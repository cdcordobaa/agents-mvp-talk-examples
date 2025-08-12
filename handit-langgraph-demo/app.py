import os
import time
from typing import TypedDict, List, Optional
from pathlib import Path
from dotenv import load_dotenv
from rich.console import Console
from langgraph.graph import StateGraph, START, END
from google import genai
from handit_service import tracker
from rag import Hit, search, seed_docs
from prompts import BASELINE_SYSTEM

# Load .env from parent directory
env_path = Path(__file__).parent.parent / '.env'
load_dotenv(env_path)

console = Console()
TEXT_MODEL = os.getenv("GEMINI_TEXT_MODEL", "gemini-2.5-flash")
AGENT_NAME = "globant talk"  # Updated to match documentation


class State(TypedDict):
    question: str
    context: List[Hit]
    answer: str
    used_prompt: str
    execution_id: Optional[str]


def fetch_best_prompt(model_id: str) -> Optional[str]:
    try:
        opt = tracker.fetch_optimized_prompt(model_id)
        return opt.get("prompt") if isinstance(opt, dict) else opt
    except Exception:
        return None


def node_retrieve(state: State) -> State:
    execution_id = state.get("execution_id")
    query = state["question"]
    
    # Perform the retrieval
    hits = search(query, k=4)
    
    # Track the node operation with detailed structure matching documentation
    if execution_id:
        tracker.track_node(
            input={
                "toolName": "get_context_from_vector_db",
                "parameters": {
                    "query": query,
                    "top_k": 4,
                    "similarity_threshold": 0.7
                },
                "extraDetails": {
                    "vector_db": "chroma",
                    "collection": "supergizmo_policies",
                    "embedding_model": "gemini-embedding-001"
                }
            },
            output={
                "query": query,
                "similar_documents": [
                    {
                        "content": hit.text,
                        "similarity_score": round(hit.score, 3),
                        "document_id": hit.doc_id
                    } for hit in hits
                ],
                "total_results": len(hits)
            },
            node_name="vector_context_retriever",
            agent_name=AGENT_NAME,
            node_type="tool",
            execution_id=execution_id
        )
    
    return {**state, "context": hits}


def node_answer(state: State) -> State:
    execution_id = state.get("execution_id")
    model_id = "support-agent-gemini"
    system_prompt = fetch_best_prompt(model_id) or BASELINE_SYSTEM

    # Prepare context
    ctx_lines = []
    for h in state["context"]:
        ctx_lines.append(f"[{h.doc_id}] {h.text}")
    context_block = "\n".join(ctx_lines) if ctx_lines else "(no context)"

    full_prompt = f"SYSTEM:\n{system_prompt}\n\nCONTEXT:\n{context_block}\n\nUSER_QUESTION:\n{state['question']}"

    contents = [
        {
            "role": "user",
            "parts": [{"text": full_prompt}],
        }
    ]

    # Perform the LLM call
    cli = genai.Client()
    t0 = time.time()
    resp = cli.models.generate_content(model=TEXT_MODEL, contents=contents)
    latency_ms = int((time.time() - t0) * 1000)

    answer = (resp.text or "").strip()
    console.print(f"[cyan]Gemini latency:[/] {latency_ms} ms")

    # Track the node operation with detailed structure matching documentation
    if execution_id:
        tracker.track_node(
            input={
                "systemPrompt": system_prompt,
                "userPrompt": state["question"],
                "extraDetails": {
                    "model": TEXT_MODEL,
                    "temperature": 0.7,
                    "context_included": True,
                    "context_documents": len(state["context"])
                }
            },
            output=answer,
            node_name="response_generator",
            agent_name=AGENT_NAME,
            node_type="llm",
            execution_id=execution_id
        )

    return {
        **state,
        "answer": answer,
        "used_prompt": ("optimized" if system_prompt != BASELINE_SYSTEM else "baseline"),
    }


def build_graph():
    g = StateGraph(State)
    g.add_node("retrieve", node_retrieve)
    g.add_node("answer", node_answer)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "answer")
    g.add_edge("answer", END)
    return g.compile()


def run_once(question: str) -> str:
    """Process a customer request with full Handit.ai tracing."""
    # Start tracing session
    tracing_response = tracker.start_tracing(agent_name=AGENT_NAME)
    execution_id = tracing_response.get("executionId") if tracing_response else None
    
    console.print(f"[dim]Execution ID: {execution_id}[/]")
    
    try:
        graph = build_graph()
        final = graph.invoke({
            "question": question, 
            "context": [], 
            "answer": "", 
            "used_prompt": "baseline",
            "execution_id": execution_id
        })
        
        console.print(f"[dim]Used prompt: {final['used_prompt']}[/]")
        return final["answer"]
        
    except Exception as e:
        console.print(f"[red]Error processing request: {e}[/]")
        raise
    finally:
        # End tracing session
        if execution_id:
            tracker.end_tracing(execution_id=execution_id, agent_name=AGENT_NAME)


if __name__ == "__main__":
    import argparse
    import pathlib

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", action="store_true", help="Seed example docs into Chroma")
    parser.add_argument("--ask", type=str, help="Ask a question to the agent")
    args = parser.parse_args()

    if args.seed:
        pathlib.Path("data/docs").mkdir(parents=True, exist_ok=True)
        docs = [
            (
                "returns_v1",
                "SuperGizmo Return Policy: You can return within 45 days with receipt.",
            ),
            ("battery", "SuperGizmo battery is covered for 1 year under limited warranty."),
        ]
        seed_docs(docs)
        console.print("[green]Seeded docs into Chroma[/]")

    if args.ask:
        console.rule("[bold]Support Agent")
        ans = run_once(args.ask)
        console.print("\n[green]Answer:[/]\n" + ans)
        console.print(
            "\n[dim]Check Handit → Tracing to see this execution with detailed node tracking.[/]"
        ) 