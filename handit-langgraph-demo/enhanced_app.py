import os
import time
from typing import TypedDict, List, Optional, Literal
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
AGENT_NAME = "globant talk"


class State(TypedDict):
    question: str
    intent: Optional[str]
    context: List[Hit]
    answer: str
    confidence_score: float
    requires_escalation: bool
    sentiment: str
    quality_score: float
    used_prompt: str
    execution_id: Optional[str]
    processing_steps: List[str]


def fetch_best_prompt(model_id: str) -> Optional[str]:
    try:
        opt = tracker.fetch_optimized_prompt(model_id)
        return opt.get("prompt") if isinstance(opt, dict) else opt
    except Exception:
        return None


def node_intent_classifier(state: State) -> State:
    """LLM-powered intent classification."""
    execution_id = state.get("execution_id")
    question = state["question"]
    
    # LLM-based intent classification
    intent_prompt = """You are an intent classifier for customer service. 
    Classify the following customer message into ONE of these categories:
    - returns (return, refund, exchange requests)
    - warranty (warranty questions, defects, repairs)
    - pricing (cost, price, discounts, offers)
    - support (how-to, setup, usage instructions)
    - general (everything else)
    
    Respond with ONLY the category name, nothing else.
    
    Customer message: {question}"""
    
    contents = [{"role": "user", "parts": [{"text": intent_prompt.format(question=question)}]}]
    
    # Call LLM for intent classification
    cli = genai.Client()
    t0 = time.time()
    resp = cli.models.generate_content(model=TEXT_MODEL, contents=contents)
    latency_ms = int((time.time() - t0) * 1000)
    
    intent = (resp.text or "general").strip().lower()
    if intent not in ["returns", "warranty", "pricing", "support", "general"]:
        intent = "general"
    
    # Track the LLM-based intent classification
    if execution_id:
        tracker.track_node(
            input={
                "systemPrompt": intent_prompt.format(question="<question>"),
                "userPrompt": question,
                "extraDetails": {
                    "model": TEXT_MODEL,
                    "temperature": 0.1,
                    "task": "intent_classification",
                    "valid_intents": ["returns", "warranty", "pricing", "support", "general"]
                }
            },
            output={
                "detected_intent": intent,
                "latency_ms": latency_ms,
                "confidence": 0.9,
                "classification_method": "llm_based"
            },
            node_name="llm_intent_classifier",
            agent_name=AGENT_NAME,
            node_type="llm",
            execution_id=execution_id
        )
    
    steps = state.get("processing_steps", [])
    steps.append(f"LLM classified intent as: {intent}")
    
    return {**state, "intent": intent, "processing_steps": steps}


def node_sentiment_analyzer(state: State) -> State:
    """LLM-powered sentiment analysis."""
    execution_id = state.get("execution_id")
    question = state["question"]
    
    # LLM-based sentiment analysis
    sentiment_prompt = """You are a sentiment analyzer for customer service. 
    Analyze the emotional tone of the following customer message.
    
    Respond with ONLY one word:
    - positive (happy, satisfied, grateful tone)
    - negative (frustrated, angry, disappointed tone)  
    - neutral (factual, no emotional indicators)
    
    Customer message: {question}"""
    
    contents = [{"role": "user", "parts": [{"text": sentiment_prompt.format(question=question)}]}]
    
    # Call LLM for sentiment analysis
    cli = genai.Client()
    t0 = time.time()
    resp = cli.models.generate_content(model=TEXT_MODEL, contents=contents)
    latency_ms = int((time.time() - t0) * 1000)
    
    sentiment = (resp.text or "neutral").strip().lower()
    if sentiment not in ["positive", "negative", "neutral"]:
        sentiment = "neutral"
    
    # Track the LLM-based sentiment analysis
    if execution_id:
        tracker.track_node(
            input={
                "systemPrompt": sentiment_prompt.format(question="<question>"),
                "userPrompt": question,
                "extraDetails": {
                    "model": TEXT_MODEL,
                    "temperature": 0.1,
                    "task": "sentiment_analysis",
                    "valid_sentiments": ["positive", "negative", "neutral"]
                }
            },
            output={
                "detected_sentiment": sentiment,
                "latency_ms": latency_ms,
                "confidence": 0.85,
                "analysis_method": "llm_based"
            },
            node_name="llm_sentiment_analyzer",
            agent_name=AGENT_NAME,
            node_type="llm",
            execution_id=execution_id
        )
    
    steps = state.get("processing_steps", [])
    steps.append(f"LLM analyzed sentiment as: {sentiment}")
    
    return {**state, "sentiment": sentiment, "processing_steps": steps}


def node_context_retriever(state: State) -> State:
    """Enhanced context retrieval with intent-aware search."""
    execution_id = state.get("execution_id")
    question = state["question"]
    intent = state.get("intent", "general")
    
    # Adjust search based on intent
    if intent == "returns":
        search_query = f"return policy {question}"
    elif intent == "warranty":
        search_query = f"warranty coverage {question}"
    else:
        search_query = question
    
    # Perform the retrieval
    hits = search(search_query, k=4)
    
    # Calculate relevance threshold based on intent
    relevance_threshold = 0.8 if intent in ["returns", "warranty"] else 0.6
    relevant_hits = [hit for hit in hits if hit.score >= relevance_threshold]
    
    # Track the enhanced retrieval
    if execution_id:
        tracker.track_node(
            input={
                "toolName": "enhanced_context_retriever",
                "parameters": {
                    "original_query": question,
                    "enhanced_query": search_query,
                    "intent": intent,
                    "top_k": 4,
                    "relevance_threshold": relevance_threshold
                },
                "extraDetails": {
                    "vector_db": "chroma",
                    "collection": "supergizmo_policies", 
                    "embedding_model": "gemini-embedding-001",
                    "intent_based_enhancement": True
                }
            },
            output={
                "query": search_query,
                "similar_documents": [
                    {
                        "content": hit.text,
                        "similarity_score": round(hit.score, 3),
                        "document_id": hit.doc_id,
                        "above_threshold": hit.score >= relevance_threshold
                    } for hit in hits
                ],
                "total_results": len(hits),
                "relevant_results": len(relevant_hits)
            },
            node_name="enhanced_context_retriever",
            agent_name=AGENT_NAME,
            node_type="tool",
            execution_id=execution_id
        )
    
    steps = state.get("processing_steps", [])
    steps.append(f"Retrieved {len(relevant_hits)} relevant documents")
    
    return {**state, "context": relevant_hits, "processing_steps": steps}


def node_confidence_evaluator(state: State) -> State:
    """Evaluate confidence in our ability to answer the question."""
    execution_id = state.get("execution_id")
    context = state.get("context", [])
    intent = state.get("intent", "general")
    sentiment = state.get("sentiment", "neutral")
    
    # Calculate confidence based on multiple factors
    base_confidence = len(context) * 0.25  # 0.25 per relevant document
    
    # Intent bonus
    if intent in ["returns", "warranty"]:
        intent_bonus = 0.2
    else:
        intent_bonus = 0.0
    
    # Sentiment adjustment
    if sentiment == "negative":
        sentiment_penalty = -0.1
    else:
        sentiment_penalty = 0.0
    
    # Document quality score
    if context:
        avg_score = sum(hit.score for hit in context) / len(context)
        quality_bonus = (avg_score - 0.7) * 0.3
    else:
        quality_bonus = 0.0
    
    confidence = min(1.0, max(0.0, base_confidence + intent_bonus + sentiment_penalty + quality_bonus))
    
    # Determine if escalation is needed
    requires_escalation = confidence < 0.5 or sentiment == "negative"
    
    # Track confidence evaluation
    if execution_id:
        tracker.track_node(
            input={
                "toolName": "confidence_evaluator",
                "parameters": {
                    "context_count": len(context),
                    "intent": intent,
                    "sentiment": sentiment
                },
                "extraDetails": {
                    "base_confidence": base_confidence,
                    "intent_bonus": intent_bonus,
                    "sentiment_penalty": sentiment_penalty,
                    "quality_bonus": quality_bonus
                }
            },
            output={
                "confidence_score": round(confidence, 3),
                "requires_escalation": requires_escalation,
                "recommendation": "escalate" if requires_escalation else "proceed"
            },
            node_name="confidence_evaluator",
            agent_name=AGENT_NAME,
            node_type="tool",
            execution_id=execution_id
        )
    
    steps = state.get("processing_steps", [])
    steps.append(f"Confidence evaluated: {confidence:.2f}")
    
    return {
        **state, 
        "confidence_score": confidence, 
        "requires_escalation": requires_escalation,
        "processing_steps": steps
    }


def node_response_generator(state: State) -> State:
    """Generate response with enhanced prompting based on state."""
    execution_id = state.get("execution_id")
    question = state["question"]
    context = state.get("context", [])
    intent = state.get("intent", "general")
    sentiment = state.get("sentiment", "neutral")
    confidence = state.get("confidence_score", 0.5)
    
    # Choose system prompt based on context
    base_prompt = fetch_best_prompt("support-agent-gemini") or BASELINE_SYSTEM
    
    # Enhance prompt based on intent and sentiment
    if intent == "returns" and sentiment == "negative":
        enhanced_prompt = base_prompt + "\n\nNote: Customer seems frustrated about returns. Be empathetic and clear about the policy."
    elif intent == "warranty" and confidence < 0.5:
        enhanced_prompt = base_prompt + "\n\nNote: Limited information available. Be honest about limitations and suggest contacting support."
    elif sentiment == "negative":
        enhanced_prompt = base_prompt + "\n\nNote: Customer appears frustrated. Use empathetic language and prioritize helpful solutions."
    else:
        enhanced_prompt = base_prompt
    
    # Prepare context
    ctx_lines = []
    for h in context:
        ctx_lines.append(f"[{h.doc_id}] {h.text}")
    context_block = "\n".join(ctx_lines) if ctx_lines else "(no context)"
    
    full_prompt = f"SYSTEM:\n{enhanced_prompt}\n\nCONTEXT:\n{context_block}\n\nUSER_QUESTION:\n{question}"
    
    contents = [{"role": "user", "parts": [{"text": full_prompt}]}]
    
    # Generate response
    cli = genai.Client()
    t0 = time.time()
    resp = cli.models.generate_content(model=TEXT_MODEL, contents=contents)
    latency_ms = int((time.time() - t0) * 1000)
    
    answer = (resp.text or "").strip()
    console.print(f"[cyan]Gemini latency:[/] {latency_ms} ms")
    
    # Track the enhanced generation
    if execution_id:
        tracker.track_node(
            input={
                "systemPrompt": enhanced_prompt,
                "userPrompt": question,
                "extraDetails": {
                    "model": TEXT_MODEL,
                    "temperature": 0.7,
                    "context_included": True,
                    "context_documents": len(context),
                    "intent": intent,
                    "sentiment": sentiment,
                    "confidence_score": confidence,
                    "prompt_enhancement": enhanced_prompt != base_prompt
                }
            },
            output={
                "answer": answer,
                "latency_ms": latency_ms,
                "answer_length": len(answer),
                "contains_escalation": "contact" in answer.lower() or "support" in answer.lower()
            },
            node_name="enhanced_response_generator",
            agent_name=AGENT_NAME,
            node_type="llm",
            execution_id=execution_id
        )
    
    steps = state.get("processing_steps", [])
    steps.append(f"Response generated ({len(answer)} chars)")
    
    return {
        **state,
        "answer": answer,
        "used_prompt": ("optimized" if enhanced_prompt != BASELINE_SYSTEM else "baseline"),
        "processing_steps": steps
    }


def node_quality_checker(state: State) -> State:
    """LLM-powered response quality assessment."""
    execution_id = state.get("execution_id")
    question = state["question"]
    answer = state.get("answer", "")
    context = state.get("context", [])
    
    # LLM-based quality assessment
    quality_prompt = """You are a quality assessment expert for customer service responses.
    
    Evaluate this customer service response on a scale of 1-10 based on:
    - Accuracy and relevance to the question
    - Helpfulness and completeness
    - Professional tone and clarity
    - Appropriate use of available context
    
    Respond with ONLY a number from 1-10, nothing else.
    
    Customer Question: {question}
    
    Available Context: {context}
    
    Agent Response: {answer}"""
    
    context_text = "\n".join([f"- {hit.text}" for hit in context]) if context else "No context available"
    
    contents = [{"role": "user", "parts": [{"text": quality_prompt.format(
        question=question,
        context=context_text,
        answer=answer
    )}]}]
    
    # Call LLM for quality assessment
    cli = genai.Client()
    t0 = time.time()
    resp = cli.models.generate_content(model=TEXT_MODEL, contents=contents)
    latency_ms = int((time.time() - t0) * 1000)
    
    try:
        quality_score = float((resp.text or "5").strip())
        quality_score = max(1, min(10, quality_score))  # Clamp to 1-10 range
    except:
        quality_score = 5.0  # Default fallback
    
    # Track the LLM-based quality assessment
    if execution_id:
        tracker.track_node(
            input={
                "systemPrompt": quality_prompt.format(question="<question>", context="<context>", answer="<answer>"),
                "userPrompt": f"Question: {question}\nAnswer: {answer}",
                "extraDetails": {
                    "model": TEXT_MODEL,
                    "temperature": 0.1,
                    "task": "quality_assessment",
                    "evaluation_criteria": ["accuracy", "helpfulness", "tone", "context_usage"],
                    "context_documents": len(context)
                }
            },
            output={
                "quality_score": quality_score,
                "latency_ms": latency_ms,
                "assessment_method": "llm_based",
                "score_range": "1-10"
            },
            node_name="llm_quality_checker",
            agent_name=AGENT_NAME,
            node_type="llm",
            execution_id=execution_id
        )
    
    steps = state.get("processing_steps", [])
    steps.append(f"Quality assessed: {quality_score}/10")
    
    return {**state, "quality_score": quality_score, "processing_steps": steps}


def node_escalation_handler(state: State) -> State:
    """Handle escalation cases with special messaging."""
    execution_id = state.get("execution_id")
    answer = state.get("answer", "")
    
    escalation_message = "\n\n🔄 For additional assistance, please contact our support team at support@supergizmo.com or call 1-800-GIZMO."
    enhanced_answer = answer + escalation_message
    
    # Track escalation
    if execution_id:
        tracker.track_node(
            input={
                "toolName": "escalation_handler",
                "parameters": {
                    "original_answer": answer,
                    "escalation_needed": True
                },
                "extraDetails": {
                    "escalation_type": "automatic",
                    "contact_info_added": True
                }
            },
            output={
                "enhanced_answer": enhanced_answer,
                "escalation_message_added": True
            },
            node_name="escalation_handler",
            agent_name=AGENT_NAME,
            node_type="tool",
            execution_id=execution_id
        )
    
    steps = state.get("processing_steps", [])
    steps.append("Escalation message added")
    
    return {**state, "answer": enhanced_answer, "processing_steps": steps}


def should_escalate(state: State) -> Literal["escalate", "respond"]:
    """Decide whether to escalate or respond directly."""
    return "escalate" if state.get("requires_escalation", False) else "respond"


def build_enhanced_graph():
    """Build the enhanced LangGraph workflow."""
    g = StateGraph(State)
    
    # Add all nodes
    g.add_node("intent_classifier", node_intent_classifier)
    g.add_node("sentiment_analyzer", node_sentiment_analyzer)
    g.add_node("context_retriever", node_context_retriever)
    g.add_node("confidence_evaluator", node_confidence_evaluator)
    g.add_node("response_generator", node_response_generator)
    g.add_node("quality_checker", node_quality_checker)
    g.add_node("escalation_handler", node_escalation_handler)
    
    # Define the workflow
    g.add_edge(START, "intent_classifier")
    g.add_edge("intent_classifier", "sentiment_analyzer")
    g.add_edge("sentiment_analyzer", "context_retriever")
    g.add_edge("context_retriever", "confidence_evaluator")
    
    # Conditional routing based on escalation need
    g.add_conditional_edges(
        "confidence_evaluator",
        should_escalate,
        {
            "respond": "response_generator",
            "escalate": "response_generator"  # Still generate response first
        }
    )
    
    # Always check quality after response generation
    g.add_edge("response_generator", "quality_checker")
    
    # After quality check, decide on escalation
    g.add_conditional_edges(
        "quality_checker",
        should_escalate,
        {
            "escalate": "escalation_handler",
            "respond": END
        }
    )
    
    g.add_edge("escalation_handler", END)
    
    return g.compile()


def run_enhanced_workflow(question: str) -> str:
    """Run the enhanced customer service workflow."""
    # Start tracing session
    tracing_response = tracker.start_tracing(agent_name=AGENT_NAME)
    execution_id = tracing_response.get("executionId") if tracing_response else None
    
    console.print(f"[dim]Execution ID: {execution_id}[/]")
    
    try:
        graph = build_enhanced_graph()
        final = graph.invoke({
            "question": question,
            "intent": None,
            "context": [],
            "answer": "",
            "confidence_score": 0.0,
            "requires_escalation": False,
            "sentiment": "neutral",
            "quality_score": 0.0,
            "used_prompt": "baseline",
            "execution_id": execution_id,
            "processing_steps": []
        })
        
        # Display workflow summary
        console.print(f"[dim]Processing steps:[/]")
        for step in final.get("processing_steps", []):
            console.print(f"[dim]  • {step}[/]")
        
        console.print(f"[dim]Intent: {final.get('intent', 'unknown')} | "
                     f"Sentiment: {final.get('sentiment', 'unknown')} | "
                     f"Confidence: {final.get('confidence_score', 0):.2f} | "
                     f"Quality: {final.get('quality_score', 0):.1f}/10 | "
                     f"Escalation: {final.get('requires_escalation', False)}[/]")
        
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
    parser.add_argument("--ask", type=str, help="Ask a question to the enhanced agent")
    args = parser.parse_args()

    if args.seed:
        pathlib.Path("data/docs").mkdir(parents=True, exist_ok=True)
        docs = [
            ("returns_v1", "SuperGizmo Return Policy: You can return within 45 days with receipt."),
            ("battery", "SuperGizmo battery is covered for 1 year under limited warranty."),
            ("warranty_details", "SuperGizmo warranty covers manufacturing defects but not physical damage."),
            ("support_contact", "For technical support, contact us at support@supergizmo.com or 1-800-GIZMO.")
        ]
        seed_docs(docs)
        console.print("[green]Seeded enhanced docs into Chroma[/]")

    if args.ask:
        console.rule("[bold]Enhanced Support Agent")
        ans = run_enhanced_workflow(args.ask)
        console.print("\n[green]Answer:[/]\n" + ans)
        console.print("\n[dim]Check Handit → Tracing to see the enhanced multi-LLM workflow.[/]") 