#!/usr/bin/env python3

import argparse
import hashlib
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Load environment variables from .env file
try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()
except ImportError:
    # python-dotenv not installed, skip loading .env
    pass

# External deps
try:
    import chromadb  # type: ignore
except Exception as e:  # pragma: no cover
    chromadb = None  # type: ignore

try:
    import google.generativeai as genai  # type: ignore
except Exception:
    genai = None  # type: ignore

try:
    from rich import box  # type: ignore
    from rich.console import Console  # type: ignore
    from rich.table import Table  # type: ignore
    from rich.panel import Panel  # type: ignore
    from rich.text import Text  # type: ignore
except Exception:
    Console = None  # type: ignore


# ---------------------------
# Globals / Defaults
# ---------------------------
console = Console() if Console else None
DEFAULT_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "text-embedding-004")
DEFAULT_TEXT_MODEL = os.getenv("GEMINI_TEXT_MODEL", "gemini-1.5-pro")
DEFAULT_THRESHOLD = 0.92
DEFAULT_PERSIST_DIR = str(Path("./data").resolve())

# Simple exact cache in memory
exact_cache: Dict[str, str] = {}


# ---------------------------
# Utils
# ---------------------------

def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_dirs(persist_dir: str) -> None:
    Path(persist_dir).mkdir(parents=True, exist_ok=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------
# Chroma setup
# ---------------------------

def load_chroma(persist_dir: str):
    if chromadb is None:
        raise RuntimeError("chromadb is not installed. pip install chromadb")

    ensure_dirs(persist_dir)
    # Use new Chroma client API
    client = chromadb.PersistentClient(path=persist_dir)
    try:
        col = client.get_or_create_collection(
            name="semantic_cache", metadata={"hnsw:space": "cosine"}
        )
    except Exception:
        # Recreate collection if corrupted
        try:
            client.delete_collection("semantic_cache")
        except Exception:
            pass
        col = client.get_or_create_collection(
            name="semantic_cache", metadata={"hnsw:space": "cosine"}
        )
    return col


# ---------------------------
# Gemini helpers
# ---------------------------

def require_gemini() -> None:
    if genai is None:
        raise RuntimeError("google-generativeai is not installed. pip install google-generativeai")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment")
    genai.configure(api_key=api_key)


def embed_texts_gemini(texts: List[str], model: str) -> List[List[float]]:
    require_gemini()
    vectors: List[List[float]] = []
    for t in texts:
        try:
            result: Any = genai.embed_content(model=model, content=t)
            # Handle multiple possible response shapes
            if hasattr(result, "embedding"):
                emb = result.embedding
                if hasattr(emb, "values"):
                    vectors.append(list(emb.values))
                elif isinstance(emb, list):
                    vectors.append(emb)
                else:
                    vectors.append(list(emb))
            elif isinstance(result, dict) and "embedding" in result:
                emb = result["embedding"]
                if isinstance(emb, dict) and "values" in emb:
                    vectors.append(list(emb["values"]))
                elif isinstance(emb, list):
                    vectors.append(emb)
                else:
                    vectors.append(list(emb))
            else:
                # Fallback assume list
                if isinstance(result, list):
                    vectors.append(result)
                else:
                    raise ValueError(f"Unexpected embed_content result type: {type(result)}")
        except Exception as e:
            raise RuntimeError(f"Embedding failed for text: {t[:80]}... Error: {e}")
    return vectors


def llm_answer_gemini(q: str, model: str, simulate_ms: int = 0) -> str:
    require_gemini()
    if simulate_ms:
        time.sleep(simulate_ms / 1000.0)
    prompt = f"Answer succinctly:\n\nUser: {q}"
    resp = genai.GenerativeModel(model_name=model).generate_content(prompt)
    return (resp.text or "").strip()


# ---------------------------
# Cache helpers
# ---------------------------

def exact_get(cache: Dict[str, str], q: str) -> Optional[str]:
    return cache.get(q)


def exact_put(cache: Dict[str, str], q: str, ans: str) -> None:
    cache[q] = ans


def _cosine_from_distance(distance: float) -> float:
    # For cosine space, Chroma returns distance; similarity approximated as 1 - distance
    # Clamp to [-1, 1] for display sanity
    sim = 1.0 - float(distance)
    if sim > 1.0:
        sim = 1.0
    if sim < -1.0:
        sim = -1.0
    return sim


def semantic_get(col, q_emb: List[float], threshold: float) -> Tuple[Optional[str], float]:
    if col is None:
        return None, 0.0
    res = col.query(
        query_embeddings=[q_emb],
        n_results=1,
        include=["documents", "metadatas", "distances"],
    )
    docs = res.get("documents") or []
    dists = res.get("distances") or []

    if not docs or not docs[0]:
        return None, 0.0

    distance = float(dists[0][0]) if dists and dists[0] else 1.0
    sim = _cosine_from_distance(distance)
    ans = docs[0][0]

    if sim >= threshold:
        return ans, sim
    return None, sim


def semantic_put(col, q: str, q_emb: List[float], ans: str) -> None:
    if col is None:
        return
    item_id = sha256_text(q)
    col.upsert(
        ids=[item_id],
        embeddings=[q_emb],
        documents=[ans],
        metadatas=[{"question": q, "added_at": now_iso()}],
    )


# ---------------------------
# Pipeline
# ---------------------------

def answer_with_cache(q: str, threshold: float, models: Dict[str, str], caches: Dict[str, Any]) -> Dict[str, Any]:
    """
    Runs: exact -> semantic -> LLM
    Returns dict with keys:
      {"answer","source":"exact|semantic|llm","similarity":float|None,
       "latency_ms":{"embed":..,"semantic_query":..,"llm":..},
       "chars":{"prompt":int,"response":int}}
    """
    text_model = models.get("text_model", DEFAULT_TEXT_MODEL)
    embed_model = models.get("embed_model", DEFAULT_EMBED_MODEL)
    simulate_ms = int(models.get("simulate_ms", 0) or 0)

    col = caches["semantic_col"]
    ex_cache = caches["exact_cache"]

    # 1) Exact
    exact = exact_get(ex_cache, q)
    if exact is not None:
        return {
            "question": q,
            "answer": exact,
            "source": "exact",
            "similarity": None,
            "latency_ms": {"embed": 0, "semantic_query": 0, "llm": 0},
            "chars": {"prompt": 0, "response": len(exact)},
        }

    # 2) Semantic
    t0 = time.perf_counter()
    q_emb = embed_texts_gemini([q], model=embed_model)[0]
    embed_ms = int((time.perf_counter() - t0) * 1000)

    t1 = time.perf_counter()
    sem_ans, sim = semantic_get(col, q_emb, threshold)
    sem_ms = int((time.perf_counter() - t1) * 1000)

    if sem_ans is not None:
        return {
            "question": q,
            "answer": sem_ans,
            "source": "semantic",
            "similarity": float(sim),
            "latency_ms": {"embed": embed_ms, "semantic_query": sem_ms, "llm": 0},
            "chars": {"prompt": 0, "response": len(sem_ans)},
        }

    # 3) LLM fallback
    t2 = time.perf_counter()
    answer = llm_answer_gemini(q, model=text_model, simulate_ms=simulate_ms)
    llm_ms = int((time.perf_counter() - t2) * 1000)

    # Store
    exact_put(ex_cache, q, answer)
    semantic_put(col, q, q_emb, answer)

    prompt_len = len(f"Answer succinctly:\n\nUser: {q}")

    return {
        "question": q,
        "answer": answer,
        "source": "llm",
        "similarity": float(sim),
        "latency_ms": {"embed": embed_ms, "semantic_query": sem_ms, "llm": llm_ms},
        "chars": {"prompt": prompt_len, "response": len(answer)},
    }


# ---------------------------
# Reporting
# ---------------------------

def _console() -> Console:
    if console is None:
        raise RuntimeError("rich is not installed. pip install rich")
    return console


def print_report(row: Dict[str, Any]) -> None:
    c = _console()
    src = row["source"]
    color = {"exact": "green", "semantic": "cyan", "llm": "yellow"}.get(src, "white")
    title = Text(f"Cache Pipeline • {src.upper()}", style=color)

    table = Table(box=box.MINIMAL, show_header=True, title=title)
    table.add_column("Query", overflow="fold", max_width=60)
    table.add_column("Source")
    table.add_column("Similarity")
    table.add_column("Embed ms", justify="right")
    table.add_column("SemQ ms", justify="right")
    table.add_column("LLM ms", justify="right")
    table.add_column("Prompt", justify="right")
    table.add_column("Resp", justify="right")

    sim = row.get("similarity")
    sim_txt = f"{sim:.3f}" if isinstance(sim, (int, float)) else "—"
    lat = row.get("latency_ms", {})
    chars = row.get("chars", {})

    query_preview = (row.get("question", "") or "").strip()
    table.add_row(
        query_preview,
        src,
        sim_txt,
        str(lat.get("embed", 0)),
        str(lat.get("semantic_query", 0)),
        str(lat.get("llm", 0)),
        str(chars.get("prompt", 0)),
        str(chars.get("response", 0)),
    )

    c.print(table)


def print_summary(rows: List[Dict[str, Any]]) -> None:
    c = _console()
    table = Table(title="Latency & Cost Summary", box=box.SIMPLE_HEAVY)
    table.add_column("Step", justify="right")
    table.add_column("Query snippet")
    table.add_column("Source")
    table.add_column("Similarity")
    table.add_column("Embed ms", justify="right")
    table.add_column("SemQ ms", justify="right")
    table.add_column("LLM ms", justify="right")
    table.add_column("Prompt", justify="right")
    table.add_column("Resp", justify="right")

    for i, r in enumerate(rows, start=1):
        sim = r.get("similarity")
        sim_txt = f"{sim:.3f}" if isinstance(sim, (int, float)) else "—"
        q = r.get("question", "")
        q_snip = (q[:28] + "…") if len(q) > 30 else q
        lat = r.get("latency_ms", {})
        chars = r.get("chars", {})
        table.add_row(
            str(i),
            q_snip,
            r.get("source", ""),
            sim_txt,
            str(lat.get("embed", 0)),
            str(lat.get("semantic_query", 0)),
            str(lat.get("llm", 0)),
            str(chars.get("prompt", 0)),
            str(chars.get("response", 0)),
        )

    c.print(table)


# ---------------------------
# CLI
# ---------------------------

def cmd_warm(args: argparse.Namespace) -> None:
    c = _console()
    threshold = float(args.threshold)
    persist_dir = args.persist_dir
    models = {
        "text_model": args.model,
        "embed_model": args.embed_model,
        "simulate_ms": args.simulate_latency_ms,
    }
    col = load_chroma(persist_dir)
    rows = []
    try:
        row = answer_with_cache(
            args.q,
            threshold=threshold,
            models=models,
            caches={"semantic_col": col, "exact_cache": exact_cache},
        )
        rows.append(row)
        print_report(row)
        print_summary(rows)
    except Exception as e:
        c.print(Panel(f"[red]Error:[/red] {e}", title="Failure"))
        sys.exit(1)


def cmd_demo(args: argparse.Namespace) -> None:
    c = _console()
    threshold = float(args.threshold)
    persist_dir = args.persist_dir
    models = {
        "text_model": DEFAULT_TEXT_MODEL,
        "embed_model": args.embed_model,
        "simulate_ms": args.simulate_latency_ms,
    }
    col = load_chroma(persist_dir)

    # Reset caches for clean demo
    exact_cache.clear()
    try:
        col.delete(where={})
    except Exception:
        pass

    if console:
        console.rule("📚 Semantic Cache Demo")
        c.print(f"Persist dir: [bold]{persist_dir}[/bold]")
        c.print(f"Embed model: [bold]{models['embed_model']}[/bold], Text model: [bold]{models['text_model']}[/bold]")
        c.print(f"Threshold τ: [bold]{threshold}[/bold]")

    q1 = "What is the return window for SuperGizmo?"
    q2 = "How long do I have to return a SuperGizmo after purchase?"
    q3 = "What is the return window for SuperGizmo?"

    rows: List[Dict[str, Any]] = []
    for q in [q1, q2, q3]:
        row = answer_with_cache(
            q,
            threshold=threshold,
            models=models,
            caches={"semantic_col": col, "exact_cache": exact_cache},
        )
        print_report(row)
        rows.append(row)

    print_summary(rows)

    # Hint if the second one missed narrowly
    try:
        r2 = rows[1]
        if r2.get("source") != "semantic":
            sim = r2.get("similarity")
            if isinstance(sim, (int, float)) and abs(sim - threshold) <= 0.02:
                c.print("[yellow]Hint:[/yellow] Similarity close to τ. Consider tuning --threshold.")
    except Exception:
        pass


def cmd_clear(args: argparse.Namespace) -> None:
    c = _console()
    col = load_chroma(args.persist_dir)
    before = 0
    try:
        before = col.count()
    except Exception:
        pass

    exact_cache.clear()
    try:
        col.delete(where={})
    except Exception:
        pass
    after = 0
    try:
        after = col.count()
    except Exception:
        pass
    c.print(f"Cleared exact cache and semantic collection (before={before}, after={after}).")


def cmd_stats(args: argparse.Namespace) -> None:
    c = _console()
    col = load_chroma(args.persist_dir)
    count = col.count()

    # Fetch a reasonable number of items to sort by added_at
    got = col.get(include=["documents", "metadatas"], limit=min(count, 1000))
    items: List[Tuple[str, str, str]] = []  # (added_at, question, answer)
    docs = got.get("documents") or []
    metas = got.get("metadatas") or []

    for i in range(len(docs)):
        doc = docs[i] if i < len(docs) else ""
        meta = metas[i] if i < len(metas) else {}
        added_at = (meta or {}).get("added_at", "")
        question = (meta or {}).get("question", "")
        answer = doc or ""
        items.append((added_at, question, answer))

    items.sort(key=lambda x: x[0], reverse=True)

    table = Table(title=f"Semantic Store • {count} items", box=box.SIMPLE)
    table.add_column("added_at")
    table.add_column("question")
    table.add_column("answer preview")

    for added_at, question, answer in items[: min(5, len(items))]:
        q_snip = (question[:60] + "…") if len(question) > 60 else question
        a_snip = (answer[:48] + "…") if len(answer) > 50 else answer
        table.add_row(added_at, q_snip, a_snip)

    c.print(table)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Semantic Cache Demo (Exact + Chroma)"
    )
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD, help="Semantic hit threshold τ"
    )
    parser.add_argument(
        "--persist-dir",
        type=str,
        default=DEFAULT_PERSIST_DIR,
        help="Chroma persistence directory",
    )
    parser.add_argument(
        "--embed-model",
        type=str,
        default=DEFAULT_EMBED_MODEL,
        help="Embedding model (Gemini)",
    )
    parser.add_argument(
        "--model", type=str, default=DEFAULT_TEXT_MODEL, help="Text model (Gemini)"
    )
    parser.add_argument(
        "--simulate-latency-ms",
        type=int,
        default=0,
        help="Simulated LLM latency to accentuate wins",
    )

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_warm = sub.add_parser("warm", help="Run one query through the cache pipeline")
    p_warm.add_argument("--q", type=str, required=True, help="Query text")
    p_warm.set_defaults(func=cmd_warm)

    p_demo = sub.add_parser("demo", help="Run the 3-step demo sequence")
    p_demo.set_defaults(func=cmd_demo)

    p_clear = sub.add_parser("clear", help="Clear both exact and semantic caches")
    p_clear.set_defaults(func=cmd_clear)

    p_stats = sub.add_parser("stats", help="Show semantic store stats and samples")
    p_stats.set_defaults(func=cmd_stats)

    return parser


def main(argv: Optional[List[str]] = None) -> None:
    if Console is None:
        print("[error] rich is not installed. pip install rich")
        sys.exit(1)

    parser = build_parser()
    args = parser.parse_args(argv)

    # Print banner
    if console:
        console.rule("⏱️ Semantic Cache = Instant Latency/Cost Win")
        console.print(
            f"Persist dir: [bold]{args.persist_dir}[/bold] • Embed: [bold]{args.embed_model}[/bold] • Text: [bold]{args.model}[/bold] • τ=[bold]{args.threshold}[/bold]"
        )

    # Run subcommand
    args.func(args)


if __name__ == "__main__":
    main() 