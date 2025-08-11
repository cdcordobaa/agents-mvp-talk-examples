#!/usr/bin/env python3

import argparse
import json
import os
import sys
import time
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Tuple

import numpy as np

# Optional import; only required for embedding/generation commands
try:
    import google.generativeai as genai  # type: ignore
except Exception:  # pragma: no cover - we handle absence at runtime
    genai = None  # type: ignore

# ---------------------------
# Constants and configuration
# ---------------------------
SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR / "data"
DOCS_DIR = DATA_DIR / "docs"
INDEX_PATH = DATA_DIR / "index.json"
LAST_RUN_DIR = DATA_DIR / "last_run"

DEFAULT_TEXT_MODEL = os.getenv("GEMINI_TEXT_MODEL", "gemini-1.5-pro")
DEFAULT_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "text-embedding-004")
DEFAULT_CHUNK_SIZE = 700
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_TOP_K = 4
SIMILARITY_THRESHOLD = 0.2

ANSI_RESET = "\x1b[0m"
ANSI_BOLD = "\x1b[1m"
ANSI_DIM = "\x1b[2m"
ANSI_RED = "\x1b[31m"
ANSI_GREEN = "\x1b[32m"
ANSI_YELLOW = "\x1b[33m"
ANSI_CYAN = "\x1b[36m"

# ---------------------------
# Utilities / Helpers
# ---------------------------

def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_dirs() -> None:
    """Ensure data directories exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    LAST_RUN_DIR.mkdir(parents=True, exist_ok=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def get_file_metadata(path: Path) -> Dict[str, Any]:
    stat = path.stat()
    text = path.read_text(encoding="utf-8")
    return {
        "mtime": stat.st_mtime,
        "sha256": sha256_text(text),
        "size": stat.st_size,
    }


def load_index() -> Optional[Dict[str, Any]]:
    if not INDEX_PATH.exists():
        return None
    try:
        with INDEX_PATH.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def save_index(index: Dict[str, Any]) -> None:
    with INDEX_PATH.open("w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)


def chunk_text(text: str, size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_CHUNK_OVERLAP) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    n = len(text)
    start = 0
    chunk_idx = 0
    while start < n:
        end = min(start + size, n)
        chunk_text_val = text[start:end]
        chunks.append({
            "chunk_index": chunk_idx,
            "start": start,
            "end": end,
            "text": chunk_text_val,
            "text_preview": chunk_text_val[:120].replace("\n", " ") + ("..." if end - start == size and end < n else ""),
        })
        if end == n:
            break
        start = max(0, end - overlap)
        chunk_idx += 1
    return chunks


# ---------------------------
# .env loader (no external dependency)
# ---------------------------

def _parse_env_line(line: str) -> Optional[Tuple[str, str]]:
    s = line.strip()
    if not s or s.startswith("#"):
        return None
    if s.lower().startswith("export "):
        s = s[7:].lstrip()
    if "=" not in s:
        return None
    key, val = s.split("=", 1)
    key = key.strip()
    val = val.strip()
    # strip surrounding quotes if present
    if (val.startswith("\"") and val.endswith("\"")) or (val.startswith("\'") and val.endswith("\'")):
        val = val[1:-1]
    return key, val


def load_env_file(path: Path, override: bool = False) -> Dict[str, str]:
    loaded: Dict[str, str] = {}
    if not path.exists():
        return loaded
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            parsed = _parse_env_line(line)
            if not parsed:
                continue
            key, val = parsed
            loaded[key] = val
            if override or key not in os.environ:
                os.environ[key] = val
        print(f"[info] loaded env from {path}")
    except Exception as e:
        print(f"[warn] failed to load {path}: {e}")
    return loaded


def load_env_defaults(override: bool = False) -> None:
    # Load project root .env (parent of script dir) then script dir .env then data/.env
    load_env_file(SCRIPT_DIR.parent / ".env", override=override)
    load_env_file(SCRIPT_DIR / ".env", override=override)
    load_env_file(DATA_DIR / ".env", override=override)


# ---------------------------
# Logging
# ---------------------------

def log_event(type: str, **kwargs: Any) -> None:
    payload = {"ts": now_iso(), "type": type}
    payload.update(kwargs)
    print(json.dumps(payload, ensure_ascii=False))


# ---------------------------
# Gemini helpers
# ---------------------------

def require_gemini() -> None:
    if genai is None:
        print("[error] google-generativeai is not installed. Install with: pip install google-generativeai")
        sys.exit(1)
    if not os.getenv("GEMINI_API_KEY"):
        print("[error] GEMINI_API_KEY is not set. Place it in a .env file or export it, then retry:")
        print("        echo 'GEMINI_API_KEY=YOUR_KEY_HERE' > .env")
        print("        # or\n        export GEMINI_API_KEY=YOUR_KEY_HERE")
        sys.exit(1)
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))


def embed_texts(texts: List[str], embed_model: str) -> np.ndarray:
    require_gemini()
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    
    vectors: List[List[float]] = []
    
    # Use single embedding calls (more reliable with current API)
    for text in texts:
        try:
            result = genai.embed_content(
                model=embed_model,
                content=text,
                task_type="retrieval_document"
            )
            # Extract embedding values - handle different response formats
            if hasattr(result, 'embedding'):
                if hasattr(result.embedding, 'values'):
                    vectors.append(list(result.embedding.values))
                elif isinstance(result.embedding, list):
                    vectors.append(result.embedding)
                else:
                    vectors.append(list(result.embedding))
            elif isinstance(result, dict) and 'embedding' in result:
                embedding = result['embedding']
                if isinstance(embedding, dict) and 'values' in embedding:
                    vectors.append(list(embedding['values']))
                elif isinstance(embedding, list):
                    vectors.append(embedding)
                else:
                    vectors.append(list(embedding))
            else:
                # Fallback: assume result is the embedding directly
                if isinstance(result, list):
                    vectors.append(result)
                else:
                    raise ValueError(f"Unexpected embedding result format: {type(result)}")
        except Exception as e:
            print(f"[error] Failed to embed text chunk: {e}")
            print(f"[error] Text: {text[:100]}...")
            # Use a zero vector as fallback
            vectors.append([0.0] * 768)  # Common embedding dimension
    
    if not vectors:
        return np.zeros((0, 1), dtype=np.float32)
    
    # Ensure all vectors have the same dimension
    if vectors:
        max_dim = max(len(v) for v in vectors)
        for i, v in enumerate(vectors):
            if len(v) < max_dim:
                vectors[i] = v + [0.0] * (max_dim - len(v))
    
    arr = np.array(vectors, dtype=np.float32)
    return arr


def generate_answer(prompt: str, text_model: str, temperature: float = 0.3, timeout_s: float = 60.0) -> str:
    require_gemini()
    model = genai.GenerativeModel(text_model)
    resp = model.generate_content(prompt, generation_config={"temperature": temperature}, request_options={"timeout": timeout_s})
    # Response may have .text or candidates; prefer .text
    txt = getattr(resp, "text", None)
    if txt is None:
        # Fallback parse
        try:
            candidates = resp.candidates  # type: ignore[attr-defined]
            if candidates and candidates[0].content.parts:
                txt = "".join([getattr(p, "text", str(getattr(p, "inline_data", ""))) for p in candidates[0].content.parts])
        except Exception:
            pass
    return txt or ""


# ---------------------------
# Indexing
# ---------------------------

def build_or_update_index(docs_dir: Path = DOCS_DIR, embed_model: str = DEFAULT_EMBED_MODEL, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP, dry_run: bool = False) -> Dict[str, Any]:
    start_time = time.perf_counter()
    ensure_dirs()

    if not any(docs_dir.glob("*.txt")):
        print("[warn] no documents found in data/docs. Run 'seed' first or add .txt files.")

    prev_index = load_index() or {
        "index_built_at": None,
        "embedding_model": embed_model,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "documents": [],
    }

    path_to_prev_doc: Dict[str, Dict[str, Any]] = {doc.get("path", doc.get("doc_id", "")): doc for doc in prev_index.get("documents", [])}

    documents: List[Dict[str, Any]] = []
    doc_files = sorted(docs_dir.glob("*.txt"))

    changed_files = 0
    total_chunks = 0

    for file_path in doc_files:
        rel_path = str(file_path)
        file_meta = get_file_metadata(file_path)
        doc_id = file_path.name
        prev_doc = path_to_prev_doc.get(rel_path) or path_to_prev_doc.get(doc_id)
        prev_sha = prev_doc["sha256"] if prev_doc else None

        if prev_doc and prev_sha == file_meta["sha256"]:
            # Reuse previous doc record as-is
            documents.append(prev_doc)
            total_chunks += len(prev_doc.get("chunks", []))
            continue

        changed_files += 1
        text = file_path.read_text(encoding="utf-8")
        chunks = chunk_text(text, size=chunk_size, overlap=chunk_overlap)
        chunk_texts = [c["text"] for c in chunks]

        if dry_run:
            # Do not embed, just simulate
            for idx, c in enumerate(chunks):
                c["chunk_id"] = f"{doc_id}::{c['chunk_index']}"
                c["embedding"] = []
            doc_record = {
                "doc_id": doc_id,
                "path": rel_path,
                "sha256": file_meta["sha256"],
                "mtime": file_meta["mtime"],
                "size": file_meta["size"],
                "chunks": chunks,
            }
        else:
            vectors = embed_texts(chunk_texts, embed_model=embed_model)
            # Normalize embeddings to unit length for stable cosine similarity
            norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9
            vectors = vectors / norms
            for idx, c in enumerate(chunks):
                c["chunk_id"] = f"{doc_id}::{c['chunk_index']}"
                c["embedding"] = vectors[idx].astype(float).tolist()
            doc_record = {
                "doc_id": doc_id,
                "path": rel_path,
                "sha256": file_meta["sha256"],
                "mtime": file_meta["mtime"],
                "size": file_meta["size"],
                "chunks": chunks,
            }

        documents.append(doc_record)
        total_chunks += len(chunks)

    index: Dict[str, Any] = {
        "index_built_at": prev_index.get("index_built_at") if dry_run else now_iso(),
        "embedding_model": embed_model,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "documents": documents,
    }

    duration_ms = int((time.perf_counter() - start_time) * 1000)
    if dry_run:
        print(f"[info] dry-run: would (re)index {changed_files} changed file(s); chunks={total_chunks}")
        return index

    save_index(index)
    print(f"[info] index built: {len(documents)} doc(s), {total_chunks} chunk(s) in {duration_ms}ms → {INDEX_PATH}")
    return index


# ---------------------------
# Retrieval & Prompting
# ---------------------------

def cosine_sim_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # a: (n, d), b: (m, d)
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return a_norm @ b_norm.T


def retrieve(index: Dict[str, Any], query: str, k: int = DEFAULT_TOP_K, embed_model: str = DEFAULT_EMBED_MODEL) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    t0 = time.perf_counter()
    q_vec = embed_texts([query], embed_model=embed_model)
    embed_ms = int((time.perf_counter() - t0) * 1000)

    # Collect all chunk embeddings and metadata
    all_embeddings: List[List[float]] = []
    meta: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []  # (doc, chunk)

    for doc in index.get("documents", []):
        for ch in doc.get("chunks", []):
            emb = ch.get("embedding")
            if emb:
                all_embeddings.append(emb)
                meta.append((doc, ch))

    if not all_embeddings:
        return [], {"embed_query": embed_ms, "search_topk": 0}

    emb_mat = np.array(all_embeddings, dtype=np.float32)
    sims = cosine_sim_matrix(q_vec, emb_mat)[0]

    t1 = time.perf_counter()
    # Top-k indices
    top_indices = np.argsort(-sims)[:k]

    hits: List[Dict[str, Any]] = []
    for idx in top_indices:
        doc, ch = meta[int(idx)]
        file_path = Path(doc.get("path", doc["doc_id"]))
        file_mtime = None
        file_sha = None
        try:
            if file_path.exists():
                md = get_file_metadata(file_path)
                file_mtime = md["mtime"]
                file_sha = md["sha256"]
        except Exception:
            pass
        hits.append({
            "doc_id": doc["doc_id"],
            "path": doc.get("path", doc["doc_id"]),
            "chunk_id": ch["chunk_id"],
            "similarity": float(sims[int(idx)]),
            "index_mtime": doc.get("mtime"),
            "file_mtime": file_mtime,
            "index_sha": doc.get("sha256"),
            "file_sha": file_sha,
            "text": ch.get("text", ""),
            "chunk_index": ch.get("chunk_index", 0),
        })

    search_ms = int((time.perf_counter() - t1) * 1000)
    return hits, {"embed_query": embed_ms, "search_topk": search_ms}


def compose_prompt(hits: List[Dict[str, Any]], question: str) -> Tuple[str, int]:
    system_rules = (
        "You are a careful assistant. Use ONLY the provided CONTEXT text blocks to answer the USER_QUESTION.\n"
        "If the CONTEXT is insufficient, reply EXACTLY with: INSUFFICIENT_CONTEXT\n"
        "Always cite the file names of the CONTEXT snippets you used in a \"Sources:\" line."
    )

    lines: List[str] = []
    lines.append(f"SYSTEM: {system_rules}")
    lines.append("CONTEXT:")

    context_chars = 0
    for h in hits:
        lines.append(f"[FILE: {h['doc_id']}, CHUNK: {h.get('chunk_index', 0)}]")
        lines.append(h["text"])  # Use stored text from index for reproducibility of stale vs fresh
        lines.append("")
        context_chars += len(h["text"])

    lines.append("USER_QUESTION:")
    lines.append(question)

    prompt = "\n".join(lines)
    return prompt, context_chars


def print_retrieval_report(hits: List[Dict[str, Any]], index_built_at: Optional[str]) -> None:
    print(f"{ANSI_CYAN}{ANSI_BOLD}=== RETRIEVAL REPORT ==={ANSI_RESET}")
    if index_built_at:
        print(f"Index built at: {index_built_at}")
    print(f"Top-{len(hits)} chunks (cosine sim):")
    for i, h in enumerate(hits, start=1):
        stale = False
        if h.get("file_mtime") is not None and h.get("index_mtime") is not None:
            stale = (abs(h["file_mtime"] - h["index_mtime"]) > 1e-6) or (h.get("file_sha") and h.get("index_sha") and h["file_sha"] != h["index_sha"])  # noqa: E501
        sim = f"{h['similarity']:.4f}"
        print(f"{i}) {h['chunk_id']}  sim={sim}")
        idx_m = h.get("index_mtime")
        fil_m = h.get("file_mtime")
        idx_sha = (h.get("index_sha") or "")[:8]
        fil_sha = (h.get("file_sha") or "")[:8]
        status = f"{ANSI_GREEN}FRESH{ANSI_RESET}" if not stale else f"{ANSI_RED}*** STALE WARNING ***{ANSI_RESET}"
        print(f"   mtime:index={idx_m}  mtime:file={fil_m}  SHA:INDEX={idx_sha}  SHA:FILE={fil_sha}  => {status}")


# ---------------------------
# CLI command handlers
# ---------------------------

def cmd_seed(_: argparse.Namespace) -> None:
    ensure_dirs()
    policy_v1 = (
        "SuperGizmo Return Policy (Version 1)\n"
        "You can return any SuperGizmo within 30 days of purchase with receipt.\n"
    )
    target = DOCS_DIR / "returns_policy.txt"
    if not target.exists():
        target.write_text(policy_v1, encoding="utf-8")
        print(f"[info] created {target}")
    else:
        print(f"[info] {target} already exists (not overwritten)")

    if not INDEX_PATH.exists():
        save_index({
            "index_built_at": None,
            "embedding_model": DEFAULT_EMBED_MODEL,
            "chunk_size": DEFAULT_CHUNK_SIZE,
            "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
            "documents": [],
        })
        print(f"[info] created {INDEX_PATH}")


def cmd_index(args: argparse.Namespace) -> None:
    # Embeddings needed unless dry-run
    if not args.dry_run:
        require_gemini()
    print(f"[info] indexing file(s), chunk_size={args.chunk_size} overlap={args.overlap} model={args.embed_model}")
    t0 = time.perf_counter()
    idx = build_or_update_index(
        docs_dir=DOCS_DIR,
        embed_model=args.embed_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.overlap,
        dry_run=args.dry_run,
    )
    duration_ms = int((time.perf_counter() - t0) * 1000)
    # Summary log
    file_summaries = [
        {
            "doc_id": d.get("doc_id"),
            "path": d.get("path"),
            "sha256": (d.get("sha256") or "")[:8],
            "mtime": d.get("mtime"),
            "chunk_count": len(d.get("chunks", [])),
        }
        for d in idx.get("documents", [])
    ]
    log_event(
        type="rag.index",
        doc_count=len(idx.get("documents", [])),
        chunk_count=sum(len(d.get("chunks", [])) for d in idx.get("documents", [])),
        duration_ms=duration_ms,
        index_built_at=idx.get("index_built_at"),
        files=file_summaries,
        dry_run=args.dry_run,
    )


def cmd_inject_change(_: argparse.Namespace) -> None:
    ensure_dirs()
    target = DOCS_DIR / "returns_policy.txt"
    if not target.exists():
        print(f"[error] {target} does not exist. Run 'seed' first.")
        sys.exit(1)
    policy_v2 = (
        "SuperGizmo Return Policy (Version 2)\n"
        "You can return any SuperGizmo within 45 days of purchase with receipt.\n"
    )
    target.write_text(policy_v2, encoding="utf-8")
    print(f"[warn] {target} updated (Version 2 → 45 days).")
    print(f"[warn] Index not updated. Expect STALE answers until you run:  python {Path(__file__).name} index")


def cmd_show_index(_: argparse.Namespace) -> None:
    idx = load_index()
    if not idx:
        print("[info] no index found. Run 'index' first.")
        return
    docs = idx.get("documents", [])
    print(f"index_built_at: {idx.get('index_built_at')}")
    print("doc_id                             filename                               sha256    mtime           chunks")
    print("-" * 100)
    for d in docs:
        doc_id = d.get("doc_id", "")
        path = d.get("path", "")
        sha = (d.get("sha256", "") or "")[:8]
        mtime = d.get("mtime", 0)
        chunk_count = len(d.get("chunks", []))
        print(f"{doc_id:<35} {path:<38} {sha:<8} {mtime:<14} {chunk_count}")


def cmd_clean(_: argparse.Namespace) -> None:
    if INDEX_PATH.exists():
        INDEX_PATH.unlink()
        print(f"[info] deleted {INDEX_PATH}")
    else:
        print(f"[info] {INDEX_PATH} not found (nothing to delete)")


def cmd_ask(args: argparse.Namespace) -> None:
    idx = load_index()
    if not idx or not idx.get("documents"):
        print("[error] index is missing or empty. Run:")
        print(f"        python {Path(__file__).name} seed")
        print(f"        python {Path(__file__).name} index")
        sys.exit(1)

    require_gemini()

    question = args.q
    k = args.k
    text_model = args.text_model
    embed_model = idx.get("embedding_model", DEFAULT_EMBED_MODEL)

    # Retrieval
    t0 = time.perf_counter()
    hits, lat = retrieve(idx, question, k=k, embed_model=embed_model)
    if not hits:
        print_retrieval_report([], idx.get("index_built_at"))
        print("ANSWER: INSUFFICIENT_CONTEXT")
        return

    print_retrieval_report(hits, idx.get("index_built_at"))

    # If top-1 similarity below threshold, do not call LLM
    if hits and hits[0]["similarity"] < SIMILARITY_THRESHOLD:
        print("ANSWER: INSUFFICIENT_CONTEXT")
        return

    # Compose prompt
    t1 = time.perf_counter()
    prompt, context_chars = compose_prompt(hits, question)
    compose_ms = int((time.perf_counter() - t1) * 1000)

    # Generate
    t2 = time.perf_counter()
    try:
        answer = generate_answer(prompt, text_model=text_model, temperature=0.3)
    except Exception as e:
        print(f"[error] Gemini generation failed: {e}")
        sys.exit(2)
    gen_ms = int((time.perf_counter() - t2) * 1000)

    # Metrics
    prompt_chars = len(prompt)
    response_chars = len(answer)

    embed_ms = lat.get("embed_query", 0)
    search_ms = lat.get("search_topk", 0)

    # Human summary line
    print(
        f"LLM(input chars={prompt_chars}, context chars={context_chars}, response chars={response_chars}, "
        f"latency: embed={embed_ms}ms, search={search_ms}ms, compose={compose_ms}ms, gen={gen_ms}ms)"
    )

    # Final answer
    print(f"ANSWER: {answer.strip()}")

    # Sources: list unique file names used by hits
    sources = []
    seen = set()
    for h in hits:
        if h["doc_id"] not in seen:
            sources.append(h["doc_id"])
            seen.add(h["doc_id"])
    print("Sources: " + ", ".join(sources))

    # Structured log event
    any_stale = any(
        (h.get("file_mtime") and h.get("index_mtime") and abs(h["file_mtime"] - h["index_mtime"]) > 1e-6)
        or (h.get("file_sha") and h.get("index_sha") and h["file_sha"] != h["index_sha"]) for h in hits
    )
    log_event(
        type="rag.retrieval",
        q=question,
        k=k,
        latency_ms={"embed_query": embed_ms, "search_topk": search_ms, "compose_prompt": compose_ms, "gemini_generate": gen_ms},
        top_files=sources,
        stale=any_stale,
        chars={"prompt": prompt_chars, "context": context_chars, "response": response_chars},
    )

    # Save last run artifacts
    try:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        (LAST_RUN_DIR / f"{ts}_prompt.txt").write_text(prompt, encoding="utf-8")
        (LAST_RUN_DIR / f"{ts}_response.txt").write_text(answer, encoding="utf-8")
    except Exception:
        pass


# ---------------------------
# Main / argparse
# ---------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Agent-IDE Build Prompt — RAG Freshness vs. Stale Answers (Gemini)")
    sub = p.add_subparsers(dest="command", required=True)

    sp_seed = sub.add_parser("seed", help="Create seed doc and empty index")
    sp_seed.set_defaults(func=cmd_seed)

    sp_index = sub.add_parser("index", help="Build or rebuild the index from data/docs/*.txt")
    sp_index.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    sp_index.add_argument("--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    sp_index.add_argument("--embed-model", type=str, default=DEFAULT_EMBED_MODEL)
    sp_index.add_argument("--dry-run", action="store_true", help="Do not persist; show which files would be re-embedded")
    sp_index.set_defaults(func=cmd_index)

    sp_ask = sub.add_parser("ask", help="Ask a question against the index")
    sp_ask.add_argument("--q", required=True, help="Question text")
    sp_ask.add_argument("--k", type=int, default=DEFAULT_TOP_K)
    sp_ask.add_argument("--text-model", type=str, default=DEFAULT_TEXT_MODEL)
    sp_ask.set_defaults(func=cmd_ask)

    sp_inject = sub.add_parser("inject-change", help="Modify the returns_policy.txt to reflect new reality (no reindex)")
    sp_inject.set_defaults(func=cmd_inject_change)

    sp_show = sub.add_parser("show-index", help="Show a summary table of the current index")
    sp_show.set_defaults(func=cmd_show_index)

    sp_clean = sub.add_parser("clean", help="Delete the index file")
    sp_clean.set_defaults(func=cmd_clean)

    return p


def main(argv: Optional[List[str]] = None) -> None:
    # Load .env automatically before any command
    load_env_defaults(override=False)

    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\n[info] interrupted")
        sys.exit(130)


if __name__ == "__main__":
    main() 