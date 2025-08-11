# Semantic Cache Demo

This demo shows how a semantic cache (exact + Chroma vector similarity) provides instant latency and cost wins for LLM applications.

## Setup

1. **Install dependencies (from project root):**
   ```bash
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure API key in `.env` (in project root):**
   ```
   GEMINI_API_KEY=your_api_key_here
   GEMINI_TEXT_MODEL=gemini-1.5-pro
   GEMINI_EMBED_MODEL=text-embedding-004
   ```

## Usage

All commands should be run from this directory:

```bash
cd semantic_cache_demo
source ../.venv/bin/activate
```

### Full Demo (3-step progression)
```bash
# Clean demo showing: LLM miss → semantic hit → exact hit
python semantic_cache_demo.py --threshold 0.85 --simulate-latency-ms 500 demo
```

### Individual Commands
```bash
# Test single query
python semantic_cache_demo.py warm --q "What is the return policy?"

# Clear both caches
python semantic_cache_demo.py clear

# Show semantic store stats  
python semantic_cache_demo.py stats
```

## What It Demonstrates

**Step 1 (LLM Call):** `"What is the return window for SuperGizmo?"`
- ❌ Cache miss → Full LLM call (~2-3 seconds)
- Stores in exact cache + semantic vector store

**Step 2 (Semantic Hit):** `"How long do I have to return a SuperGizmo after purchase?"`  
- ❌ Exact miss, ✅ Semantic hit (similarity > threshold)
- Fast: embedding + vector lookup (~700ms, 70% faster)

**Step 3 (Exact Hit):** Repeat of step 1 query
- ✅ Exact cache hit → Instant (0ms, 100% faster)

## Key Benefits

- **Latency:** 70% faster for paraphrases, 100% faster for exact repeats
- **Cost:** No LLM API calls for cache hits  
- **Persistence:** ChromaDB stores vectors in `./data/` directory
- **Tuneable:** Adjust `--threshold` for hit rate vs accuracy

Perfect for demonstrating semantic caching wins in talks! 🚀 