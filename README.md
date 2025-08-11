# Agent MVP Talk Examples

A collection of practical demos showcasing AI agent patterns and optimization techniques.

## Project Structure

```
agents-mvp-talk-examples/
├── .env                         # Shared API keys and configuration
├── .venv/                       # Python virtual environment
├── requirements.txt             # Shared dependencies
├── README.md                    # This file
├── rag_freshness_demo/          # Demo 1: RAG staleness detection
│   ├── README.md
│   ├── rag_freshness_demo.py
│   └── data/
├── semantic_cache_demo/         # Demo 2: Semantic caching wins
│   ├── README.md
│   ├── semantic_cache_demo.py
│   └── data/
└── injection_copilot_demo/      # Demo 3: Prompt injection + co-pilot
    ├── README.md
    ├── injection_copilot_demo.py
    └── malicious.html
```

## Available Demos

### 1. RAG Freshness Demo
**Purpose:** Shows how RAG systems can give stale answers when documents change but indexes aren't updated.

**Key Concepts:**
- Document embedding and indexing
- Similarity search and retrieval
- Freshness detection (file mtime vs index mtime)
- Visual staleness warnings

**Run:** `cd rag_freshness_demo && python rag_freshness_demo.py --help`

### 2. Semantic Cache Demo  
**Purpose:** Demonstrates instant latency/cost wins from semantic caching (exact + vector similarity).

**Key Concepts:**
- Exact cache (dict) + semantic cache (ChromaDB)
- Embedding similarity with tunable thresholds
- Cost/latency optimization
- Cache hit progression: LLM miss → semantic hit → exact hit

**Run:** `cd semantic_cache_demo && python semantic_cache_demo.py demo`

### 3. Injection + Co-Pilot Demo
**Purpose:** Shows indirect prompt injection from scraped pages and how co-pilot confirmation provides mitigation.

**Key Concepts:**
- Indirect prompt injection (HTML comments, hidden elements, data attributes)
- Agent tool execution with allowlists
- Co-pilot human-in-the-loop confirmation
- LLM influence from malicious content

**Run:** `cd injection_copilot_demo && python injection_copilot_demo.py run --url http://localhost:8009/malicious.html --mode copilot --llm gemini --verbose`

## Quick Setup

1. **Create virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API keys in `.env`:**
   ```
   GEMINI_API_KEY=your_api_key_here
   GEMINI_TEXT_MODEL=gemini-1.5-pro
   GEMINI_EMBED_MODEL=text-embedding-004
   ```

4. **Run any demo:**
   ```bash
   cd [demo_folder]
   source ../.venv/bin/activate
   python [demo_script].py --help
   ```

## Technologies Used

- **Python 3.9+** - Core language
- **Google Gemini** - LLM and embeddings
- **ChromaDB** - Vector database for semantic search
- **Rich** - Beautiful terminal output
- **NumPy/scikit-learn** - Vector operations
- **httpx** - HTTP requests
- **BeautifulSoup** - HTML parsing

## Talk-Ready Features

All demos include:
- ✅ **Rich terminal output** with tables and colors
- ✅ **Timing metrics** for performance comparisons  
- ✅ **Clear progression stories** suitable for live demos
- ✅ **Error handling** for robust presentations
- ✅ **Configurable parameters** for different scenarios
- ✅ **Verbose logging** for deep-dive explanations

Perfect for demonstrating AI agent optimization patterns! 🚀 