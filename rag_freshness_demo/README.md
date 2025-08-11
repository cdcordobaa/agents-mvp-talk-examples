# RAG Freshness Demo

This demo shows how a RAG (Retrieval Augmented Generation) system can give stale answers when the underlying documents change but the index isn't updated.

## Setup

1. Activate the virtual environment (from the project root):
   ```bash
   source .venv/bin/activate
   ```

2. Ensure you have the required dependencies installed:
   ```bash
   pip install google-generativeai numpy
   ```

3. Set your Gemini API key:
   ```bash
   export GEMINI_API_KEY=your_api_key_here
   # or create a .env file in the project root with: GEMINI_API_KEY=your_api_key_here
   ```

## Usage

All commands should be run from this directory with the virtual environment activated:

```bash
source .venv/bin/activate  # if not already activated
cd rag_freshness_demo
```

### Basic Workflow

1. **Initialize with seed data:**
   ```bash
   python rag_freshness_demo.py seed
   ```

2. **Build the index:**
   ```bash
   python rag_freshness_demo.py index
   ```

3. **Ask a question:**
   ```bash
   python rag_freshness_demo.py ask --q "What is the return policy?"
   ```

4. **Simulate document change (without reindexing):**
   ```bash
   python rag_freshness_demo.py inject-change
   ```

5. **Ask the same question again (will show stale warning):**
   ```bash
   python rag_freshness_demo.py ask --q "What is the return policy?"
   ```

6. **Reindex to get fresh answers:**
   ```bash
   python rag_freshness_demo.py index
   ```

### Commands

- `seed` - Create initial document and empty index
- `index` - Build/rebuild the search index from documents
- `ask --q "question"` - Ask a question using RAG
- `inject-change` - Modify the document without updating index (simulates staleness)
- `show-index` - Display current index status
- `clean` - Delete the index file

## What This Demonstrates

- How RAG systems work with embeddings and similarity search
- The importance of keeping indexes fresh when documents change
- Visual indicators when the system detects potentially stale data
- Performance metrics for different stages of the RAG pipeline 