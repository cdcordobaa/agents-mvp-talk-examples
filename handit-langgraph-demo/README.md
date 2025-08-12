# Handit + LangGraph + Gemini + Chroma Demo

A RAG-style Support Agent that demonstrates Handit tracing, evaluators, and prompt optimization using Gemini and Chroma.

## Prereqs

- Python 3.11+
- `GEMINI_API_KEY` from Google AI Studio
- `HANDIT_API_KEY` from Handit dashboard

```bash
pip install -U -r requirements.txt
export GEMINI_API_KEY=...  # Google AI Studio key
export HANDIT_API_KEY=...  # Handit API key
```

## Run

```bash
# 1) Seed example docs
python app.py --seed

# 2) Ask a question (sends traces to Handit)
python app.py --ask "What is the return policy?"
```

Then open Handit → Tracing to view the root trace `support_agent` and node steps `vector-search` and `answer-generator`.

Attach an evaluator to `answer-generator` in Handit, enable Optimization, and re-run to see `used_prompt` switch to the optimized prompt automatically. 