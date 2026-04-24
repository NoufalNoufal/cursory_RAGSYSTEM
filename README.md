# Ask the Brand (Acme Co.) - RAG Take-Home

Small Python RAG system for a fictional brand corpus.  
Includes corpus generation, incremental indexing, hybrid retrieval, grounded answering with citations, and evaluation.

## What This Project Covers

- Generate synthetic Acme documents (`1,000-2,000`) with fields:
  - `id`, `source`, `posted_at`, `author`, `body`, `url`, `sentiment`
- Deliberate contradictory items for robustness testing
- Ingest + chunk + embed + index into Chroma vector DB
- `/ask` API + Streamlit UI
- Grounded answers with citations and refusal behavior
- Incremental ingestion (skip unchanged docs)
- Metadata filters (`source`, `start_date`, `end_date`, `sentiment`)
- Hybrid retrieval (dense + BM25 + merge)
- Beyond plain Q&A:
  - summarization mode
  - comparison mode (before/after sentiment)
- Eval set + script with retrieval metrics

## Stack

- API: `FastAPI`
- UI: `Streamlit`
- Vector DB: `ChromaDB` (local persistent)
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Retrieval: Dense + BM25 + merge (RRF)
- LLM: Gemini (with safe fallback handling)

## Project Structure

- `app/main.py` - API endpoints (`/health`, `/generate-corpus`, `/ingest`, `/ask`)
- `app/corpus.py` - corpus generation (themes, sentiment, contradiction docs)
- `app/indexer.py` - incremental ingestion + Chroma writes
- `app/retriever.py` - metadata filters + hybrid retrieval pipeline
- `app/llm.py` - grounded answer, summarization, comparison response logic
- `app/query_intent.py` - query intent parsing to infer optional filters/mode
- `scripts/make_corpus.py` - generate corpus file
- `scripts/run_eval.py` - run retrieval/citation evaluation
- `scripts/check_gemini_model.py` - verify model resolution for your API key
- `data/eval_set.json` - eval cases (retrieval focused)
- `data/eval_qa_pairs.json` - separate hand-written QA pairs

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create `.env`:

```bash
EMBED_MODEL_NAME=all-MiniLM-L6-v2
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-1.5-flash
```

Validate model compatibility:

```bash
python scripts/check_gemini_model.py
```

## Run

1) Generate corpus:

```bash
python scripts/make_corpus.py
```

2) Ingest corpus:

```bash
python -c "from app.indexer import ingest_json; from pathlib import Path; print(ingest_json(Path('data/acme_corpus.json')))"
```

3) Start API:

```bash
uvicorn app.main:app --reload
```

4) Start UI:

```bash
streamlit run streamlit_app.py
```

## API Example

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question":"Was there contradictory reporting about Acme One overheating?",
    "mode":"qa",
    "source":"news",
    "top_k":6
  }'
```

## Incremental Ingestion (How to Demonstrate)

Run ingest twice without changing corpus:

- First run: high `new_docs`, high `embedded_chunks`
- Second run: high `skipped_docs`, near-zero `embedded_chunks`

Implementation details:

- Doc-level content hash in `data/ingest_manifest.json`
- Model/index consistency checks to rebuild stale collections safely when needed

## Hybrid Retrieval (How merge works)

Retriever combines:

1. Dense semantic similarity (embedding search)
2. BM25 lexical signal
3. RRF merge into final ranking

This balances semantic recall with keyword precision.

## Eval

```bash
python scripts/run_eval.py
```

Outputs:

- `retrieval_hit_rate`
- `citation_candidate_rate`

## Notes

- Contradiction docs: `acme-contradict-001`, `acme-contradict-002`
- `/ask` returns `answer`, `citations`, `retrieved`, and applied filters
- If evidence is insufficient, system refuses or uses grounded fallback wording