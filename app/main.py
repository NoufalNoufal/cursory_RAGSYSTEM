from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.config import DATA_DIR
from app.corpus import generate_corpus, save_corpus
from app.indexer import ingest_json
from app.llm import answer_question, compare_sentiment_before_after, summarize_negative_news
from app.query_intent import (
    analyze_query,
    merge_user_and_inferred_filters,
)
from app.retriever import hybrid_retrieve

app = FastAPI(title="Ask the Brand - Acme Co.")


class AskRequest(BaseModel):
    question: str
    mode: Literal["qa", "summarize_negative_news"] = "qa"
    source: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    sentiment: str | None = None
    top_k: int = Field(default=6, ge=2, le=20)


def _is_change_query(question: str) -> bool:
    q = question.lower()
    return "what changed" in q or "change" in q or "shift" in q or "trend" in q


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/generate-corpus")
def generate_corpus_endpoint(n_docs: int = 1500) -> dict:
    docs = generate_corpus(n_docs=n_docs)
    out = DATA_DIR / "acme_corpus.json"
    save_corpus(out, docs)
    return {"saved_to": str(out), "count": len(docs)}


@app.post("/ingest")
def ingest(corpus_path: str = str(DATA_DIR / "acme_corpus.json")) -> dict:
    return ingest_json(Path(corpus_path))


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    # Normalize optional request filters before retrieval.
    filters = {
        "source": req.source,
        "start_date": req.start_date,
        "end_date": req.end_date,
        "sentiment": req.sentiment,
    }
    user_filters = {k: v for k, v in filters.items() if v is not None}
    analysis = analyze_query(req.question)
    inferred_filters = analysis.get("filters", {})
    filters = merge_user_and_inferred_filters(user_filters, inferred_filters)

    split_date = analysis.get("comparison_date")
    if req.mode == "qa" and split_date and (analysis.get("is_comparison") or _is_change_query(req.question)):
        base_filters = {k: v for k, v in filters.items() if k not in {"start_date", "end_date", "sentiment"}}
        before_filters = {**base_filters, "end_date": split_date}
        after_filters = {**base_filters, "start_date": split_date}
        before = hybrid_retrieve(req.question, filters=before_filters, top_k=max(req.top_k * 2, 10))
        after = hybrid_retrieve(req.question, filters=after_filters, top_k=max(req.top_k * 2, 10))
        result = compare_sentiment_before_after(split_date, before, after)
        result["retrieved"] = before[:3] + after[:3]
        result["applied_filters"] = {"before": before_filters, "after": after_filters}
        return result

    # Time-bound change query: compare inferred range against its opposite side.
    if req.mode == "qa" and _is_change_query(req.question):
        base_filters = {k: v for k, v in filters.items() if k not in {"start_date", "end_date", "sentiment"}}
        if filters.get("start_date"):
            split_date = filters["start_date"]
            before_filters = {**base_filters, "end_date": split_date}
            after_filters = {**base_filters, "start_date": split_date}
            before = hybrid_retrieve(req.question, filters=before_filters, top_k=max(req.top_k * 2, 10))
            after = hybrid_retrieve(req.question, filters=after_filters, top_k=max(req.top_k * 2, 10))
            result = compare_sentiment_before_after(split_date, before, after)
            result["retrieved"] = before[:3] + after[:3]
            result["applied_filters"] = {"before": before_filters, "after": after_filters}
            return result
        if filters.get("end_date"):
            split_date = filters["end_date"]
            before_filters = {**base_filters, "end_date": split_date}
            after_filters = {**base_filters, "start_date": split_date}
            before = hybrid_retrieve(req.question, filters=before_filters, top_k=max(req.top_k * 2, 10))
            after = hybrid_retrieve(req.question, filters=after_filters, top_k=max(req.top_k * 2, 10))
            result = compare_sentiment_before_after(split_date, before, after)
            result["retrieved"] = before[:3] + after[:3]
            result["applied_filters"] = {"before": before_filters, "after": after_filters}
            return result

    retrieved = hybrid_retrieve(req.question, filters=filters, top_k=req.top_k)

    if req.mode == "summarize_negative_news":
        answer = summarize_negative_news(retrieved)
        return {
            "answer": answer,
            "citations": [r["doc_id"] for r in retrieved[:5]],
            "retrieved": retrieved,
            "applied_filters": filters,
        }

    # Default path: grounded QA with citations/refusal handling.
    result = answer_question(req.question, retrieved)
    result["retrieved"] = retrieved
    result["applied_filters"] = filters
    return result
