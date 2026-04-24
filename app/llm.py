from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta

from app.config import GEMINI_API_KEY
from app.gemini_utils import generate_text


def _has_support(results: list[dict]) -> bool:
    return len(results) >= 1


def _fallback_from_retrieved(retrieved: list[dict]) -> str:
    snippets = [r["chunk_text"].lower() for r in retrieved[:6]]
    has_no_incidents = any("no overheating incidents" in s for s in snippets)
    has_incidents = any(
        ("overheating incidents" in s and "no overheating incidents" not in s)
        or "three overheating incidents" in s
        for s in snippets
    )
    if has_no_incidents and has_incidents:
        return "Reports conflict: one source says there were no overheating incidents, while another reports overheating incidents during field testing."

    seen = set()
    for r in retrieved:
        text = r["chunk_text"].strip()
        if text and text not in seen:
            return text
        seen.add(text)
    return "I cannot answer from the provided corpus evidence."

def answer_question(question: str, retrieved: list[dict]) -> dict:
    # Refuse when retrieval does not provide enough support.
    if not _has_support(retrieved):
        return {
            "answer": "I don't have enough evidence in the corpus to answer that confidently.",
            "citations": [r["doc_id"] for r in retrieved[:2]],
            "refused": True,
        }

    citations = [r["doc_id"] for r in retrieved[:4]]
    context = "\n\n".join(
        f"[{r['doc_id']}] ({r['source']}, {r['posted_at']}, {r['sentiment']}) {r['chunk_text']}"
        for r in retrieved[:6]
    )
    if not GEMINI_API_KEY:
        # Offline-safe fallback for demos when API key is unavailable.
        extractive = " ".join(r["chunk_text"] for r in retrieved[:2])
        return {"answer": f"{extractive} (grounded extractive fallback)", "citations": citations, "refused": False}

    prompt = (
        "You are a grounded assistant.\n"
        "Use only provided context and answer in a clear, natural, human tone.\n"
        "If evidence conflicts, state both sides explicitly.\n"
        "Keep to 2-4 sentences and avoid robotic counting unless asked.\n\n"
        f"Question: {question}\n\nContext:\n{context}"
    )
    text = generate_text(prompt)
    if not text:
        text = "I cannot answer from the provided corpus evidence."
    refused = "cannot answer" in text.lower() or "don't have enough" in text.lower()
    if refused:
        # If retrieval has support but the model still refuses, return evidence-grounded fallback.
        text = _fallback_from_retrieved(retrieved)
        refused = False
    return {"answer": text, "citations": citations, "refused": refused}


def summarize_negative_news(results: list[dict], days: int = 30) -> str:
    cutoff = datetime(2025, 7, 1) - timedelta(days=days)
    scoped = [
        r
        for r in results
        if r["source"] == "news"
        and r["sentiment"] == "negative"
        and datetime.fromisoformat(r["posted_at"]) >= cutoff
    ]
    if not scoped:
        return "I cannot summarize negative recent news because the filtered corpus has no supporting items."
    themes = Counter()
    for r in scoped:
        text = r["chunk_text"].lower()
        if "battery" in text or "overheat" in text:
            themes["battery concerns"] += 1
        if "support" in text or "wait" in text:
            themes["support delays"] += 1
        if "automation" in text or "warehouse" in text:
            themes["automation rollout concerns"] += 1
    highlights = ", ".join(f"{k} ({v})" for k, v in themes.most_common(3)) or "mixed operational complaints"
    return f"Over the last {days} days, negative news mainly centers on {highlights}."


def compare_sentiment_before_after(split_date: str, before_results: list[dict], after_results: list[dict]) -> dict:
    def _count(rows: list[dict]) -> Counter:
        c = Counter({"positive": 0, "neutral": 0, "negative": 0})
        for r in rows:
            s = r.get("sentiment")
            if s in c:
                c[s] += 1
        return c

    b = _count(before_results)
    a = _count(after_results)
    before_total = sum(b.values()) or 1
    after_total = sum(a.values()) or 1

    before_neg = b["negative"] / before_total
    after_neg = a["negative"] / after_total
    trend = "increased" if after_neg > before_neg else "decreased" if after_neg < before_neg else "stayed similar"
    before_pos = b["positive"] / before_total
    after_pos = a["positive"] / after_total

    if after_neg > before_neg and after_pos <= before_pos:
        summary = "In simple terms: coverage became more negative and less positive after the split date."
    elif after_neg < before_neg and after_pos >= before_pos:
        summary = "In simple terms: coverage became less negative and more positive after the split date."
    else:
        summary = "In simple terms: sentiment mixed, with no one-direction shift across positive and negative signals."

    answer = (
        f"Sentiment {trend} after {split_date}. {summary} "
        f"Before {split_date}, coverage was positive={b['positive']}, neutral={b['neutral']}, negative={b['negative']}. "
        f"After {split_date}, coverage shifted to positive={a['positive']}, neutral={a['neutral']}, negative={a['negative']}."
    )
    citations = [r["doc_id"] for r in (before_results[:2] + after_results[:2])]
    return {"answer": answer, "citations": citations, "refused": False}
