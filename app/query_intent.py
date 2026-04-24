from __future__ import annotations

import json
import re

from app.config import GEMINI_API_KEY
from app.gemini_utils import generate_text


def _extract_json_object(raw: str) -> dict:
    cleaned = raw.replace("```json", "").replace("```", "").strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    try:
        parsed = json.loads(cleaned[start : end + 1])
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _llm_json(prompt: str) -> dict:
    if not GEMINI_API_KEY:
        return {}
    try:
        raw = generate_text(prompt) or ""
        return _extract_json_object(raw)
    except Exception:
        return {}


def analyze_query_with_llm(question: str) -> dict:
    prompt = (
        "You are a query intent parser for RAG metadata filtering.\n"
        "Return ONLY JSON object with keys: "
        "sentiment (positive|neutral|negative|null), "
        "source (news|social|null), "
        "start_date (YYYY-MM-DD|null), "
        "end_date (YYYY-MM-DD|null), "
        "comparison_date (YYYY-MM-DD|null), "
        "is_comparison (true|false), "
        "mode (qa|summarize_negative_news). "
        "If user expresses negative/complaint/problem intent, set sentiment='negative'. "
        "Do NOT force sentiment for contradiction/conflict questions; they may require mixed evidence. "
        "If user expresses positive/praise intent, set sentiment='positive'. "
        "If query asks 'before <date>' only, set end_date. "
        "If query asks 'after <date>' only, set start_date. "
        "If query asks before vs after, set comparison_date and is_comparison=true. "
        "Use mode='summarize_negative_news' only when the user explicitly asks to summarize negative news. "
        "Otherwise mode='qa'. "
        "For noisy phrasing like 'after before april 10', choose the boundary nearest the date mention. "
        f"Question: {question}"
    )
    return _llm_json(prompt)


def infer_default_filters_with_llm(question: str) -> dict:
    prompt = (
        "Infer default retrieval filters for the user question.\n"
        "Return ONLY JSON with keys: sentiment, source, start_date, end_date.\n"
        "Use null when unknown. Prefer setting sentiment/source when intent is clear.\n"
        "Question: "
        + question
    )
    parsed = _llm_json(prompt)
    return {
        "sentiment": parsed.get("sentiment"),
        "source": parsed.get("source"),
        "start_date": parsed.get("start_date"),
        "end_date": parsed.get("end_date"),
    }


def infer_explicit_filters(question: str) -> dict[str, str]:
    q = question.lower()
    inferred: dict[str, str] = {}

    # Explicit source mentions.
    if re.search(r"\bnews\b", q):
        inferred["source"] = "news"
    elif re.search(r"\bsocial\b", q):
        inferred["source"] = "social"

    # Explicit sentiment mentions.
    if re.search(r"\bnegative\b", q):
        inferred["sentiment"] = "negative"
    elif re.search(r"\bpositive\b", q):
        inferred["sentiment"] = "positive"
    elif re.search(r"\bneutral\b", q):
        inferred["sentiment"] = "neutral"

    # Explicit ISO dates.
    before_m = re.search(r"\bbefore\s+(\d{4}-\d{2}-\d{2})\b", q)
    after_m = re.search(r"\bafter\s+(\d{4}-\d{2}-\d{2})\b", q)
    if before_m:
        inferred["end_date"] = before_m.group(1)
    if after_m:
        inferred["start_date"] = after_m.group(1)

    # Contradiction questions should not hard-filter sentiment; prefer source=news.
    if re.search(r"\b(contradict|contradiction|contradictory|conflict|conflicting|disagree)\b", q):
        inferred.pop("sentiment", None)
        if "source" not in inferred:
            inferred["source"] = "news"
    return inferred


def merge_user_and_inferred_filters(user_filters: dict[str, str], inferred_filters: dict[str, str]) -> dict[str, str]:
    # User filters always win; inferred filters fill missing slots.
    merged = dict(inferred_filters)
    merged.update(user_filters)
    return merged


def analyze_query(question: str) -> dict:
    llm = analyze_query_with_llm(question)
    inferred: dict[str, str] = {}
    if llm.get("sentiment"):
        inferred["sentiment"] = llm["sentiment"]
    if llm.get("source"):
        inferred["source"] = llm["source"]
    if llm.get("start_date"):
        inferred["start_date"] = llm["start_date"]
    if llm.get("end_date"):
        inferred["end_date"] = llm["end_date"]

    # Deterministic extraction for explicit constraints in the question.
    explicit = infer_explicit_filters(question)
    for k, v in explicit.items():
        if k not in inferred:
            inferred[k] = v

    if not inferred:
        defaults = infer_default_filters_with_llm(question)
        inferred = {k: v for k, v in defaults.items() if v}

    comparison_date = llm.get("comparison_date")
    comparison = bool(llm.get("is_comparison"))
    mode = llm.get("mode") if llm.get("mode") in {"qa", "summarize_negative_news"} else "qa"
    return {"filters": inferred, "comparison_date": comparison_date, "is_comparison": comparison, "mode": mode}
