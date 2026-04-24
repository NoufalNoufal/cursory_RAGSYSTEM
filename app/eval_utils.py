from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.retriever import hybrid_retrieve


def load_eval_set(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_cases(cases: list[dict[str, Any]], top_k: int = 6) -> dict[str, Any]:
    hit = 0
    cite_ok = 0
    rows: list[dict[str, Any]] = []

    for case in cases:
        expected_docs = case.get("expected_docs", [])
        results = hybrid_retrieve(case["question"], filters=case.get("filters"), top_k=top_k)
        ids = [r["doc_id"] for r in results]
        retrieved_expected = sorted(set(ids).intersection(expected_docs))
        has_hit = len(retrieved_expected) > 0

        if has_hit:
            hit += 1
            cite_ok += 1

        rows.append(
            {
                "question": case["question"],
                "expected_docs": ", ".join(expected_docs),
                "retrieved_top_ids": ", ".join(ids[:5]),
                "matched_expected": ", ".join(retrieved_expected) if retrieved_expected else "-",
                "hit": has_hit,
                "citation_candidate_ok": has_hit,
            }
        )

    n = len(cases)
    retrieval_hit_rate = (hit / n) if n else 0.0
    citation_candidate_rate = (cite_ok / n) if n else 0.0
    return {
        "cases": n,
        "retrieval_hit_rate": retrieval_hit_rate,
        "citation_candidate_rate": citation_candidate_rate,
        "rows": rows,
    }
