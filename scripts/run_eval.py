from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from app.config import DATA_DIR
from app.llm import answer_question
from app.retriever import hybrid_retrieve


def load_eval_set(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    eval_path = DATA_DIR / "eval_set.json"
    cases = load_eval_set(eval_path)
    retrieval_hit = 0
    answer_citation_hit = 0
    rows: list[dict] = []

    for i, case in enumerate(cases, start=1):
        question = case["question"]
        expected_docs = case.get("expected_docs", [])
        filters = case.get("filters")

        retrieved = hybrid_retrieve(question, filters=filters, top_k=6)
        retrieved_ids = [r["doc_id"] for r in retrieved]
        retrieval_ok = bool(set(expected_docs).intersection(retrieved_ids))
        if retrieval_ok:
            retrieval_hit += 1

        answer = answer_question(question, retrieved)
        cited_ids = answer.get("citations", [])
        citation_ok = bool(set(expected_docs).intersection(cited_ids))
        if citation_ok:
            answer_citation_hit += 1

        rows.append(
            {
                "case": i,
                "retrieval_hit": retrieval_ok,
                "citation_hit": citation_ok,
                "expected_docs": ",".join(expected_docs),
                "retrieved_top": ",".join(retrieved_ids[:4]),
                "answer_citations": ",".join(cited_ids[:4]) if cited_ids else "-",
            }
        )

    n = len(cases) or 1
    print(f"cases={len(cases)}")
    print(f"retrieval_hit_rate={retrieval_hit / n:.2f}")
    print(f"answer_citation_hit_rate={answer_citation_hit / n:.2f}")
    print("")
    print("case | retrieval_hit | citation_hit | expected_docs | retrieved_top | answer_citations")
    print("-" * 96)
    for r in rows:
        print(
            f"{r['case']} | {r['retrieval_hit']} | {r['citation_hit']} | "
            f"{r['expected_docs']} | {r['retrieved_top']} | {r['answer_citations']}"
        )


if __name__ == "__main__":
    main()
