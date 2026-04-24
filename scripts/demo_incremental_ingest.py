from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from app.config import DATA_DIR
from app.indexer import ingest_json


def _load(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save(path: Path, docs: list[dict]) -> None:
    path.write_text(json.dumps(docs, indent=2), encoding="utf-8")


def main() -> None:
    base_path = DATA_DIR / "acme_corpus.json"
    demo_path = DATA_DIR / "acme_corpus_incremental_demo.json"

    docs = _load(base_path)
    _save(demo_path, docs)

    print("== First ingest (baseline corpus) ==")
    first = ingest_json(demo_path)
    print(first)

    extra_docs = [
        {
            "id": "acme-incremental-0001",
            "source": "news",
            "posted_at": "2026-04-01",
            "author": "TechDaily",
            "body": "Acme Co. posted a new update on support staffing with moderate improvements in response time.",
            "url": "https://acme.example/news/acme-incremental-0001",
            "sentiment": "neutral",
        },
        {
            "id": "acme-incremental-0002",
            "source": "social",
            "posted_at": "2026-04-02",
            "author": "Jordan Kim",
            "body": "Users shared positive reactions to the latest Acme battery stability patch in early April.",
            "url": "https://acme.example/social/acme-incremental-0002",
            "sentiment": "positive",
        },
    ]

    docs_after = _load(demo_path)
    docs_after.extend(extra_docs)
    _save(demo_path, docs_after)

    print("== Second ingest (after adding 2 new docs) ==")
    second = ingest_json(demo_path)
    print(second)
    print("Expected on second ingest: new_docs=2, skipped_docs=all previous unchanged docs.")


if __name__ == "__main__":
    main()
