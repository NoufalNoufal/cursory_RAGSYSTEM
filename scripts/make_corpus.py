from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from app.config import DATA_DIR
from app.corpus import generate_corpus, save_corpus


def main() -> None:
    docs = generate_corpus(n_docs=1500)
    out = DATA_DIR / "acme_corpus.json"
    save_corpus(out, docs)
    print(f"saved {len(docs)} docs to {out}")


if __name__ == "__main__":
    main()
