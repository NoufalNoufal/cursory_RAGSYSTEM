from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import EMBED_MODEL_NAME

_MODEL = SentenceTransformer(EMBED_MODEL_NAME)


def embed_texts(texts: list[str]) -> np.ndarray:
    return np.asarray(_MODEL.encode(texts, normalize_embeddings=True), dtype=np.float32)
