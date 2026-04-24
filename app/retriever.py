from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from functools import lru_cache
import re

import numpy as np
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from app.config import CHROMA_DIR, COLLECTION_NAME, DEFAULT_TOP_K
from app.embedder import embed_texts


def _collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(name=COLLECTION_NAME)


def _build_where(filters: dict | None) -> dict | None:
    if not filters:
        return None
    clauses: list[dict] = []
    if filters.get("source"):
        clauses.append({"source": filters["source"]})
    if filters.get("sentiment"):
        clauses.append({"sentiment": filters["sentiment"]})
    if filters.get("start_date"):
        start_ts = int(datetime.fromisoformat(filters["start_date"]).timestamp())
        clauses.append({"posted_ts": {"$gte": start_ts}})
    if filters.get("end_date"):
        end_ts = int(datetime.fromisoformat(filters["end_date"]).timestamp())
        clauses.append({"posted_ts": {"$lte": end_ts}})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    # Chroma expects explicit boolean composition for multiple predicates.
    return {"$and": clauses}


def reciprocal_rank_fusion(dense_ids: list[str], keyword_ids: list[str], k: int = 60) -> list[str]:
    # RRF merge:
    # Each ranked list contributes 1 / (k + rank) to a chunk's score.
    # This keeps items that score well in either dense or keyword ranking.
    scores: dict[str, float] = defaultdict(float)
    for r, cid in enumerate(dense_ids, start=1):
        scores[cid] += 1.0 / (k + r)
    for r, cid in enumerate(keyword_ids, start=1):
        scores[cid] += 1.0 / (k + r)
    return [cid for cid, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


@lru_cache(maxsize=1)
def _cross_encoder() -> CrossEncoder:
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def _mmr_select(
    candidate_ids: list[str],
    candidate_embeddings: dict[str, np.ndarray],
    relevance_scores: dict[str, float],
    top_k: int,
    lambda_diversity: float = 0.7,
) -> list[str]:
    if not candidate_ids:
        return []
    selected: list[str] = []
    remaining = set(candidate_ids)

    # Seed with highest relevance.
    first = max(candidate_ids, key=lambda cid: relevance_scores.get(cid, 0.0))
    selected.append(first)
    remaining.remove(first)

    while remaining and len(selected) < top_k:
        best_id = None
        best_score = -1e9
        for cid in remaining:
            rel = relevance_scores.get(cid, 0.0)
            emb = candidate_embeddings[cid]
            max_sim = max(float(np.dot(emb, candidate_embeddings[s])) for s in selected)
            mmr = lambda_diversity * rel - (1.0 - lambda_diversity) * max_sim
            if mmr > best_score:
                best_score = mmr
                best_id = cid
        if best_id is None:
            break
        selected.append(best_id)
        remaining.remove(best_id)
    return selected


def _content_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def hybrid_retrieve(query: str, filters: dict | None = None, top_k: int = DEFAULT_TOP_K) -> list[dict]:
    collection = _collection()
    where = _build_where(filters)
    # 1) Metadata filtering first, then fetch candidates.
    candidates = collection.get(where=where, include=["documents", "metadatas", "embeddings"])
    candidate_ids = candidates["ids"]
    candidate_docs = candidates["documents"]
    candidate_meta = candidates["metadatas"]
    candidate_embeddings = candidates["embeddings"]
    if not candidate_ids:
        return []

    # Hard lexical gating for high-signal queries (e.g. overheating/contradiction),
    # to avoid irrelevant repetitive chunks dominating the ranker.
    query_tokens = _content_tokens(query)
    generic_terms = {
        "about",
        "there",
        "which",
        "where",
        "what",
        "acme",
        "company",
        "brand",
        "report",
        "reporting",
        "news",
        "social",
    }
    meaningful = {t for t in query_tokens if len(t) > 3 and t not in generic_terms}
    if meaningful:
        overlaps = []
        for i, doc in enumerate(candidate_docs):
            doc_tokens = _content_tokens(doc)
            overlaps.append(len(meaningful.intersection(doc_tokens)))
        max_overlap = max(overlaps) if overlaps else 0
        if max_overlap > 0:
            keep = [i for i, ov in enumerate(overlaps) if ov >= max_overlap]
            candidate_ids = [candidate_ids[i] for i in keep]
            candidate_docs = [candidate_docs[i] for i in keep]
            candidate_meta = [candidate_meta[i] for i in keep]
            candidate_embeddings = [candidate_embeddings[i] for i in keep]
            if not candidate_ids:
                return []

    # 2) BM25 keyword ranking first (lexical precision).
    tokenized = [d.lower().split() for d in candidate_docs]
    bm25 = BM25Okapi(tokenized)
    bm25_scores = bm25.get_scores(query.lower().split())
    keyword_pool_size = min(len(candidate_ids), max(top_k * 8, 40))
    kw_indices = np.argsort(-bm25_scores)[:keyword_pool_size]
    kw_rank = [candidate_ids[i] for i in kw_indices]

    # 3) Dense semantic rerank over BM25 shortlist (meaning match).
    qvec = embed_texts([query])[0]
    emb_by_id = {cid: np.asarray(emb, dtype=np.float32) for cid, emb in zip(candidate_ids, candidate_embeddings)}
    dense_scores = [(cid, float(np.dot(emb_by_id[cid], qvec))) for cid in kw_rank]
    dense_rank = [cid for cid, _ in sorted(dense_scores, key=lambda x: x[1], reverse=True)]

    # 4) Cross-encoder reranking over keyword shortlist.
    ce = _cross_encoder()
    pair_docs = [candidate_docs[i] for i in kw_indices]
    ce_scores = ce.predict([(query, doc) for doc in pair_docs], show_progress_bar=False)
    ce_rank = [kw_rank[i] for i in np.argsort(-np.asarray(ce_scores))]

    # 5) Merge dense + BM25 + cross-encoder signals.
    merged = reciprocal_rank_fusion(dense_rank, kw_rank)
    merged = reciprocal_rank_fusion(merged, ce_rank)

    # 6) MMR diversity selection on top merged pool.
    top_pool = merged[: min(len(merged), max(top_k * 5, 30))]
    ce_map = {cid: float(score) for cid, score in zip(kw_rank, ce_scores)}
    rel_map = {cid: (0.55 * ce_map.get(cid, 0.0)) + (0.45 * float(np.dot(emb_by_id[cid], qvec))) for cid in top_pool}
    final_ids = _mmr_select(top_pool, emb_by_id, rel_map, top_k=top_k, lambda_diversity=0.7)

    by_id = {
        cid: {"chunk_text": doc, **meta, "chunk_id": cid}
        for cid, doc, meta in zip(candidate_ids, candidate_docs, candidate_meta)
    }
    results = [dict(by_id[cid]) for cid in final_ids if cid in by_id]
    return results
