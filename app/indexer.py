from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import chromadb

from app.config import CHROMA_DIR, CHUNK_OVERLAP, CHUNK_SIZE, COLLECTION_NAME, EMBED_MODEL_NAME, INGEST_MANIFEST_PATH
from app.embedder import embed_texts


def _client() -> chromadb.PersistentClient:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def _collection() -> chromadb.Collection:
    return _client().get_or_create_collection(name=COLLECTION_NAME)


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = text.split()
    if len(words) <= chunk_size:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks


def _load_manifest() -> dict[str, str]:
    if not INGEST_MANIFEST_PATH.exists():
        return {}
    raw = json.loads(INGEST_MANIFEST_PATH.read_text(encoding="utf-8"))
    # Backward-compatible: older manifest format was {doc_id: body_hash}.
    if "_meta" not in raw:
        return raw
    return raw.get("docs", {})


def _save_manifest(manifest: dict[str, str]) -> None:
    INGEST_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {"_meta": {"embedding_model": EMBED_MODEL_NAME}, "docs": manifest}
    INGEST_MANIFEST_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _manifest_model_mismatch() -> bool:
    if not INGEST_MANIFEST_PATH.exists():
        return False
    raw = json.loads(INGEST_MANIFEST_PATH.read_text(encoding="utf-8"))
    if "_meta" not in raw:
        return True
    return raw.get("_meta", {}).get("embedding_model") != EMBED_MODEL_NAME


def ingest_json(corpus_path: Path) -> dict:
    client = _client()
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    expected_dim = int(embed_texts(["dimension probe"]).shape[1])
    sample = collection.get(limit=1, include=["embeddings"])
    sample_embeddings = sample.get("embeddings")
    if sample_embeddings is None:
        sample_embeddings = []
    has_existing_vector = len(sample_embeddings) > 0 and sample_embeddings[0] is not None
    has_dim_mismatch = has_existing_vector and len(sample_embeddings[0]) != expected_dim
    if _manifest_model_mismatch() or has_dim_mismatch:
        # Rebuild collection when embedding model changes to avoid fixed-dimension mismatch.
        client.delete_collection(name=COLLECTION_NAME)
        collection = client.get_or_create_collection(name=COLLECTION_NAME)
        if INGEST_MANIFEST_PATH.exists():
            INGEST_MANIFEST_PATH.unlink()
    # Manifest tracks doc_id -> body hash for incremental ingestion.
    manifest = _load_manifest()
    if manifest:
        # Safety check: if collection is missing many docs tracked in manifest, rebuild index.
        snapshot = collection.get(include=["metadatas"])
        indexed_doc_ids = {m["doc_id"] for m in snapshot["metadatas"] if m and "doc_id" in m}
        missing_doc_ids = set(manifest.keys()) - indexed_doc_ids
        if missing_doc_ids or len(indexed_doc_ids) < max(1, int(len(manifest) * 0.8)):
            client.delete_collection(name=COLLECTION_NAME)
            collection = client.get_or_create_collection(name=COLLECTION_NAME)
            manifest = {}
            if INGEST_MANIFEST_PATH.exists():
                INGEST_MANIFEST_PATH.unlink()
    docs = json.loads(corpus_path.read_text(encoding="utf-8"))

    new_docs = 0
    updated_docs = 0
    skipped_docs = 0
    embedded_chunks = 0

    for doc in docs:
        body_hash = _hash_text(doc["body"])
        existing_hash = manifest.get(doc["id"])
        # Extra safety: if manifest is stale/missing but Chroma already has the same doc_id+body_hash,
        # skip re-embedding to avoid duplicate work on re-ingestion.
        if not existing_hash:
            existing_chunks = collection.get(where={"doc_id": doc["id"]}, include=["metadatas"], limit=1)
            existing_meta = (existing_chunks.get("metadatas") or [None])[0]
            if existing_meta and existing_meta.get("body_hash") == body_hash:
                manifest[doc["id"]] = body_hash
                skipped_docs += 1
                continue
        # Skip unchanged docs to avoid unnecessary re-embedding.
        if existing_hash and existing_hash == body_hash:
            skipped_docs += 1
            continue

        if existing_hash:
            updated_docs += 1
        else:
            new_docs += 1

        # Replace prior vectors if the document changed.
        old_chunk_ids = collection.get(where={"doc_id": doc["id"]}, include=[])["ids"]
        if old_chunk_ids:
            collection.delete(ids=old_chunk_ids)

        chunks = _chunk_text(doc["body"])
        embeddings = embed_texts(chunks).tolist()
        posted_ts = int(datetime.fromisoformat(doc["posted_at"]).timestamp())
        chunk_ids: list[str] = []
        metadatas: list[dict] = []

        for idx, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            chunk_id = f"{doc['id']}::chunk::{idx}"
            chunk_ids.append(chunk_id)
            metadatas.append(
                {
                    "doc_id": doc["id"],
                    "chunk_idx": idx,
                    "source": doc["source"],
                    "posted_at": doc["posted_at"],
                    "posted_ts": posted_ts,
                    "author": doc["author"],
                    "url": doc["url"],
                    "sentiment": doc["sentiment"],
                    "body_hash": body_hash,
                }
            )
            embedded_chunks += 1
        # Persist chunk text + vectors + metadata in Chroma for retrieval/filtering.
        collection.add(ids=chunk_ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
        manifest[doc["id"]] = body_hash

    _save_manifest(manifest)
    return {
        "new_docs": new_docs,
        "updated_docs": updated_docs,
        "skipped_docs": skipped_docs,
        "embedded_chunks": embedded_chunks,
    }
