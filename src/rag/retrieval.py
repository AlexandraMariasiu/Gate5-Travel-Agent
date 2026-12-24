"""Search over ingested travel notes in ChromaDB (dense, hybrid BM25, and rerank)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import re
from typing import Any

from src.config import (
    CHROMA_DB_DIR,
    EMBEDDING_MODEL_NAME,
    RAG_CANDIDATE_K,
    RAG_COLLECTION_NAME,
    RAG_MIN_SCORE,
    RAG_RERANKER_MODEL,
    RAG_RETRIEVAL_MODE,
    RAG_TOP_K,
)
from src.rag.ingestion import embed_texts, get_chroma_collection

VALID_RETRIEVAL_MODES = ("dense", "hybrid", "hybrid_rerank")
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Cache loaded CrossEncoder instances so repeat calls reuse weights in memory
_RERANKER_CACHE: dict[str, Any] = {}


def _build_where_filter(
    city: str | None = None,
    topic: str | None = None,
    source_type: str | None = None,
) -> dict[str, Any] | None:
    """Build a ChromaDB `where` metadata filter, ignoring blank values."""
    clauses: list[dict[str, str]] = []
    if city and city.strip():
        clauses.append({"city": city.strip().title()})
    if topic and topic.strip():
        clauses.append({"topic": topic.strip().lower()})
    if source_type and source_type.strip():
        clauses.append({"source_type": source_type.strip().lower()})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _format_chunk(
    chunk_id: str,
    text: str,
    meta: dict[str, Any] | None,
    score: float,
) -> dict[str, Any]:
    """Build a uniform retrieval result dictionary for one chunk."""
    meta = meta or {}
    return {
        "chunk_id": chunk_id,
        "text": text,
        "score": round(float(score), 4),
        "document_id": meta.get("document_id", ""),
        "title": meta.get("title", ""),
        "city": meta.get("city", ""),
        "section": meta.get("section", ""),
        "source_type": meta.get("source_type", ""),
        "topic": meta.get("topic", ""),
        "source_url": meta.get("source_url", ""),
        "file_path": meta.get("file_path", ""),
    }


def _tokenize(text: str) -> list[str]:
    """Split text into lowercase alphanumeric tokens for BM25."""
    return _TOKEN_RE.findall(text.lower())


def _dense_search(
    collection: Any,
    query: str,
    top_k: int,
    model_name: str,
    where: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Run vector (cosine similarity) search in ChromaDB."""
    total_chunks = collection.count()
    if total_chunks == 0:
        return []

    query_embedding = embed_texts([query], model_name=model_name)[0]
    query_kwargs: dict[str, Any] = {
        "query_embeddings": [query_embedding],
        "n_results": min(top_k, total_chunks),
        "include": ["documents", "metadatas", "distances"],
    }
    if where is not None:
        query_kwargs["where"] = where

    raw = collection.query(**query_kwargs)
    ids = (raw.get("ids") or [[]])[0]
    documents = (raw.get("documents") or [[]])[0]
    metadatas = (raw.get("metadatas") or [[]])[0]
    distances = (raw.get("distances") or [[]])[0]

    return [
        # ChromaDB uses cosine distance, so similarity is 1 - distance
        _format_chunk(cid, text, meta, 1.0 - float(dist))
        for cid, text, meta, dist in zip(ids, documents, metadatas, distances)
    ]


def _bm25_search(
    collection: Any,
    query: str,
    top_k: int,
    where: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Run sparse BM25 keyword search over chunks matching `where`."""
    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    get_kwargs: dict[str, Any] = {"include": ["documents", "metadatas"]}
    if where is not None:
        get_kwargs["where"] = where

    raw = collection.get(**get_kwargs)
    ids = raw.get("ids") or []
    documents = raw.get("documents") or []
    metadatas = raw.get("metadatas") or []
    if not ids:
        return []

    from rank_bm25 import BM25Okapi

    corpus_tokens = [_tokenize(doc) for doc in documents]
    bm25 = BM25Okapi(corpus_tokens)
    scores = bm25.get_scores(query_tokens)

    # Keep only chunks with at least one matching query token (score > 0)
    ranked = sorted(
        (
            (float(score), cid, doc, meta)
            for score, cid, doc, meta in zip(scores, ids, documents, metadatas)
            if float(score) > 0.0
        ),
        key=lambda row: row[0],
        reverse=True,
    )
    return [_format_chunk(cid, doc, meta, score) for score, cid, doc, meta in ranked[:top_k]]


def _fuse_rrf(
    dense_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    k: int = 60,
) -> list[dict[str, Any]]:
    """Merge Dense and BM25 rankings using Reciprocal Rank Fusion (1 / (k + rank))."""
    rrf_scores: dict[str, float] = {}
    items_by_id: dict[str, dict[str, Any]] = {}

    for results in (dense_results, bm25_results):
        for rank, item in enumerate(results, start=1):
            cid = item["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)
            items_by_id.setdefault(cid, item)

    ordered_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)
    return [{**items_by_id[cid], "score": round(rrf_scores[cid], 4)} for cid in ordered_ids]


def get_reranker_model(model_name: str = RAG_RERANKER_MODEL) -> Any:
    """Load and cache the CrossEncoder reranker (preferring local cache first)."""
    if model_name not in _RERANKER_CACHE:
        from sentence_transformers import CrossEncoder

        try:
            _RERANKER_CACHE[model_name] = CrossEncoder(model_name, local_files_only=True)
        except Exception:
            _RERANKER_CACHE[model_name] = CrossEncoder(model_name)
    return _RERANKER_CACHE[model_name]


def _sigmoid(logit: float) -> float:
    """Map an unbounded cross-encoder logit cleanly into (0.0, 1.0)."""
    clamped = max(-50.0, min(50.0, float(logit)))
    return 1.0 / (1.0 + math.exp(-clamped))


def _rerank(
    query: str,
    candidates: list[dict[str, Any]],
    reranker_model: str = RAG_RERANKER_MODEL,
) -> list[dict[str, Any]]:
    """Rescore candidate chunks jointly with the query using a CrossEncoder."""
    if not candidates:
        return []

    reranker = get_reranker_model(reranker_model)
    pairs = [(query, item["text"]) for item in candidates]
    logits = reranker.predict(pairs)

    rescored = [
        {**item, "score": round(_sigmoid(float(logit)), 4)}
        for item, logit in zip(candidates, logits)
    ]
    rescored.sort(key=lambda item: item["score"], reverse=True)
    return rescored


def search_travel_notes(
    query: str,
    top_k: int = RAG_TOP_K,
    persist_dir: Path | str = CHROMA_DB_DIR,
    collection_name: str = RAG_COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL_NAME,
    *,
    city: str | None = None,
    topic: str | None = None,
    source_type: str | None = None,
    min_score: float | None = None,
    mode: str = RAG_RETRIEVAL_MODE,
    reranker_model: str = RAG_RERANKER_MODEL,
    candidate_k: int = RAG_CANDIDATE_K,
) -> list[dict[str, Any]]:
    """Retrieve the top-k most relevant travel note chunks with source metadata.

    Modes:
    - "dense": ChromaDB cosine similarity only (default).
    - "hybrid": Dense + BM25 merged with Reciprocal Rank Fusion (RRF).
    - "hybrid_rerank": Hybrid candidates rescored by a local CrossEncoder.
    """
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Query must not be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be positive.")
    if min_score is not None and not (0.0 <= min_score <= 1.0):
        raise ValueError("min_score must be between 0.0 and 1.0.")
    if mode not in VALID_RETRIEVAL_MODES:
        raise ValueError(f"mode must be one of {VALID_RETRIEVAL_MODES}, got {mode!r}.")

    collection = get_chroma_collection(
        persist_dir=persist_dir,
        collection_name=collection_name,
        reset=False,
    )
    if collection.count() == 0:
        return []

    where = _build_where_filter(city=city, topic=topic, source_type=source_type)

    if mode == "dense":
        results = _dense_search(collection, cleaned_query, top_k, model_name, where)
    else:
        pool_k = max(candidate_k, top_k)
        dense_hits = _dense_search(collection, cleaned_query, pool_k, model_name, where)
        bm25_hits = _bm25_search(collection, cleaned_query, pool_k, where)
        results = _fuse_rrf(dense_hits, bm25_hits)
        if mode == "hybrid_rerank":
            results = _rerank(cleaned_query, results[:pool_k], reranker_model=reranker_model)

    if min_score is not None:
        results = [item for item in results if item["score"] >= min_score]
    return results[:top_k]


def retrieve_travel_notes(
    query: str,
    *,
    city: str | None = None,
    topic: str | None = None,
    source_type: str | None = None,
    top_k: int = RAG_TOP_K,
    min_score: float | None = None,
    persist_dir: Path | str = CHROMA_DB_DIR,
    collection_name: str = RAG_COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL_NAME,
    mode: str = RAG_RETRIEVAL_MODE,
    reranker_model: str = RAG_RERANKER_MODEL,
) -> dict[str, Any]:
    """Search travel notes with a relevance threshold and explicit status payload."""
    # RRF scores (~0.016-0.033) are rank-based, not calibrated [0, 1] similarities.
    effective_min_score = (
        min_score
        if min_score is not None
        else (0.0 if mode == "hybrid" else RAG_MIN_SCORE)
    )
    results = search_travel_notes(
        query=query,
        top_k=top_k,
        persist_dir=persist_dir,
        collection_name=collection_name,
        model_name=model_name,
        city=city,
        topic=topic,
        source_type=source_type,
        min_score=effective_min_score,
        mode=mode,
        reranker_model=reranker_model,
    )
    status = "ok" if results else "insufficient_local_context"
    return {"status": status, "results": results}


def format_results(results: list[dict[str, Any]]) -> str:
    """Format retrieved chunks with traceable sources for terminal inspection."""
    if not results:
        return (
            "No matching travel notes found. "
            "Have you run `python -m src.rag.ingestion`?"
        )

    lines: list[str] = []
    for idx, item in enumerate(results, start=1):
        section = f" | Section: {item['section']}" if item.get("section") else ""
        lines.append(
            f"[{idx}] score={item['score']:.4f} | {item['title']}{section}\n"
            f"    source: {item['source_url'] or item['file_path']} ({item['source_type']})\n"
            f"    {item['text']}"
        )
    return "\n\n".join(lines)


def main() -> None:
    """CLI entrypoint to query the ChromaDB travel notes index."""
    parser = argparse.ArgumentParser(
        description="Search travel notes stored in ChromaDB."
    )
    parser.add_argument("query", type=str, help="Travel question to search for.")
    parser.add_argument("--top-k", type=int, default=RAG_TOP_K)
    parser.add_argument("--city", type=str, default=None)
    parser.add_argument("--topic", type=str, default=None)
    parser.add_argument("--source-type", type=str, default=None)
    parser.add_argument("--min-score", type=float, default=None)
    parser.add_argument("--mode", choices=VALID_RETRIEVAL_MODES, default=RAG_RETRIEVAL_MODE)
    parser.add_argument("--persist-dir", type=Path, default=CHROMA_DB_DIR)
    parser.add_argument("--collection", type=str, default=RAG_COLLECTION_NAME)
    parser.add_argument("--model", type=str, default=EMBEDDING_MODEL_NAME)
    args = parser.parse_args()

    results = search_travel_notes(
        query=args.query,
        top_k=args.top_k,
        city=args.city,
        topic=args.topic,
        source_type=args.source_type,
        min_score=args.min_score,
        mode=args.mode,
        persist_dir=args.persist_dir,
        collection_name=args.collection,
        model_name=args.model,
    )
    print(format_results(results))


if __name__ == "__main__":
    main()
