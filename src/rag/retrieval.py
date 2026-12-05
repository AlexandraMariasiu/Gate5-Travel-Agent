"""Semantic search over ingested travel notes in ChromaDB."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.config import (
    CHROMA_DB_DIR,
    EMBEDDING_MODEL_NAME,
    RAG_COLLECTION_NAME,
    RAG_MIN_SCORE,
    RAG_TOP_K,
)
from src.rag.ingestion import embed_texts, get_chroma_collection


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
) -> list[dict[str, Any]]:
    """Retrieve the top-k most relevant travel note chunks with source metadata."""
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Query must not be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be positive.")
    if min_score is not None and not (0.0 <= min_score <= 1.0):
        raise ValueError("min_score must be between 0.0 and 1.0.")

    collection = get_chroma_collection(
        persist_dir=persist_dir,
        collection_name=collection_name,
        reset=False,
    )

    total_chunks = collection.count()
    if total_chunks == 0:
        return []

    # Reuse embed_texts so query vectors match the document normalization and model
    query_embedding = embed_texts([cleaned_query], model_name=model_name)[0]

    # Clamp n_results to total_chunks so ChromaDB does not fail on small test indexes
    query_kwargs: dict[str, Any] = {
        "query_embeddings": [query_embedding],
        "n_results": min(top_k, total_chunks),
        "include": ["documents", "metadatas", "distances"],
    }
    where = _build_where_filter(city=city, topic=topic, source_type=source_type)
    if where is not None:
        query_kwargs["where"] = where

    raw = collection.query(**query_kwargs)

    ids = (raw.get("ids") or [[]])[0]
    documents = (raw.get("documents") or [[]])[0]
    metadatas = (raw.get("metadatas") or [[]])[0]
    distances = (raw.get("distances") or [[]])[0]

    results: list[dict[str, Any]] = []
    for chunk_id, text, meta, distance in zip(ids, documents, metadatas, distances):
        meta = meta or {}
        # Collection uses cosine space, so similarity is 1 - cosine_distance
        score = round(1.0 - float(distance), 4)
        if min_score is not None and score < min_score:
            continue
        results.append(
            {
                "chunk_id": chunk_id,
                "text": text,
                "score": score,
                "document_id": meta.get("document_id", ""),
                "title": meta.get("title", ""),
                "city": meta.get("city", ""),
                "section": meta.get("section", ""),
                "source_type": meta.get("source_type", ""),
                "topic": meta.get("topic", ""),
                "source_url": meta.get("source_url", ""),
                "file_path": meta.get("file_path", ""),
            }
        )

    return results


def retrieve_travel_notes(
    query: str,
    *,
    city: str | None = None,
    topic: str | None = None,
    source_type: str | None = None,
    top_k: int = RAG_TOP_K,
    min_score: float = RAG_MIN_SCORE,
    persist_dir: Path | str = CHROMA_DB_DIR,
    collection_name: str = RAG_COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> dict[str, Any]:
    """Search travel notes with a relevance threshold and explicit status payload."""
    results = search_travel_notes(
        query=query,
        top_k=top_k,
        persist_dir=persist_dir,
        collection_name=collection_name,
        model_name=model_name,
        city=city,
        topic=topic,
        source_type=source_type,
        min_score=min_score,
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
        description="Search Rome travel notes stored in ChromaDB."
    )
    parser.add_argument("query", type=str, help="Travel question to search for.")
    parser.add_argument("--top-k", type=int, default=RAG_TOP_K)
    parser.add_argument("--city", type=str, default=None)
    parser.add_argument("--topic", type=str, default=None)
    parser.add_argument("--source-type", type=str, default=None)
    parser.add_argument("--min-score", type=float, default=None)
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
        persist_dir=args.persist_dir,
        collection_name=args.collection,
        model_name=args.model,
    )
    print(format_results(results))


if __name__ == "__main__":
    main()
