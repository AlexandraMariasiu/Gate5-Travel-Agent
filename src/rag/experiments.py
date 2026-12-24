"""RAG chunking baselines, retrieval metrics, and isolated experiment runner."""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from src.config import (
    EMBEDDING_MODEL_NAME,
    RAG_MIN_SCORE,
    RAG_RERANKER_MODEL,
    RAG_RETRIEVAL_MODE,
    RAG_SOURCES_DIR,
    RAG_WORD_CHUNK_OVERLAP,
    RAG_WORD_CHUNK_SIZE,
)
from src.rag.ingestion import (
    DocumentChunk,
    chunk_document_fixed_words,
    embed_texts,
    get_chroma_collection,
    load_and_chunk_documents,
    load_and_chunk_fixed_words,
)
from src.rag.retrieval import search_travel_notes

FIXED_WORD_SIZE = RAG_WORD_CHUNK_SIZE
FIXED_WORD_OVERLAP = RAG_WORD_CHUNK_OVERLAP


@dataclass(frozen=True)
class RagEvalCase:
    """One RAG retrieval evaluation case."""

    test_id: str
    query: str
    expected_files: tuple[str, ...]
    expect_refusal: bool = False
    city: str | None = None


def hit_at_k(retrieved_paths: Sequence[str], expected_paths: Sequence[str], k: int = 3) -> float:
    """Return 1.0 if any expected source file appears in the top-k retrieved paths, else 0.0."""
    if not expected_paths:
        return 0.0
    expected = set(expected_paths)
    return 1.0 if any(path in expected for path in retrieved_paths[:k]) else 0.0


def precision_at_k(retrieved_paths: Sequence[str], expected_paths: Sequence[str], k: int = 3) -> float:
    """Return the fraction of top-k retrieved chunks coming from expected source files."""
    if not expected_paths or k <= 0:
        return 0.0
    top = list(retrieved_paths[:k])
    if not top:
        return 0.0
    expected = set(expected_paths)
    hits = sum(1 for path in top if path in expected)
    return hits / len(top)


def reciprocal_rank(retrieved_paths: Sequence[str], expected_paths: Sequence[str]) -> float:
    """Return 1 / rank (1-indexed) of the first expected source file, or 0.0 if absent."""
    if not expected_paths:
        return 0.0
    expected = set(expected_paths)
    for rank, path in enumerate(retrieved_paths, start=1):
        if path in expected:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(runs: Sequence[tuple[Sequence[str], Sequence[str]]]) -> float:
    """Compute Mean Reciprocal Rank across (retrieved_paths, expected_paths) pairs."""
    if not runs:
        return 0.0
    return sum(reciprocal_rank(retrieved, expected) for retrieved, expected in runs) / len(runs)


def _ingest_chunks_isolated(
    chunks: Sequence[DocumentChunk],
    persist_dir: Path,
    collection_name: str,
    model_name: str,
    batch_size: int = 64,
) -> float:
    t0 = time.perf_counter()
    collection = get_chroma_collection(
        persist_dir=persist_dir,
        collection_name=collection_name,
        reset=True,
    )
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [c.text for c in batch]
        embeddings = embed_texts(texts, model_name=model_name)
        collection.upsert(
            ids=[c.chunk_id for c in batch],
            documents=texts,
            metadatas=[c.metadata for c in batch],
            embeddings=embeddings,
        )
    return time.perf_counter() - t0


def _score_cases(
    *,
    name: str,
    chunking: str,
    model_name: str,
    mode: str,
    reranker_model: str,
    num_chunks: int,
    index_seconds: float,
    cases: Sequence[RagEvalCase],
    persist_dir: Path,
    collection_name: str,
    top_k: int,
    min_score: float,
) -> dict[str, Any]:
    """Run retrieval cases against an already-indexed temporary collection."""
    runs: list[tuple[list[str], tuple[str, ...]]] = []
    hit3_scores: list[float] = []
    prec3_scores: list[float] = []
    case_details: list[dict[str, Any]] = []
    refusal_correct = 0
    refusal_total = 0
    query_times: list[float] = []

    for case in cases:
        t0 = time.perf_counter()
        raw_results = search_travel_notes(
            case.query,
            top_k=top_k,
            persist_dir=persist_dir,
            collection_name=collection_name,
            model_name=model_name,
            city=case.city,
            min_score=0.0,
            mode=mode,
            reranker_model=reranker_model,
        )
        query_times.append(time.perf_counter() - t0)

        retrieved_paths = [str(r.get("file_path", "")) for r in raw_results]
        top_score = float(raw_results[0]["score"]) if raw_results else 0.0
        filtered_count = sum(1 for r in raw_results if float(r["score"]) >= min_score)

        detail: dict[str, Any] = {
            "test_id": case.test_id,
            "query": case.query,
            "top_score": round(top_score, 4),
            "above_min_score": filtered_count,
            "top_results": [
                {
                    "file_path": r.get("file_path", ""),
                    "section": r.get("section", ""),
                    "score": round(float(r["score"]), 4),
                }
                for r in raw_results[:top_k]
            ],
        }

        if case.expect_refusal:
            refusal_total += 1
            refused = filtered_count == 0
            if refused:
                refusal_correct += 1
            detail["expect_refusal"] = True
            detail["refused_unfiltered"] = refused
        else:
            h3 = hit_at_k(retrieved_paths, case.expected_files, k=3)
            p3 = precision_at_k(retrieved_paths, case.expected_files, k=3)
            rr = reciprocal_rank(retrieved_paths, case.expected_files)
            hit3_scores.append(h3)
            prec3_scores.append(p3)
            runs.append((retrieved_paths, case.expected_files))
            detail["expected_files"] = list(case.expected_files)
            detail["hit_at_3"] = h3
            detail["precision_at_3"] = round(p3, 4)
            detail["reciprocal_rank"] = round(rr, 4)

        case_details.append(detail)

    return {
        "name": name,
        "chunking": chunking,
        "model_name": model_name,
        "mode": mode,
        "num_chunks": num_chunks,
        "index_seconds": round(index_seconds, 2),
        "avg_query_ms": round((sum(query_times) / len(query_times)) * 1000, 1) if query_times else 0.0,
        "hit_rate_at_3": round(sum(hit3_scores) / len(hit3_scores), 4) if hit3_scores else 0.0,
        "precision_at_3": round(sum(prec3_scores) / len(prec3_scores), 4) if prec3_scores else 0.0,
        "mrr": round(mean_reciprocal_rank(runs), 4),
        "refusal_accuracy": round(refusal_correct / refusal_total, 4) if refusal_total else None,
        "cases": case_details,
    }


def _load_chunks(chunking: str, sources_dir: Path | str) -> list[DocumentChunk]:
    if chunking == "heading_aware":
        return load_and_chunk_documents(sources_dir=sources_dir)
    if chunking == "fixed_words":
        return load_and_chunk_fixed_words(sources_dir=sources_dir)
    raise ValueError(f"Unknown chunking strategy: {chunking}")


def evaluate_rag_config(
    *,
    name: str,
    chunking: str,
    model_name: str = EMBEDDING_MODEL_NAME,
    cases: Sequence[RagEvalCase],
    sources_dir: Path | str = RAG_SOURCES_DIR,
    top_k: int = 4,
    min_score: float = RAG_MIN_SCORE,
    mode: str = RAG_RETRIEVAL_MODE,
    reranker_model: str = RAG_RERANKER_MODEL,
) -> dict[str, Any]:
    """Index `sources_dir` into an isolated temp ChromaDB and evaluate `cases`."""
    chunks = _load_chunks(chunking, sources_dir)
    collection_name = f"eval_{name.lower().replace(' ', '_').replace('/', '_')}"

    with tempfile.TemporaryDirectory(
        prefix="gate5_rag_eval_", ignore_cleanup_errors=True
    ) as tmp_dir:
        persist_dir = Path(tmp_dir)
        index_seconds = _ingest_chunks_isolated(chunks, persist_dir, collection_name, model_name)
        return _score_cases(
            name=name,
            chunking=chunking,
            model_name=model_name,
            mode=mode,
            reranker_model=reranker_model,
            num_chunks=len(chunks),
            index_seconds=index_seconds,
            cases=cases,
            persist_dir=persist_dir,
            collection_name=collection_name,
            top_k=top_k,
            min_score=min_score,
        )


def evaluate_retrieval_modes(
    *,
    modes: Sequence[str] = ("dense", "hybrid", "hybrid_rerank"),
    chunking: str = "fixed_words",
    model_name: str = EMBEDDING_MODEL_NAME,
    reranker_model: str = RAG_RERANKER_MODEL,
    cases: Sequence[RagEvalCase],
    sources_dir: Path | str = RAG_SOURCES_DIR,
    top_k: int = 4,
    min_score: float = RAG_MIN_SCORE,
) -> dict[str, dict[str, Any]]:
    """Index `sources_dir` once and compare multiple retrieval modes on `cases`."""
    chunks = _load_chunks(chunking, sources_dir)
    collection_name = "eval_rag_e3_shared"

    with tempfile.TemporaryDirectory(
        prefix="gate5_rag_e3_", ignore_cleanup_errors=True
    ) as tmp_dir:
        persist_dir = Path(tmp_dir)
        index_seconds = _ingest_chunks_isolated(chunks, persist_dir, collection_name, model_name)
        results: dict[str, dict[str, Any]] = {}
        for mode in modes:
            results[mode] = _score_cases(
                name=f"{chunking}_{mode}",
                chunking=chunking,
                model_name=model_name,
                mode=mode,
                reranker_model=reranker_model,
                num_chunks=len(chunks),
                index_seconds=index_seconds,
                cases=cases,
                persist_dir=persist_dir,
                collection_name=collection_name,
                top_k=top_k,
                min_score=min_score,
            )
        return results
