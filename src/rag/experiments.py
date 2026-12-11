"""RAG chunking baselines, retrieval metrics, and isolated experiment runner."""

from __future__ import annotations

import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from src.config import EMBEDDING_MODEL_NAME, RAG_MIN_SCORE, RAG_SOURCES_DIR
from src.rag.ingestion import (
    DocumentChunk,
    embed_texts,
    get_chroma_collection,
    load_and_chunk_documents,
    parse_markdown_document,
)
from src.rag.retrieval import search_travel_notes

FIXED_WORD_SIZE = 300
FIXED_WORD_OVERLAP = 50
_HEADING_LINE_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)


@dataclass(frozen=True)
class RagEvalCase:
    """One Golden Dataset RAG evaluation case."""

    test_id: str
    query: str
    expected_files: tuple[str, ...]
    expect_refusal: bool = False


def chunk_document_fixed_words(
    path: Path | str,
    sources_dir: Path | str = RAG_SOURCES_DIR,
    word_size: int = FIXED_WORD_SIZE,
    word_overlap: int = FIXED_WORD_OVERLAP,
) -> list[DocumentChunk]:
    """Split a Markdown file into fixed word-count windows without heading preservation."""
    if word_size <= 0:
        raise ValueError("word_size must be positive")
    if word_overlap < 0 or word_overlap >= word_size:
        raise ValueError("word_overlap must be >= 0 and < word_size")

    path = Path(path)
    sources_dir = Path(sources_dir)
    metadata, body = parse_markdown_document(path, sources_dir=sources_dir)
    if not body:
        return []

    plain_body = _HEADING_LINE_RE.sub("", body)
    words = plain_body.split()
    if not words:
        return []

    step = word_size - word_overlap
    doc_id = metadata["document_id"]
    chunks: list[DocumentChunk] = []
    chunk_index = 0

    for start in range(0, len(words), step):
        window = words[start : start + word_size]
        if not window:
            break
        chunk_meta: dict[str, str | int] = {
            "document_id": doc_id,
            "title": metadata.get("title", path.stem),
            "city": metadata.get("city", ""),
            "topic": metadata.get("topic", ""),
            "source_type": metadata.get("source_type", ""),
            "source_url": metadata.get("source_url", ""),
            "file_path": metadata.get("file_path", path.name),
            "section": "",
            "chunk_index": chunk_index,
        }
        chunks.append(
            DocumentChunk(
                chunk_id=f"{doc_id}::fixed_{chunk_index:04d}",
                text=" ".join(window),
                metadata=chunk_meta,
            )
        )
        chunk_index += 1
        if start + word_size >= len(words):
            break

    return chunks


def load_and_chunk_fixed_words(
    sources_dir: Path | str = RAG_SOURCES_DIR,
    word_size: int = FIXED_WORD_SIZE,
    word_overlap: int = FIXED_WORD_OVERLAP,
) -> list[DocumentChunk]:
    """Load and fixed-word-chunk all Markdown documents under `sources_dir`."""
    sources_dir = Path(sources_dir)
    if not sources_dir.exists():
        raise FileNotFoundError(f"RAG sources directory not found: {sources_dir}")

    all_chunks: list[DocumentChunk] = []
    for md_path in sorted(sources_dir.rglob("*.md")):
        all_chunks.extend(
            chunk_document_fixed_words(
                md_path,
                sources_dir=sources_dir,
                word_size=word_size,
                word_overlap=word_overlap,
            )
        )
    return all_chunks


def hit_at_k(retrieved_paths: Sequence[str], expected_paths: Sequence[str], k: int = 3) -> float:
    """Return 1.0 if any expected source file appears in the top-k retrieved paths, else 0.0."""
    if not expected_paths:
        return 0.0
    expected = set(expected_paths)
    return 1.0 if any(path in expected for path in retrieved_paths[:k]) else 0.0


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


def evaluate_rag_config(
    *,
    name: str,
    chunking: str,
    model_name: str = EMBEDDING_MODEL_NAME,
    cases: Sequence[RagEvalCase],
    sources_dir: Path | str = RAG_SOURCES_DIR,
    top_k: int = 4,
    min_score: float = RAG_MIN_SCORE,
) -> dict[str, Any]:
    """Index `sources_dir` into an isolated temp ChromaDB and evaluate `cases`."""
    if chunking == "heading_aware":
        chunks = load_and_chunk_documents(sources_dir=sources_dir)
    elif chunking == "fixed_words":
        chunks = load_and_chunk_fixed_words(sources_dir=sources_dir)
    else:
        raise ValueError(f"Unknown chunking strategy: {chunking}")

    collection_name = f"eval_{name.lower().replace(' ', '_').replace('/', '_')}"

    with tempfile.TemporaryDirectory(
        prefix="gate5_rag_eval_", ignore_cleanup_errors=True
    ) as tmp_dir:
        persist_dir = Path(tmp_dir)
        index_seconds = _ingest_chunks_isolated(chunks, persist_dir, collection_name, model_name)

        rome_runs: list[tuple[list[str], tuple[str, ...]]] = []
        hit3_scores: list[float] = []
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
                min_score=0.0,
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
                rr = reciprocal_rank(retrieved_paths, case.expected_files)
                hit3_scores.append(h3)
                rome_runs.append((retrieved_paths, case.expected_files))
                detail["expected_files"] = list(case.expected_files)
                detail["hit_at_3"] = h3
                detail["reciprocal_rank"] = round(rr, 4)

            case_details.append(detail)

    return {
        "name": name,
        "chunking": chunking,
        "model_name": model_name,
        "num_chunks": len(chunks),
        "index_seconds": round(index_seconds, 2),
        "avg_query_ms": round((sum(query_times) / len(query_times)) * 1000, 1) if query_times else 0.0,
        "hit_rate_at_3": round(sum(hit3_scores) / len(hit3_scores), 4) if hit3_scores else 0.0,
        "mrr": round(mean_reciprocal_rank(rome_runs), 4),
        "refusal_accuracy": round(refusal_correct / refusal_total, 4) if refusal_total else None,
        "cases": case_details,
    }
