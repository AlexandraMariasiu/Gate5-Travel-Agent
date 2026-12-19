"""Load Markdown travel documents, chunk them, and store embeddings in ChromaDB."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any
import yaml

from src.config import (
    CHROMA_DB_DIR,
    EMBEDDING_MODEL_NAME,
    RAG_CHUNKING_STRATEGY,
    RAG_CHUNK_OVERLAP,
    RAG_CHUNK_SIZE,
    RAG_COLLECTION_NAME,
    RAG_SOURCES_DIR,
    RAG_WORD_CHUNK_OVERLAP,
    RAG_WORD_CHUNK_SIZE,
)

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_HEADING_LINE_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Cache loaded SentenceTransformer instances so repeat calls reuse weights in memory
_MODEL_CACHE: dict[str, Any] = {}


@dataclass(frozen=True)
class DocumentChunk:
    """One text chunk with deterministic ID and Chroma-compatible metadata."""

    chunk_id: str
    text: str
    metadata: dict[str, str | int]


def parse_markdown_document(
    path: Path | str,
    sources_dir: Path | str = RAG_SOURCES_DIR,
) -> tuple[dict[str, str], str]:
    """Parse YAML frontmatter and Markdown body from a RAG source file."""
    path = Path(path)
    sources_dir = Path(sources_dir)
    raw = path.read_text(encoding="utf-8")
    metadata: dict[str, str] = {}
    body = raw

    # Extract YAML frontmatter between opening and closing --- lines
    if raw.startswith("---"):
        lines = raw.splitlines(keepends=True)
        end_idx = None
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                end_idx = idx
                break
        if end_idx is not None:
            frontmatter_text = "".join(lines[1:end_idx])
            parsed = yaml.safe_load(frontmatter_text) or {}
            if isinstance(parsed, dict):
                # Chroma metadata only accepts scalar primitives, so stringify YAML values
                metadata = {
                    str(k): str(v) for k, v in parsed.items() if v is not None
                }
            body = "".join(lines[end_idx + 1 :])

    # Use a portable POSIX relative path for traceable source citations
    try:
        rel_path = path.resolve().relative_to(sources_dir.resolve()).as_posix()
    except ValueError:
        rel_path = path.name

    metadata.setdefault("document_id", path.stem)
    metadata.setdefault("title", path.stem)
    metadata.setdefault("source_type", path.parent.name)
    metadata.setdefault("source_url", "")
    metadata.setdefault("topic", "")
    metadata.setdefault("city", "")
    metadata["file_path"] = rel_path
    return metadata, body.strip()


def _split_by_headings(body: str) -> list[tuple[str, str]]:
    """Split Markdown text into (section_heading, section_body) pairs."""
    sections: list[tuple[str, str]] = []
    current_section = ""
    buffer: list[str] = []

    for line in body.splitlines():
        match = HEADING_RE.match(line)
        if match:
            # Flush the accumulated section body before switching headings
            content = "\n".join(buffer).strip()
            if content:
                sections.append((current_section, content))
            current_section = match.group(2).strip()
            buffer = []
        else:
            buffer.append(line)

    trailing = "\n".join(buffer).strip()
    if trailing:
        sections.append((current_section, trailing))
    return sections


def _split_oversized_block(text: str, max_chars: int) -> list[str]:
    """Split a long paragraph along sentence or word boundaries."""
    if len(text) <= max_chars:
        return [text]

    pieces: list[str] = []
    current = ""
    for sentence in SENTENCE_SPLIT_RE.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            # Fall back to word-level splitting when a single sentence exceeds max_chars
            if current:
                pieces.append(current)
                current = ""
            words = sentence.split()
            word_buf = ""
            for word in words:
                candidate = f"{word_buf} {word}".strip() if word_buf else word
                if len(candidate) <= max_chars:
                    word_buf = candidate
                else:
                    if word_buf:
                        pieces.append(word_buf)
                    word_buf = word
            if word_buf:
                pieces.append(word_buf)
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                pieces.append(current)
            current = sentence

    if current:
        pieces.append(current)
    return pieces


def _tail_overlap(text: str, overlap: int) -> str:
    """Return up to `overlap` trailing characters snapped to a word boundary."""
    if overlap <= 0 or len(text) <= overlap:
        return text if overlap > 0 else ""
    snippet = text[-overlap:]
    # Snap to the next space so the overlapped prefix does not start mid-word
    space_idx = snippet.find(" ")
    if space_idx != -1 and space_idx + 1 < len(snippet):
        return snippet[space_idx + 1 :].strip()
    return snippet.strip()


def _pack_section_text(
    section_text: str,
    max_chars: int,
    overlap: int,
) -> list[str]:
    """Pack paragraphs in a section into overlapping chunks <= `max_chars`."""
    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", section_text) if p.strip()]
    blocks: list[str] = []
    for para in raw_paragraphs:
        blocks.extend(_split_oversized_block(para, max_chars))

    chunks: list[str] = []
    current = ""
    for block in blocks:
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
                carry = _tail_overlap(current, overlap)
                # Ensure carry + block still fits inside max_chars
                if carry and len(carry) + 2 + len(block) <= max_chars:
                    current = f"{carry}\n\n{block}"
                else:
                    current = block
            else:
                current = block

    if current:
        chunks.append(current)
    return chunks


def chunk_document(
    path: Path | str,
    sources_dir: Path | str = RAG_SOURCES_DIR,
    chunk_size: int = RAG_CHUNK_SIZE,
    chunk_overlap: int = RAG_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Load one Markdown file and split it into `DocumentChunk` objects."""
    path = Path(path)
    sources_dir = Path(sources_dir)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    metadata, body = parse_markdown_document(path, sources_dir=sources_dir)
    if not body:
        return []

    title = metadata["title"]
    doc_id = metadata["document_id"]
    chunks: list[DocumentChunk] = []
    chunk_index = 0

    for section, section_body in _split_by_headings(body):
        # Include title/section in chunk text so embeddings keep topic context
        header = f"{title} — {section}" if section and section != title else title
        prefix = f"{header}\n\n"
        # Reserve space for the context header so total chunk length stays bounded
        available = max(chunk_size - len(prefix), min(200, chunk_size))
        # Cap overlap so short sections are not mostly repeated text
        effective_overlap = min(chunk_overlap, available // 3)

        for body_piece in _pack_section_text(section_body, available, effective_overlap):
            chunk_meta: dict[str, str | int] = {
                "document_id": doc_id,
                "title": title,
                "city": metadata.get("city", ""),
                "topic": metadata.get("topic", ""),
                "source_type": metadata.get("source_type", ""),
                "source_url": metadata.get("source_url", ""),
                "file_path": metadata.get("file_path", path.name),
                "section": section,
                "chunk_index": chunk_index,
            }
            chunks.append(
                DocumentChunk(
                    # Deterministic ID keeps repeated ingestion idempotent on upsert
                    chunk_id=f"{doc_id}::chunk_{chunk_index:04d}",
                    text=f"{prefix}{body_piece}",
                    metadata=chunk_meta,
                )
            )
            chunk_index += 1

    return chunks


def load_and_chunk_documents(
    sources_dir: Path | str = RAG_SOURCES_DIR,
    chunk_size: int = RAG_CHUNK_SIZE,
    chunk_overlap: int = RAG_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Load and chunk all Markdown documents under `sources_dir`."""
    sources_dir = Path(sources_dir)
    if not sources_dir.exists():
        raise FileNotFoundError(f"RAG sources directory not found: {sources_dir}")

    all_chunks: list[DocumentChunk] = []
    for md_path in sorted(sources_dir.rglob("*.md")):
        all_chunks.extend(
            chunk_document(
                md_path,
                sources_dir=sources_dir,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return all_chunks


def chunk_document_fixed_words(
    path: Path | str,
    sources_dir: Path | str = RAG_SOURCES_DIR,
    word_size: int = RAG_WORD_CHUNK_SIZE,
    word_overlap: int = RAG_WORD_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Split a Markdown file into overlapping fixed word-count windows."""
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
    word_size: int = RAG_WORD_CHUNK_SIZE,
    word_overlap: int = RAG_WORD_CHUNK_OVERLAP,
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


def get_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> Any:
    """Load and cache the SentenceTransformer embedding model (preferring local cache)."""
    if model_name not in _MODEL_CACHE:
        # Lazy import avoids heavy PyTorch startup when only chunking or mocking
        from sentence_transformers import SentenceTransformer

        try:
            _MODEL_CACHE[model_name] = SentenceTransformer(
                model_name, local_files_only=True
            )
        except Exception:
            _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]


def embed_texts(
    texts: list[str],
    model_name: str = EMBEDDING_MODEL_NAME,
) -> list[list[float]]:
    """Encode text strings into L2-normalized embedding vectors."""
    if not texts:
        return []
    model = get_embedding_model(model_name)
    # Normalize vectors so cosine distance in ChromaDB matches dot-product similarity
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


def get_chroma_collection(
    persist_dir: Path | str = CHROMA_DB_DIR,
    collection_name: str = RAG_COLLECTION_NAME,
    reset: bool = False,
) -> Any:
    """Open (or recreate) the persistent ChromaDB collection."""
    import chromadb

    persist_path = Path(persist_dir)
    persist_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_path))

    if reset:
        # Drop existing collection so stale chunks from deleted/edited files do not linger
        existing = {col.name for col in client.list_collections()}
        if collection_name in existing:
            client.delete_collection(name=collection_name)

    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def ingest_documents(
    sources_dir: Path | str = RAG_SOURCES_DIR,
    persist_dir: Path | str = CHROMA_DB_DIR,
    collection_name: str = RAG_COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL_NAME,
    chunk_size: int = RAG_CHUNK_SIZE,
    chunk_overlap: int = RAG_CHUNK_OVERLAP,
    *,
    chunking: str = RAG_CHUNKING_STRATEGY,
    word_size: int = RAG_WORD_CHUNK_SIZE,
    word_overlap: int = RAG_WORD_CHUNK_OVERLAP,
    reset: bool = False,
    batch_size: int = 64,
) -> int:
    """Load, chunk, embed, and upsert all RAG documents into ChromaDB."""
    if chunking == "fixed_words":
        chunks = load_and_chunk_fixed_words(
            sources_dir=sources_dir,
            word_size=word_size,
            word_overlap=word_overlap,
        )
    elif chunking == "heading_aware":
        chunks = load_and_chunk_documents(
            sources_dir=sources_dir,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    else:
        raise ValueError(f"Unknown chunking strategy: {chunking}")

    if not chunks:
        return 0

    collection = get_chroma_collection(
        persist_dir=persist_dir,
        collection_name=collection_name,
        reset=reset,
    )

    # Batch embeddings and upserts to keep memory steady on larger document sets
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [chunk.text for chunk in batch]
        embeddings = embed_texts(texts, model_name=model_name)
        collection.upsert(
            ids=[chunk.chunk_id for chunk in batch],
            documents=texts,
            metadatas=[chunk.metadata for chunk in batch],
            embeddings=embeddings,
        )

    return len(chunks)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint to build or refresh the ChromaDB travel notes index."""
    parser = argparse.ArgumentParser(
        description="Ingest travel Markdown documents into ChromaDB."
    )
    parser.add_argument("--sources-dir", type=Path, default=RAG_SOURCES_DIR)
    parser.add_argument("--persist-dir", type=Path, default=CHROMA_DB_DIR)
    parser.add_argument("--collection", type=str, default=RAG_COLLECTION_NAME)
    parser.add_argument("--model", type=str, default=EMBEDDING_MODEL_NAME)
    parser.add_argument(
        "--chunking",
        choices=("fixed_words", "heading_aware"),
        default=RAG_CHUNKING_STRATEGY,
        help=f"Chunking strategy (default: {RAG_CHUNKING_STRATEGY}).",
    )
    parser.add_argument("--word-size", type=int, default=RAG_WORD_CHUNK_SIZE)
    parser.add_argument("--word-overlap", type=int, default=RAG_WORD_CHUNK_OVERLAP)
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and rebuild the collection before ingesting.",
    )
    args = parser.parse_args(argv)

    count = ingest_documents(
        sources_dir=args.sources_dir,
        persist_dir=args.persist_dir,
        collection_name=args.collection,
        model_name=args.model,
        chunking=args.chunking,
        word_size=args.word_size,
        word_overlap=args.word_overlap,
        reset=args.reset,
    )
    print(
        f"Ingested {count} chunks ({args.chunking}, {args.model}) into "
        f"'{args.collection}' at {args.persist_dir}"
    )


if __name__ == "__main__":
    main()
