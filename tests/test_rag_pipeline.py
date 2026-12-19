from pathlib import Path
import pytest

from src.config import RAG_SOURCES_DIR
from src.rag import ingestion, retrieval


SAMPLE_DOC = """---
document_id: Rome_test_guide
title: 'Rome Test Guide: Transport'
city: Rome
topic: getting_around
source_type: official_guide
source_url: https://example.org/rome-transport
---

# Getting Around

Buses and trams cover most neighborhoods. Buy tickets before boarding.

## Metro

Rome has three metro lines: A, B, and C. Validate your ticket at the gate.
"""


def test_parse_markdown_document_extracts_frontmatter_and_body(tmp_path: Path):
    doc = tmp_path / "official_guide" / "transport.md"
    doc.parent.mkdir(parents=True)
    doc.write_text(SAMPLE_DOC, encoding="utf-8")

    meta, body = ingestion.parse_markdown_document(doc, sources_dir=tmp_path)

    assert meta["document_id"] == "Rome_test_guide"
    assert meta["title"] == "Rome Test Guide: Transport"
    assert meta["topic"] == "getting_around"
    assert meta["source_url"] == "https://example.org/rome-transport"
    assert meta["file_path"] == "official_guide/transport.md"
    assert "---" not in body
    assert body.startswith("# Getting Around")


def test_chunk_document_preserves_metadata_and_sections(tmp_path: Path):
    doc = tmp_path / "official_guide" / "transport.md"
    doc.parent.mkdir(parents=True)
    doc.write_text(SAMPLE_DOC, encoding="utf-8")

    chunks = ingestion.chunk_document(doc, sources_dir=tmp_path, chunk_size=400, chunk_overlap=50)

    assert len(chunks) == 2
    assert chunks[0].chunk_id == "Rome_test_guide::chunk_0000"
    assert chunks[1].chunk_id == "Rome_test_guide::chunk_0001"
    assert chunks[0].metadata["section"] == "Getting Around"
    assert chunks[1].metadata["section"] == "Metro"
    assert all(c.metadata["source_url"] == "https://example.org/rome-transport" for c in chunks)
    assert "Rome Test Guide: Transport — Metro" in chunks[1].text


def test_chunk_document_splits_oversized_paragraphs_within_limit(tmp_path: Path):
    long_sentences = " ".join(
        [f"Sentence number {i} gives practical Rome travel advice." for i in range(30)]
    )
    doc = tmp_path / "travel_blog" / "long.md"
    doc.parent.mkdir(parents=True)
    doc.write_text(
        "---\n"
        "document_id: long_doc\n"
        "title: Long Guide\n"
        "source_type: travel_blog\n"
        "source_url: https://example.org/long\n"
        "---\n\n"
        f"## Tips\n\n{long_sentences}\n",
        encoding="utf-8",
    )

    chunks = ingestion.chunk_document(doc, sources_dir=tmp_path, chunk_size=300, chunk_overlap=40)

    assert len(chunks) > 2
    assert all(len(c.text) <= 300 for c in chunks)


@pytest.mark.parametrize("size,overlap", [(0, 0), (-10, 0), (100, -1), (100, 100)])
def test_chunk_document_rejects_invalid_sizes(tmp_path: Path, size: int, overlap: int):
    doc = tmp_path / "doc.md"
    doc.write_text(SAMPLE_DOC, encoding="utf-8")

    with pytest.raises(ValueError):
        ingestion.chunk_document(doc, sources_dir=tmp_path, chunk_size=size, chunk_overlap=overlap)


def test_load_and_chunk_real_rag_sources():
    chunks = ingestion.load_and_chunk_documents(RAG_SOURCES_DIR)

    assert len(chunks) > 36
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    for chunk in chunks:
        assert chunk.text.strip()
        assert chunk.metadata["title"]
        assert chunk.metadata["source_url"]
        assert chunk.metadata["source_type"] in {
            "official_guide",
            "travel_blog",
            "community_forum",
        }


class _FakeCollection:
    def __init__(self):
        self.upserts = []
        self.stored_count = 0
        self.query_calls = []
        self.query_response = {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }

    def upsert(self, ids, documents, metadatas, embeddings):
        self.upserts.append((ids, documents, metadatas, embeddings))
        self.stored_count += len(ids)

    def count(self):
        return self.stored_count

    def query(self, query_embeddings, n_results, include):
        self.query_calls.append((query_embeddings, n_results, include))
        return self.query_response


def test_ingest_documents_upserts_batches_with_metadata(tmp_path: Path, monkeypatch):
    doc = tmp_path / "official_guide" / "transport.md"
    doc.parent.mkdir(parents=True)
    doc.write_text(SAMPLE_DOC, encoding="utf-8")

    fake_collection = _FakeCollection()
    monkeypatch.setattr(ingestion, "get_chroma_collection", lambda **_: fake_collection)
    monkeypatch.setattr(
        ingestion,
        "embed_texts",
        lambda texts, model_name=None: [[0.1, 0.2, 0.3] for _ in texts],
    )

    total = ingestion.ingest_documents(
        sources_dir=tmp_path,
        persist_dir=tmp_path / "chroma_db",
        chunking="heading_aware",
        batch_size=1,
    )

    assert total == 2
    assert len(fake_collection.upserts) == 2
    assert fake_collection.upserts[0][0] == ["Rome_test_guide::chunk_0000"]
    assert fake_collection.upserts[1][0] == ["Rome_test_guide::chunk_0001"]


def test_search_travel_notes_returns_top_k_with_traceable_sources(monkeypatch):
    fake_collection = _FakeCollection()
    fake_collection.stored_count = 2
    fake_collection.query_response = {
        "ids": [["Rome_test_guide::chunk_0001", "Rome_test_guide::chunk_0000"]],
        "documents": [["Metro lines A, B, C", "Buses and trams"]],
        "metadatas": [
            [
                {
                    "document_id": "Rome_test_guide",
                    "title": "Rome Test Guide: Transport",
                    "section": "Metro",
                    "source_type": "official_guide",
                    "topic": "getting_around",
                    "source_url": "https://example.org/rome-transport",
                    "file_path": "official_guide/transport.md",
                },
                {
                    "document_id": "Rome_test_guide",
                    "title": "Rome Test Guide: Transport",
                    "section": "Getting Around",
                    "source_type": "official_guide",
                    "topic": "getting_around",
                    "source_url": "https://example.org/rome-transport",
                    "file_path": "official_guide/transport.md",
                },
            ]
        ],
        "distances": [[0.15, 0.32]],
    }

    monkeypatch.setattr(retrieval, "get_chroma_collection", lambda **_: fake_collection)
    monkeypatch.setattr(retrieval, "embed_texts", lambda texts, model_name=None: [[0.5, 0.5]])

    results = retrieval.search_travel_notes("How do I use the metro in Rome?")

    # Default top_k=4 is clamped to stored_count=2
    assert fake_collection.query_calls[0][1] == 2
    assert len(results) == 2
    assert results[0]["score"] == 0.85
    assert results[0]["title"] == "Rome Test Guide: Transport"
    assert results[0]["section"] == "Metro"
    assert results[0]["source_url"] == "https://example.org/rome-transport"
    assert results[0]["text"] == "Metro lines A, B, C"


def test_search_travel_notes_empty_collection_returns_empty_list(monkeypatch):
    fake_collection = _FakeCollection()
    monkeypatch.setattr(retrieval, "get_chroma_collection", lambda **_: fake_collection)

    assert retrieval.search_travel_notes("getting around Rome") == []


@pytest.mark.parametrize("query,top_k", [("", 4), ("   ", 4), ("Rome", 0), ("Rome", -2)])
def test_search_travel_notes_validates_inputs(query: str, top_k: int):
    with pytest.raises(ValueError):
        retrieval.search_travel_notes(query, top_k=top_k)


def test_format_results_includes_title_and_source():
    formatted = retrieval.format_results(
        [
            {
                "score": 0.85,
                "title": "Rome Test Guide",
                "section": "Metro",
                "source_url": "https://example.org/rome",
                "file_path": "official_guide/transport.md",
                "source_type": "official_guide",
                "text": "Validate your ticket.",
            }
        ]
    )

    assert "Rome Test Guide | Section: Metro" in formatted
    assert "https://example.org/rome" in formatted
    assert "Validate your ticket." in formatted


def _seed_real_chroma(tmp_path: Path):
    """Populate a small real ChromaDB collection with known 3D unit vectors."""
    collection = ingestion.get_chroma_collection(
        persist_dir=tmp_path / "chroma",
        collection_name="test_notes",
        reset=True,
    )
    collection.upsert(
        ids=["rome_transport::0", "rome_safety::0", "paris_transport::0"],
        documents=[
            "Validate your ATAC bus and metro ticket in Rome.",
            "Watch out for pickpockets on Rome metro line A.",
            "Buy a Navigo pass for the Paris metro.",
        ],
        metadatas=[
            {
                "document_id": "rome_transport",
                "title": "Rome Transport",
                "city": "Rome",
                "topic": "getting_around",
                "source_type": "official_guide",
                "source_url": "https://example.org/rome-transport",
                "file_path": "official_guide/rome_transport.md",
                "section": "Metro",
            },
            {
                "document_id": "rome_safety",
                "title": "Rome Safety",
                "city": "Rome",
                "topic": "safety",
                "source_type": "community_forum",
                "source_url": "https://example.org/rome-safety",
                "file_path": "community_forum/rome_safety.md",
                "section": "Scams",
            },
            {
                "document_id": "paris_transport",
                "title": "Paris Transport",
                "city": "Paris",
                "topic": "getting_around",
                "source_type": "official_guide",
                "source_url": "https://example.org/paris-transport",
                "file_path": "official_guide/paris_transport.md",
                "section": "Metro",
            },
        ],
        # Cosine similarity with query vector [1, 0, 0]: 1.0, 0.5, 0.9
        embeddings=[
            [1.0, 0.0, 0.0],
            [0.5, 0.8660254, 0.0],
            [0.9, 0.4358899, 0.0],
        ],
    )
    return tmp_path / "chroma"


def test_search_travel_notes_filters_by_city_topic_and_source_type(tmp_path: Path, monkeypatch):
    persist_dir = _seed_real_chroma(tmp_path)
    monkeypatch.setattr(retrieval, "embed_texts", lambda texts, model_name=None: [[1.0, 0.0, 0.0]])

    # Single city filter (case/whitespace normalized) excludes Paris
    rome_only = retrieval.search_travel_notes(
        "metro tickets",
        persist_dir=persist_dir,
        collection_name="test_notes",
        city="  rome ",
    )
    assert [r["chunk_id"] for r in rome_only] == ["rome_transport::0", "rome_safety::0"]
    assert all(r["city"] == "Rome" for r in rome_only)

    # Combined multi-field filter ($and) narrows to exact city + topic + source_type
    safety_only = retrieval.search_travel_notes(
        "metro tickets",
        persist_dir=persist_dir,
        collection_name="test_notes",
        city="Rome",
        topic=" SAFETY ",
        source_type="Community_Forum",
    )
    assert [r["chunk_id"] for r in safety_only] == ["rome_safety::0"]

    # Blank filter strings are ignored
    unfiltered = retrieval.search_travel_notes(
        "metro tickets",
        persist_dir=persist_dir,
        collection_name="test_notes",
        city="   ",
        topic="",
    )
    assert len(unfiltered) == 3


def test_search_travel_notes_applies_min_score_and_validates_bounds(tmp_path: Path, monkeypatch):
    persist_dir = _seed_real_chroma(tmp_path)
    monkeypatch.setattr(retrieval, "embed_texts", lambda texts, model_name=None: [[1.0, 0.0, 0.0]])

    filtered = retrieval.search_travel_notes(
        "metro tickets",
        persist_dir=persist_dir,
        collection_name="test_notes",
        city="Rome",
        min_score=0.7,
    )
    assert [r["chunk_id"] for r in filtered] == ["rome_transport::0"]

    with pytest.raises(ValueError):
        retrieval.search_travel_notes("metro", min_score=-0.1)
    with pytest.raises(ValueError):
        retrieval.search_travel_notes("metro", min_score=1.1)


def test_retrieve_travel_notes_returns_ok_when_relevant(tmp_path: Path, monkeypatch):
    persist_dir = _seed_real_chroma(tmp_path)
    monkeypatch.setattr(retrieval, "embed_texts", lambda texts, model_name=None: [[1.0, 0.0, 0.0]])

    payload = retrieval.retrieve_travel_notes(
        "metro tickets",
        city="Rome",
        min_score=0.6,
        persist_dir=persist_dir,
        collection_name="test_notes",
    )

    assert payload["status"] == "ok"
    assert [r["chunk_id"] for r in payload["results"]] == ["rome_transport::0"]


def test_retrieve_travel_notes_returns_insufficient_local_context(tmp_path: Path, monkeypatch):
    persist_dir = _seed_real_chroma(tmp_path)
    # Orthogonal vector -> cosine similarity 0.0 against all Rome chunks
    monkeypatch.setattr(retrieval, "embed_texts", lambda texts, model_name=None: [[0.0, 0.0, 1.0]])

    low_conf = retrieval.retrieve_travel_notes(
        "how to bake cookies",
        city="Rome",
        min_score=0.4,
        persist_dir=persist_dir,
        collection_name="test_notes",
    )
    assert low_conf == {"status": "insufficient_local_context", "results": []}

    # Unknown city with matching vector still returns insufficient_local_context
    monkeypatch.setattr(retrieval, "embed_texts", lambda texts, model_name=None: [[1.0, 0.0, 0.0]])
    missing_city = retrieval.retrieve_travel_notes(
        "metro tickets",
        city="Tokyo",
        min_score=0.4,
        persist_dir=persist_dir,
        collection_name="test_notes",
    )
    assert missing_city == {"status": "insufficient_local_context", "results": []}


def test_get_embedding_model_prefers_local_cache_and_falls_back_when_missing(monkeypatch):
    import sys
    from types import SimpleNamespace

    calls = []

    def fake_loader(model_name, **kwargs):
        calls.append((model_name, kwargs))
        if model_name == "uncached-model" and kwargs.get("local_files_only"):
            raise OSError("model not in local cache")
        return SimpleNamespace(name=model_name, kwargs=kwargs)

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=fake_loader),
    )
    monkeypatch.setattr(ingestion, "_MODEL_CACHE", {})

    cached = ingestion.get_embedding_model("cached-model")
    assert cached.name == "cached-model"
    assert calls == [("cached-model", {"local_files_only": True})]
    # Second call uses in-memory cache without reloading
    assert ingestion.get_embedding_model("cached-model") is cached
    assert len(calls) == 1

    downloaded = ingestion.get_embedding_model("uncached-model")
    assert downloaded.name == "uncached-model"
    assert calls[1:] == [
        ("uncached-model", {"local_files_only": True}),
        ("uncached-model", {}),
    ]


def test_rag_config_locks_winning_chunking_and_embedding_model():
    from src import config

    assert config.RAG_CHUNKING_STRATEGY == "fixed_words"
    assert config.RAG_WORD_CHUNK_SIZE == 300
    assert config.RAG_WORD_CHUNK_OVERLAP == 50
    assert config.EMBEDDING_MODEL_NAME == "all-MiniLM-L6-v2"
    assert config.RAG_MIN_SCORE == 0.40


def test_chunk_document_fixed_words_preserves_metadata_and_word_overlap(tmp_path: Path):
    words = " ".join(f"word{i}" for i in range(65))
    doc = tmp_path / "official_guide" / "etiquette.md"
    doc.parent.mkdir(parents=True)
    doc.write_text(
        "---\n"
        "document_id: rome_etiquette\n"
        "title: 'Wikivoyage Rome: Respect'\n"
        "city: Rome\n"
        "topic: etiquette\n"
        "source_type: official_guide\n"
        "source_url: https://en.wikivoyage.org/wiki/Rome#Respect\n"
        "---\n\n"
        f"# Respect\n\n{words}\n",
        encoding="utf-8",
    )

    chunks = ingestion.chunk_document_fixed_words(
        doc,
        sources_dir=tmp_path,
        word_size=30,
        word_overlap=10,
    )

    assert len(chunks) == 3
    assert chunks[0].chunk_id == "rome_etiquette::fixed_0000"
    assert chunks[1].chunk_id == "rome_etiquette::fixed_0001"
    assert chunks[0].metadata["city"] == "Rome"
    assert chunks[0].metadata["title"] == "Wikivoyage Rome: Respect"
    assert chunks[0].metadata["source_url"] == "https://en.wikivoyage.org/wiki/Rome#Respect"
    assert chunks[0].metadata["file_path"] == "official_guide/etiquette.md"
    assert chunks[0].text.split()[-10:] == chunks[1].text.split()[:10]


def test_ingest_documents_defaults_to_fixed_words_chunking(tmp_path: Path, monkeypatch):
    doc = tmp_path / "official_guide" / "transport.md"
    doc.parent.mkdir(parents=True)
    doc.write_text(SAMPLE_DOC, encoding="utf-8")

    fake_collection = _FakeCollection()
    monkeypatch.setattr(ingestion, "get_chroma_collection", lambda **_: fake_collection)
    monkeypatch.setattr(
        ingestion,
        "embed_texts",
        lambda texts, model_name=None: [[0.1, 0.2, 0.3] for _ in texts],
    )

    total = ingestion.ingest_documents(
        sources_dir=tmp_path,
        persist_dir=tmp_path / "chroma_db",
    )

    assert total == 1
    assert len(fake_collection.upserts) == 1
    assert fake_collection.upserts[0][0] == ["Rome_test_guide::fixed_0000"]
    assert fake_collection.upserts[0][2][0]["city"] == "Rome"


def test_ingest_documents_rejects_unknown_chunking_strategy(tmp_path: Path):
    doc = tmp_path / "official_guide" / "transport.md"
    doc.parent.mkdir(parents=True)
    doc.write_text(SAMPLE_DOC, encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown chunking strategy"):
        ingestion.ingest_documents(
            sources_dir=tmp_path,
            persist_dir=tmp_path / "chroma_db",
            chunking="unknown_strategy",
        )


def test_ingestion_cli_main_defaults_to_fixed_words_and_supports_chunking_flag(
    tmp_path: Path, monkeypatch
):
    captured = []

    def fake_ingest(**kwargs):
        captured.append(kwargs)
        return 12

    monkeypatch.setattr(ingestion, "ingest_documents", fake_ingest)

    ingestion.main(["--sources-dir", str(tmp_path), "--persist-dir", str(tmp_path / "db"), "--reset"])
    ingestion.main([
        "--sources-dir", str(tmp_path),
        "--persist-dir", str(tmp_path / "db"),
        "--chunking", "heading_aware",
    ])

    assert captured[0]["chunking"] == "fixed_words"
    assert captured[0]["reset"] is True
    assert captured[1]["chunking"] == "heading_aware"
    assert captured[1]["reset"] is False
