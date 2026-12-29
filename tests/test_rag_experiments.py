from pathlib import Path

import pytest

from src.rag import retrieval
from src.rag.experiments import (
    chunk_document_fixed_words,
    hit_at_k,
    mean_reciprocal_rank,
    precision_at_k,
    reciprocal_rank,
)


def test_chunk_document_fixed_words_splits_with_overlap_and_strips_headings(tmp_path: Path):
    md = tmp_path / "sample.md"
    words = [f"w{i}" for i in range(65)]
    md.write_text(
        "---\ntitle: Sample\ncity: Rome\n---\n\n# Heading One\n\n" + " ".join(words),
        encoding="utf-8",
    )

    chunks = chunk_document_fixed_words(md, sources_dir=tmp_path, word_size=30, word_overlap=10)
    assert len(chunks) == 3
    assert not chunks[0].text.startswith("#")
    assert chunks[0].text.split()[:3] == ["Heading", "One", "w0"]
    assert len(chunks[0].text.split()) == 30
    # Overlap of 10 words between chunk 0 and chunk 1
    assert chunks[0].text.split()[-10:] == chunks[1].text.split()[:10]


def test_chunk_document_fixed_words_validates_params(tmp_path: Path):
    md = tmp_path / "doc.md"
    md.write_text("hello world", encoding="utf-8")
    with pytest.raises(ValueError):
        chunk_document_fixed_words(md, sources_dir=tmp_path, word_size=0)
    with pytest.raises(ValueError):
        chunk_document_fixed_words(md, sources_dir=tmp_path, word_size=10, word_overlap=10)


def test_hit_at_k_and_mrr_metrics():
    expected = ["a.md", "b.md"]
    assert hit_at_k(["x.md", "b.md", "y.md"], expected, k=3) == 1.0
    assert hit_at_k(["x.md", "y.md", "z.md", "a.md"], expected, k=3) == 0.0
    assert reciprocal_rank(["x.md", "b.md", "a.md"], expected) == 0.5
    assert reciprocal_rank(["x.md", "y.md"], expected) == 0.0

    mrr = mean_reciprocal_rank([
        (["a.md", "x.md"], expected),
        (["x.md", "b.md"], expected),
        (["x.md", "y.md"], expected),
    ])
    assert mrr == pytest.approx((1.0 + 0.5 + 0.0) / 3)
    assert precision_at_k(["a.md", "x.md", "b.md"], expected, k=3) == pytest.approx(2 / 3)
    assert precision_at_k(["x.md", "y.md", "z.md"], expected, k=3) == 0.0


class _FakeHybridCollection:
    def __init__(self, docs: list[tuple[str, str, dict]]):
        self._docs = docs

    def count(self) -> int:
        return len(self._docs)

    def query(self, query_embeddings, n_results, include, where=None):
        # Return documents in stored order with decreasing cosine similarity
        subset = self._docs[:n_results]
        return {
            "ids": [[d[0] for d in subset]],
            "documents": [[d[1] for d in subset]],
            "metadatas": [[d[2] for d in subset]],
            "distances": [[0.2 + 0.1 * i for i in range(len(subset))]],
        }

    def get(self, include, where=None):
        return {
            "ids": [d[0] for d in self._docs],
            "documents": [d[1] for d in self._docs],
            "metadatas": [d[2] for d in self._docs],
        }


class _FakeReranker:
    def predict(self, pairs):
        # Give a high positive logit to Navigo pass text, negative logit to unrelated text
        return [4.0 if "navigo" in text.lower() else -4.0 for _, text in pairs]


def test_fuse_rrf_boosts_chunk_ranked_high_in_both_lists():
    dense = [
        {"chunk_id": "c1", "text": "a", "score": 0.8},
        {"chunk_id": "c2", "text": "b", "score": 0.7},
    ]
    bm25 = [
        {"chunk_id": "c2", "text": "b", "score": 5.0},
        {"chunk_id": "c3", "text": "c", "score": 2.0},
    ]
    fused = retrieval._fuse_rrf(dense, bm25, k=60)
    assert [item["chunk_id"] for item in fused] == ["c2", "c1", "c3"]
    assert fused[0]["score"] == pytest.approx(round(1 / 62 + 1 / 61, 4))


def test_hybrid_and_hybrid_rerank_modes_offline(monkeypatch):
    docs = [
        ("c_generic", "General walking tour advice in Europe.", {"file_path": "generic.md"}),
        ("c_navigo", "Buy a Navigo pass for the RATP metro in Paris.", {"file_path": "paris.md"}),
        ("c_rome", "Walk around the Colosseum and Roman Forum.", {"file_path": "rome.md"}),
    ]
    fake_col = _FakeHybridCollection(docs)
    monkeypatch.setattr(retrieval, "get_chroma_collection", lambda **_: fake_col)
    monkeypatch.setattr(retrieval, "embed_texts", lambda texts, model_name=None: [[0.1] * 4 for _ in texts])
    monkeypatch.setattr(retrieval, "get_reranker_model", lambda model_name=None: _FakeReranker())

    # Dense alone puts c_generic first (per fake distance order)
    dense_res = retrieval.search_travel_notes("Navigo RATP pass", top_k=2, mode="dense")
    assert dense_res[0]["chunk_id"] == "c_generic"

    # Hybrid BM25 + RRF lifts c_navigo because BM25 ranks it #1
    hybrid_res = retrieval.search_travel_notes("Navigo RATP pass", top_k=2, mode="hybrid")
    assert hybrid_res[0]["chunk_id"] == "c_navigo"

    # Hybrid + CrossEncoder maps logits through sigmoid into (0, 1) and filters irrelevant chunk
    rerank_payload = retrieval.retrieve_travel_notes("Navigo RATP pass", top_k=2, mode="hybrid_rerank")
    assert rerank_payload["status"] == "ok"
    assert [r["chunk_id"] for r in rerank_payload["results"]] == ["c_navigo"]
    assert rerank_payload["results"][0]["score"] > 0.95


def test_search_travel_notes_rejects_unknown_mode():
    with pytest.raises(ValueError, match="mode"):
        retrieval.search_travel_notes("Rome metro", mode="unknown")
