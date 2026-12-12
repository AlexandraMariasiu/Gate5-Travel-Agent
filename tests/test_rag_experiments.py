from pathlib import Path

import pytest

from src.rag.experiments import (
    chunk_document_fixed_words,
    hit_at_k,
    mean_reciprocal_rank,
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
