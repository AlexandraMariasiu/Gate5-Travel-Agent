# RAG-E1 & RAG-E2 Retrieval Experiments

**Goal:** Benchmark chunking strategies (**RAG-E1**) and local embedding models (**RAG-E2**) on the 9 annotated RAG cases (`GD10`–`GD18`) in [golden_dataset.json](../../tests/golden_dataset.json) using isolated temporary ChromaDB collections (`chroma_db/travel_notes` untouched).

Reproducible script: [eval_rag.py](../../scripts/eval_rag.py) · Raw outputs: [summary.json](../../results/rag/summary.json), [comparison.md](../../results/rag/comparison.md)

---

## 1. Setup & Metrics

- **Corpus:** `data/rag_sources/` (22 Markdown files across `official_guide/`, `travel_blog/`, and `community_forum/`).
- **Cases (`GD10`–`GD18`):**
  - `GD10`–`GD17` (8 Rome travel-advice queries): evaluated with **Hit Rate@3** and **MRR** (Mean Reciprocal Rank) against the annotated expected source files in `tests/golden_dataset.json`.
  - `GD18` (*"What should I know about getting around Lisbon?"*): evaluated for unfiltered out-of-city refusal at `RAG_MIN_SCORE = 0.40`.

---

## 2. Results Summary

| Experiment | Config | Chunks | Hit Rate@3 | MRR | GD18 Unfiltered Refusal (Top Score) | Index (s) | Avg Query (ms) |
|---|---|---:|---:|---:|---|---:|---:|
| RAG-E1 | `fixed_300w_minilm` (300 words, 50 overlap) | 298 | **1.00** | **0.9375** | No (`0.4500`) | 26.83 | 20.7 |
| RAG-E1 | `heading_aware_minilm` (800 chars, 120 overlap) | 874 | 0.88 | 0.8750 | No (`0.4185`) | **24.64** | **20.0** |
| RAG-E2 | `fixed_300w_minilm` (`all-MiniLM-L6-v2`) | 298 | 1.00 | 0.9375 | No (`0.4500`) | **26.83** | **20.7** |
| RAG-E2 | `fixed_words_bge_base` (`BAAI/bge-base-en-v1.5`) | 298 | **1.00** | **1.0000** | No (`0.6449`) | 164.01 | 60.1 |

---

## 3. Analysis & Winning Configuration

### RAG-E1 (Chunking)
- **Winner:** `fixed_words` (`300` words, `50`-word overlap) outperformed `heading_aware` (`800` chars, `120` overlap) on both **Hit Rate@3** (`1.00` vs `0.88`) and **MRR** (`0.9375` vs `0.8750`).
- **Why:** Heading-aware splitting produced `874` small chunks (`~3×` more than `298`), which fragmented short etiquette sections and allowed multi-chunk Reddit threads (`rome_reddit_rome_1sld0o3.md`) to crowd out `rome_wikivoyage_respect.md` on `GD14`. Larger 300-word windows kept the full etiquette guidance together in one chunk.

### RAG-E2 (Embeddings)
- **Accuracy winner:** `BAAI/bge-base-en-v1.5` achieved **Hit Rate@3 = `1.00`** and **MRR = `1.0000`** (every Rome query `GD10`–`GD17` retrieved an expected source at **Rank #1**).
- **Speed / Threshold trade-off:**
  - `BAAI/bge-base-en-v1.5` is ~6× slower to index (`164.01s` vs `26.83s`) and ~3× slower per query (`60.1 ms` vs `20.7 ms`), though `60 ms` is still negligible in interactive chat.
  - Because `bge-base-en-v1.5` produces higher cosine similarity scores overall (`0.6449` on Lisbon `GD18` vs `0.4500` on MiniLM), keeping `RAG_MIN_SCORE = 0.40` does **not** filter out `GD18` without either passing a `city` metadata filter or recalibrating `RAG_MIN_SCORE` (or relying on `guide_qa.py`'s `INSUFFICIENT_LOCAL_CONTEXT` SLM refusal).

---

## 4. Concrete Retrieval Examples

1. **Good vs. Bad on `GD14` (*"What etiquette should I follow in Rome, for example on buses or when visiting churches?"*):**
   - **Bad (`heading_aware_minilm`, Hit@3 = `0.0`):** Top 3 results were `rome_reddit_rome_1sld0o3.md` (`0.7267`), `rome_blog_romewise_transport.md` (`0.6804`), and `rome_reddit_rome_1sld0o3.md` (`0.6798`) — missing `rome_wikivoyage_respect.md` (bus etiquette) and `rome_wikivoyage_see.md` (church dress code).
   - **Good (`fixed_words_bge_base`, RR = `1.0`):** Rank #1 was `official_guide/rome_wikivoyage_respect.md` (`0.8034`), with `official_guide/rome_wikivoyage_see.md` also in top-4 (`0.7274`).

2. **Good on `GD10` (*"What should I know about getting around Rome?"*):**
   - Both `fixed_300w_minilm` and `fixed_words_bge_base` returned `official_guide/rome_wikivoyage_get_around.md` and `travel_blog/rome_blog_romewise_transport.md` in the top results.

3. **Out-of-City Refusal Watch-Out on `GD18` (*"What should I know about getting around Lisbon?"*):**
   - Without a `city` filter, `fixed_300w_minilm` scored `0.4500` (`rome_reddit_italytravel_1peqb3d.md`) and `fixed_words_bge_base` scored `0.6449` (`rome_blog_romewise_transport.md`), both above `RAG_MIN_SCORE = 0.40`.
   - Passing `city="Lisbon"` in `search_travel_notes()` returns `0` chunks immediately (`insufficient_local_context`), and `guide_qa.py` instructs the SLM to emit `INSUFFICIENT_LOCAL_CONTEXT` when passages cover a different city.
