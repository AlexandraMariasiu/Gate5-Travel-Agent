# RAG Retrieval Flow (`src/rag/retrieval.py`)

This diagram traces a travel-guide query through `retrieve_travel_notes()` and `search_travel_notes()` across all three retrieval modes (`dense`, `hybrid`, and `hybrid_rerank`), showing the exact helper methods used at each step.

```mermaid
flowchart TD
    Start["User query + optional filters (city, topic, source_type, mode)"]
    --> Entry["retrieve_travel_notes() — sets default min_score (0.40 for dense/hybrid_rerank, 0.0 for hybrid)"]
    --> Search["search_travel_notes() — validates query, top_k, min_score, mode"]
    --> OpenCol["get_chroma_collection() — opens ChromaDB & checks count() > 0"]
    --> Where["_build_where_filter(city, topic, source_type) — builds ChromaDB metadata filter"]
    --> ModeCheck{"mode?"}

    %% Dense-only path
    ModeCheck -->|"dense (default)"| DenseOnly["_dense_search(collection, query, top_k, model_name, where)"]
    DenseOnly --> Embed1["embed_texts() -> collection.query() -> _format_chunk(score = 1 - cosine_distance)"]
    Embed1 --> Threshold

    %% Hybrid / Hybrid + Rerank path
    ModeCheck -->|"hybrid or hybrid_rerank"| Pool["Set pool_k = max(candidate_k=10, top_k)"]
    Pool --> DensePool["_dense_search(..., top_k=pool_k) — vector cosine candidates"]
    Pool --> Bm25Pool["_bm25_search(collection, query, pool_k, where)"]
    Bm25Pool --> Bm25Steps["collection.get(where) -> _tokenize() -> BM25Okapi.get_scores() -> _format_chunk()"]

    DensePool --> Fuse["_fuse_rrf(dense_hits, bm25_hits, k=60) — sums 1 / (60 + rank) per chunk_id"]
    Bm25Steps --> Fuse

    Fuse --> RerankCheck{"mode == hybrid_rerank?"}
    RerankCheck -->|"No (hybrid)"| Threshold
    RerankCheck -->|"Yes (hybrid_rerank)"| Rerank["_rerank(query, candidates[:pool_k], reranker_model)"]
    Rerank --> RerankSteps["get_reranker_model() [cached CrossEncoder] -> predict((query, text) pairs) -> _sigmoid(logit) -> sort desc"]
    RerankSteps --> Threshold

    %% Final filtering & status
    Threshold["Filter items with score >= min_score & slice [:top_k]"]
    --> StatusCheck{"Any results left?"}
    StatusCheck -->|"Yes"| Ok["Return status='ok' + top-k chunks with source metadata"]
    StatusCheck -->|"No"| Insufficient["Return status='insufficient_local_context', results=[]"]
```

## Method Cheat Sheet (`src/rag/retrieval.py`)

| Method | Role | Input → Output |
|---|---|---|
| `retrieve_travel_notes()` | Public wrapper with threshold + status | Query & filters → `{"status": "ok" \| "insufficient_local_context", "results": [...]}` |
| `search_travel_notes()` | Main orchestrator for all 3 modes | Query, `mode`, filters → top-`k` formatted chunk dicts |
| `_build_where_filter()` | Metadata pre-filter builder | `city`, `topic`, `source_type` → ChromaDB `where` dict or `None` |
| `_dense_search()` | Semantic vector search | Query → top-`k` chunks scored by `1 - cosine_distance` |
| `_tokenize()` | Simple keyword tokenizer | Text → lowercase alphanumeric tokens (`[a-z0-9]+`) |
| `_bm25_search()` | Sparse lexical keyword search | Filtered chunks + query tokens → top-`k` `BM25Okapi` matches (`score > 0`) |
| `_fuse_rrf()` | Reciprocal Rank Fusion | Dense list + BM25 list → merged list sorted by $\sum \frac{1}{60 + \text{rank}}$ |
| `get_reranker_model()` | Lazy cache-first model loader | Model name → cached `CrossEncoder` (`local_files_only=True` fallback) |
| `_sigmoid()` | Score calibration helper | Cross-encoder logit → `(0.0, 1.0)` probability |
| `_rerank()` | Joint `(query, chunk)` rescoring | Top-`pool_k` candidates → rescored & sorted list |
| `_format_chunk()` | Result normalizer | Raw Chroma/BM25 fields → standard 11-field chunk dict |
