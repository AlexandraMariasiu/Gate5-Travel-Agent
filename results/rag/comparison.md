# RAG Experiments Comparison

## RAG-E3: Retrieval Mode Comparison (Golden RAG Cases)

| Experiment | Config | Chunks | Hit@3 | Prec@3 | MRR | Unfiltered Refusals | Avg Query (ms) |
|---|---|---:|---:|---:|---:|---|---:|
| RAG-E3 (Golden) | fixed_words_dense | 685 | 1.00 | 0.71 | 0.8571 | - | 28.0 |
| RAG-E3 (Golden) | fixed_words_hybrid | 685 | 1.00 | 0.67 | 0.8095 | - | 161.6 |
| RAG-E3 (Golden) | fixed_words_hybrid_rerank | 685 | 1.00 | 0.81 | 0.9286 | - | 2302.1 |

## RAG-E3: Multi-City Proper-Noun & Refusal Benchmark (Rome, Paris, London)

| Experiment | Config | Chunks | Hit@3 | Prec@3 | MRR | Unfiltered Refusals | Avg Query (ms) |
|---|---|---:|---:|---:|---:|---|---:|
| RAG-E3 (Proper Nouns) | fixed_words_dense | 685 | 0.80 | 0.57 | 0.6833 | 0/2 (top: 0.4965, 0.4834) | 23.7 |
| RAG-E3 (Proper Nouns) | fixed_words_hybrid | 685 | 0.80 | 0.60 | 0.7500 | N/A (RRF: 0.0323, 0.0320) | 142.1 |
| RAG-E3 (Proper Nouns) | fixed_words_hybrid_rerank | 685 | 0.80 | 0.60 | 0.6167 | 1/2 (top: 0.0214, 0.4234) | 765.9 |
