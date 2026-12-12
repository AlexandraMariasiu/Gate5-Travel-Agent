# RAG-E1 & RAG-E2 Comparison

| Experiment | Config | Chunks | Hit Rate@3 | MRR | GD18 Unfiltered Refusal (Top Score) | Index (s) | Avg Query (ms) |
|---|---|---:|---:|---:|---|---:|---:|
| RAG-E1 | fixed_300w_minilm | 298 | 1.00 | 0.9375 | No (0.4500) | 26.83 | 20.7 |
| RAG-E1 | heading_aware_minilm | 874 | 0.88 | 0.8750 | No (0.4185) | 24.64 | 20.0 |
| RAG-E2 | fixed_300w_minilm | 298 | 1.00 | 0.9375 | No (0.4500) | 26.83 | 20.7 |
| RAG-E2 | fixed_words_bge_base | 298 | 1.00 | 1.0000 | No (0.6449) | 164.01 | 60.1 |
