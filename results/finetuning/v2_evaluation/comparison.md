# Gate5 V2 development comparison

## Extraction

| Metric              | qwen2.5-3b-instruct | gate5-qwen2.5-3b-v1 | gate5-qwen2.5-3b-v2 |
|---------------------|---------------------|---------------------|---------------------|
| Cases scored        | 15                  | 15                  | 15                  |
| JSON valid          | 80%                 | 100%                | 100%                |
| Exact match         | 60%                 | 100%                | 93%                 |
| Field accuracy      | 74%                 | 100%                | 99%                 |
|   city              | 80%                 | 100%                | 100%                |
|   days              | 73%                 | 100%                | 100%                |
|   start_date        | 80%                 | 100%                | 100%                |
|   interests         | 60%                 | 100%                | 100%                |
|   pace              | 73%                 | 100%                | 100%                |
|   budget            | 80%                 | 100%                | 93%                 |
| Missing fields      | 1                   | 0                   | 1                   |
| Hallucinated fields | 2                   | 0                   | 0                   |
| Interests F1        | 82%                 | 100%                | 100%                |
| Avg latency         | 1.06s               | 0.86s               | 0.83s               |
| Median latency      | 0.99s               | 0.82s               | 0.79s               |

## MCP tool selection

| Metric | qwen2.5-3b-instruct | gate5-qwen2.5-3b-v1 | gate5-qwen2.5-3b-v2 |
|---|---:|---:|---:|
| Cases | 15 | 15 | 15 |
| Valid output rate | 80% | 100% | 87% |
| Accuracy | 60% | 73% | 87% |
| Average latency (s) | 0.16 | 0.19 | 0.18 |
| Median latency (s) | 0.19 | 0.19 | 0.18 |
| search_places | 3/3 | 3/3 | 3/3 |
| get_place_details | 1/3 | 1/3 | 3/3 |
| validate_day | 3/3 | 3/3 | 3/3 |
| search_travel_notes | 1/3 | 3/3 | 3/3 |
| no_tool | 1/3 | 1/3 | 1/3 |

## Intent classification (dev + boundary cases)

- qwen2.5-3b-instruct: 25/29

- gate5-qwen2.5-3b-v1: 26/29

- gate5-qwen2.5-3b-v2: 29/29

Review edit and RAG transcripts manually in smoke_tests/.
