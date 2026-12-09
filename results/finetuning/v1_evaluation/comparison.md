| Metric              | qwen2.5-3b-instruct | llama-3.2-3b-instruct | gate5-qwen2.5-3b-v1 |
|---------------------|---------------------|-----------------------|---------------------|
| Cases scored        | 15                  | 15                    | 15                  |
| JSON valid          | 80%                 | 33%                   | 100%                |
| Exact match         | 60%                 | 13%                   | 100%                |
| Field accuracy      | 74%                 | 26%                   | 100%                |
|   city              | 80%                 | 33%                   | 100%                |
|   days              | 73%                 | 27%                   | 100%                |
|   start_date        | 80%                 | 20%                   | 100%                |
|   interests         | 60%                 | 20%                   | 100%                |
|   pace              | 73%                 | 27%                   | 100%                |
|   budget            | 80%                 | 27%                   | 100%                |
| Missing fields      | 1                   | 2                     | 0                   |
| Hallucinated fields | 2                   | 3                     | 0                   |
| Interests F1        | 82%                 | 73%                   | 100%                |
| Avg latency         | 0.99s               | 1.02s                 | 0.81s               |
| Median latency      | 0.93s               | 1.04s                 | 0.76s               |
