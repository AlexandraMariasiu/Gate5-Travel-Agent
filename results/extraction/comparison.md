| Metric              | qwen2.5-3b-instruct | llama-3.2-3b-instruct |
|---------------------|---------------------|-----------------------|
| Cases scored        | 15                  | 15                    |
| JSON valid          | 93%                 | 60%                   |
| Exact match         | 73%                 | 47%                   |
| Field accuracy      | 89%                 | 58%                   |
|   city              | 87%                 | 60%                   |
|   days              | 93%                 | 60%                   |
|   start_date        | 93%                 | 53%                   |
|   interests         | 87%                 | 60%                   |
|   pace              | 87%                 | 53%                   |
|   budget            | 87%                 | 60%                   |
| Missing fields      | 1                   | 0                     |
| Hallucinated fields | 0                   | 1                     |
| Interests F1        | 99%                 | 100%                  |
| Avg latency         | 1.00s               | 1.02s                 |
| Median latency      | 0.96s               | 1.05s                 |
