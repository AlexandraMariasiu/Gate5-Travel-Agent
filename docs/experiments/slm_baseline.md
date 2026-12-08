# SLM Baseline Evaluation

## 1. Objective

Compare Qwen 2.5 3B Instruct and Llama 3.2 3B Instruct
based on request understanding, structured output generation,
and response time, and select a base model for fine-tuning.

## 2. Experimental Setup

Both models were evaluated locally on November 29, 2026,
using the same extraction prompt and configuration.

| Setting | Value |
|---|---|
| Hardware | Apple M3 Pro |
| Backend | LM Studio |
| Quantization | GGUF Q4_K_M |
| Context length | 8192 |
| Temperature | 0 |
| GPU offload | Full |
| CPU threads | 9 |
| Evaluation batch size | 2048 |
| Physical batch size | 512 |
| Flash attention | Enabled |
| API timeout | 60 seconds |
| Warm-up requests | 1 per model |
| Prompt version | week8-v1 |

## 3. Methodology

- Both models received the same 15 requests from
  `tests/extraction_eval_cases.json`.
- Only one model was loaded at a time.
- One warm-up request was performed before each evaluation
  and excluded from the results.
- Responses were validated against the `TripRequest` schema.
- Raw responses, parsed outputs, validation errors, and
  response times were recorded.
- Metrics were calculated using the existing evaluation framework.

A preliminary run without warm-up produced identical accuracy
metrics.

## 4. Results

| Metric | Qwen 2.5 3B | Llama 3.2 3B |
|---|---:|---:|
| Cases evaluated | 15 | 15 |
| Valid responses | 14 | 9 |
| JSON validity | 93% | 60% |
| Exact match | 73% | 47% |
| Overall field accuracy | 89% | 58% |
| City accuracy | 87% | 60% |
| Days accuracy | 93% | 60% |
| Start date accuracy | 93% | 53% |
| Interests accuracy | 87% | 60% |
| Pace accuracy | 87% | 53% |
| Budget accuracy | 87% | 60% |
| Missing fields | 1 | 0 |
| Hallucinated fields | 0 | 1 |
| Interests F1 | 99% | 100% |
| Average latency | 1.00s | 1.02s |
| Median latency | 0.96s | 1.05s |

## 5. Failure Analysis

### Qwen 2.5 3B Instruct

| Case | Issue |
|---|---|
| EX05 | Invalid pace value: `slow` instead of `relaxed` |
| EX08 | Budget extracted as `student` instead of `low` |
| EX12 | Included `chill vibes` as an interest and returned `balanced` instead of `relaxed` |
| EX14 | Failed to extract Rome from a guide question |

Qwen mainly struggled with informal language, pace normalization,
and qualitative budget extraction.

### Llama 3.2 3B Instruct

| Case | Issue |
|---|---|
| EX01, EX11 | Missing closing JSON brace |
| EX02, EX07, EX10 | String `"null"` instead of JSON `null` |
| EX05 | Returned `balanced` instead of `relaxed` |
| EX12 | Invalid pace value: `chill` |
| EX15 | Hallucinated start date: `2024-01-01` |

Llama mainly struggled with JSON syntax, schema compliance,
and handling missing information.

No API connection errors occurred during the experiment.

## 6. Model Selection

**Qwen 2.5 3B Instruct was selected as the base model
for fine-tuning.**

It achieved higher structured output validity (93% vs. 60%),
field accuracy (89% vs. 58%), and exact match (73% vs. 47%),
while maintaining a similar response time.

Future training examples should focus on pace normalization,
informal expressions, qualitative budgets, missing information,
and schema compliance, without duplicating evaluation cases.

## 7. Limitations

- The dataset contains only 15 evaluation cases.
- Tool selection, itinerary modifications, and RAG-grounded
  responses are not evaluated at this stage.
- JSON validity includes both syntax and schema validation.
- Invalid responses count as incorrect across all six fields.
- Interests F1, missing fields, and hallucinated fields are
  calculated only from valid responses.
- Budget normalization may overlook missing currency or
  qualifiers, as observed in EX13.
- Generation finish reasons were not recorded, so the cause
  of incomplete JSON responses remains unknown.
- Latency measures end-to-end local API response time.

## 8. Reproduction

Start the LM Studio server on port 1234 and run:

```bash
python -m scripts.compare_models
```

Load each model individually when prompted.

Results are saved in `results/extraction/`:

- `qwen2.5-3b-instruct.json`
- `llama-3.2-3b-instruct.json`
- `summary.json`
- `comparison.md`

Run the automated tests:

```bash
python -m pytest tests/test_compare_models.py -v
python -m pytest -q
```

All four comparison tests and all 210 project tests passed.

## 9. GPU Availability

GPU availability for future QLoRA fine-tuning was verified
on November 29, 2026.

Google Colab was initially tested, but GPU allocation
was unsuccessful. Kaggle Notebooks was selected as
an alternative.

| Component | Value |
|---|---|
| Platform | Kaggle Notebooks |
| GPU | NVIDIA Tesla T4 x2 |
| VRAM per GPU | 14.56 GiB |
| PyTorch version | 2.11.0+cu130 |
| CUDA version | 13.0 |
| CUDA available | True |
| GPU computation | Successful |

GPU access was confirmed using `nvidia-smi` and a
PyTorch tensor computation on `cuda:0`.

This configuration is expected to support QLoRA
fine-tuning of Qwen 2.5 3B Instruct.

Training library compatibility and actual training
will be tested in Week 10. Future GPU availability
is subject to platform resource limits.

The GPU verification notebook is available at
[`notebooks/gpu_check.ipynb`](../../notebooks/gpu_check.ipynb).

The notebook contains the verification code.
The execution results are shown below, as the exported
notebook does not retain cell outputs.

![Kaggle GPU verification](../images/kaggle_gpu_check.png)