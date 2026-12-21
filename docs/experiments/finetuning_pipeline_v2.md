# Gate5 multi-task QLoRA: V2 training and evaluation

V2 classified all 29 development intents correctly and selected the right tool on all 12 requests that required one. It also missed one explicit budget and answered a Lisbon question using Rome evidence. **Use V2 as a candidate for routing and edit extraction, not as the sole authority on evidence or tool execution.**

[Training notebook](../../notebooks/qlora_finetune_v2.ipynb) · [Development comparison](../../results/finetuning/v2_evaluation/comparison.md) · [GGUF repository](https://huggingface.co/alemariasiu/gate5-qwen2.5-3b-v2-GGUF) (access may be required)

## 1. Objective

Can a single local model handle three additional tasks without losing the extraction and grounded answering capabilities tested in [V1](finetuning_pipeline.md)? We started from Qwen/Qwen2.5-3B-Instruct again, not from the V1 adapter. V1 used 56 examples for extraction and grounded QA. V2 used all three parts and added itinerary edits, MCP tool selection and intent classification. The data mix, sequence limit and number of updates changed together, so this comparison cannot isolate their individual effects.

## 2. Dataset and sequence length

| File | Rows | SHA256 |
|---|---:|---|
| `sft_part1.jsonl` | 56 | `efb7b83f983e33f4e90b41c34cbc142c932950e4e73a8028450ac4a0b5a5b03c` |
| `sft_part2.jsonl` | 70 | `7ebb872d6a9ac0903aba35b6020b50ff9a9a7e956db9dfab9ee2250f25772648` |
| `sft_part3.jsonl` | 45 | `160ddad9d715574724c6e6f328eb086f7277f3cd9538a6f62d888497b1164901` |

Verify the inputs from the repository root with `shasum -a 256 data/sft/sft_part*.jsonl`. The hashes identify the training inputs, not whether examples are semantically independent of development cases.

![Training examples per task](../../results/finetuning/v2/task_distribution.png)

The 171 examples include 44 trip requests, 38 edits, 38 tool choices, 26 grounded answers and 25 intents. Only two new grounded answers were added after V1. This is a reason to test abstention separately, not proof of why it changed.

![Sequence lengths against both training limits](../../results/finetuning/v2/token_length_distribution.png)

The native Qwen chat template produced sequences of 176 to 1,230 tokens (median 363). At V1's 1,024-token limit, 38 examples would exceed the available space. Truncating the end could remove the answer. All examples fit within 2,048 tokens.

## 3. Training setup

Kaggle exposed two Tesla T4 GPUs. Training used one GPU with 14.56 GiB, CUDA 13.0, Python 3.13.16 and PyTorch 2.11.0+cu130. The notebook pins Unsloth; the following are observed package versions, not a complete lockfile.

```text
unsloth==2026.12.4
unsloth_zoo==2026.12.10
transformers==5.17.0
trl==1.15.0
datasets==4.8.5
peft==0.21.2
accelerate==1.15.0
bitsandbytes==0.51.0
xformers==0.0.36
```

The base weights were loaded in 4-bit precision. LoRA trained 29,933,568 of 3,115,872,256 parameters (0.96%) across `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj` and `down_proj`.

| Setting | Value |
|---|---|
| Rank / alpha / dropout | 16 / 16 / 0 |
| Bias / rank stabilization | none / off |
| Epochs / updates | 3 / 129 |
| Microbatch / accumulation | 1 / 4 (nominal effective batch 4) |
| Optimizer / weight decay | 8-bit AdamW / 0.01 |
| Peak learning rate / warmup | 0.0002 / 3 steps |
| Precision / packing / seed | FP16 / off / 42 |

`train_on_responses_only` keeps the prompt available as context but excludes it from the loss. Of 90,179 tokens, 83,600 were masked and 6,579 contributed to supervision (7.30%). The small supervised fraction reflects short answers to sometimes long prompts. When reproducing the run, inspect decoded unmasked labels before training.

![Warmup followed by linear decay](../../results/finetuning/v2/learning_rate.png)

The learning rate rose to its peak during warmup, then decreased linearly across all three epochs without restarting at epoch boundaries.

## 4. Training results

![Per-step loss and ten-step moving average](../../results/finetuning/v2/training_loss.png)

| Epoch | Updates | Mean loss | Median loss |
|---|---:|---:|---:|
| 1 | 43 | 0.2081 | 0.1298 |
| 2 | 43 | 0.0820 | 0.0383 |
| 3 | 43 | 0.0511 | 0.0156 |

Mean loss fell from 0.3781 over the first ten updates to 0.0352 over the last ten. Individual spikes persisted, particularly around step 80. The run-wide mean was 0.1137, not the final step's 0.0156. No validation curve is available to establish generalization or rule out overfitting.

Training took 277.11 seconds at 1.851 samples/s. Peak allocated memory was 8.66 GiB, versus 9.11 GiB reserved. Export time is separate.

[Configuration](../../results/finetuning/v2/training_config.json) · [Metrics](../../results/finetuning/v2/training_metrics.json) · [History](../../results/finetuning/v2/training_history.json) · [Epoch statistics](../../results/finetuning/v2/epoch_summary.csv)

## 5. Export and local inference

Run the notebook in order with the three JSONL files attached under `/kaggle/input`. Check the hashes and token counts above, run training, then review the [inference checks](../../results/finetuning/v2/inference_checks.json). The notebook uses Unsloth's `save_pretrained_gguf` to merge the adapter and export Q4_K_M weights. Export took 319.30 seconds. The [export metadata](../../results/finetuning/v2/export_metadata.json) identifies the distributed file, not a guarantee of byte-identical retraining.

Download `gate5-qwen2.5-3b-v2-Q4_K_M.gguf` (1,929,902,688 bytes) from the model repository. Review its LICENSE and Notice before redistribution. Verify SHA256:

```text
c44b90a4e5aed8ca8ae500e42dfe1fe83b304512defbb661af6a461a6c5d1325
```

On macOS use `shasum -a 256 gate5-qwen2.5-3b-v2-Q4_K_M.gguf`; on Windows use `Get-FileHash .\gate5-qwen2.5-3b-v2-Q4_K_M.gguf -Algorithm SHA256`.

Import the file into LM Studio and keep the native Qwen template. Use Metal on Apple Silicon or a compatible CUDA runtime on NVIDIA Windows systems. Set GPU offload as high as memory permits and set `n_ctx=4096` for inference. This is distinct from the 2,048-token training limit. Start the server on port 1234 and check `http://localhost:1234/v1/models` for the exact identifier below. Windows instructions are setup guidance, not a measured Windows benchmark.

```bash
# macOS
export GATE5_SLM_MODEL=gate5-qwen2.5-3b-v2
```

```powershell
# Windows PowerShell
$env:GATE5_SLM_MODEL = "gate5-qwen2.5-3b-v2"
```

Set the variable before starting Python. The [SLM client](../../src/models/slm_client.py) registers V2 and disables automatic SDK retries (`max_retries=0`) with a 60-second timeout. Failures surface to the caller rather than triggering silent retries. This does not disable application-level recovery. The [request extractor](../../src/models/request_extractor.py) also filters literal null interests. Do not attribute application cleanup to learned behavior.

## 6. Reproducing the development comparison

From the repository root, activate the project environment and install the project requirements. Load the corresponding model before each command. Use the same context and offload settings throughout. Run in a clean working copy: the runner replaces per-model files and combines saved scores, so a partial rerun can mix old and new results.

```bash
python -m scripts.evaluate_v2 qwen2.5-3b-instruct
python -m scripts.evaluate_v2 gate5-qwen2.5-3b-v1
python -m scripts.evaluate_v2 gate5-qwen2.5-3b-v2
python -m pytest -q
```

The [runner](../../scripts/evaluate_v2.py) reuses `compare_finetuned_models` rather than the older single-message baseline. It warms up extraction and tool selection separately, snapshots MCP schemas and stops if they change. Intent classification uses `--split dev`: 21 golden development cases plus eight boundary cases. The seven held-out cases are excluded. The following results measure components, not complete itinerary success.



### Request extraction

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

### MCP tool selection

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


### Extraction errors

The evaluator scores six fields per request. Schema validity does not imply exact agreement. The saved runs disable deterministic date correction and null-interest normalization. V2 matched 89 of 90 fields but returned a null budget for EX11 despite “€150 per person”. V1 matched all 15 requests. The base model matched nine.

| Base case | Fields that failed scoring |
|---|---|
| EX03 | interests: hallucinated |
| EX04 | Invalid structured output; all six fields failed |
| EX08 | days: missing, interests: hallucinated |
| EX12 | interests: wrong, pace: wrong |
| EX14 | Invalid structured output; all six fields failed |
| EX15 | Invalid structured output; all six fields failed |

### Tool selection errors

The base model missed TS05, TS06, TS10, TS12, TS13 and TS15. V1 missed TS05, TS06, TS14 and TS15. V2 recovered all three `get_place_details` cases. However, TS13 (booking tickets) and TS14 (live strikes) produced bare `null` instead of `{"tool": null}`. Both are invalid under the required object schema, even though the parsed placeholder looks identical to the expected value. TS15 returned the correct object.

Keep strict validation and the deterministic fallback. This benchmark tests selection, not argument construction or tool execution.

### Intent classification

| Model | Correct | Accuracy | Missed cases |
|---|---:|---:|---|
| Base | 25/29 | 86.2% | GD03, GD04, GD24, GD25 |
| V1 | 26/29 | 89.7% | GD03, GD24, GD25 |
| V2 | 29/29 | 100% | None |

GD03 asks whether six museums fit into two hours. GD04, GD24 and GD25 concern visits at specific times. The development labels treat these as `new_trip`. Correct routing does not establish feasibility or opening hours; those require separate application checks.

## 7. Manual smoke tests

[Review all six transcripts](../../results/finetuning/v2_evaluation/smoke_tests/). Each model received six edit requests and three grounded QA prompts. These observations are qualitative, not a comprehensive semantic score.

**Edits.** For an indoor museum near the Pantheon on day 1, the base model invented a morning slot and treated the description as a place name. V1 supplied Museo Egizio without being asked. V2 preserved `near_place="Pantheon"`, `indoor=true` and `category="museums"` without inventing a venue or slot. In the two Galleria Borghese requests, V2 identified the target by name but left the day unspecified. The application still needs to resolve that target before editing.

**Grounding.** All three models abstained on the missing metro price. Base and V1 also abstained when given Rome notes for Lisbon. V2 extrapolated to Lisbon and cited the Rome source. On church attire, all models mentioned covering shoulders and knees, but V2 opened with an unsupported “Yes” while the others gave categorical refusals. A better answer would distinguish dress guidance from guaranteed entry. These prompts test generation with supplied passages, not retrieval quality.

## 8. Decision and limitations

V1 remains the strongest extraction reference on this small set. V2 is the stronger routing candidate, with better tool accuracy but lower output validity than V1. The observed 0.03-second extraction latency difference between V1 and V2 is too small to establish a reliable speed advantage from one run.

Keep city filtering and checks for missing evidence outside the model. Before changing the default, evaluate the complete agent under a frozen protocol, including abstention, structured no-tool responses and budget preservation. Development results guided iteration and should not be reported as independent held-out performance.
