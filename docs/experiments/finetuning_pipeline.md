# QLoRA Fine-Tuning Pipeline - V1

## 1. Objective

The objective of this experiment was to fine-tune a small
language model for the Gate5 travel planning application.

Qwen 2.5 3B Instruct was selected based on the Week 9
extraction evaluation and the successful Week 10 QLoRA
smoke test.

V1 focuses on two tasks:

- Structured travel request extraction.
- Grounded travel guide question answering.

Tool selection and itinerary edit extraction are planned
for the next fine-tuning iteration.

## 2. Experimental Setup

| Component | Value |
|---|---|
| Platform | Kaggle Notebooks |
| GPU used | NVIDIA Tesla T4 |
| Base model | Qwen/Qwen2.5-3B-Instruct |
| Framework | Unsloth |
| Training method | QLoRA |
| Model loading | 4-bit |
| Precision | FP16 |
| Maximum sequence length | 1024 |
| LoRA rank | 16 |
| LoRA alpha | 16 |
| LoRA dropout | 0 |
| Learning rate | 2e-4 |
| Batch size | 1 |
| Gradient accumulation | 4 |
| Effective batch size | 4 |
| Epochs | 3 |
| Warmup steps | 3 |
| Optimizer | AdamW 8-bit |
| Learning rate scheduler | Linear |
| Weight decay | 0.01 |
| Seed | 42 |

### Software Versions

| Package | Version |
|---|---|
| PyTorch | 2.11.0+cu130 |
| Unsloth | 2026.12.4 |
| Transformers | 5.17.0 |
| TRL | 1.15.0 |

The experiment used a fresh base model rather than continuing
training from the Week 10 smoke test adapter.

## 3. Training Dataset

The first SFT dataset contains 56 conversational examples.

| Task | Examples |
|---|---:|
| Travel request extraction | 32 |
| Grounded RAG question answering | 24 |
| Total | 56 |

Each example contains system, user and assistant messages.

The extraction examples follow the TripRequest schema.
The RAG examples cover grounded answers, source citations
and refusal when the supplied context is insufficient.

Dataset: [sft_part1.jsonl](../../data/sft/sft_part1.jsonl)

Dataset SHA-256:

`efb7b83f983e33f4e90b41c34cbc142c932950e4e73a8028450ac4a0b5a5b03c`

### Token Length Analysis

| Metric | Value |
|---|---:|
| Minimum example length | 179 tokens |
| Maximum example length | 477 tokens |
| Average example length | 254.55 tokens |
| Maximum sequence length | 1024 tokens |

No training examples exceeded the configured sequence length.

## 4. Training Method

The base model was loaded in 4-bit precision and LoRA
adapters were attached to the following modules:

- q_proj
- k_proj
- v_proj
- o_proj
- gate_proj
- up_proj
- down_proj

The native Qwen chat template was applied to the
conversational training examples.

### Assistant-Only Loss

Unlike the initial smoke test, V1 uses assistant-only loss.

The system and user tokens are masked with the label -100,
so the training objective focuses on the expected assistant
responses.

The masking was implemented using Unsloth:

```python
from unsloth.chat_templates import train_on_responses_only

trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)
```

The token labels and a training batch were inspected before
training to verify that the masking was applied correctly.

## 5. Training Results

| Metric | Value |
|---|---:|
| Training examples | 56 |
| Training steps | 42 |
| Trainable parameters | 29,933,568 |
| Total parameters | 3,115,872,256 |
| Trainable percentage | 0.96% |
| Average training loss | 0.2516 |
| Training runtime | 70.30 seconds |
| Training samples per second | 2.39 |
| Training steps per second | 0.597 |

Training completed successfully across three epochs.

The training loss is not directly comparable to the Week 10
smoke test because the dataset, training configuration and
loss masking strategy are different.

Detailed results:

- [Training configuration](../../results/finetuning/v1/training_config.json)
- [Training metrics](../../results/finetuning/v1/training_metrics.json)
- [Training history](../../results/finetuning/v1/training_history.json)

## 6. Model Export

The trained LoRA adapter and tokenizer were saved using:

```python
model.save_pretrained(LORA_DIR)
tokenizer.save_pretrained(LORA_DIR)
```

The adapter was merged with the base model and exported
to GGUF using Unsloth:

```python
model.save_pretrained_gguf(
    GGUF_DIR,
    tokenizer,
    quantization_method="q4_k_m",
)
```

| Property | Value |
|---|---|
| File | gate5-qwen2.5-3b-v1-Q4_K_M.gguf |
| Quantization | Q4_K_M |
| File size | Approximately 1.8 GiB |
| Model identifier | gate5-qwen2.5-3b-v1 |

The model weights and LoRA adapter are stored outside
the Git repository due to their size.

The GGUF model is available on Hugging Face:

[Gate5 Qwen 2.5 3B V1 GGUF](https://huggingface.co/alemariasiu/gate5-qwen2.5-3b-v1-GGUF)

The repository includes a model card and the upstream
Qwen Research license.

## 7. LM Studio Integration

To use the fine-tuned model locally:

1. Download the GGUF file from Hugging Face.
2. Import the file into LM Studio.
3. Load the model using the identifier `gate5-qwen2.5-3b-v1`.
4. Keep the native Qwen chat template.
5. Start the local OpenAI-compatible API server on port 1234.

The model can also be imported using the LM Studio CLI:

```bash
lms import gate5-qwen2.5-3b-v1-Q4_K_M.gguf
```

Verify the available model identifiers:

```bash
curl http://localhost:1234/v1/models
```

Select V1 for the Gate5 application:

```bash
export GATE5_SLM_MODEL=gate5-qwen2.5-3b-v1
```

The original Qwen model remains the application default.

Unset the environment variable to restore the default:

```bash
unset GATE5_SLM_MODEL
```

## 8. Prompt Alignment and Extraction Improvements

The SLM client was updated to support separate system
and user messages.

The extraction system prompt now matches the prompt used
in the SFT dataset, while the user message is passed
without additional instructions.

Date handling was also improved through deterministic
normalization:

- Explicit dates retain their specified year.
- Dates without a year resolve to the next valid occurrence.
- Supported relative dates use the current reference date.
- Unspecified or unsupported dates remain null.

This prevents the model from inventing dates when the
user has not provided a sufficiently specific date.

Empty or whitespace-only GATE5_SLM_MODEL environment
variables now fall back to the default model.

## 9. Extraction Evaluation

The original Qwen model, Llama model and fine-tuned V1
were evaluated on the same 15 extraction cases.

All three models received the same SFT-aligned system
prompt and original user messages.

Deterministic date correction and null-interest
normalization were disabled during this comparison
to measure the raw model behaviour.

| Metric | Qwen Base | Llama Base | Qwen V1 |
|---|---:|---:|---:|
| Cases | 15 | 15 | 15 |
| Schema validity | 80% | 33% | 100% |
| Exact match | 60% | 13% | 100% |
| Field accuracy | 74% | 26% | 100% |
| City accuracy | 80% | 33% | 100% |
| Days accuracy | 73% | 27% | 100% |
| Date accuracy | 80% | 20% | 100% |
| Interests accuracy | 60% | 20% | 100% |
| Pace accuracy | 73% | 27% | 100% |
| Budget accuracy | 80% | 27% | 100% |
| Average latency | 0.99s | 1.02s | 0.81s |

V1 improved exact match by 40 percentage points compared
to the original Qwen model.

The model also achieved full schema validity on this
development evaluation set.

Detailed results:

[Extraction comparison](../../results/finetuning/v1_evaluation/comparison.md)

### Training Overlap Analysis

The 32 extraction training prompts were compared against
the 15 evaluation prompts.

No exact duplicate prompts were identified.

The highest character-level similarity was approximately
56.9%.

However, the training dataset was designed to address
previously identified extraction failure patterns.
Therefore, this evaluation is considered a development
benchmark rather than an independent held-out test.

[Training overlap results](../../results/finetuning/v1_evaluation/training_overlap.txt)

## 10. RAG Generation Smoke Test

The original Qwen model and V1 were tested using the
RAG system prompt from the SFT dataset.

Three scenarios were evaluated using controlled synthetic
passages.

| Scenario | Qwen Base | Qwen V1 |
|---|---|---|
| Grounded answer with citation | Pass | Pass |
| Missing information refusal | Pass | Pass |
| Different city refusal | Pass | Pass |

Both models returned grounded answers with source
references and correctly produced the
INSUFFICIENT_LOCAL_CONTEXT marker when appropriate.

V1 produced a shorter grounded answer in this experiment.

This smoke test evaluates generation behaviour independently
of retrieval. It does not evaluate the complete RAG pipeline.

## 11. Itinerary Edit Extraction

An EditRequest extractor was implemented to convert natural
language itinerary modifications into structured requests.

The supported actions are:

- replace_activity
- add_activity
- remove_activity
- change_pace

The extractor receives a compact representation of the
existing itinerary, including activity names, time slots
and pinned activities.

The application enforces keep_pinned as true independently
of the model output. Actual protection of pinned activities
must also be enforced by the itinerary modification component.

Six edit requests were tested with Qwen Base and V1.

| Metric | Qwen Base | Qwen V1 |
|---|---:|---:|
| Accepted structured responses | 6/6 | 6/6 |
| Correct action | 6/6 | 6/6 |
| Correct target day | 6/6 | 6/6 |

Both models successfully resolved implicit references
to existing itinerary activities.

Remaining failure patterns include:

- Confusing specific place names with attraction categories.
- Omitting proximity constraints.
- Introducing unsupported indoor or time-slot preferences.
- Inventing a specific attraction when only a category
  was requested.

The accepted response rate measures structural validity,
not complete semantic correctness.

V1 was not trained on itinerary edit extraction examples.

## 12. Reproducibility

The complete training and export pipeline is available in:

[qlora_finetune_v1.ipynb](../../notebooks/qlora_finetune_v1.ipynb)

Run the extraction evaluation:

```bash
python -m scripts.compare_finetuned_models
```

Run the training overlap analysis:

```bash
python -m scripts.check_training_overlap
```

Run the RAG generation smoke test:

```bash
python -m scripts.smoke_test_rag
```

Run the itinerary edit extraction smoke test:

```bash
python -m scripts.smoke_test_edit
```

Run the automated tests:

```bash
python -m pytest -v
```

At the time of this experiment, all 450 automated tests passed.

## 13. Limitations and Next Steps

The training dataset is relatively small and the extraction
evaluation contains only 15 development cases.

The results demonstrate improved performance on the current
extraction benchmark but do not establish generalization
to unseen travel requests.

The RAG smoke test covers generation rather than retrieval
quality.

Tool selection and itinerary edit extraction remain
challenging because neither task was included in V1 training.

The next steps are:

- Extend the SFT dataset with edit extraction and tool
  selection examples.
- Train V2 using the combined SFT dataset.
- Evaluate the models on independent held-out cases.
- Compare extraction, grounded answering, edit extraction
  and tool selection performance.