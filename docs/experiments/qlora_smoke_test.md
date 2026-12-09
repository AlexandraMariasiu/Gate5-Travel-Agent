# QLoRA Smoke Test

## 1. Objective

The objective of this experiment was to verify the complete
fine-tuning pipeline before training on the full SFT dataset.

Qwen 2.5 3B Instruct was selected based on the Week 9
model comparison.

## 2. Experimental Setup

| Component | Value |
|---|---|
| Platform | Kaggle Notebooks |
| GPU used | NVIDIA Tesla T4 |
| Available VRAM | 14.56 GiB |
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
| Gradient accumulation | 2 |
| Epochs | 2 |
| Optimizer | AdamW 8-bit |
| Seed | 42 |

## 3. Training Dataset

A temporary dataset containing 10 travel request extraction
examples was created for the smoke test.

Each example contains system, user and assistant messages.
The expected assistant response follows the TripRequest
JSON structure.

The model's native chat template was applied before training.

Dataset: [smoke_training_data.jsonl](../../data/training/smoke_training_data.jsonl)

## 4. Training Results

| Metric | Value |
|---|---|
| Training examples | 10 |
| Training steps | 10 |
| Trainable parameters | 29,933,568 |
| Total parameters | 3,115,872,256 |
| Trainable percentage | 0.96% |
| Initial step loss | 3.8454 |
| Final step loss | 1.4034 |
| Average training loss | 2.2821 |
| Training runtime | 15.30 seconds |

Training completed successfully, and the loss decreased
throughout most of the experiment.

Detailed results:

- [Training metrics](../../results/finetuning/training_metrics.json)
- [Training history](../../results/finetuning/training_history.json)

## 5. Model Export

The LoRA adapter was saved successfully.

The adapter was merged with the base model, converted to
GGUF and quantized using Q4_K_M.

| Property | Value |
|---|---|
| File | gate5-qwen2.5-3b-smoke-Q4_K_M.gguf |
| Quantization | Q4_K_M |
| File size | Approximately 1.8 GiB |

The model weights and LoRA adapter are stored outside
the Git repository due to their size.

## 6. LM Studio Integration

The exported model was imported into LM Studio and exposed
through its local OpenAI-compatible API.

Model identifier: `gate5-qwen2.5-3b-smoke`

The application supports model selection through the
`GATE5_SLM_MODEL` environment variable.

The original Qwen model remains the default.

The fine-tuned model was successfully tested using the
existing request extraction pipeline and returned a valid
TripRequest object.

![Fine-tuned model integration test](../images/finetuned_model_test.png)

## 7. Tool Selection Evaluation

A separate evaluation dataset containing 15 cases was
prepared for the Week 11 tool selection experiment.

The dataset covers:

- Place search
- Place details
- Itinerary validation
- Travel note retrieval
- Requests requiring no tool call

Each category contains three examples.

Five automated tests verify the dataset structure,
unique identifiers, required fields, supported tool
names and category balance.

Dataset: [tool_selection_eval_cases.json](../../tests/tool_selection_eval_cases.json)

## 8. Reproducibility

The complete training and export pipeline is available in
the following notebook:

[qlora_smoke_test.ipynb](../../notebooks/qlora_smoke_test.ipynb)

## 9. Limitations and Next Steps

This experiment verifies technical feasibility rather
than model quality.

The small training dataset and decreasing training loss
are not sufficient to demonstrate improved generalization.

Unsloth used PyTorch attention because xFormers could not
be loaded in the Kaggle environment. This did not prevent
training or model export.

The next steps are:

- Train on the full SFT dataset.
- Evaluate tool selection capabilities.
- Compare the original and fine-tuned models.
- Analyze performance on held-out evaluation cases.