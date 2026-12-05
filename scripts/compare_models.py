import datetime as dt
import json
import time
from pathlib import Path

import platform

from openai import APIError

from src.models.slm_client import ask_model, BASE_MODELS
from src.models.request_extractor import build_extraction_prompt

from src.evaluation.results_format import (
    ExtractionRun,
    load_eval_set,
    save_run,
)

from src.evaluation.extraction_metrics import (
    make_case_result,
    score_run,
    format_summary_table,
)


OUTPUT_DIR = Path("results/extraction")


# Run all evaluation cases using one model
def evaluate_model(model, eval_set):
    results = []
    run_at = dt.datetime.now(dt.timezone.utc)

    print(f"\nEvaluating {model}")

    for case in eval_set.cases:
        prompt = build_extraction_prompt(case.user_message)

        raw_output = None
        error = None

        # Measure model response time
        start = time.perf_counter()

        try:
            raw_output = ask_model(prompt, model)
        except APIError as exc:
            error = str(exc)

        latency = time.perf_counter() - start

        # Convert the raw response into the shared evaluation format
        result = make_case_result(
            case_id=case.case_id,
            user_message=case.user_message,
            raw_output=raw_output,
            latency_seconds=latency,
            error=error,
        )

        results.append(result)

        status = "VALID" if result.json_valid else "INVALID"

        print(f"{case.case_id}: {status} ({latency:.2f}s)")

    return ExtractionRun(
        model=model,
        run_at=run_at,
        cases_file="tests/extraction_eval_cases.json",
        prompt_version="week8-v1",
        settings={
            "temperature": 0,
            "timeout_seconds": 60,
            "backend": "LM Studio",
            "quantization": "Q4_K_M",
            "context_length": 8192,
            "gpu_offload": "full",
            "cpu_threads": 9,
            "evaluation_batch_size": 2048,
            "physical_batch_size": 512,
            "flash_attention": True,
            "warmup_requests": 1,
            "hardware": platform.platform(),
            "processor": platform.processor(),
        },
        results=results,
    )


# Compare all configured models
def main():
    eval_set = load_eval_set()
    summaries = []

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for model in BASE_MODELS:
        input(f"\nLoad only {model} in LM Studio, then press Enter...")

        # Warm up the model before measuring latency
        print(f"Warming up {model}...")
        ask_model(
            build_extraction_prompt("Plan a trip to London."),
            model
        )

        run = evaluate_model(model, eval_set)

        # Save raw responses and parsed results
        save_run(run, OUTPUT_DIR / f"{model}.json")

        # Calculate evaluation metrics
        summary = score_run(run, eval_set)
        summaries.append(summary)

    # Display the comparison table
    table = format_summary_table(summaries)

    print("\nModel comparison:\n")
    print(table)

    # Save detailed metrics
    summary_path = OUTPUT_DIR / "summary.json"

    summary_path.write_text(
        json.dumps(
            [summary.model_dump(mode="json") for summary in summaries],
            indent=2,
        ),
        encoding="utf-8",
    )

    # Save the comparison table
    (OUTPUT_DIR / "comparison.md").write_text(
        table + "\n",
        encoding="utf-8",
    )

    print(f"\nResults saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()