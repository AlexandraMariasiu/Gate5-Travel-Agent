import datetime as dt
import json
import platform
import time
from pathlib import Path

from openai import APIError

from src.models.slm_client import ask_model, BASE_MODELS
from src.models.request_extractor import EXTRACTION_SYSTEM_PROMPT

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


MODELS = BASE_MODELS + ["gate5-qwen2.5-3b-v1"]

OUTPUT_DIR = Path("results/finetuning/v1_evaluation")


# Evaluate raw model responses without application-level corrections
def evaluate_model(model, eval_set):
    results = []
    run_at = dt.datetime.now(dt.timezone.utc)

    print(f"\nEvaluating {model}")

    for case in eval_set.cases:
        raw_output = None
        error = None

        start = time.perf_counter()

        try:
            raw_output = ask_model(
                case.user_message,
                model,
                system_prompt=EXTRACTION_SYSTEM_PROMPT,
            )
        except APIError as exc:
            error = str(exc)

        latency = time.perf_counter() - start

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
        prompt_version="week11-sft-aligned-v1",
        settings={
            "temperature": 0,
            "timeout_seconds": 60,
            "backend": "LM Studio",
            "quantization": "Q4_K_M",
            "warmup_requests": 1,
            "hardware": platform.platform(),
            "processor": platform.processor(),
            "system_prompt": EXTRACTION_SYSTEM_PROMPT,
            "deterministic_date_correction": False,
            "null_interests_normalization": False,
        },
        results=results,
    )


def main():
    eval_set = load_eval_set()
    summaries = []

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for model in MODELS:
        input(f"\nLoad only {model} in LM Studio, then press Enter...")

        print(f"Warming up {model}...")

        ask_model(
            "Plan a trip to London.",
            model,
            system_prompt=EXTRACTION_SYSTEM_PROMPT,
        )

        run = evaluate_model(model, eval_set)

        save_run(run, OUTPUT_DIR / f"{model}.json")

        summary = score_run(run, eval_set)
        summaries.append(summary)

    table = format_summary_table(summaries)

    print("\nModel comparison:\n")
    print(table)

    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(
            [summary.model_dump(mode="json") for summary in summaries],
            indent=2,
        ),
        encoding="utf-8",
    )

    (OUTPUT_DIR / "comparison.md").write_text(
        table + "\n",
        encoding="utf-8",
    )

    print(f"\nResults saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()