import json
import time
import statistics
from pathlib import Path
from datetime import datetime, timezone

from openai import APIError

from src.models.slm_client import ask_model, BASE_MODELS
from src.models.tool_selector import (
    TOOL_SELECTION_SYSTEM_PROMPT,
    parse_tool_selection,
)


MODELS = BASE_MODELS + ["gate5-qwen2.5-3b-v1"]

DATASET_PATH = Path("tests/tool_selection_eval_cases.json")
OUTPUT_DIR = Path("results/tool_selection")


def load_cases():
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    return data["cases"]


def evaluate_model(model, cases):
    results = []

    for case in cases:
        raw_output = None
        predicted_tool = None
        error = None

        start = time.perf_counter()

        try:
            raw_output = ask_model(
                case["user_message"],
                model,
                system_prompt=TOOL_SELECTION_SYSTEM_PROMPT,
            )
        except APIError as exc:
            error = str(exc)

        latency = time.perf_counter() - start

        if error is None:
            try:
                predicted_tool = parse_tool_selection(raw_output)
            except ValueError as exc:
                error = str(exc)

        valid = error is None

        correct = (
            valid
            and predicted_tool == case["expected_tool"]
        )

        result = {
            "case_id": case["case_id"],
            "user_message": case["user_message"],
            "expected_tool": case["expected_tool"],
            "predicted_tool": predicted_tool,
            "raw_output": raw_output,
            "valid": valid,
            "correct": correct,
            "latency_seconds": latency,
            "error": error,
        }

        results.append(result)

        status = "PASS" if correct else "FAIL"

        print(
            f"{case['case_id']}: {status} | "
            f"expected={case['expected_tool']} | "
            f"predicted={predicted_tool} | "
            f"{latency:.2f}s"
        )

    return {
        "model": model,
        "run_at": datetime.now(timezone.utc).isoformat(),
        "prompt_version": "week11-tool-selection-v1",
        "system_prompt": TOOL_SELECTION_SYSTEM_PROMPT,
        "dataset": str(DATASET_PATH),
        "temperature": 0,
        "warmup_requests": 1,
        "results": results,
    }


def summarize(run):
    results = run["results"]
    total = len(results)

    no_tool_cases = [
        result for result in results
        if result["expected_tool"] is None
    ]

    tool_cases = [
        result for result in results
        if result["expected_tool"] is not None
    ]

    latencies = [
        result["latency_seconds"]
        for result in results
    ]

    return {
        "model": run["model"],
        "total_cases": total,
        "valid_output_rate": sum(
            result["valid"] for result in results
        ) / total,
        "accuracy": sum(
            result["correct"] for result in results
        ) / total,
        "tool_required_accuracy": sum(
            result["correct"] for result in tool_cases
        ) / len(tool_cases),
        "no_tool_accuracy": sum(
            result["correct"] for result in no_tool_cases
        ) / len(no_tool_cases),
        "average_latency_seconds": statistics.mean(latencies),
        "median_latency_seconds": statistics.median(latencies),
    }


def format_table(summaries):
    metrics = [
        ("Cases", "total_cases", ""),
        ("Valid output", "valid_output_rate", ".0%"),
        ("Accuracy", "accuracy", ".0%"),
        ("Tool required accuracy", "tool_required_accuracy", ".0%"),
        ("No tool accuracy", "no_tool_accuracy", ".0%"),
        ("Average latency (s)", "average_latency_seconds", ".2f"),
        ("Median latency (s)", "median_latency_seconds", ".2f"),
    ]

    header = ["Metric"] + [
        summary["model"] for summary in summaries
    ]

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]

    for label, key, spec in metrics:
        values = [
            format(summary[key], spec)
            for summary in summaries
        ]

        lines.append(
            "| " + " | ".join([label] + values) + " |"
        )

    return "\n".join(lines)


def main():
    cases = load_cases()
    summaries = []

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for model in MODELS:
        input(
            f"\nLoad only {model} in LM Studio, "
            "then press Enter..."
        )

        print(f"Warming up {model}...")

        ask_model(
            "Find museums in Florence.",
            model,
            system_prompt=TOOL_SELECTION_SYSTEM_PROMPT,
        )

        print(f"\nEvaluating {model}")

        run = evaluate_model(model, cases)

        (OUTPUT_DIR / f"{model}.json").write_text(
            json.dumps(run, indent=2),
            encoding="utf-8",
        )

        summaries.append(summarize(run))

    table = format_table(summaries)

    print("\nTool selection comparison:\n")
    print(table)

    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summaries, indent=2),
        encoding="utf-8",
    )

    (OUTPUT_DIR / "comparison.md").write_text(
        table + "\n",
        encoding="utf-8",
    )

    print(f"\nResults saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()