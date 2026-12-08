import json
import statistics
import time

from datetime import datetime, timezone
from pathlib import Path

from src.agent.mcp_client import MCPToolClient
from src.models.slm_client import ask_model, BASE_MODELS
from src.models.tool_selector import (
    build_mcp_tool_selection_prompt,
    parse_tool_selection,
)


MODELS = BASE_MODELS + ["gate5-qwen2.5-3b-v1"]

DATASET_PATH = Path("tests/tool_selection_eval_cases.json")
OUTPUT_DIR = Path("results/tool_selection/mcp_schemas")


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def evaluate_model(model, cases, system_prompt):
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
                system_prompt=system_prompt,
            )

            predicted_tool = parse_tool_selection(raw_output)

        except Exception as exc:
            error = str(exc)

        latency = time.perf_counter() - start

        valid = error is None
        correct = valid and predicted_tool == case["expected_tool"]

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
            f"{case['case_id']} {status} | "
            f"expected={case['expected_tool']} | "
            f"predicted={predicted_tool} | "
            f"{latency:.2f}s"
        )

    return {
        "model": model,
        "run_at": datetime.now(timezone.utc).isoformat(),
        "prompt_version": "week11-mcp-schemas-v1",
        "temperature": 0,
        "warmup_requests": 1,
        "system_prompt": system_prompt,
        "results": results,
    }


def summarize(run):
    results = run["results"]

    tool_names = [
        "search_places",
        "get_place_details",
        "validate_day",
        "search_travel_notes",
        None,
    ]

    per_tool = {}

    for tool in tool_names:
        subset = [
            result for result in results
            if result["expected_tool"] == tool
        ]

        key = tool if tool is not None else "no_tool"

        per_tool[key] = {
            "correct": sum(result["correct"] for result in subset),
            "total": len(subset),
            "accuracy": (
                sum(result["correct"] for result in subset) / len(subset)
                if subset else 0
            ),
        }

    latencies = [
        result["latency_seconds"]
        for result in results
    ]

    return {
        "model": run["model"],
        "total_cases": len(results),
        "valid_output_rate": (
            sum(result["valid"] for result in results) / len(results)
        ),
        "accuracy": (
            sum(result["correct"] for result in results) / len(results)
        ),
        "average_latency_seconds": statistics.mean(latencies),
        "median_latency_seconds": statistics.median(latencies),
        "per_tool": per_tool,
    }


def format_table(summaries):
    lines = [
        "| Metric | " + " | ".join(
            item["model"] for item in summaries
        ) + " |",
        "|---|" + "---:|" * len(summaries),
    ]

    metrics = [
        ("Cases", "total_cases", "d"),
        ("Valid output rate", "valid_output_rate", ".0%"),
        ("Accuracy", "accuracy", ".0%"),
        ("Average latency (s)", "average_latency_seconds", ".2f"),
        ("Median latency (s)", "median_latency_seconds", ".2f"),
    ]

    for label, key, spec in metrics:
        values = [
            format(item[key], spec)
            for item in summaries
        ]

        lines.append(
            f"| {label} | " + " | ".join(values) + " |"
        )

    for tool in summaries[0]["per_tool"]:
        values = []

        for item in summaries:
            result = item["per_tool"][tool]

            values.append(
                f"{result['correct']}/{result['total']}"
            )

        lines.append(
            f"| {tool} | " + " | ".join(values) + " |"
        )

    return "\n".join(lines)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    cases = dataset["cases"]

    with MCPToolClient() as client:
        tools = client.list_tools()

    system_prompt = build_mcp_tool_selection_prompt(tools)

    save_json(OUTPUT_DIR / "mcp_tools.json", tools)

    summaries = []

    for model in MODELS:
        input(
            f"\nLoad only {model} in LM Studio "
            "and press Enter..."
        )

        ask_model(
            "Find museums in Florence.",
            model,
            system_prompt=system_prompt,
        )

        run = evaluate_model(
            model,
            cases,
            system_prompt,
        )

        save_json(
            OUTPUT_DIR / f"{model}.json",
            run,
        )

        summaries.append(summarize(run))

    save_json(
        OUTPUT_DIR / "summary.json",
        summaries,
    )

    table = format_table(summaries)

    (OUTPUT_DIR / "comparison.md").write_text(
        table + "\n",
        encoding="utf-8",
    )

    print("\n" + table)


if __name__ == "__main__":
    main()