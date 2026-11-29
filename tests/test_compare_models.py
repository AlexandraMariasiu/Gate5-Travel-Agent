import json
from unittest.mock import patch

from openai import APIConnectionError

from scripts.compare_models import evaluate_model, main
from src.evaluation.results_format import load_eval_set

import httpx

VALID_RESPONSE = json.dumps({
    "city": "Rome",
    "days": 2,
    "start_date": None,
    "interests": ["history"],
    "pace": "balanced",
    "budget": None
})

MODEL = "qwen2.5-3b-instruct"


# Test evaluation with valid model responses
def test_evaluate_valid_responses():
    eval_set = load_eval_set()

    with patch(
        "scripts.compare_models.ask_model",
        return_value=VALID_RESPONSE
    ) as mock_model:
        run = evaluate_model(MODEL, eval_set)

    assert run.model == MODEL
    assert len(run.results) == len(eval_set.cases)
    assert mock_model.call_count == len(eval_set.cases)
    assert all(result.json_valid for result in run.results)
    assert all(
        result.latency_seconds >= 0
        for result in run.results
    )


# Test evaluation with invalid JSON responses
def test_evaluate_invalid_responses():
    eval_set = load_eval_set()

    with patch(
        "scripts.compare_models.ask_model",
        return_value="Invalid JSON"
    ):
        run = evaluate_model(MODEL, eval_set)

    assert len(run.results) == len(eval_set.cases)
    assert all(not result.json_valid for result in run.results)
    assert all(result.error for result in run.results)


# Test evaluation when LM Studio is unavailable
def test_evaluate_api_error():
    eval_set = load_eval_set()

    request = httpx.Request(
        "POST",
        "http://localhost:1234/v1/chat/completions"
    )

    with patch(
        "scripts.compare_models.ask_model",
        side_effect=APIConnectionError(request=request)
    ):
        run = evaluate_model(MODEL, eval_set)

    assert len(run.results) == len(eval_set.cases)
    assert all(not result.json_valid for result in run.results)
    assert all(result.error for result in run.results)


# Test comparison and result export
def test_comparison_exports_results(tmp_path):
    with (
        patch("scripts.compare_models.OUTPUT_DIR", tmp_path),
        patch("builtins.input", return_value=""),
        patch(
            "scripts.compare_models.ask_model",
            return_value=VALID_RESPONSE
        )
    ):
        main()

    assert (tmp_path / "qwen2.5-3b-instruct.json").exists()
    assert (tmp_path / "llama-3.2-3b-instruct.json").exists()
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "comparison.md").exists()

    summaries = json.loads(
        (tmp_path / "summary.json").read_text()
    )

    assert len(summaries) == 2
    assert all(summary["total_cases"] == 15 for summary in summaries)