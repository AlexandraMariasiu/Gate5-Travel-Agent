import json

import pytest

from scripts import eval_intent_classification as intent_eval
from src.agent.models import Intent

HELD_OUT_IDS = {"GD02", "GD05", "GD07", "GD09", "GD13", "GD18", "GD19"}


def test_default_cases_never_contain_held_out():
    ids = {case["id"] for case in intent_eval.load_eval_cases()}

    assert not ids & HELD_OUT_IDS
    assert sum(case_id.startswith("GD") for case_id in ids) == 21


def test_held_out_needs_explicit_flag():
    with pytest.raises(SystemExit):
        intent_eval.main(["--split", "all"])


def test_expected_intents_follow_category_and_trip():
    expected = {case["id"]: case["expected"] for case in intent_eval.load_eval_cases("all")}

    assert expected["GD08"] == Intent.NEW_TRIP
    assert expected["GD09"] == Intent.EDIT_TRIP
    assert expected["GD10"] == Intent.GUIDE_QUESTION
    assert expected["GD20"] == Intent.OUT_OF_SCOPE


def test_results_are_saved_with_every_prediction(monkeypatch, tmp_path):
    monkeypatch.setattr(intent_eval, "ask_model", lambda *args, **kwargs: '{"intent": "new_trip"}')
    intent_eval.main(["--model", "gate5-qwen2.5-3b-v1", "--output-dir", str(tmp_path)])

    data = json.loads((tmp_path / "intent_gate5-qwen2.5-3b-v1.json").read_text(encoding="utf-8"))
    assert data["split"] == "dev"
    assert data["total"] == len(data["results"]) == 29
    assert data["correct"] == sum(result["correct"] for result in data["results"])
    assert 0 < data["correct"] < data["total"]
