import json

import pytest

from scripts import eval_golden
from scripts.eval_golden import build_report, filter_split, format_markdown, output_path, parse_args, run_cases
from src.agent.models import AgentResponse, Intent, ResponseStatus
from src.evaluation.golden_checks import GoldenReport, save_report
from src.places.place_service import load_place_dataset
from src.schemas import GoldenDataset

HELD_OUT_IDS = {"GD02", "GD05", "GD07", "GD09", "GD13", "GD18", "GD19"}


@pytest.fixture(scope="module")
def golden():
    return GoldenDataset.model_validate_json(eval_golden.GOLDEN_PATH.read_bytes())


# Answers every message with the same text and remembers what it was asked
class FakeController:
    def __init__(self, response=None, crash_on=None):
        self.response = response or AgentResponse(
            intent=Intent.NEW_TRIP, status=ResponseStatus.NEEDS_INFO, message="Which city would you like to visit?"
        )
        self.crash_on = crash_on
        self.calls = []

    def handle(self, user_message, existing_trip=None, existing_request=None):
        self.calls.append((user_message, existing_trip))
        if self.crash_on and self.crash_on in user_message:
            raise RuntimeError("LM Studio timed out")
        return self.response


@pytest.fixture
def fake_main(monkeypatch, tmp_path):
    controller = FakeController()
    monkeypatch.setattr(eval_golden, "check_model_available", lambda model: None)
    monkeypatch.setattr(eval_golden.slm_client, "ask_model", lambda *args, **kwargs: "OK")
    monkeypatch.setattr(eval_golden, "retrieve_travel_notes", lambda *args, **kwargs: {})
    monkeypatch.setattr(eval_golden, "build_controller", lambda *args, **kwargs: controller)
    monkeypatch.setattr(eval_golden, "RESULTS_DIR", tmp_path)
    return controller, tmp_path


def test_dev_split_never_contains_held_out_cases(golden):
    dev = {case.test_id for case in filter_split(golden, "dev").cases}
    held_out = {case.test_id for case in filter_split(golden, "held_out").cases}

    assert len(dev) == 21
    assert held_out == HELD_OUT_IDS
    assert not dev & held_out
    assert len(filter_split(golden, "all").cases) == len(dev) + len(held_out) == len(golden.cases)


def test_unknown_split_is_rejected(golden):
    with pytest.raises(ValueError):
        filter_split(golden, "test")


def test_default_run_asks_only_dev_prompts(golden, fake_main):
    controller, output = fake_main
    eval_golden.main([])

    asked = {message for message, _ in controller.calls}
    held_out_prompts = {case.user_request for case in golden.cases if case.test_id in HELD_OUT_IDS}
    assert len(controller.calls) == 21
    assert not asked & held_out_prompts
    assert (output / "dev").is_dir() and not (output / "held_out").exists()


@pytest.mark.parametrize("split", ["held_out", "all"])
def test_held_out_needs_explicit_flag(split, fake_main):
    controller, _ = fake_main
    with pytest.raises(SystemExit):
        eval_golden.main(["--split", split])
    assert controller.calls == []
    assert parse_args(["--split", split, "--allow-held-out"]).split == split


def test_saved_reports_have_run_details_and_check_breakdown(golden, fake_main):
    _, output = fake_main
    eval_golden.main(["--model", "gate5-qwen2.5-3b-v1", "--no-explain"])

    path = output / "dev" / "gate5-qwen2.5-3b-v1_no-explain.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["model"] == "gate5-qwen2.5-3b-v1"
    assert data["split"] == "dev"
    assert data["place_dataset_version"] == golden.place_dataset_version
    assert data["explain"] is False and data["mcp"] is False
    assert data["summary"]["dev"]["cases"] == 21
    assert data["summary"]["held_out"]["cases"] == 0
    assert len(data["runs"]) == 21
    assert all(run["latency_seconds"] >= 0 for run in data["runs"])

    markdown = path.with_suffix(".md").read_text(encoding="utf-8")
    assert "gate5-qwen2.5-3b-v1 (dev)" in markdown
    assert "| information_reliability |" in markdown
    # GD08 asks for a follow-up question, which is exactly what the fake controller answers
    assert "| GD08 | missing_information | new_trip | needs_info |" in markdown
    assert "### GD01" in markdown and "### GD08" not in markdown


def test_existing_trip_is_passed_as_a_copy(golden):
    dataset = golden.model_copy(update={"cases": [case for case in golden.cases if case.test_id == "GD06"]})
    controller = FakeController()
    run_cases(controller, dataset)

    original = dataset.cases[0].context.existing_trip
    passed_trip = controller.calls[0][1]
    assert passed_trip == original and passed_trip is not original


def test_crash_is_scored_as_failed_case_and_run_continues(golden, tmp_path):
    dataset = filter_split(golden, "dev")
    runs = run_cases(FakeController(crash_on="two-day trip to Rome"), dataset)
    report = build_report(dataset, runs, load_place_dataset().places, model="m", split="dev")

    assert len(runs) == 21
    assert "LM Studio timed out" in runs[0].error
    assert runs[0].response.status == ResponseStatus.ERROR
    assert not report.cases[0].passed
    assert "LM Studio timed out" in format_markdown(report)

    save_report(report, tmp_path / "run.json")
    saved = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert set(GoldenReport.model_fields) <= set(saved)


def test_output_names_do_not_collide(tmp_path):
    names = {output_path(tmp_path, "m", mcp=mcp, explain=explain).name for mcp in (True, False) for explain in (True, False)}
    assert len(names) == 4


# LM Studio silently answers with the loaded model when the requested one is missing
def test_missing_model_stops_the_run(monkeypatch):
    class FakeClient:
        base_url = "http://localhost:1234/v1"
        models = type("Models", (), {"list": staticmethod(lambda: [type("M", (), {"id": "other-model"})()])})

        def with_options(self, **_):
            return self

    monkeypatch.setattr(eval_golden.slm_client, "client", FakeClient())
    with pytest.raises(SystemExit, match="no model named"):
        eval_golden.check_model_available("gate5-qwen2.5-3b-v1")


def test_every_slm_call_uses_the_selected_model(monkeypatch):
    models = []

    def fake_create(**kwargs):
        models.append(kwargs["model"])
        raise RuntimeError("stop")

    monkeypatch.setattr(eval_golden.slm_client.client.chat.completions, "create", fake_create)
    controller = eval_golden.build_controller("gate5-qwen2.5-3b-v1")
    for call in (
        lambda: controller.safety_fn("hi"),
        lambda: controller.classify_fn("hi"),
        lambda: controller.extract_fn("2 days in Rome"),
        lambda: controller.ask_model_fn("hi"),
        lambda: controller.edit_fn("Remove it", _one_stop_trip()),
        lambda: controller.explain_fn.keywords["ask_fn"]("hi"),
    ):
        with pytest.raises(RuntimeError, match="stop"):
            call()
    assert models == ["gate5-qwen2.5-3b-v1"] * 6


def _one_stop_trip():
    from src.schemas import Trip

    return Trip(city="Rome", days=[{"day_number": 1, "activities": []}])
