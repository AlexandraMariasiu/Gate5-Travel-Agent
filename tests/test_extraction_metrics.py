import json
from datetime import date, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.evaluation.extraction_metrics import (
    FIELDS,
    average_latency,
    budgets_match,
    compare_field,
    compare_interests,
    field_accuracy,
    format_summary_table,
    json_validity_rate,
    main,
    make_case_result,
    median_latency,
    normalize_city,
    outcome_counts,
    parse_budget,
    parse_model_output,
    score_case,
    score_run,
)
from src.evaluation.results_format import (
    EVAL_CASES_PATH,
    ExtractionCaseResult,
    ExtractionEvalCase,
    ExtractionEvalSet,
    ExtractionRun,
    load_eval_set,
    load_run,
    save_run,
)
from src.schemas import GoldenDataset, Pace, TripRequest


GOLDEN_PATH = Path(__file__).with_name("golden_dataset.json")

COMPLETE_OUTPUT = json.dumps(
    {
        "city": "Rome",
        "days": 2,
        "start_date": "2026-12-10",
        "interests": ["history", "museums"],
        "pace": "relaxed",
        "budget": "300 EUR",
    }
)


@pytest.fixture
def eval_set():
    return ExtractionEvalSet.model_validate(
        {
            "version": "test",
            "cases": [
                {
                    "case_id": "EX01",
                    "description": "Complete request",
                    "user_message": "Plan 2 days in Rome from 2026-12-10, history and museums, relaxed, 300 EUR.",
                    "expected": json.loads(COMPLETE_OUTPUT),
                },
                {
                    "case_id": "EX02",
                    "description": "Only the number of days",
                    "user_message": "I have 3 days.",
                    "expected": {"days": 3},
                },
                {
                    "case_id": "EX03",
                    "description": "No information",
                    "user_message": "Plan a trip.",
                    "expected": {},
                },
            ],
        }
    )


def run_with(results, model="qwen2.5-3b-instruct"):
    return ExtractionRun(model=model, run_at=datetime(2026, 12, 1, 10, 0), results=results)


def test_eval_cases_file_is_valid():
    eval_set = load_eval_set()

    assert 10 <= len(eval_set.cases) <= 20


def test_eval_cases_state_every_expected_field_explicitly():
    data = json.loads(EVAL_CASES_PATH.read_text(encoding="utf-8"))

    for case in data["cases"]:
        assert set(case["expected"]) == set(FIELDS), f"{case['case_id']} must list all fields"


def test_eval_cases_cover_required_situations():
    eval_set = load_eval_set()
    expected = [case.expected for case in eval_set.cases]

    assert any(all(getattr(request, field) not in (None, []) for field in FIELDS) for request in expected)
    assert any(request.city is None for request in expected)
    assert any(request.days is None for request in expected)
    assert {request.pace for request in expected} == set(Pace)
    assert any(request.budget is not None for request in expected)
    assert any(request.start_date is not None for request in expected)


def test_eval_cases_from_golden_dataset_use_the_same_prompt():
    golden = GoldenDataset.model_validate_json(GOLDEN_PATH.read_bytes())
    golden_requests = {case.test_id: case.user_request for case in golden.cases}

    sourced = [case for case in load_eval_set().cases if case.source]
    assert sourced
    for case in sourced:
        kind, test_id = case.source.split(":")
        assert kind == "golden"
        assert case.user_message == golden_requests[test_id], case.case_id


def test_eval_case_rejects_misspelled_expected_field():
    with pytest.raises(ValidationError) as error:
        ExtractionEvalCase.model_validate(
            {
                "case_id": "EX01",
                "description": "Typo",
                "user_message": "Rome",
                "expected": {"citty": "Rome"},
            }
        )

    assert [detail["loc"] for detail in error.value.errors()] == [("expected", "citty")]


def test_eval_set_rejects_duplicate_case_ids(eval_set):
    data = eval_set.model_dump(mode="json")
    data["cases"][1]["case_id"] = "EX01"

    with pytest.raises(ValidationError, match="Duplicate case_id"):
        ExtractionEvalSet.model_validate(data)


def test_parse_model_output_accepts_valid_json():
    parsed, error = parse_model_output(COMPLETE_OUTPUT)

    assert error is None
    assert parsed.city == "Rome"
    assert parsed.start_date == date(2026, 12, 10)
    assert parsed.pace == Pace.RELAXED


def test_parse_model_output_removes_markdown_fence():
    parsed, error = parse_model_output('```json\n{"city": "Rome", "days": 2}\n```')

    assert error is None
    assert parsed.days == 2


@pytest.mark.parametrize(
    ("raw_output", "message"),
    [
        (None, "Empty response"),
        ("   ", "Empty response"),
        ("Sure! Here is your trip to Rome.", "Invalid JSON"),
        ('{"city": "Rome", "pace": "fast"}', "pace"),
        ('{"days": "two"}', "days"),
        ('{"start_date": "next friday"}', "start_date"),
    ],
)
def test_parse_model_output_reports_invalid_output(raw_output, message):
    parsed, error = parse_model_output(raw_output)

    assert parsed is None
    assert message in error


def test_make_case_result_for_valid_output():
    result = make_case_result("EX01", COMPLETE_OUTPUT, latency_seconds=1.5, user_message="Plan.")

    assert result.json_valid
    assert result.parsed.days == 2
    assert result.error is None
    assert result.raw_output == COMPLETE_OUTPUT
    assert result.latency_seconds == 1.5


def test_make_case_result_for_invalid_output():
    result = make_case_result("EX01", "not json", latency_seconds=0.8)

    assert not result.json_valid
    assert result.parsed is None
    assert result.error


def test_make_case_result_for_failed_request():
    result = make_case_result("EX01", None, error="Connection refused")

    assert not result.json_valid
    assert result.error == "Connection refused"


@pytest.mark.parametrize(
    "record",
    [
        {"case_id": "EX01", "json_valid": True},
        {"case_id": "EX01", "json_valid": True, "parsed": {"city": "Rome"}, "error": "boom"},
        {"case_id": "EX01", "json_valid": False, "parsed": {"city": "Rome"}, "error": "boom"},
        {"case_id": "EX01", "json_valid": False},
        {"case_id": "EX01", "json_valid": False, "error": "boom", "latency_seconds": -1},
        {"case_id": "EX01", "json_valid": False, "error": "boom", "latecy_seconds": 1},
    ],
)
def test_case_result_rejects_inconsistent_records(record):
    with pytest.raises(ValidationError):
        ExtractionCaseResult.model_validate(record)


def test_run_rejects_duplicate_case_ids():
    result = make_case_result("EX01", COMPLETE_OUTPUT)

    with pytest.raises(ValidationError, match="Duplicate case_id"):
        run_with([result, result])


def test_run_rejects_unknown_format_version():
    with pytest.raises(ValidationError):
        ExtractionRun.model_validate(
            {
                "format_version": "2.0",
                "model": "qwen2.5-3b-instruct",
                "run_at": "2026-12-01T10:00:00",
                "results": [make_case_result("EX01", COMPLETE_OUTPUT).model_dump(mode="json")],
            }
        )


def test_run_save_and_load_round_trip(tmp_path):
    run = run_with(
        [
            make_case_result("EX01", COMPLETE_OUTPUT, latency_seconds=1.2),
            make_case_result("EX02", "oops", latency_seconds=0.4),
        ]
    )
    run.settings = {"temperature": 0}
    path = tmp_path / "results" / "qwen.json"

    save_run(run, path)
    saved = json.loads(path.read_text(encoding="utf-8"))

    assert saved["format_version"] == "1.0"
    assert saved["results"][0]["parsed"]["start_date"] == "2026-12-10"
    assert saved["results"][1]["parsed"] is None
    assert load_run(path) == run


@pytest.mark.parametrize(
    ("city", "normalized"),
    [("Rome", "rome"), ("  ROME ", "rome"), ("Rome, Italy", "rome"), ("", None), (None, None)],
)
def test_normalize_city(city, normalized):
    assert normalize_city(city) == normalized


@pytest.mark.parametrize(
    ("expected", "predicted"),
    [
        (["museums"], ["Museum"]),
        (["history", "local food"], ["food", "History"]),
        (["history"], ["Roman history"]),
        (["churches", "galleries"], ["church", "gallery"]),
        ([], []),
    ],
)
def test_compare_interests_matches(expected, predicted):
    missing, extra, f1 = compare_interests(expected, predicted)

    assert missing == []
    assert extra == []
    assert f1 == 1.0


def test_compare_interests_reports_missing_and_extra():
    missing, extra, f1 = compare_interests(["history", "museums"], ["history", "shopping"])

    assert missing == ["museums"]
    assert extra == ["shopping"]
    assert f1 == pytest.approx(0.5)


def test_compare_interests_with_one_empty_side():
    assert compare_interests(["art"], []) == (["art"], [], 0.0)
    assert compare_interests([], ["art"]) == ([], ["art"], 0.0)


def test_parse_budget():
    info = parse_budget("Around €1,500 per person")

    assert info.amounts == ("1500",)
    assert info.currency == "eur"
    assert info.level is None


@pytest.mark.parametrize(
    ("expected", "predicted", "matches"),
    [
        ("300 EUR", "300 EUR", True),
        ("300 EUR", "€300", True),
        ("300 EUR", "300 euros", True),
        ("300 EUR", "300", True),
        ("300 EUR", "300 USD", False),
        ("300 EUR", "350 EUR", False),
        ("300 EUR", "low", False),
        ("€150 per person", "150 EUR", True),
        ("low", "cheap", True),
        ("low", "tight budget", True),
        ("low", "inexpensive", True),
        ("low", "high", False),
        ("low", "50 EUR", False),
        ("medium", "mid-range", True),
        ("student", "Student", True),
        ("student", "low", False),
    ],
)
def test_budgets_match(expected, predicted, matches):
    assert budgets_match(expected, predicted) is matches


@pytest.mark.parametrize(
    ("field", "expected", "predicted", "outcome"),
    [
        ("city", {"city": "Rome"}, {"city": "rome"}, "correct"),
        ("city", {"city": "Rome"}, {"city": "Paris"}, "wrong"),
        ("city", {"city": "Rome"}, {}, "missing"),
        ("city", {}, {"city": "Rome"}, "hallucinated"),
        ("city", {}, {"city": "  "}, "correct"),
        ("days", {"days": 2}, {"days": 2}, "correct"),
        ("days", {"days": 2}, {"days": 3}, "wrong"),
        ("days", {}, {"days": 1}, "hallucinated"),
        ("start_date", {"start_date": "2026-12-10"}, {"start_date": "2026-12-10"}, "correct"),
        ("start_date", {"start_date": "2026-12-10"}, {"start_date": "2025-12-10"}, "wrong"),
        ("start_date", {"start_date": "2026-12-10"}, {}, "missing"),
        ("interests", {"interests": ["art"]}, {"interests": ["arts"]}, "correct"),
        ("interests", {"interests": ["art"]}, {"interests": ["art", "food"]}, "wrong"),
        ("interests", {"interests": ["art"]}, {}, "missing"),
        ("interests", {}, {"interests": ["sightseeing"]}, "hallucinated"),
        ("pace", {}, {}, "correct"),
        ("pace", {"pace": "relaxed"}, {}, "wrong"),
        ("pace", {}, {"pace": "intensive"}, "wrong"),
        ("budget", {"budget": "300 EUR"}, {"budget": "€300"}, "correct"),
        ("budget", {"budget": "300 EUR"}, {}, "missing"),
        ("budget", {}, {"budget": "medium"}, "hallucinated"),
    ],
)
def test_compare_field(field, expected, predicted, outcome):
    assert compare_field(field, TripRequest(**expected), TripRequest(**predicted)) == outcome


def test_compare_field_rejects_unknown_field():
    with pytest.raises(ValueError):
        compare_field("hotel", TripRequest(), TripRequest())


def test_score_case_exact_match(eval_set):
    score = score_case(eval_set.cases[0], make_case_result("EX01", COMPLETE_OUTPUT, 1.0))

    assert score.json_valid
    assert score.exact_match
    assert set(score.fields.values()) == {"correct"}
    assert score.interests_f1 == 1.0


def test_score_case_invalid_json(eval_set):
    score = score_case(eval_set.cases[0], make_case_result("EX01", "nope", 2.0))

    assert not score.json_valid
    assert not score.exact_match
    assert set(score.fields.values()) == {"invalid_json"}
    assert score.interests_f1 is None
    assert score.error


def test_score_case_rejects_result_for_other_case(eval_set):
    with pytest.raises(ValueError):
        score_case(eval_set.cases[0], make_case_result("EX02", COMPLETE_OUTPUT))


@pytest.fixture
def mixed_run():
    return run_with(
        [
            make_case_result("EX01", COMPLETE_OUTPUT, latency_seconds=1.0),
            # days correct; city and interests invented; pace wrong
            make_case_result(
                "EX02",
                '{"city": "Rome", "days": 3, "interests": ["sightseeing"], "pace": "intensive"}',
                latency_seconds=2.0,
            ),
            make_case_result("EX03", "I need more details.", latency_seconds=6.0),
        ]
    )


def test_score_run_summary(eval_set, mixed_run):
    summary = score_run(mixed_run, eval_set)

    assert summary.model == "qwen2.5-3b-instruct"
    assert summary.total_cases == 3
    assert summary.json_valid_count == 2
    assert summary.json_valid_rate == pytest.approx(2 / 3)
    assert summary.exact_match_rate == pytest.approx(1 / 3)
    # EX01: 6 correct, EX02: days, start_date and budget correct, EX03: invalid
    assert summary.overall_field_accuracy == pytest.approx(9 / 18)
    assert summary.fields["days"].accuracy == pytest.approx(2 / 3)
    assert summary.fields["days"].accuracy_valid_only == 1.0
    assert summary.fields["city"].hallucinated == 1
    assert summary.fields["city"].invalid_json == 1
    assert summary.fields["pace"].wrong == 1
    assert summary.missing_field_count == 0
    assert summary.hallucinated_field_count == 2
    assert summary.mean_interests_f1 == pytest.approx(0.5)
    assert summary.avg_latency_seconds == pytest.approx(3.0)
    assert summary.median_latency_seconds == pytest.approx(2.0)
    assert summary.unscored_case_ids == []
    assert [case.case_id for case in summary.cases] == ["EX01", "EX02", "EX03"]


def test_score_run_counts_missing_fields(eval_set):
    summary = score_run(run_with([make_case_result("EX01", '{"city": "Rome"}')]), eval_set)

    assert summary.fields["city"].correct == 1
    assert summary.missing_field_count == 4  # days, start_date, interests, budget
    assert summary.fields["pace"].wrong == 1
    assert summary.avg_latency_seconds is None
    assert summary.unscored_case_ids == ["EX02", "EX03"]


def test_score_run_rejects_unknown_case_id(eval_set):
    with pytest.raises(ValueError, match="EX99"):
        score_run(run_with([make_case_result("EX99", COMPLETE_OUTPUT)]), eval_set)


def test_metric_helpers(eval_set, mixed_run):
    scores = [score_case(eval_set.cases[index], result) for index, result in enumerate(mixed_run.results)]

    assert json_validity_rate(mixed_run.results) == pytest.approx(2 / 3)
    assert field_accuracy(scores, "city") == pytest.approx(1 / 3)
    assert field_accuracy(scores, "city", valid_only=True) == pytest.approx(1 / 2)
    assert outcome_counts(scores, "hallucinated") == {
        "city": 1, "days": 0, "start_date": 0, "interests": 1, "pace": 0, "budget": 0,
    }
    assert average_latency(mixed_run.results) == pytest.approx(3.0)
    assert median_latency(mixed_run.results) == pytest.approx(2.0)


def test_metric_helpers_reject_empty_input():
    with pytest.raises(ValueError):
        json_validity_rate([])
    with pytest.raises(ValueError):
        field_accuracy([], "city")
    with pytest.raises(ValueError):
        field_accuracy([], "hotel")


def test_field_accuracy_valid_only_without_valid_cases(eval_set):
    score = score_case(eval_set.cases[0], make_case_result("EX01", "nope"))

    assert field_accuracy([score], "city", valid_only=True) is None


def test_average_latency_without_latencies():
    assert average_latency([make_case_result("EX01", COMPLETE_OUTPUT)]) is None


def test_format_summary_table(eval_set, mixed_run):
    llama_run = run_with(mixed_run.results, model="llama-3.2-3b-instruct")
    table = format_summary_table([score_run(mixed_run, eval_set), score_run(llama_run, eval_set)])
    lines = table.splitlines()

    assert "qwen2.5-3b-instruct" in lines[0]
    assert "llama-3.2-3b-instruct" in lines[0]
    assert any(line.startswith("| JSON valid") and "67%" in line for line in lines)
    assert len({len(line) for line in lines}) == 1


def test_main_scores_saved_runs(tmp_path, eval_set, mixed_run, capsys):
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(eval_set.model_dump_json(), encoding="utf-8")
    run_path = tmp_path / "qwen.json"
    save_run(run_with(mixed_run.results[:2]), run_path)
    output_path = tmp_path / "summary" / "summary.json"

    exit_code = main([str(run_path), "--cases", str(cases_path), "--output", str(output_path)])

    printed = capsys.readouterr().out
    assert exit_code == 0
    assert "qwen2.5-3b-instruct" in printed
    assert "no result for EX03" in printed
    summaries = json.loads(output_path.read_text(encoding="utf-8"))
    assert summaries[0]["model"] == "qwen2.5-3b-instruct"
    assert summaries[0]["json_valid_rate"] == 1.0
