import pytest
from unittest.mock import patch
from pydantic import ValidationError

from src.models.request_extractor import extract_trip_request


@patch("src.models.request_extractor.ask_model")
def test_ignore_literal_null_interests(mock_model):
    mock_model.return_value = '{"interests": ["null", "history", " NULL "]}'
    assert extract_trip_request("I like history").interests == ["history"]


# Test a complete travel request
@patch("src.models.request_extractor.ask_model")
def test_complete_request(mock_model):
    mock_model.return_value = """
    {
        "city": "Rome",
        "days": 2,
        "start_date": "2026-12-10",
        "interests": ["history", "museums"],
        "pace": "relaxed",
        "budget": "300 EUR"
    }
    """

    result = extract_trip_request(
        "Plan my trip to Rome starting December 10, 2026."
    )

    assert result.city == "Rome"
    assert result.days == 2
    assert str(result.start_date) == "2026-12-10"
    assert result.interests == ["history", "museums"]
    assert result.pace == "relaxed"
    assert result.budget == "300 EUR"


# Test missing information
@patch("src.models.request_extractor.ask_model")
def test_missing_information(mock_model):
    mock_model.return_value = '{"city": "Rome"}'

    result = extract_trip_request("I want to visit Rome.")

    assert result.city == "Rome"
    assert result.days is None
    assert result.start_date is None
    assert result.interests == []
    assert result.pace == "balanced"
    assert result.budget is None


# Test JSON wrapped in markdown
@patch("src.models.request_extractor.ask_model")
def test_markdown_response(mock_model):
    mock_model.return_value = """
    ```json
    {"city": "Rome", "days": 2}
    ```
    """

    result = extract_trip_request("Two days in Rome.")

    assert result.city == "Rome"
    assert result.days == 2


# Test invalid JSON
@patch("src.models.request_extractor.ask_model")
def test_invalid_json(mock_model):
    mock_model.return_value = "Invalid JSON"

    with pytest.raises(ValidationError):
        extract_trip_request("Plan a trip.")


# Test invalid field values
@patch("src.models.request_extractor.ask_model")
def test_invalid_pace(mock_model):
    mock_model.return_value = '{"city": "Rome", "pace": "fast"}'

    with pytest.raises(ValidationError):
        extract_trip_request("Plan a trip.")


# Test an empty model response
@patch("src.models.request_extractor.ask_model")
def test_empty_response(mock_model):
    mock_model.return_value = ""

    with pytest.raises(ValueError):
        extract_trip_request("Plan a trip.")


@patch("src.models.request_extractor.ask_model")
def test_extraction_prompt_format(mock_model):
    from datetime import date
    from src.models.request_extractor import EXTRACTION_SYSTEM_PROMPT
    from src.models.slm_client import DEFAULT_MODEL

    mock_model.return_value = '{"city": "Rome", "days": 2}'

    user_message = "Two days in Rome."

    extract_trip_request(
        user_message,
        reference_date=date(2026, 12, 8)
    )

    mock_model.assert_called_once_with(
        user_message,
        DEFAULT_MODEL,
        system_prompt=EXTRACTION_SYSTEM_PROMPT
    )


# Test that the extraction system prompt matches the training dataset
def test_extraction_prompt_matches_training_data():
    import json
    from pathlib import Path
    from src.models.request_extractor import EXTRACTION_SYSTEM_PROMPT

    dataset_path = (
        Path(__file__).resolve().parents[1]
        / "data" / "sft" / "sft_part1.jsonl"
    )

    examples = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    prompts = {
        example["messages"][0]["content"]
        for example in examples
        if example["task_type"] == "extraction"
    }

    assert prompts == {EXTRACTION_SYSTEM_PROMPT}

@pytest.mark.parametrize(
    "message, expected",
    [
        ("Visit Rome on December 15.", "2026-12-15"),
        ("Visit Rome on January 10.", "2027-01-10"),
        ("Visit Rome on December 15, 2027.", "2027-12-15"),
        ("Visit Rome tomorrow.", "2026-12-09"),
        ("Visit Rome today.", "2026-12-08"),
        ("Visit Rome the day after tomorrow.", "2026-12-10"),
        ("Visit Rome next month.", None),
        ("Two days in Rome visiting museums.", None),
        ("Visit Rome on December 1.", "2027-12-01"),
        ("Visit Rome on December 8.", "2026-12-08"),
        ("Visit Rome on 15 December.", "2026-12-15"),
        ("Visit Rome on 15th December 2027.", "2027-12-15"),
        ("Visit Rome on 2027-01-10.", "2027-01-10"),
        ("Visit Rome on February 30.", None),
        ("Visit Rome on February 29.", "2028-02-29"),
    ]
)
def test_resolve_start_date(message, expected):
    from datetime import date
    from src.models.request_extractor import resolve_start_date

    result = resolve_start_date(
        message,
        reference_date=date(2026, 12, 8)
    )

    actual = result.isoformat() if result else None

    assert actual == expected


@patch("src.models.request_extractor.ask_model")
def test_hallucinated_date_removed(mock_model):
    mock_model.return_value = """
    {
        "city": "Rome",
        "start_date": "2023-12-15"
    }
    """

    result = extract_trip_request("I want to visit Rome.")

    assert result.start_date is None


@patch("src.models.request_extractor.ask_model")
def test_incorrect_year_corrected(mock_model):
    from datetime import date

    mock_model.return_value = """
    {
        "city": "Rome",
        "start_date": "2023-12-15"
    }
    """

    result = extract_trip_request(
        "Visit Rome on December 15.",
        reference_date=date(2026, 12, 8)
    )

    assert result.start_date == date(2026, 12, 15)


@patch("src.models.request_extractor.ask_model")
def test_null_interests_normalized(mock_model):
    mock_model.return_value = """
    {
        "city": "Rome",
        "interests": null
    }
    """

    result = extract_trip_request("I want to visit Rome.")

    assert result.interests == []