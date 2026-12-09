import json

import pytest
from unittest.mock import patch
from pydantic import ValidationError

from src.schemas import Trip, EditAction, TimeSlot, Pace

from src.models.edit_extractor import (
    extract_edit_request,
    summarize_trip,
    build_edit_user_prompt,
    EDIT_SYSTEM_PROMPT,
)

from src.models.slm_client import DEFAULT_MODEL


@pytest.fixture
def existing_trip():
    return Trip(
        city="Rome",
        days=[
            {
                "day_number": 1,
                "activities": [
                    {
                        "provider": "openstreetmap",
                        "provider_id": "1",
                        "name": "Pantheon",
                        "start": "09:00",
                        "end": "10:00",
                        "pinned": True,
                    }
                ],
            },
            {
                "day_number": 2,
                "activities": [
                    {
                        "provider": "openstreetmap",
                        "provider_id": "2",
                        "name": "Galleria Borghese",
                        "start": "14:00",
                        "end": "16:00",
                    }
                ],
            },
        ],
    )


@pytest.mark.parametrize(
    "message, output",
    [
        (
            "Replace the afternoon activity on day 2 with an indoor museum.",
            {
                "action": "replace_activity",
                "target_day": 2,
                "target_slot": "afternoon",
                "category": "museums",
                "indoor": True,
            },
        ),
        (
            "Make day 2 more relaxed.",
            {
                "action": "change_pace",
                "target_day": 2,
                "new_pace": "relaxed",
            },
        ),
        (
            "Add an indoor museum near the Pantheon on day 1.",
            {
                "action": "add_activity",
                "target_day": 1,
                "category": "museums",
                "indoor": True,
                "near_place": "Pantheon",
            },
        ),
        (
            "Remove Galleria Borghese from day 2.",
            {
                "action": "remove_activity",
                "target_day": 2,
                "target_place": "Galleria Borghese",
            },
        ),
        (
            "Replace Galleria Borghese with another museum.",
            {
                "action": "replace_activity",
                "target_day": 2,
                "target_place": "Galleria Borghese",
                "category": "museums",
            },
        ),
    ],
)
def test_edit_extraction(message, output, existing_trip):
    with patch("src.models.edit_extractor.ask_model") as mock:
        mock.return_value = json.dumps(output)

        result = extract_edit_request(
            message,
            existing_trip,
        )

        for field, expected in output.items():
            assert getattr(result, field) == expected

        assert result.keep_pinned is True


def test_trip_summary(existing_trip):
    summary = summarize_trip(existing_trip)

    assert "City: Rome" in summary
    assert "Day 1:" in summary
    assert "Day 2:" in summary
    assert "Pantheon [PINNED]" in summary
    assert "Galleria Borghese" in summary
    assert "14:00-16:00" in summary


def test_no_existing_trip():
    assert summarize_trip(None) == (
        "No existing itinerary provided."
    )


@patch("src.models.edit_extractor.ask_model")
def test_prompt_format(mock, existing_trip):
    message = "Make day 2 more relaxed."

    mock.return_value = json.dumps({
        "action": "change_pace",
        "target_day": 2,
        "new_pace": "relaxed",
    })

    extract_edit_request(message, existing_trip)

    mock.assert_called_once_with(
        build_edit_user_prompt(message, existing_trip),
        DEFAULT_MODEL,
        system_prompt=EDIT_SYSTEM_PROMPT,
    )


@patch("src.models.edit_extractor.ask_model")
def test_markdown_response(mock):
    mock.return_value = (
        '```json\n'
        '{"action": "remove_activity", "target_day": 1}'
        '\n```'
    )

    result = extract_edit_request("Remove a stop.")

    assert result.action == EditAction.REMOVE_ACTIVITY


@pytest.mark.parametrize("response", [
    "Invalid JSON",
    "{}",
    '{"action": "delete_trip"}',
    '{"action": "change_pace", "new_pace": "fast"}',
    '{"action": "replace_activity", "target_slot": "night"}',
    '{"action": "remove_activity", "unknown": true}',
])
def test_invalid_response(response):
    with patch("src.models.edit_extractor.ask_model") as mock:
        mock.return_value = response

        with pytest.raises(ValidationError):
            extract_edit_request("Modify my trip.")


@pytest.mark.parametrize("response", ["", None, "   "])
def test_empty_response(response):
    with patch("src.models.edit_extractor.ask_model") as mock:
        mock.return_value = response

        with pytest.raises(ValueError):
            extract_edit_request("Modify my trip.")


@pytest.mark.parametrize("day", [0, -1, 4])
def test_invalid_target_day(day):
    with patch("src.models.edit_extractor.ask_model") as mock:
        mock.return_value = json.dumps({
            "action": "remove_activity",
            "target_day": day,
        })

        with pytest.raises(ValueError):
            extract_edit_request("Remove a stop.")


@patch("src.models.edit_extractor.ask_model")
def test_nonexistent_day(mock, existing_trip):
    mock.return_value = json.dumps({
        "action": "remove_activity",
        "target_day": 3,
    })

    with pytest.raises(ValueError):
        extract_edit_request(
            "Remove a stop from day 3.",
            existing_trip,
        )


@patch("src.models.edit_extractor.ask_model")
def test_pinned_protection(mock):
    mock.return_value = json.dumps({
        "action": "remove_activity",
        "target_day": 1,
        "keep_pinned": False,
    })

    result = extract_edit_request("Remove pinned stops.")

    assert result.keep_pinned is True


@patch("src.models.edit_extractor.ask_model")
def test_existing_trip_unchanged(mock, existing_trip):
    before = existing_trip.model_dump_json()

    mock.return_value = json.dumps({
        "action": "change_pace",
        "target_day": 2,
        "new_pace": "relaxed",
    })

    extract_edit_request(
        "Make day 2 more relaxed.",
        existing_trip,
    )

    assert existing_trip.model_dump_json() == before


# The SLM often writes "keep_pinned": null when no stop is pinned
@pytest.mark.parametrize("value", [None, False, True])
def test_keep_pinned_from_model_is_ignored(value):
    with patch("src.models.edit_extractor.ask_model") as mock:
        mock.return_value = json.dumps({
            "action": "replace_activity",
            "target_day": 2,
            "target_place": "Cloisters of Bramante",
            "indoor": True,
            "keep_pinned": value,
        })

        result = extract_edit_request("Replace Cloisters of Bramante on Day 2 with an indoor museum")

    assert result.keep_pinned is True
    assert result.target_place == "Cloisters of Bramante"
    assert result.indoor is True

