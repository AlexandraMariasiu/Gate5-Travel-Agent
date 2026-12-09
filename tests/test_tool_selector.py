import pytest
from unittest.mock import patch

from src.models.tool_selector import (
    parse_tool_selection,
    select_tool,
    TOOL_SELECTION_SYSTEM_PROMPT,
)
from src.models.slm_client import DEFAULT_MODEL


@pytest.mark.parametrize("tool", [
    "search_places",
    "get_place_details",
    "validate_day",
    "search_travel_notes",
])
def test_valid_tool(tool):
    response = f'{{"tool": "{tool}"}}'

    assert parse_tool_selection(response) == tool


def test_no_tool():
    assert parse_tool_selection('{"tool": null}') is None


def test_markdown_response():
    response = '```json\n{"tool": "search_places"}\n```'

    assert parse_tool_selection(response) == "search_places"


@pytest.mark.parametrize("response", [
    "",
    None,
    "Invalid JSON",
    "{}",
    "[]",
    "null",
    '{"tool": "book_tickets"}',
    '{"tool": "null"}',
    '{"tool": 123}',
    '{"tool": []}',
    '{"tool": "search_places", "extra": true}',
])
def test_invalid_response(response):
    with pytest.raises(ValueError):
        parse_tool_selection(response)


@patch("src.models.tool_selector.ask_model")
def test_select_tool(mock_model):
    mock_model.return_value = '{"tool": "search_places"}'

    message = "Find museums in Rome."

    assert select_tool(message) == "search_places"

    mock_model.assert_called_once_with(
        message,
        DEFAULT_MODEL,
        system_prompt=TOOL_SELECTION_SYSTEM_PROMPT,
    )