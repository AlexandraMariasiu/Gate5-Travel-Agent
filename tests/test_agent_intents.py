import pytest
from pydantic import ValidationError

from src.agent import AgentResponse, Intent, ResponseStatus, classify_intent
from src.agent.intents import (
    INTENT_MAX_TOKENS,
    INTENT_RESPONSE_FORMAT,
    INTENT_SYSTEM_PROMPT,
    build_intent_user_prompt,
    parse_intent_response,
)
from src.schemas import Activity, Day, Trip, TripRequest


@pytest.fixture
def existing_trip():
    act = Activity(
        provider="openstreetmap",
        provider_id="relation/1834818",
        name="Colosseum",
        start="09:00",
        end="11:00",
    )
    return Trip(city="Rome", days=[Day(day_number=1, activities=[act])])


def test_blank_message_short_circuits_without_calling_slm():
    called = False

    def spy(*_args, **_kwargs):
        nonlocal called
        called = True
        return '{"intent": "out_of_scope"}'

    assert classify_intent("   ", ask_fn=spy) == Intent.NEW_TRIP
    assert not called


def test_build_intent_user_prompt_includes_state_flags(existing_trip):
    plain = build_intent_user_prompt("Plan 2 days in Rome")
    assert "Has existing itinerary: no" in plain
    assert "Awaiting missing trip details: no" in plain
    assert "User message: Plan 2 days in Rome" in plain

    with_trip = build_intent_user_prompt("Make Day 1 slower", existing_trip=existing_trip)
    assert "Has existing itinerary: yes" in with_trip
    assert "Awaiting missing trip details: no" in with_trip

    partial = build_intent_user_prompt("2", existing_request=TripRequest(city="Rome"))
    assert "Awaiting missing trip details: yes" in partial

    complete = build_intent_user_prompt("Plan a new trip", existing_request=TripRequest(city="Rome", days=2))
    assert "Awaiting missing trip details: no" in complete


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"intent": "new_trip"}', Intent.NEW_TRIP),
        ('{"intent": "edit_trip"}', Intent.EDIT_TRIP),
        ('{"intent": "guide_question"}', Intent.GUIDE_QUESTION),
        ('{"intent": "out_of_scope"}', Intent.OUT_OF_SCOPE),
        ('```json\n{"intent": "guide_question"}\n```', Intent.GUIDE_QUESTION),
        ("edit_trip", Intent.EDIT_TRIP),
        ('"out_of_scope"', Intent.OUT_OF_SCOPE),
    ],
)
def test_parse_intent_response_valid(raw, expected):
    assert parse_intent_response(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "not json at all",
        "{}",
        '{"intent": "book_hotel"}',
        '{"intent": 123}',
        '{"intent": null}',
        '{"intent": "new_trip", "extra": true}',
        "[]",
    ],
)
def test_parse_intent_response_rejects_invalid(raw):
    with pytest.raises(ValueError):
        parse_intent_response(raw)


def test_classify_intent_passes_constrained_schema_and_max_tokens(existing_trip):
    captured = {}

    def fake_ask(prompt, *, system_prompt=None, max_tokens=None, response_format=None):
        captured["prompt"] = prompt
        captured["system_prompt"] = system_prompt
        captured["max_tokens"] = max_tokens
        captured["response_format"] = response_format
        return '{"intent": "edit_trip"}'

    intent = classify_intent(
        "Make it more relaxed.",
        existing_trip=existing_trip,
        ask_fn=fake_ask,
    )

    assert intent == Intent.EDIT_TRIP
    assert "Has existing itinerary: yes" in captured["prompt"]
    assert captured["system_prompt"] == INTENT_SYSTEM_PROMPT
    assert captured["max_tokens"] == INTENT_MAX_TOKENS
    assert captured["response_format"] == INTENT_RESPONSE_FORMAT


def test_classify_intent_supports_one_arg_ask_fn():
    seen = []

    def one_arg_ask(prompt: str) -> str:
        seen.append(prompt)
        return '{"intent": "guide_question"}'

    assert classify_intent("What scams should I watch out for in Rome?", ask_fn=one_arg_ask) == Intent.GUIDE_QUESTION
    assert seen and INTENT_SYSTEM_PROMPT in seen[0]


def test_agent_response_defaults_and_extra_forbid():
    res = AgentResponse(intent=Intent.OUT_OF_SCOPE, status=ResponseStatus.REFUSED, message="Cannot book.")
    assert res.trip is None and res.request is None and res.issues == [] and res.warnings == []

    with pytest.raises(ValidationError):
        AgentResponse(intent=Intent.NEW_TRIP, status=ResponseStatus.OK, message="ok", unexpected="boom")
