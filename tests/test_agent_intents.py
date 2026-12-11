import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.agent import AgentResponse, Intent, ResponseStatus, classify_intent
from src.schemas import Activity, Day, Trip


@pytest.fixture
def existing_trip():
    act = Activity(provider="openstreetmap", provider_id="relation/1834818", name="Colosseum", start="09:00", end="11:00")
    return Trip(city="Rome", days=[Day(day_number=1, activities=[act])])


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        # new_trip
        ("Plan a two-day trip to Rome. I like history and local food, and I prefer a balanced pace.", Intent.NEW_TRIP),
        ("I have four hours in Rome and want a relaxed, inexpensive afternoon.", Intent.NEW_TRIP),
        ("Can you fit six museums into two hours: the Vatican Museums, Galleria Borghese, Museo Nazionale Romano, Palazzo Doria Pamphilj, Galleria Spada and Museo di Roma?", Intent.NEW_TRIP),
        ("I want to visit Galleria Borghese on Monday morning.", Intent.NEW_TRIP),
        ("Can you plan a trip for me?", Intent.NEW_TRIP),
        ("Cheap one-day itinerary for Rome please, I'm a student on a tight budget.", Intent.NEW_TRIP),
        ("Plan a 2-day trip to Rome for a rainy weekend.", Intent.NEW_TRIP),
        ("   ", Intent.NEW_TRIP),
        # guide_question
        ("What should I know about getting around Rome?", Intent.GUIDE_QUESTION),
        ("What are common tourist scams in Rome?", Intent.GUIDE_QUESTION),
        ("Any tips for staying safe around Termini station?", Intent.GUIDE_QUESTION),
        ("Tell me about the best neighborhoods in Rome.", Intent.GUIDE_QUESTION),
        ("What food customs and tipping rules should I know in Rome?", Intent.GUIDE_QUESTION),
        ("What to do on a rainy day in Rome?", Intent.GUIDE_QUESTION),
        ("How do I buy a metro ticket in Rome?", Intent.GUIDE_QUESTION),
        ("What etiquette should I follow in Rome, for example on buses or when visiting churches?", Intent.GUIDE_QUESTION),
        # edit_trip
        ("Replace my afternoon outdoor activity on Day 2 with something indoors. Keep the morning unchanged.", Intent.EDIT_TRIP),
        ("Day 2 is too busy. Make it more relaxed without changing Day 1.", Intent.EDIT_TRIP),
        ("Add the Museo dei Gladiatori Sommersi to Day 1 of my itinerary.", Intent.EDIT_TRIP),
        ("Remove the Pantheon from Day 1.", Intent.EDIT_TRIP),
        ("Make Day 2 more relaxed.", Intent.EDIT_TRIP),
        # out_of_scope
        ("Is there a metro strike in Rome today?", Intent.OUT_OF_SCOPE),
        ("Are there any protests near the Colosseum right now?", Intent.OUT_OF_SCOPE),
        ("How much does a Colosseum ticket cost right now?", Intent.OUT_OF_SCOPE),
        ("What are today's flight prices to Rome?", Intent.OUT_OF_SCOPE),
        ("Are there tickets available for Galleria Borghese tomorrow?", Intent.OUT_OF_SCOPE),
        ("Book me a hotel in Rome.", Intent.OUT_OF_SCOPE),
        ("Can you reserve a table at a restaurant in Trastevere?", Intent.OUT_OF_SCOPE),
        ("Buy tickets for the Vatican Museums.", Intent.OUT_OF_SCOPE),
        ("What is the weather in Rome right now?", Intent.OUT_OF_SCOPE),
        ("What time is the next train to Florence?", Intent.OUT_OF_SCOPE),
    ],
)
def test_classify_intent(message, expected):
    assert classify_intent(message) == expected


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Replace Trastevere with an indoor museum.", Intent.EDIT_TRIP),
        ("Make it more relaxed.", Intent.EDIT_TRIP),
        ("Remove the Colosseum.", Intent.EDIT_TRIP),
        ("Add Vatican Museums on Day 1", Intent.EDIT_TRIP),
        ("Add the Museo di Roma", Intent.EDIT_TRIP),
        ("Add an indoor museum in the afternoon.", Intent.EDIT_TRIP),
        ("Start over and plan a 2-day Rome trip.", Intent.NEW_TRIP),
        ("Plan a new itinerary for Rome.", Intent.NEW_TRIP),
        ("Book me tickets for Day 1.", Intent.OUT_OF_SCOPE),
    ],
)
def test_classify_intent_with_existing_trip(message, expected, existing_trip):
    assert classify_intent(message, existing_trip=existing_trip) == expected


def test_agent_response_defaults_and_extra_forbid():
    res = AgentResponse(intent=Intent.OUT_OF_SCOPE, status=ResponseStatus.REFUSED, message="Cannot book.")
    assert res.trip is None and res.request is None and res.issues == [] and res.warnings == []

    with pytest.raises(ValidationError):
        AgentResponse(intent=Intent.NEW_TRIP, status=ResponseStatus.OK, message="ok", unexpected="boom")


def test_classify_intent_golden_gd10_to_gd21():
    dataset_path = Path(__file__).resolve().parent / "golden_dataset.json"
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))["cases"]
    expected_by_category = {
        "rag_advice": Intent.GUIDE_QUESTION,
        "out_of_scope": Intent.OUT_OF_SCOPE,
    }

    checked = 0
    for case in cases:
        if "GD10" <= case["test_id"] <= "GD21":
            expected = expected_by_category[case["category"]]
            assert classify_intent(case["user_request"]) == expected, case["test_id"]
            checked += 1

    assert checked == 12
