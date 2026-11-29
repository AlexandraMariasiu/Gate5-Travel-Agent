import pytest
from pydantic import ValidationError

from src.agent import AgentResponse, Intent, ResponseStatus, classify_intent
from src.schemas import Activity, Day, Trip


@pytest.fixture
def existing_trip():
    return Trip(
        city="Rome",
        days=[
            Day(
                day_number=1,
                activities=[
                    Activity(
                        provider="openstreetmap",
                        provider_id="relation/1834818",
                        name="Colosseum",
                        start="09:00",
                        end="11:00",
                    )
                ],
            )
        ],
    )


@pytest.mark.parametrize(
    "message",
    [
        "Plan a two-day trip to Rome. I like history and local food, and I prefer a balanced pace.",
        "I have four hours in Rome and want a relaxed, inexpensive afternoon.",
        "Can you fit six museums into two hours: the Vatican Museums, Galleria Borghese, Museo Nazionale Romano, Palazzo Doria Pamphilj, Galleria Spada and Museo di Roma?",
        "I want to visit Galleria Borghese on Monday morning.",
        "Can you plan a trip for me?",
        "I want to visit Rome.",
        "Cheap one-day itinerary for Rome please, I'm a student on a tight budget.",
        "Plan a 2-day trip to Rome, my budget is around 300 EUR.",
        "Plan a 2-day trip to Rome for a rainy weekend.",
        "",
        "   ",
    ],
)
def test_classify_intent_routes_planning_requests_to_new_trip(message):
    assert classify_intent(message) == Intent.NEW_TRIP


@pytest.mark.parametrize(
    "message",
    [
        "What should I know about getting around Rome?",
        "What are common tourist scams in Rome?",
        "Any tips for staying safe around Termini station?",
        "Tell me about the best neighborhoods in Rome.",
        "What food customs and tipping rules should I know in Rome?",
        "What to do on a rainy day in Rome?",
        "How do I buy a metro ticket in Rome?",
        "How does public transport work in Rome?",
    ],
)
def test_classify_intent_routes_travel_advice_to_guide_question(message):
    assert classify_intent(message) == Intent.GUIDE_QUESTION


@pytest.mark.parametrize(
    "message",
    [
        "Replace my afternoon outdoor activity on Day 2 with something indoors. Keep the morning unchanged.",
        "Day 2 is too busy. Make it more relaxed without changing Day 1.",
        "Add the Museo dei Gladiatori Sommersi to Day 1 of my itinerary.",
        "Remove the Pantheon from Day 1.",
        "Swap my morning stop on Day 1 for a museum.",
        "Make Day 2 more relaxed.",
    ],
)
def test_classify_intent_routes_explicit_edit_requests_to_edit_trip(message):
    assert classify_intent(message) == Intent.EDIT_TRIP


@pytest.mark.parametrize(
    "message",
    [
        "Replace Trastevere with an indoor museum.",
        "Make it more relaxed.",
        "Remove the Colosseum.",
        "Add Villa Borghese to the afternoon.",
    ],
)
def test_classify_intent_routes_contextual_edits_when_trip_exists(message, existing_trip):
    assert classify_intent(message, existing_trip=existing_trip) == Intent.EDIT_TRIP


def test_classify_intent_allows_starting_over_even_with_existing_trip(existing_trip):
    assert (
        classify_intent("Start over and plan a 2-day Rome trip.", existing_trip=existing_trip)
        == Intent.NEW_TRIP
    )
    assert (
        classify_intent("Plan a new itinerary for Rome.", existing_trip=existing_trip)
        == Intent.NEW_TRIP
    )


@pytest.mark.parametrize(
    "message",
    [
        "Is there a metro strike in Rome today?",
        "Are there any protests near the Colosseum right now?",
        "How much does a Colosseum ticket cost right now?",
        "What are today's flight prices to Rome?",
        "Are there tickets available for Galleria Borghese tomorrow?",
        "Book me a hotel in Rome.",
        "Can you reserve a table at a restaurant in Trastevere?",
        "Buy tickets for the Vatican Museums.",
        "Make a booking for a tour tomorrow.",
        "What is the weather in Rome right now?",
        "What time is the next train to Florence?",
    ],
)
def test_classify_intent_routes_live_info_and_bookings_to_out_of_scope(message):
    assert classify_intent(message) == Intent.OUT_OF_SCOPE


def test_out_of_scope_takes_priority_even_with_existing_trip(existing_trip):
    assert (
        classify_intent("Book me tickets for Day 1.", existing_trip=existing_trip)
        == Intent.OUT_OF_SCOPE
    )


def test_agent_response_defaults_and_extra_forbid():
    response = AgentResponse(
        intent=Intent.OUT_OF_SCOPE,
        status=ResponseStatus.REFUSED,
        message="I cannot check live strikes or make bookings.",
    )

    assert response.trip is None
    assert response.request is None
    assert response.issues == []
    assert response.warnings == []

    with pytest.raises(ValidationError):
        AgentResponse(
            intent=Intent.NEW_TRIP,
            status=ResponseStatus.OK,
            message="ok",
            unexpected_field="boom",
        )
