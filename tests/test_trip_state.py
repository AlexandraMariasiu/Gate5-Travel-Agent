from datetime import date

import pytest

from src.agent.models import AgentResponse, Intent, ResponseStatus
from src.schemas import Activity, Day, Trip, TripRequest, TripState, ValidationIssue


def make_activity(pid, name, start, end, pinned=False):
    return Activity(provider="openstreetmap", provider_id=pid, name=name, start=start, end=end, pinned=pinned)


def make_trip(ids=("P1", "P2", "P3")):
    activities = []
    hour = 9
    for pid in ids:
        activities.append(make_activity(pid, f"Place {pid}", f"{hour:02d}:00", f"{hour:02d}:45"))
        hour += 1
    day = Day(day_number=1, date=date(2026, 12, 10), activities=activities)
    return Trip(city="Rome", request=TripRequest(city="Rome", days=1), days=[day])


def make_response(intent=Intent.NEW_TRIP, status=ResponseStatus.OK, trip=None, **extra):
    return AgentResponse(
        intent=intent,
        status=status,
        message="Here is your plan.",
        trip=trip,
        request=TripRequest(city="Rome", days=1, interests=["history"]),
        **extra,
    )


def test_new_state_is_empty():
    state = TripState()
    assert state.trip is None
    assert state.request is None
    assert state.pinned_stops == []
    assert state.messages == []
    assert state.history == []


def test_user_message_is_recorded():
    state = TripState()
    state.add_user_message("2 days in Rome")
    assert state.messages == [{"role": "user", "content": "2 days in Rome"}]
    assert state.history == ["user_message"]


def test_apply_response_stores_trip_request_and_reply():
    state = TripState()
    response = make_response(
        trip=make_trip(),
        warnings=["hours not verified"],
        issues=[ValidationIssue(code="HOURS_NOT_VERIFIED", severity="warning", message="Hours unknown")],
    )
    state.apply_response(response)

    assert state.trip == response.trip
    assert state.request.interests == ["history"]
    message = state.messages[-1]
    assert message["role"] == "assistant"
    assert message["content"] == "Here is your plan."
    assert message["intent"] == "new_trip"
    assert message["status"] == "ok"
    assert message["warnings"] == ["hours not verified"]
    assert message["issues"][0]["code"] == "HOURS_NOT_VERIFIED"
    assert message["sources"] == []
    assert state.history == ["new_trip:ok"]


def test_response_without_trip_keeps_current_trip():
    state = TripState()
    state.apply_response(make_response(trip=make_trip()))
    state.apply_response(make_response(intent=Intent.GUIDE_QUESTION, trip=None))
    assert state.trip is not None
    assert len(state.messages) == 2


def test_sources_are_read_when_response_has_them():
    class FakeResponse:
        intent = "guide_question"
        status = "ok"
        message = "Take the metro."
        trip = None
        request = None
        sources = [{"title": "Rome", "source_type": "wikivoyage", "source_url": "https://example.org"}]

    state = TripState()
    state.apply_response(FakeResponse())
    assert state.messages[-1]["sources"][0]["title"] == "Rome"
    assert state.messages[-1]["warnings"] == []


def test_pin_and_unpin_stay_in_sync():
    state = TripState()
    state.apply_response(make_response(trip=make_trip()))

    state.set_pin(1, 1, True)
    assert state.trip.days[0].activities[1].pinned is True
    assert state.pinned_stops == [("openstreetmap", "P2")]
    assert state.is_pinned("openstreetmap", "P2")

    state.set_pin(1, 1, False)
    assert state.trip.days[0].activities[1].pinned is False
    assert state.pinned_stops == []
    assert state.history[-2:] == ["pin:openstreetmap:P2", "unpin:openstreetmap:P2"]


def test_toggle_pin_flips_and_returns_new_value():
    state = TripState()
    state.apply_response(make_response(trip=make_trip()))
    assert state.toggle_pin(1, 0) is True
    assert state.toggle_pin(1, 0) is False
    assert state.pinned_stops == []


def test_pinning_twice_does_not_duplicate():
    state = TripState()
    state.apply_response(make_response(trip=make_trip()))
    state.set_pin(1, 0, True)
    state.set_pin(1, 0, True)
    assert state.pinned_stops == [("openstreetmap", "P1")]


@pytest.mark.parametrize(("day_number", "index"), [(2, 0), (1, 5), (1, -1)])
def test_pinning_unknown_stop_raises(day_number, index):
    state = TripState()
    state.apply_response(make_response(trip=make_trip()))
    with pytest.raises(ValueError):
        state.set_pin(day_number, index, True)


def test_pinning_without_trip_raises():
    with pytest.raises(ValueError):
        TripState().toggle_pin(1, 0)


def test_edit_keeps_pins_for_places_still_in_trip():
    state = TripState()
    state.apply_response(make_response(trip=make_trip()))
    state.set_pin(1, 0, True)
    state.set_pin(1, 2, True)

    edited = make_trip(ids=("P1", "P4", "P5"))
    state.apply_response(make_response(intent=Intent.EDIT_TRIP, trip=edited))

    assert state.pinned_stops == [("openstreetmap", "P1")]
    assert state.trip.days[0].activities[0].pinned is True
    assert state.trip.days[0].activities[1].pinned is False


def test_new_trip_clears_old_pins():
    state = TripState()
    state.apply_response(make_response(trip=make_trip()))
    state.set_pin(1, 0, True)
    state.apply_response(make_response(trip=make_trip()))
    assert state.pinned_stops == []
    assert state.trip.days[0].activities[0].pinned is False


def test_pins_already_set_in_trip_are_picked_up():
    trip = make_trip()
    trip.days[0].activities[2].pinned = True
    state = TripState()
    state.apply_response(make_response(intent=Intent.EDIT_TRIP, trip=trip))
    assert state.pinned_stops == [("openstreetmap", "P3")]


def test_reset_clears_everything():
    state = TripState()
    state.add_user_message("2 days in Rome")
    state.apply_response(make_response(trip=make_trip()))
    state.set_pin(1, 0, True)

    state.reset()

    assert state == TripState()


def test_json_round_trip_keeps_everything():
    state = TripState()
    state.add_user_message("2 days in Rome")
    state.apply_response(make_response(trip=make_trip(), warnings=["hours not verified"]))
    state.set_pin(1, 1, True)

    restored = TripState.from_json(state.to_json())

    assert restored == state
    assert restored.trip.days[0].activities[1].pinned is True
    assert restored.pinned_stops == [("openstreetmap", "P2")]


def test_error_message_is_kept_in_the_chat():
    state = TripState()
    state.add_user_message("2 days in Rome")
    state.add_error_message("Something went wrong while answering: boom")

    assert state.messages[-1] == {
        "role": "assistant",
        "content": "Something went wrong while answering: boom",
        "intent": "",
        "status": "error",
        "warnings": [],
        "issues": [],
        "sources": [],
    }
    assert state.history[-1] == "error"
    assert TripState.from_json(state.to_json()) == state
