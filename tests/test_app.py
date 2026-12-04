from datetime import date
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.places.place_service import load_place_dataset
from src.schemas import Activity, Day, Trip, TripRequest, TripState

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


# A one-day trip with the first two real places from data/places.json
def make_state():
    places = load_place_dataset().places[:2]
    activities = [
        Activity(provider=places[0].provider, provider_id=places[0].provider_id,
                 name=places[0].name, start="09:00", end="11:00"),
        Activity(provider=places[1].provider, provider_id=places[1].provider_id,
                 name=places[1].name, start="11:30", end="13:00", note="hours not verified"),
    ]
    day = Day(day_number=1, date=date(2026, 12, 10), activities=activities)
    trip = Trip(city="Rome", request=TripRequest(city="Rome", days=1), days=[day])
    return TripState(trip=trip), places


@pytest.fixture
def app():
    return AppTest.from_file(str(APP_PATH), default_timeout=30)


def test_empty_state_shows_no_trip_message(app):
    app.run()
    assert not app.exception
    captions = [caption.value for caption in app.sidebar.caption]
    assert any("No trip yet" in text for text in captions)


def test_itinerary_shows_times_links_and_labels(app):
    state, places = make_state()
    app.session_state["trip_state"] = state
    app.run()
    assert not app.exception

    lines = [md.value for md in app.sidebar.markdown]
    assert f"**09:00–11:00** · [{places[0].name}]({places[0].source_url})" in lines
    assert f"**11:30–13:00** · [{places[1].name}]({places[1].source_url})" in lines

    captions = [caption.value for caption in app.sidebar.caption]
    assert "estimated duration & walking time" in captions
    assert "estimated duration & walking time · hours not verified" in captions
    assert [header.value for header in app.sidebar.subheader] == ["Day 1 — Thu 10 Dec 2026"]


def test_pin_checkbox_updates_trip_state(app):
    state, places = make_state()
    app.session_state["trip_state"] = state
    app.run()
    assert [box.value for box in app.sidebar.checkbox] == [False, False]

    app.sidebar.checkbox[1].check().run()
    saved = app.session_state["trip_state"]
    assert saved.pinned_stops == [(places[1].provider.value, places[1].provider_id)]
    assert saved.trip.days[0].activities[1].pinned is True

    app.sidebar.checkbox[1].uncheck().run()
    saved = app.session_state["trip_state"]
    assert saved.pinned_stops == []
    assert saved.trip.days[0].activities[1].pinned is False


def test_checkbox_follows_trip_state(app):
    state, places = make_state()
    state.set_pin(1, 0, True)
    app.session_state["trip_state"] = state
    app.run()
    assert [box.value for box in app.sidebar.checkbox] == [True, False]
