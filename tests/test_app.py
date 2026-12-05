from datetime import date
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.agent.controller import TravelAgentController
from src.models import slm_client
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


# Stand-in for the LM Studio client, so tests never need LM Studio open
class FakeModels:
    def __init__(self, running):
        self.running = running

    def list(self):
        if not self.running:
            raise ConnectionError("Connection refused")
        return []


class FakeClient:
    base_url = "http://localhost:1234/v1/"

    def __init__(self, running=True):
        self.models = FakeModels(running)

    def with_options(self, **options):
        return self


@pytest.fixture
def app(monkeypatch):
    st.cache_data.clear()
    st.cache_resource.clear()
    monkeypatch.setattr(slm_client, "client", FakeClient(running=True))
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


def test_sources_are_shown_under_reply(app):
    state = TripState()
    state.messages.append({
        "role": "assistant", "content": "Use the metro.", "intent": "guide_question", "status": "ok",
        "warnings": [], "issues": [],
        "sources": [{"title": "Rome guide", "source_type": "wikivoyage", "source_url": "https://example.org/rome"}],
    })
    app.session_state["trip_state"] = state
    app.run()
    assert not app.exception
    texts = [md.value for md in app.markdown]
    assert "**Sources**\n- [Rome guide](https://example.org/rome) · wikivoyage" in texts


def test_notes_are_blue_and_errors_are_red(app):
    state = TripState()
    state.messages.append({
        "role": "assistant", "content": "Here is your plan.", "intent": "new_trip", "status": "ok",
        "warnings": ["Day 2: shifted 'Harry's Bar' to 12:48-13:33."],
        "issues": [
            {"code": "HOURS_NOT_VERIFIED", "severity": "warning", "message": "Hours unknown"},
            {"code": "OVERLAP", "severity": "error", "message": "Stops overlap"},
        ],
        "sources": [],
    })
    app.session_state["trip_state"] = state
    app.run()

    assert len(app.info) == 1
    assert "Notes about this plan" in app.info[0].value
    assert "shifted 'Harry's Bar'" in app.info[0].value
    assert "**HOURS_NOT_VERIFIED**: Hours unknown" in app.info[0].value
    assert len(app.error) == 1
    assert "**OVERLAP**: Stops overlap" in app.error[0].value
    assert len(app.warning) == 0


def test_reply_without_sources_shows_no_sources_block(app):
    state, places = make_state()
    state.add_user_message("hi")
    app.session_state["trip_state"] = state
    app.run()
    assert not any(md.value.startswith("**Sources**") for md in app.markdown)


def test_reset_button_clears_the_session(app):
    state, places = make_state()
    state.add_user_message("2 days in Rome")
    state.set_pin(1, 0, True)
    app.session_state["trip_state"] = state
    app.run()

    app.sidebar.button[0].click().run()

    assert app.session_state["trip_state"] == TripState()
    captions = [caption.value for caption in app.sidebar.caption]
    assert any("No trip yet" in text for text in captions)


def test_no_banner_when_lm_studio_is_running(app):
    app.run()
    assert [error.value for error in app.error] == []


def test_banner_when_lm_studio_is_not_running(app, monkeypatch):
    monkeypatch.setattr(slm_client, "client", FakeClient(running=False))
    app.run()
    assert not app.exception
    assert len(app.error) == 1
    assert "LM Studio isn't running" in app.error[0].value


def test_agent_crash_shows_error_instead_of_breaking_the_page(app, monkeypatch):
    def broken_handle(self, user_message, existing_trip=None):
        raise RuntimeError("boom")

    monkeypatch.setattr(TravelAgentController, "handle", broken_handle)
    app.run()
    app.chat_input[0].set_value("2 days in Rome").run()

    assert not app.exception
    assert any("boom" in error.value for error in app.error)
    assert app.session_state["trip_state"].history[-1] == "error"
