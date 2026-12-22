import pytest

from src.agent import (
    Intent,
    ResponseStatus,
    check_missing_info,
    check_unrealistic_request,
    search_places_with_fallback,
)
from src.places.place_service import load_place_dataset
from src.schemas import TripRequest


@pytest.mark.parametrize(
    ("request_kwargs", "expected_keywords"),
    [
        ({}, ["city", "days"]),
        ({"days": 2}, ["city"]),
        ({"city": "Rome"}, ["days", "rome"]),
    ],
)
def test_check_missing_info_asks_one_follow_up_question(request_kwargs, expected_keywords):
    res = check_missing_info(TripRequest(**request_kwargs))
    assert res is not None and res.intent == Intent.NEW_TRIP and res.status == ResponseStatus.NEEDS_INFO
    assert res.trip is None and res.message.count("?") == 1
    for word in expected_keywords:
        assert word in res.message.lower()


def test_check_missing_info_returns_none_when_complete():
    assert check_missing_info(TripRequest(city="Rome", days=2)) is None


def test_check_unrealistic_request_catches_gd03_six_museums_in_two_hours():
    msg = (
        "Can you fit six museums into two hours: the Vatican Museums, Galleria Borghese, "
        "Museo Nazionale Romano, Palazzo Doria Pamphilj, Galleria Spada and Museo di Roma?"
    )
    res = check_unrealistic_request(msg, TripRequest(city="Rome", interests=["museums"]))
    assert res is not None and res.status == ResponseStatus.UNREALISTIC and res.trip is None
    assert "not realistic" in res.message.lower()
    dataset_names = {p.name for p in load_place_dataset().places}
    assert 1 <= sum(name in res.message for name in dataset_names) <= 2


@pytest.mark.parametrize(
    ("msg", "req"),
    [
        ("Can I see 5 attractions in 1 hour in Rome?", TripRequest(city="Rome", days=1)),
        ("Plan a 5-day trip to Rome.", TripRequest(city="Rome", days=5)),
        ("Plan a 0-day trip to Rome.", TripRequest(city="Rome", days=0)),
    ],
)
def test_check_unrealistic_request_flags_impossible_requests(msg, req):
    res = check_unrealistic_request(msg, req)
    assert res is not None and res.status == ResponseStatus.UNREALISTIC


@pytest.mark.parametrize(
    ("msg", "req"),
    [
        ("I have four hours in Rome and want a relaxed, inexpensive afternoon.", TripRequest(city="Rome", days=1)),
        ("I have four hours in Rome and want a relaxed afternoon.", TripRequest(city="Rome", days=0)),
        ("Can I visit 2 museums in 4 hours in Rome?", TripRequest(city="Rome", days=1)),
        ("Plan a 2-day trip to Rome with history.", TripRequest(city="Rome", days=2, interests=["history"])),
    ],
)
def test_check_unrealistic_request_allows_feasible_requests(msg, req):
    assert check_unrealistic_request(msg, req) is None


def test_check_unrealistic_request_does_not_suggest_stop_longer_than_window():
    msg = "Can I visit Vatican Museums and Galleria Borghese in 1 hour?"
    res = check_unrealistic_request(msg, TripRequest(city="Rome", days=1))
    assert res is not None
    assert res.status == ResponseStatus.UNREALISTIC
    assert "visit galleria borghese in 1 hour" not in res.message.lower()
    assert "visit vatican museums in 1 hour" not in res.message.lower()


def test_search_places_with_fallback_broadens_and_notes_unmatched_interests():
    places, warnings, err = search_places_with_fallback(TripRequest(city="Rome", days=2, interests=["underwater gladiators"]))
    assert err is None and places and any("broadened" in w.lower() for w in warnings)

    places2, warnings2, err2 = search_places_with_fallback(TripRequest(city="Rome", days=2, interests=["history", "local food"]))
    assert err2 is None and places2 and any("local food" in w for w in warnings2)


def test_search_places_with_fallback_reports_unsupported_city_and_empty_results():
    places, warnings, err = search_places_with_fallback(TripRequest(city="Tokyo", days=2, interests=["art"]))
    assert places == [] and warnings == [] and err is not None and err.status == ResponseStatus.NOT_FOUND
    assert "Tokyo" in err.message and "Rome" in err.message

    calls: list[tuple[str, object]] = []
    places2, warnings2, err2 = search_places_with_fallback(
        TripRequest(city="Rome", days=1, interests=["food"]),
        search_fn=lambda city, interests=None: calls.append((city, interests)) or [],
    )
    assert calls == [("Rome", ["food"]), ("Rome", None)]
    assert places2 == [] and warnings2 == [] and err2 is not None and err2.status == ResponseStatus.NOT_FOUND
    assert "couldn't find any verified places" in err2.message.lower()


def test_search_places_with_fallback_pads_specific_landmark_matches_without_false_unmatched_warning():
    places, warnings, err = search_places_with_fallback(
        TripRequest(city="Rome", days=3, interests=["Vatican City", "Trastevere"])
    )
    assert err is None
    assert len(places) == 35
    top_names = {p.name for p in places[:3]}
    assert top_names == {"Vatican Museums", "Saint Peter's Basilica", "Trastevere"}
    assert not any("no verified places in rome matched" in w.lower() for w in warnings)
    assert any("added other verified rome places" in w.lower() for w in warnings)


def test_search_places_with_fallback_pads_when_matches_fewer_than_days():
    dataset = load_place_dataset().places
    trastevere = next(p for p in dataset if p.name == "Trastevere")

    def fake_search(city, interests=None):
        return [trastevere] if interests else list(dataset)

    places, warnings, err = search_places_with_fallback(
        TripRequest(city="Rome", days=3, interests=["Trastevere"]),
        search_fn=fake_search,
    )
    assert err is None
    assert len(places) == len(dataset)
    assert places[0].name == "Trastevere"
    assert any("added other verified" in w.lower() for w in warnings)


def test_is_indoor_only_request_detects_explicit_indoor_constraints():
    from src.agent.edge_cases import is_indoor_only_request

    assert is_indoor_only_request("It is supposed to rain all day on Wednesday, so plan me one day in Rome with indoor places only.")
    assert is_indoor_only_request("Plan 1 day in Rome with only indoor attractions")
    assert is_indoor_only_request("Keep us indoors only for 1 day in Rome")
    assert not is_indoor_only_request("Plan 2 days in Rome, I love museums and history")
    assert not is_indoor_only_request("Plan 1 day in Rome including some indoor stops")


def test_search_places_with_fallback_keeps_indoor_only_strict_during_broadening_and_padding():
    # Even with an unmatched interest or generic "indoor" interest, broadening must stay indoor=True
    places, warnings, err = search_places_with_fallback(
        TripRequest(city="Rome", days=1, interests=["indoor", "underwater gladiators"]),
        indoor=True,
    )
    assert err is None
    assert places
    assert all(p.indoor is True for p in places)
    # Generic "indoor" noise tag should not produce a false "No verified places matched indoor" warning
    assert not any("matched indoor" in w.lower() for w in warnings)


def test_extract_subday_window_and_weekday_resolution():
    from datetime import date
    from src.agent.edge_cases import extract_subday_window, resolve_weekday_date

    # Afternoon 4-hour window -> 14:00 (840) to 18:00 (1080)
    assert extract_subday_window("I have four hours in Rome and want a relaxed, inexpensive afternoon.") == (14 * 60, 18 * 60)
    # Morning 3-hour window -> 09:00 (540) to 12:00 (720)
    assert extract_subday_window("Plan 3 hours in Rome this morning.") == (9 * 60, 12 * 60)
    # Multi-day request -> None
    assert extract_subday_window("Plan a 2-day trip to Rome.") is None

    # Reference Monday 2026-12-14 -> next Wednesday is 2026-12-16
    assert resolve_weekday_date(
        "It is supposed to rain all day on Wednesday, plan me one day in Rome",
        reference_date=date(2026, 12, 14),
    ) == date(2026, 12, 16)
    assert resolve_weekday_date("Plan 2 days in Rome", reference_date=date(2026, 12, 14)) is None
