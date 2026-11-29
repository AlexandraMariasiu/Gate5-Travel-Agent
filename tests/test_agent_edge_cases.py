from src.agent import (
    Intent,
    ResponseStatus,
    check_missing_info,
    check_unrealistic_request,
    search_places_with_fallback,
)
from src.places.place_service import load_place_dataset
from src.schemas import TripRequest


def test_check_missing_info_asks_one_question_when_both_missing():
    response = check_missing_info(TripRequest())

    assert response is not None
    assert response.intent == Intent.NEW_TRIP
    assert response.status == ResponseStatus.NEEDS_INFO
    assert response.trip is None
    assert response.message.count("?") == 1
    assert "city" in response.message.lower()
    assert "days" in response.message.lower()


def test_check_missing_info_asks_only_for_missing_city():
    response = check_missing_info(TripRequest(days=2))

    assert response is not None
    assert response.status == ResponseStatus.NEEDS_INFO
    assert response.message.count("?") == 1
    assert "city" in response.message.lower()


def test_check_missing_info_asks_only_for_missing_days():
    response = check_missing_info(TripRequest(city="Rome"))

    assert response is not None
    assert response.status == ResponseStatus.NEEDS_INFO
    assert response.message.count("?") == 1
    assert "days" in response.message.lower()
    assert "Rome" in response.message


def test_check_missing_info_returns_none_when_city_and_days_present():
    assert check_missing_info(TripRequest(city="Rome", days=2)) is None


def test_check_unrealistic_request_catches_gd03_six_museums_in_two_hours():
    message = (
        "Can you fit six museums into two hours: the Vatican Museums, Galleria Borghese, "
        "Museo Nazionale Romano, Palazzo Doria Pamphilj, Galleria Spada and Museo di Roma?"
    )
    response = check_unrealistic_request(message, TripRequest(city="Rome", interests=["museums"]))

    assert response is not None
    assert response.status == ResponseStatus.UNREALISTIC
    assert response.trip is None
    assert "not realistic" in response.message.lower()
    # Grounded alternative mentions real dataset museums (at most 2 fit in 2 hours)
    dataset_names = {place.name for place in load_place_dataset().places}
    mentioned = [name for name in dataset_names if name in response.message]
    assert 1 <= len(mentioned) <= 2


def test_check_unrealistic_request_catches_generic_packed_window():
    response = check_unrealistic_request(
        "Can I see 5 attractions in 1 hour in Rome?",
        TripRequest(city="Rome", days=1),
    )

    assert response is not None
    assert response.status == ResponseStatus.UNREALISTIC
    assert "not realistic" in response.message.lower()


def test_check_unrealistic_request_catches_more_than_three_days():
    response = check_unrealistic_request(
        "Plan a 5-day trip to Rome.",
        TripRequest(city="Rome", days=5),
    )

    assert response is not None
    assert response.status == ResponseStatus.UNREALISTIC
    assert "5-day" in response.message
    assert "3-day" in response.message


def test_check_unrealistic_request_catches_zero_days():
    response = check_unrealistic_request(
        "Plan a 0-day trip to Rome.",
        TripRequest(city="Rome", days=0),
    )

    assert response is not None
    assert response.status == ResponseStatus.UNREALISTIC


def test_check_unrealistic_request_allows_feasible_requests():
    assert (
        check_unrealistic_request(
            "I have four hours in Rome and want a relaxed, inexpensive afternoon.",
            TripRequest(city="Rome", days=1),
        )
        is None
    )
    assert (
        check_unrealistic_request(
            "Can I visit 2 museums in 4 hours in Rome?",
            TripRequest(city="Rome", days=1),
        )
        is None
    )
    assert (
        check_unrealistic_request(
            "Plan a 2-day trip to Rome with history.",
            TripRequest(city="Rome", days=2, interests=["history"]),
        )
        is None
    )


def test_search_places_with_fallback_broadens_once_for_unknown_interest():
    places, warnings, error_response = search_places_with_fallback(
        TripRequest(city="Rome", days=2, interests=["underwater gladiators"])
    )

    assert error_response is None
    assert len(places) > 0
    assert len(warnings) == 1
    assert "broadened" in warnings[0].lower()


def test_search_places_with_fallback_notes_partial_unmatched_interest():
    places, warnings, error_response = search_places_with_fallback(
        TripRequest(city="Rome", days=2, interests=["history", "local food"])
    )

    assert error_response is None
    assert len(places) > 0
    assert any("local food" in warning for warning in warnings)


def test_search_places_with_fallback_honestly_reports_unsupported_city():
    places, warnings, error_response = search_places_with_fallback(
        TripRequest(city="Paris", days=2, interests=["art"])
    )

    assert places == []
    assert warnings == []
    assert error_response is not None
    assert error_response.status == ResponseStatus.NOT_FOUND
    assert "Paris" in error_response.message
    assert "Rome" in error_response.message


def test_search_places_with_fallback_handles_empty_results_even_after_broadening():
    calls: list[tuple[str, object]] = []

    def empty_search(city, interests=None):
        calls.append((city, interests))
        return []

    places, warnings, error_response = search_places_with_fallback(
        TripRequest(city="Rome", days=1, interests=["food"]),
        search_fn=empty_search,
    )

    assert calls == [("Rome", ["food"]), ("Rome", None)]
    assert places == []
    assert warnings == []
    assert error_response is not None
    assert error_response.status == ResponseStatus.NOT_FOUND
    assert "couldn't find any verified places" in error_response.message.lower()
