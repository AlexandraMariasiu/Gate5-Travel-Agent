import json
from pathlib import Path

from src.agent.edit_handler import make_edit_fn
from src.agent.models import Intent, ResponseStatus
from src.schemas import EditRequest, Trip

GOLDEN_PATH = Path(__file__).resolve().parent / "golden_dataset.json"


def golden_trip(test_id: str) -> Trip:
    with GOLDEN_PATH.open(encoding="utf-8") as file:
        cases = json.load(file)["cases"]
    case = next(c for c in cases if c["test_id"] == test_id)
    return Trip.model_validate(case["context"]["existing_trip"])


def extractor_returning(**fields):
    seen = []

    def extract(user_message, existing_trip):
        seen.append((user_message, existing_trip))
        return EditRequest(**fields)

    extract.seen = seen
    return extract


def test_edit_is_applied_and_explained():
    trip = golden_trip("GD27")
    extract = extractor_returning(
        action="replace_activity", target_day=1, target_place="Galleria Borghese", category="museums"
    )
    edit_fn = make_edit_fn(extract_fn=extract)

    response = edit_fn("Swap Galleria Borghese for another museum", trip)

    assert response.intent == Intent.EDIT_TRIP
    assert response.status == ResponseStatus.OK
    assert "Galleria Borghese" in response.message and "→" in response.message
    assert "Galleria Borghese" not in [a.name for a in response.trip.days[0].activities]
    assert response.request == trip.request
    assert extract.seen == [("Swap Galleria Borghese for another museum", trip)]


def test_unknown_place_returns_not_found_and_same_trip():
    trip = golden_trip("GD09")
    edit_fn = make_edit_fn(
        extract_fn=extractor_returning(action="add_activity", target_day=1, place_name="Museo dei Gladiatori Sommersi")
    )

    response = edit_fn("Add the Museo dei Gladiatori Sommersi", trip)

    assert response.status == ResponseStatus.NOT_FOUND
    assert response.trip.model_dump() == trip.model_dump()


def test_pinned_stop_refusal_is_reported():
    trip = golden_trip("GD27")
    edit_fn = make_edit_fn(
        extract_fn=extractor_returning(action="remove_activity", target_day=1, target_place="Pantheon")
    )

    response = edit_fn("Remove the Pantheon", trip)

    assert response.status == ResponseStatus.UNREALISTIC
    assert "pinned" in response.message
    assert response.trip.model_dump() == trip.model_dump()


def test_question_back_when_day_is_missing():
    trip = golden_trip("GD28")
    edit_fn = make_edit_fn(extract_fn=extractor_returning(action="add_activity", category="museums"))

    response = edit_fn("Add a museum", trip)

    assert response.status == ResponseStatus.NEEDS_INFO


def test_no_trip_yet_asks_for_a_trip_first():
    def never_called(user_message, existing_trip):
        raise AssertionError("extractor should not run without a trip")

    response = make_edit_fn(extract_fn=never_called)("Make Day 2 relaxed", None)

    assert response.status == ResponseStatus.NEEDS_INFO
    assert response.trip is None


def test_bad_extraction_keeps_trip_and_asks_again():
    trip = golden_trip("GD27")

    def broken_extract(user_message, existing_trip):
        raise ValueError("invalid JSON")

    response = make_edit_fn(extract_fn=broken_extract)("do something", trip)

    assert response.status == ResponseStatus.NEEDS_INFO
    assert response.trip == trip


def test_injected_tools_are_used():
    trip = golden_trip("GD27")
    calls = []

    from src.places.place_service import search_places
    from src.validation.day_validator import validate_day

    def search(*args, **kwargs):
        calls.append("search")
        return search_places(*args, **kwargs)

    def validate(*args, **kwargs):
        calls.append("validate")
        return validate_day(*args, **kwargs)

    edit_fn = make_edit_fn(
        extract_fn=extractor_returning(action="replace_activity", target_day=1, target_place="Galleria Borghese",
                                       category="museums"),
        search_fn=search,
        validate_day_fn=validate,
    )
    response = edit_fn("Swap Galleria Borghese", trip)

    assert response.status == ResponseStatus.OK
    assert "search" in calls and "validate" in calls
