import json
from pathlib import Path

import pytest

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
    edit_fn = make_edit_fn(extract_fn=extractor_returning(action="replace_activity", indoor=True))

    response = edit_fn("Replace something with an indoor place", trip)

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


def test_day_guessed_by_the_model_is_ignored():
    trip = golden_trip("GD28")
    trip.days[0].activities.append(trip.days[0].activities[2].model_copy(update={
        "provider_id": "node/301361919", "name": 'Statua "parlante" di Pasquino',
        "start": "15:00", "end": "15:10",
    })) 
    edit_fn = make_edit_fn(
        extract_fn=extractor_returning(action="add_activity", target_day=1, place_name="Museo di Roma")
    )

    response = edit_fn("Add the Museo di Roma", trip)

    assert response.status == ResponseStatus.OK
    assert "Museo di Roma" in [a.name for a in response.trip.days[1].activities]


@pytest.mark.parametrize("message", [
    "Add the Museo di Roma to Day 1",
    "add the museo di roma to day1",
    "Add the Museo di Roma on the first day",
    "Add the Museo di Roma to day one",
])
def test_day_written_by_the_user_is_kept(message):
    trip = golden_trip("GD28")
    trip.days[0].activities.append(trip.days[0].activities[2].model_copy(update={
        "provider_id": "node/301361919", "name": 'Statua "parlante" di Pasquino',
        "start": "15:00", "end": "15:10",
    })) 
    edit_fn = make_edit_fn(
        extract_fn=extractor_returning(action="add_activity", target_day=1, place_name="Museo di Roma")
    )

    response = edit_fn(message, trip)

    assert response.status == ResponseStatus.UNREALISTIC
    assert "Day 1 already has 4 stops" in response.message


def test_place_name_the_model_forgot_is_taken_from_the_message():
    trip = golden_trip("GD28")
    edit_fn = make_edit_fn(extract_fn=extractor_returning(action="add_activity", target_day=1, target_slot="afternoon"))

    response = edit_fn("Add the Museo di Roma to Day 1 in the afternoon", trip)

    assert response.status == ResponseStatus.OK
    assert "added Museo di Roma" in response.message


def test_place_already_in_trip_is_not_used_as_the_new_place():
    trip = golden_trip("GD27")
    edit_fn = make_edit_fn(extract_fn=extractor_returning(
        action="replace_activity", target_day=1, target_place="Galleria Borghese"
    ))

    response = edit_fn("Replace Galleria Borghese on Day 1 with Museo di Roma", trip)

    assert response.status == ResponseStatus.OK
    assert "Galleria Borghese (11:30–13:30) → Museo di Roma" in response.message


def test_city_places_are_searched_once():
    trip = golden_trip("GD27")
    calls = []

    from src.places.place_service import search_places

    def counting_search(*args, **kwargs):
        calls.append((args, kwargs))
        return search_places(*args, **kwargs)

    edit_fn = make_edit_fn(
        extract_fn=extractor_returning(action="add_activity", target_day=1, place_name="Museo di Roma"),
        search_fn=counting_search,
    )
    edit_fn("Add Museo di Roma to Day 1", trip)

    assert len(calls) == 1


@pytest.mark.parametrize("fields", [
    dict(action="add_activity", target_day=1, target_slot="afternoon",
         category="museums", indoor=True, near_place="Pantheon"),
    dict(action="add_activity", target_day=1, target_slot="afternoon"),
])
def test_landmark_is_not_added_as_the_new_place(fields):
    trip = golden_trip("GD28")
    edit_fn = make_edit_fn(extract_fn=extractor_returning(**fields))

    response = edit_fn("Add an indoor museum near the Pantheon to the afternoon of Day 1.", trip)

    added = [a.name for a in response.trip.days[0].activities]
    assert "Pantheon" not in added


def test_landmark_words_are_skipped_when_guessing_a_name():
    from src.agent.edit_handler import find_named_place
    from src.places.place_service import search_places

    trip = golden_trip("GD28")
    places = search_places("Rome")

    assert find_named_place("Add a museum near the Pantheon", places, trip) is None
    assert find_named_place("Add a museum next to Piazza Navona", places, trip) is None
    assert find_named_place("Add the Pantheon to Day 1", places, trip) == "Pantheon"

def test_name_is_taken_even_when_the_model_sets_indoor_false():
    trip = golden_trip("GD28")
    edit_fn = make_edit_fn(extract_fn=extractor_returning(action="add_activity", target_day=2, indoor=False))

    response = edit_fn("Add Vatican Museums on Day 2", trip)

    assert "Vatican Museums" in [a.name for a in response.trip.days[1].activities]


def test_description_in_place_name_is_searched_as_a_category():
    trip = golden_trip("GD28")
    edit_fn = make_edit_fn(extract_fn=extractor_returning(
        action="add_activity", target_day=1, target_slot="afternoon",
        place_name="indoor museum", near_place="Pantheon",
    ))

    response = edit_fn("Add an indoor museum near the Pantheon to the afternoon of Day 1.", trip)

    assert response.status.value == "ok"
    added = [a.name for a in response.trip.days[0].activities]
    assert "Pantheon" not in added
    assert len(added) == len(trip.days[0].activities) + 1


def test_unknown_proper_name_is_still_not_found():
    trip = golden_trip("GD28")
    edit_fn = make_edit_fn(extract_fn=extractor_returning(
        action="add_activity", target_day=1, place_name="Museo dei Gladiatori Sommersi",
    ))

    response = edit_fn("Add Museo dei Gladiatori Sommersi to Day 1", trip)

    assert response.status.value == "not_found"


# Week 12 audit, bugs 3 and 4: the model returned category null and indoor false
@pytest.mark.parametrize("message, fields, expected", [
    ("Replace Palatine Hill with an indoor museum",
     dict(action="replace_activity", target_place="Palatine Hill", indoor=False),
     {"category": "museums", "indoor": True}),
    ("Swap Castle of the Holy Angel for a church",
     dict(action="replace_activity", target_place="Castle of the Holy Angel"),
     {"category": "religion", "indoor": None}),
    ("Replace my outdoor stop with an indoor gallery",
     dict(action="replace_activity", target_slot="afternoon"),
     {"category": "museums", "indoor": True}),
    ("Add a museum to Day 1",
     dict(action="add_activity", target_day=1, category="historic"),
     {"category": "historic", "indoor": None}),
])
def test_kind_of_place_is_read_from_the_message(message, fields, expected):
    from src.agent.edit_handler import filters_from_message

    edit = filters_from_message(EditRequest(**fields), message)

    assert {"category": edit.category, "indoor": edit.indoor} == expected


def test_replace_with_indoor_museum_adds_an_indoor_museum():
    trip = golden_trip("GD06")
    old_day = trip.days[0]
    edit_fn = make_edit_fn(extract_fn=extractor_returning(
        action="replace_activity", target_place="Palatine Hill", indoor=False,
    ))

    response = edit_fn("Replace Palatine Hill with an indoor museum", trip)

    from src.places.place_service import search_places
    by_name = {p.name: p for p in search_places("Rome")}
    old_names = {a.name for a in old_day.activities}
    added = [a.name for a in response.trip.days[0].activities if a.name not in old_names]
    assert response.status.value == "ok"
    assert added and all(by_name[n].category == "museums" and by_name[n].indoor for n in added)
