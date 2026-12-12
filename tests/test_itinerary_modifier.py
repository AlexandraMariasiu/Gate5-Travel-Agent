import json
from pathlib import Path

import pytest

import src.planner.itinerary_modifier as modifier
from src.places.geo import walking_time_minutes
from src.places.place_service import search_places
from src.planner.itinerary_modifier import modify_trip, verify_edit_locality
from src.schemas import EditRequest, Trip, ValidationIssue
from src.validation.day_validator import validate_day

GOLDEN_PATH = Path(__file__).resolve().parent / "golden_dataset.json"
ROME = {(p.provider.value, p.provider_id): p for p in search_places("Rome")}


def golden_trip(test_id: str) -> Trip:
    with GOLDEN_PATH.open(encoding="utf-8") as file:
        cases = json.load(file)["cases"]
    case = next(c for c in cases if c["test_id"] == test_id)
    return Trip.model_validate(case["context"]["existing_trip"])


def day(trip: Trip, number: int):
    return next(d for d in trip.days if d.day_number == number)


def dump(trip_day):
    return [a.model_dump() for a in trip_day.activities]


def place_of(activity):
    return ROME.get((activity.provider.value, activity.provider_id))


def errors(trip_day, pace):
    issues = validate_day(trip_day, list(ROME.values()), pace)
    return {(i.code, i.activity_index) for i in issues if i.severity == "error"}



def test_gd06_replaces_afternoon_outdoor_stop_with_indoor_place():
    trip = golden_trip("GD06")
    edit = EditRequest(action="replace_activity", target_day=2, target_slot="afternoon", indoor=True)

    result = modify_trip(trip, edit)

    assert result.status == "applied"
    new_day2 = day(result.trip, 2)
    assert dump(day(result.trip, 1)) == dump(day(trip, 1))
    assert dump(new_day2)[:2] == dump(day(trip, 2))[:2]
    assert "Trastevere" not in [a.name for a in new_day2.activities]
    replacement = place_of(new_day2.activities[2])
    assert replacement is not None and replacement.indoor is True
    assert errors(new_day2, trip.pace) == set()
    assert "Trastevere" in result.summary and "→" in result.summary


def test_gd07_relaxes_busy_day_without_touching_day_1():
    trip = golden_trip("GD07")
    edit = EditRequest(action="change_pace", target_day=2, new_pace="relaxed")

    result = modify_trip(trip, edit)

    assert result.status == "applied"
    new_day2 = day(result.trip, 2)
    assert dump(day(result.trip, 1)) == dump(day(trip, 1))
    assert len(result.trip.days) == 2
    assert 1 <= len(new_day2.activities) <= 3
    assert all(place_of(a) is not None for a in new_day2.activities)
    assert errors(new_day2, "relaxed") == set()
    assert "Removed:" in result.summary


def test_gd09_unknown_place_is_not_added_and_trip_is_unchanged():
    trip = golden_trip("GD09")
    edit = EditRequest(action="add_activity", target_day=1, place_name="Museo dei Gladiatori Sommersi")

    result = modify_trip(trip, edit)

    assert result.status == "not_found"
    assert result.trip.model_dump() == trip.model_dump()
    assert "Museo dei Gladiatori Sommersi" in result.summary
    assert "couldn't find" in result.summary
    # suggestions, if any, are real places from the dataset
    names = {p.name for p in ROME.values()}
    suggested = result.summary.split("Similar verified places: ")[-1].rstrip(".").split(", ")
    assert all(name in names for name in suggested)


def test_gd27_swaps_museum_and_keeps_pinned_pantheon():
    trip = golden_trip("GD27")
    edit = EditRequest(action="replace_activity", target_day=1, target_place="Galleria Borghese", category="museums")

    result = modify_trip(trip, edit)

    assert result.status == "applied"
    new_day1 = day(result.trip, 1)
    assert dump(new_day1)[:2] == dump(day(trip, 1))[:2]  # pinned Pantheon + Piazza Navona
    assert new_day1.activities[0].pinned is True
    assert dump(day(result.trip, 2)) == dump(day(trip, 2))
    replacement = place_of(new_day1.activities[2])
    assert replacement.category == "museums"
    assert replacement.name not in ("Galleria Borghese", "Galleria Spada")
    assert errors(new_day1, trip.pace) == set()


def test_gd28_adds_indoor_museum_near_pantheon_in_the_afternoon():
    trip = golden_trip("GD28")
    edit = EditRequest(
        action="add_activity", target_day=1, target_slot="afternoon",
        category="museums", indoor=True, near_place="Pantheon",
    )

    result = modify_trip(trip, edit)

    assert result.status == "applied"
    old_day1, new_day1 = day(trip, 1), day(result.trip, 1)
    assert dump(new_day1)[:3] == dump(old_day1)
    assert dump(day(result.trip, 2)) == dump(day(trip, 2))
    assert len(new_day1.activities) == 4
    added = new_day1.activities[3]
    place = place_of(added)
    assert place.indoor is True and place.category == "museums"
    assert place.name != "Galleria Colonna"
    walk = walking_time_minutes(place_of(old_day1.activities[-1]), place)
    assert modifier._minutes(added.start) >= modifier._minutes("13:45") + walk
    assert errors(new_day1, trip.pace) <= errors(old_day1, trip.pace)



def test_pinned_stop_cannot_be_replaced():
    trip = golden_trip("GD27")
    edit = EditRequest(action="replace_activity", target_day=1, target_place="Pantheon")

    result = modify_trip(trip, edit)

    assert result.status == "rejected"
    assert "pinned" in result.summary
    assert result.trip.model_dump() == trip.model_dump()


def test_pinned_stop_cannot_be_removed():
    trip = golden_trip("GD27")
    edit = EditRequest(action="remove_activity", target_day=1, target_place="Pantheon")

    result = modify_trip(trip, edit)

    assert result.status == "rejected"
    assert result.trip.model_dump() == trip.model_dump()


def test_remove_unpinned_stop_keeps_the_rest():
    trip = golden_trip("GD27")
    edit = EditRequest(action="remove_activity", target_day=1, target_place="Piazza Navona")

    result = modify_trip(trip, edit)

    assert result.status == "applied"
    names = [a.name for a in day(result.trip, 1).activities]
    assert names == ["Pantheon", "Galleria Borghese"]
    assert dump(day(result.trip, 2)) == dump(day(trip, 2))
    assert "removed Piazza Navona" in result.summary


def test_change_pace_keeps_pinned_stop_at_same_time():
    trip = golden_trip("GD07")
    trip.days[1].activities[3].pinned = True 
    pinned = trip.days[1].activities[3].model_dump()

    result = modify_trip(trip, EditRequest(action="change_pace", target_day=2, new_pace="relaxed"))

    assert result.status == "applied"
    assert pinned in dump(day(result.trip, 2))
    assert len(day(result.trip, 2).activities) <= 3


def test_locality_guard_accepts_change_on_target_day_only():
    old = golden_trip("GD27")
    new = old.model_copy(deep=True)
    new.days[0].activities[1].start = "10:20"

    assert verify_edit_locality(old, new, target_day=1) == []


def test_locality_guard_catches_change_on_other_day():
    old = golden_trip("GD27")
    new = old.model_copy(deep=True)
    new.days[1].activities[0].start = "09:10"

    problems = verify_edit_locality(old, new, target_day=1)

    assert any("Day 2" in p for p in problems)


def test_locality_guard_catches_pinned_change_on_target_day():
    old = golden_trip("GD27")
    new = old.model_copy(deep=True)
    new.days[0].activities[0].start = "09:45"

    problems = verify_edit_locality(old, new, target_day=1)

    assert any("pinned stop Pantheon" in p for p in problems)


def test_locality_guard_catches_added_day():
    old = golden_trip("GD09")
    new = old.model_copy(deep=True)
    new.days.append(new.days[0].model_copy(update={"day_number": 2}))

    assert verify_edit_locality(old, new, target_day=1)


def test_modify_trip_rejects_edit_that_breaks_locality(monkeypatch):
    trip = golden_trip("GD27")

    def bad_action(trip_day, edit, ctx):
        changed = trip_day.model_copy(deep=True)
        changed.activities[0].start = "09:40"  
        return changed, "bad edit"

    monkeypatch.setitem(modifier.ACTIONS, modifier.EditAction.REMOVE_ACTIVITY, bad_action)
    result = modify_trip(trip, EditRequest(action="remove_activity", target_day=1, target_place="Piazza Navona"))

    assert result.status == "rejected"
    assert result.trip.model_dump() == trip.model_dump()
    assert any("Edit-locality guard" in w for w in result.warnings)



def test_history_records_the_edit():
    trip = golden_trip("GD27")
    result = modify_trip(trip, EditRequest(action="remove_activity", target_day=1, target_place="Piazza Navona"))

    assert result.trip.history == trip.history + ["remove_activity: day 1"]
    assert "remove_activity: day 1" not in trip.history  # the old trip is not mutated


def test_unknown_day_is_rejected():
    trip = golden_trip("GD09")
    result = modify_trip(trip, EditRequest(action="change_pace", target_day=3, new_pace="relaxed"))

    assert result.status == "rejected"
    assert "Day 3" in result.summary


def test_missing_day_on_multi_day_trip_asks_which_day():
    trip = golden_trip("GD28")
    result = modify_trip(trip, EditRequest(action="replace_activity", indoor=True))

    assert result.status == "needs_info"
    assert "Which day" in result.summary


def test_add_is_refused_when_day_is_full_for_the_pace():
    trip = golden_trip("GD07")  # Day 2 has 7 stops, intensive allows 5
    result = modify_trip(trip, EditRequest(action="add_activity", target_day=2, category="museums"))

    assert result.status == "rejected"
    assert result.trip.model_dump() == trip.model_dump()


def test_already_planned_place_is_not_added_twice():
    trip = golden_trip("GD28")
    result = modify_trip(trip, EditRequest(action="add_activity", target_day=1, place_name="Vatican Museums"))

    assert result.status == "rejected"
    assert "Vatican Museums is already in your trip: Day 2, 09:00–12:00." in result.summary


def test_candidates_that_fail_validation_are_skipped():
    trip = golden_trip("GD06")
    calls = []

    def strict_validator(trip_day, places, pace):
        calls.append(1)
        bad = [
            ValidationIssue(code="OUTSIDE_OPENING_HOURS", severity="error", activity_index=i, message="closed")
            for i, a in enumerate(trip_day.activities)
            if a.name == "Cloisters of Bramante"
        ]
        return bad

    edit = EditRequest(action="replace_activity", target_day=2, target_slot="afternoon", indoor=True)
    result = modify_trip(trip, edit, validate_day_fn=strict_validator)

    assert result.status == "applied"
    assert calls
    assert "Cloisters of Bramante" not in [a.name for a in day(result.trip, 2).activities]


def test_no_valid_candidate_keeps_trip_unchanged():
    trip = golden_trip("GD06")

    def always_closed(trip_day, places, pace):
        return [
            ValidationIssue(code="OUTSIDE_OPENING_HOURS", severity="error", activity_index=i, message="closed")
            for i, a in enumerate(trip_day.activities)
            if a.name != "Vatican Museums" and a.name != "Saint Peter's Basilica" and a.name != "Trastevere"
        ]

    edit = EditRequest(action="replace_activity", target_day=2, target_slot="afternoon", indoor=True)
    result = modify_trip(trip, edit, validate_day_fn=always_closed)

    assert result.status == "rejected"
    assert result.trip.model_dump() == trip.model_dump()


def test_search_fn_is_used_for_candidates():
    trip = golden_trip("GD06")
    only = ROME[("openstreetmap", "node/656829698")]  # Museo di Roma

    def fake_search(city, interests=None, **filters):
        if not filters and not interests:
            return list(ROME.values())
        return [only]

    edit = EditRequest(action="replace_activity", target_day=2, target_slot="afternoon", indoor=True)
    result = modify_trip(trip, edit, search_fn=fake_search)

    assert result.status == "applied"
    assert day(result.trip, 2).activities[2].name == "Museo di Roma"


def test_new_stop_with_unknown_hours_gets_note():
    trip = golden_trip("GD09")
    result = modify_trip(trip, EditRequest(action="add_activity", target_day=1, place_name="Piazza Navona"))

    assert result.status == "applied"
    added = [a for a in day(result.trip, 1).activities if a.name == "Piazza Navona"][0]
    assert added.note == "hours not verified"


@pytest.mark.parametrize("name", ["galleria borghese", "Borghese"])
def test_target_place_matches_case_and_partial_names(name):
    trip = golden_trip("GD27")
    result = modify_trip(trip, EditRequest(action="remove_activity", target_day=1, target_place=name))

    assert result.status == "applied"
    assert "Galleria Borghese" not in [a.name for a in day(result.trip, 1).activities]


@pytest.mark.parametrize(
    "test_id, edit",
    [
        ("GD06", dict(action="replace_activity", target_day=2, target_slot="afternoon", indoor=True)),
        ("GD07", dict(action="change_pace", target_day=2, new_pace="relaxed")),
        ("GD27", dict(action="replace_activity", target_day=1, target_place="Galleria Borghese", category="museums")),
        ("GD28", dict(action="add_activity", target_day=1, target_slot="afternoon",
                      category="museums", indoor=True, near_place="Pantheon")),
    ],
)
def test_edit_fits_the_mcp_tool_call_limit(test_id, edit):
    calls = []

    def counting_search(*args, **kwargs):
        calls.append("search")
        return search_places(*args, **kwargs)

    def counting_validate(*args, **kwargs):
        calls.append("validate")
        return validate_day(*args, **kwargs)

    result = modify_trip(
        golden_trip(test_id), EditRequest(**edit),
        search_fn=counting_search, validate_day_fn=counting_validate,
    )

    assert result.status == "applied"
    assert calls.count("validate") <= modifier.MAX_VALIDATIONS
    assert len(calls) <= 8


@pytest.mark.parametrize("category", ["museum", "indoor museum"])
def test_singular_category_from_the_model_still_matches(category):
    trip = golden_trip("GD28")
    edit = EditRequest(
        action="add_activity", target_day=1, target_slot="afternoon",
        category=category, indoor=True, near_place="Pantheon",
    )

    result = modify_trip(trip, edit)

    assert result.status == "applied"
    assert place_of(day(result.trip, 1).activities[3]).category == "museums"


def test_change_pace_refuses_when_pinned_stops_exceed_the_pace():
    trip = golden_trip("GD06")
    for activity in trip.days[1].activities:
        activity.pinned = True
    trip.days[1].activities.append(trip.days[0].activities[2].model_copy(update={
        "start": "17:00", "end": "17:30", "pinned": True,
    }))

    result = modify_trip(trip, EditRequest(action="change_pace", target_day=2, new_pace="relaxed"))

    assert result.status == "rejected"
    assert "4 pinned stops" in result.summary and "Unpin" in result.summary
    assert result.trip.model_dump() == trip.model_dump()


def test_change_pace_says_so_when_day_already_fits():
    trip = golden_trip("GD27")
    palatine = trip.days[1].activities[1]
    palatine.start, palatine.end = "11:45", "13:45"  # 45-minute break after the Colosseum
    result = modify_trip(trip, EditRequest(action="change_pace", target_day=2, new_pace="relaxed"))

    assert result.status == "applied"
    assert "already fits a relaxed pace" in result.summary
    assert result.trip.days[1].activities == trip.days[1].activities


def test_named_place_that_is_closed_explains_its_hours():
    trip = golden_trip("GD09")  # Day 1 is Tuesday; the Bersaglieri museum opens Mo, We, Fr mornings
    edit = EditRequest(action="add_activity", target_day=1, place_name="Museo Storico dei Bersaglieri")

    result = modify_trip(trip, edit)

    assert result.status == "rejected"
    assert "Museo Storico dei Bersaglieri doesn't fit Day 1" in result.summary
    assert "Mo,We,Fr 09:00-13:00" in result.summary
    assert result.trip.model_dump() == trip.model_dump()


def test_add_without_day_uses_first_day_where_it_fits():
    trip = golden_trip("GD28")
    trip.days[0].activities.append(trip.days[0].activities[2].model_copy(update={
        "provider_id": "node/301361919", "name": 'Statua "parlante" di Pasquino',
        "start": "15:00", "end": "15:10",
    }))  # Day 1 is now full (4 stops, balanced)

    result = modify_trip(trip, EditRequest(action="add_activity", place_name="Museo di Roma"))

    assert result.status == "applied"
    assert result.target_day == 2
    assert "Museo di Roma" in [a.name for a in day(result.trip, 2).activities]
    assert dump(day(result.trip, 1)) == dump(day(trip, 1))
    assert result.summary.startswith("Day 2: added Museo di Roma")


def test_add_without_day_explains_when_no_day_fits():
    trip = golden_trip("GD27")  # Day 1 Tuesday, Day 2 Wednesday 09:00-13:15
    result = modify_trip(trip, EditRequest(action="add_activity", place_name="Galleria Colonna"))

    assert result.status == "rejected"
    assert result.summary.startswith("I couldn't fit it into any day.")
    assert result.trip.model_dump() == trip.model_dump()


def test_add_without_day_unknown_place_is_not_found():
    trip = golden_trip("GD28")
    result = modify_trip(trip, EditRequest(action="add_activity", place_name="Museo dei Gladiatori Sommersi"))

    assert result.status == "not_found"


def test_vague_add_asks_which_place():
    trip = golden_trip("GD27")
    result = modify_trip(trip, EditRequest(action="add_activity", target_day=1))

    assert result.status == "needs_info"
    assert "Which place" in result.summary
    assert result.trip.model_dump() == trip.model_dump()


def test_add_without_day_when_every_day_is_full():
    trip = golden_trip("GD07")  # intensive: Day 2 has 7 stops; fill Day 1 to 5
    extra = [("node/301361919", 'Statua "parlante" di Pasquino'), ("way/24098531", "Spanish Steps")]
    for index, (pid, name) in enumerate(extra):
        trip.days[0].activities.append(trip.days[0].activities[0].model_copy(update={
            "provider_id": pid, "name": name, "start": f"1{3 + index}:00", "end": f"1{3 + index}:10",
        }))

    result = modify_trip(trip, EditRequest(action="add_activity", place_name="Museo di Roma"))

    assert result.status == "rejected"
    assert result.summary.startswith("Every day already has 5 stops")


# Seen in the app: with no category, the landmark (distance 0) was the first indoor candidate
def test_landmark_itself_is_never_added_for_near_requests():
    trip = golden_trip("GD28")
    edit = EditRequest(action="add_activity", target_day=1, target_slot="afternoon",
                       indoor=True, near_place="Pantheon")

    result = modify_trip(trip, edit)

    assert result.status == "applied"
    added = [a.name for a in day(result.trip, 1).activities]
    assert "Pantheon" not in added
    assert len(added) == len(day(trip, 1).activities) + 1
