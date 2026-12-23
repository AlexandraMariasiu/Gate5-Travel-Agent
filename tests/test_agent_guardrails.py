from datetime import date

from src.agent.guardrails import enforce_allow_list, repair_day
from src.places.place_service import load_place_dataset
from src.planner.itinerary_generator import generate_itinerary
from src.schemas import Activity, Day, Pace, Place, Trip, TripRequest, ValidationIssue
from src.validation.day_validator import validate_day


def make_place(pid, name=None, *, hours_status="known", opening_hours="Mo-Su 09:00-18:00", lat=41.9, lon=12.5, minutes=60):
    return Place(
        provider="openstreetmap", provider_id=pid, name=name or f"Place {pid}",
        city="Rome", category="historic", interest_tags=["history"], lat=lat, lon=lon,
        source_url=f"https://example.com/{pid}",
        opening_hours=opening_hours if hours_status == "known" else None,
        hours_status=hours_status, est_visit_minutes=minutes, retrieved_at=date(2026, 11, 19),
    )


def make_activity(pid, name=None, start="09:00", end="10:00"):
    return Activity(provider="openstreetmap", provider_id=pid, name=name or f"Place {pid}", start=start, end=end)


def make_day(*activities, day_number=1, day_date=date(2026, 11, 24), issues=()):
    return Day(day_number=day_number, date=day_date, activities=list(activities), issues=list(issues))


def test_enforce_allow_list_drops_unverified_and_keeps_valid_unchanged():
    allowed = [make_place("A", "Colosseum")]
    valid_trip = Trip(city="Rome", days=[make_day(make_activity("A", "Colosseum"))], history=["plan_created"])
    assert enforce_allow_list(valid_trip, allowed) == (valid_trip, [])

    dirty_trip = Trip(
        city="Rome",
        days=[make_day(make_activity("A", "Colosseum", "09:00", "11:00"), make_activity("FAKE", "Invented Trattoria", "12:00", "13:00"))],
        history=["plan_created"],
    )
    cleaned, warnings = enforce_allow_list(dirty_trip, allowed)
    assert [a.provider_id for a in cleaned.days[0].activities] == ["A"]
    assert len(warnings) == 1 and "Invented Trattoria" in warnings[0]
    assert "allow_list_filtered" in cleaned.history
    assert len(dirty_trip.days[0].activities) == 2  # input not mutated


def test_repair_day_skips_repair_when_no_errors_and_preserves_warnings():
    places = [make_place("A", hours_status="unknown")]
    warn = ValidationIssue(code="NOT_ENOUGH_PLACES", severity="warning", message="Only 1 of 4 stops.")
    day = make_day(make_activity("A"), issues=[warn])
    calls = 0

    def spy(d, p, pace):
        nonlocal calls
        calls += 1
        return validate_day(d, p, pace)

    repaired, issues, notes = repair_day(day, places, Pace.BALANCED, validate_day_fn=spy)
    assert calls == 1 and notes == [] and repaired.activities == day.activities
    assert [i.code for i in issues] == ["NOT_ENOUGH_PLACES", "HOURS_NOT_VERIFIED"]
    assert [i.code for i in repaired.issues] == ["NOT_ENOUGH_PLACES", "HOURS_NOT_VERIFIED"]


def test_repair_day_shifts_opening_hours_overlap_and_walking_gap():
    places = [
        make_place("A", "Late Museum", opening_hours="Mo-Su 10:00-18:00", lat=41.90, lon=12.50),
        make_place("B", "Far Away", opening_hours="Mo-Su 09:00-19:00", lat=41.93, lon=12.50),  # ~71 min walk
    ]
    day = make_day(make_activity("A", "Late Museum", "09:00", "10:00"), make_activity("B", "Far Away", "09:45", "10:45"))

    repaired, issues, notes = repair_day(day, places, Pace.BALANCED)
    assert [i for i in issues if i.severity == "error"] == []
    assert [(a.provider_id, a.start, a.end) for a in repaired.activities] == [("A", "10:00", "11:00"), ("B", "12:11", "13:11")]
    assert any("shifted" in n for n in notes)


def test_repair_day_shifts_date_less_stop_to_known_daily_hours():
    place = make_place("A", "Late Museum", opening_hours="Mo-Su 10:00-18:00")
    day = make_day(
        make_activity("A", "Late Museum", "09:00", "10:00"),
        day_date=None,
    )

    repaired, issues, notes = repair_day(day, [place], Pace.BALANCED)

    assert [issue for issue in issues if issue.severity == "error"] == []
    assert [(activity.start, activity.end) for activity in repaired.activities] == [
        ("10:00", "11:00")
    ]
    assert any("shifted" in note for note in notes)


def test_repair_day_preserves_valid_early_morning_stop():
    places = [
        make_place("EARLY", "Early Chapel", opening_hours="Mo-Su 08:00-09:30"),
        make_place("LATE", "Late Museum", opening_hours="Mo-Su 10:00-18:00"),
    ]
    day = make_day(
        make_activity("EARLY", "Early Chapel", "08:00", "09:00"),
        make_activity("LATE", "Late Museum", "09:30", "10:30"),
    )

    repaired, issues, _ = repair_day(day, places, Pace.BALANCED)
    assert [i for i in issues if i.severity == "error"] == []
    assert [(a.provider_id, a.start, a.end) for a in repaired.activities] == [
        ("EARLY", "08:00", "09:00"),
        ("LATE", "10:00", "11:00"),
    ]


def test_repair_day_swaps_closed_place_respecting_excluded_keys():
    closed = make_place("CLOSED", "Galleria Borghese", opening_hours="Tu-Su 09:00-19:00")
    used = make_place("USED", "Colosseum", opening_hours="Mo-Su 09:00-18:00")
    open_alt = make_place("OPEN", "Pantheon", opening_hours="Mo-Sa 08:30-19:15")
    monday = make_day(make_activity("CLOSED", "Galleria Borghese"), day_number=2, day_date=date(2026, 11, 23))

    repaired, issues, notes = repair_day(monday, [closed, used, open_alt], Pace.RELAXED, excluded_keys={("openstreetmap", "USED")})
    assert [i for i in issues if i.severity == "error"] == []
    assert [a.provider_id for a in repaired.activities] == ["OPEN"]
    assert any("swapped" in n and "Pantheon" in n for n in notes)


def test_repair_day_drops_unfixable_stop_when_no_replacement_exists():
    closed = make_place("CLOSED", "Galleria Borghese", opening_hours="Tu-Su 09:00-19:00")
    monday = make_day(make_activity("CLOSED", "Galleria Borghese"), day_date=date(2026, 11, 23))

    repaired, issues, notes = repair_day(monday, [closed], Pace.RELAXED)
    assert [i for i in issues if i.severity == "error"] == []
    assert repaired.activities == [] and any("dropped" in n for n in notes)


def test_repair_day_trims_duplicates_and_pace_limit():
    places = [make_place(str(i), f"Stop {i}") for i in range(5)]
    day = make_day(
        make_activity("0", "Stop 0", "09:00", "09:30"),
        make_activity("0", "Stop 0", "10:00", "10:30"),
        make_activity("1", "Stop 1", "11:00", "11:30"),
        make_activity("2", "Stop 2", "12:00", "12:30"),
        make_activity("3", "Stop 3", "13:00", "13:30"),
    )

    repaired, issues, notes = repair_day(day, places, Pace.RELAXED)
    assert [i for i in issues if i.severity == "error"] == []
    assert [a.provider_id for a in repaired.activities] == ["0", "1", "2"]
    assert any("duplicate" in n for n in notes) and any("pace limit" in n for n in notes)


def test_repair_day_runs_at_most_one_repair_and_warns_if_unresolved():
    places = [make_place("A", "Colosseum")]
    day = make_day(make_activity("A", "Colosseum"))
    calls = 0

    def stubborn(_d, _p, _pace):
        nonlocal calls
        calls += 1
        return [ValidationIssue(code="CUSTOM_FAILURE", severity="error", activity_index=0, message="Forced failure.")]

    repaired, issues, notes = repair_day(day, places, Pace.BALANCED, validate_day_fn=stubborn)
    assert calls == 2 and repaired.activities == []
    assert [i.code for i in issues] == ["CUSTOM_FAILURE"]
    assert any("unresolved validation issue" in n for n in notes)


def test_repair_day_fixes_real_rome_itinerary_opening_hours():
    dataset = load_place_dataset()
    trip = generate_itinerary(
        TripRequest(city="Rome", days=3, start_date=date(2026, 11, 24), interests=["history", "art"], pace=Pace.BALANCED),
        dataset.places,
    )
    used_keys: set[tuple[str, str]] = set()
    for day in trip.days:
        repaired, issues, _ = repair_day(day, dataset.places, trip.pace, excluded_keys=used_keys)
        assert [i for i in issues if i.severity == "error"] == []
        for act in repaired.activities:
            key = (act.provider.value, act.provider_id)
            assert key not in used_keys
            used_keys.add(key)
