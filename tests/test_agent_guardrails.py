from datetime import date

from src.agent.guardrails import enforce_allow_list, repair_day
from src.places.place_service import load_place_dataset
from src.planner.itinerary_generator import generate_itinerary
from src.schemas import Activity, Day, Pace, Place, Trip, TripRequest, ValidationIssue
from src.validation.day_validator import validate_day


def make_place(
    provider_id: str,
    name: str | None = None,
    *,
    hours_status: str = "known",
    opening_hours: str | None = "Mo-Su 09:00-18:00",
    lat: float = 41.9,
    lon: float = 12.5,
    minutes: int = 60,
) -> Place:
    return Place(
        provider="openstreetmap",
        provider_id=provider_id,
        name=name or f"Place {provider_id}",
        city="Rome",
        category="historic",
        interest_tags=["history"],
        lat=lat,
        lon=lon,
        source_url=f"https://example.com/{provider_id}",
        opening_hours=opening_hours if hours_status == "known" else None,
        hours_status=hours_status,
        est_visit_minutes=minutes,
        retrieved_at=date(2026, 11, 19),
    )


def make_activity(provider_id: str, name: str | None = None, start: str = "09:00", end: str = "10:00") -> Activity:
    return Activity(
        provider="openstreetmap",
        provider_id=provider_id,
        name=name or f"Place {provider_id}",
        start=start,
        end=end,
    )


def test_enforce_allow_list_drops_unverified_places_without_mutating_input():
    allowed = [make_place("A", "Colosseum")]
    trip = Trip(
        city="Rome",
        days=[
            Day(
                day_number=1,
                activities=[
                    make_activity("A", "Colosseum", "09:00", "11:00"),
                    make_activity("FAKE", "Invented Trattoria", "12:00", "13:00"),
                ],
            )
        ],
        history=["plan_created"],
    )

    cleaned, warnings = enforce_allow_list(trip, allowed)

    assert [a.provider_id for a in cleaned.days[0].activities] == ["A"]
    assert len(warnings) == 1
    assert "Invented Trattoria" in warnings[0]
    assert "allow_list_filtered" in cleaned.history
    # Original trip was not mutated
    assert len(trip.days[0].activities) == 2


def test_enforce_allow_list_keeps_valid_trip_untouched():
    allowed = [make_place("A", "Colosseum")]
    trip = Trip(
        city="Rome",
        days=[Day(day_number=1, activities=[make_activity("A", "Colosseum")])],
        history=["plan_created"],
    )

    cleaned, warnings = enforce_allow_list(trip, allowed)

    assert cleaned == trip
    assert warnings == []


def test_repair_day_returns_immediately_when_no_errors():
    places = [make_place("A", hours_status="unknown")]
    day = Day(day_number=1, date=date(2026, 11, 24), activities=[make_activity("A")])

    calls = 0

    def spy_validator(d, p, pace):
        nonlocal calls
        calls += 1
        return validate_day(d, p, pace)

    repaired, issues, notes = repair_day(day, places, Pace.BALANCED, validate_day_fn=spy_validator)

    assert calls == 1
    assert [i.code for i in issues] == ["HOURS_NOT_VERIFIED"]
    assert notes == []
    assert repaired.activities == day.activities


def test_repair_day_shifts_stop_into_known_opening_hours():
    places = [
        make_place("A", "Late Museum", opening_hours="Mo-Su 10:00-18:00", minutes=60),
        make_place("B", "Nearby Square", opening_hours="Mo-Su 09:00-19:00", lat=41.9002, minutes=45),
    ]
    day = Day(
        day_number=1,
        date=date(2026, 11, 24),
        activities=[
            make_activity("A", "Late Museum", "09:00", "10:00"),
            make_activity("B", "Nearby Square", "10:30", "11:15"),
        ],
    )

    repaired, issues, notes = repair_day(day, places, Pace.BALANCED)

    assert [i for i in issues if i.severity == "error"] == []
    assert [a.provider_id for a in repaired.activities] == ["A", "B"]
    assert repaired.activities[0].start == "10:00"
    assert repaired.activities[0].end == "11:00"
    assert repaired.activities[1].start >= "11:30"
    assert any("shifted" in note for note in notes)


def test_repair_day_swaps_closed_place_with_open_alternative_respecting_excluded_keys():
    closed_monday = make_place("CLOSED", "Galleria Borghese", opening_hours="Tu-Su 09:00-19:00")
    used_other_day = make_place("USED", "Colosseum", opening_hours="Mo-Su 09:00-18:00")
    open_alternative = make_place("OPEN", "Pantheon", opening_hours="Mo-Sa 08:30-19:15")
    day = Day(
        day_number=2,
        date=date(2026, 11, 23),  # Monday
        activities=[make_activity("CLOSED", "Galleria Borghese", "09:00", "10:00")],
    )

    repaired, issues, notes = repair_day(
        day,
        [closed_monday, used_other_day, open_alternative],
        Pace.RELAXED,
        excluded_keys={("openstreetmap", "USED")},
    )

    assert [i for i in issues if i.severity == "error"] == []
    assert [a.provider_id for a in repaired.activities] == ["OPEN"]
    assert any("swapped" in note and "Pantheon" in note for note in notes)


def test_repair_day_drops_unfixable_stop_when_no_replacement_exists():
    closed_monday = make_place("CLOSED", "Galleria Borghese", opening_hours="Tu-Su 09:00-19:00")
    day = Day(
        day_number=1,
        date=date(2026, 11, 23),  # Monday
        activities=[make_activity("CLOSED", "Galleria Borghese", "09:00", "10:00")],
    )

    repaired, issues, notes = repair_day(day, [closed_monday], Pace.RELAXED)

    assert [i for i in issues if i.severity == "error"] == []
    assert repaired.activities == []
    assert any("dropped" in note for note in notes)


def test_repair_day_fixes_overlap_and_insufficient_walking_time():
    places = [
        make_place("A", "Start", lat=41.90, lon=12.50, minutes=60),
        make_place("B", "Far Away", lat=41.93, lon=12.50, minutes=60),  # ~71 min walk
    ]
    day = Day(
        day_number=1,
        date=date(2026, 11, 24),
        activities=[
            make_activity("A", "Start", "09:00", "10:00"),
            make_activity("B", "Far Away", "09:45", "10:45"),  # overlaps AND too close
        ],
    )

    repaired, issues, notes = repair_day(day, places, Pace.BALANCED)

    assert [i for i in issues if i.severity == "error"] == []
    assert [a.provider_id for a in repaired.activities] == ["A", "B"]
    assert repaired.activities[0].end == "10:00"
    assert repaired.activities[1].start == "11:11"
    assert any("shifted" in note for note in notes)


def test_repair_day_trims_pace_limit_and_duplicates():
    places = [make_place(str(i), f"Stop {i}") for i in range(5)]
    day = Day(
        day_number=1,
        date=date(2026, 11, 24),
        activities=[
            make_activity("0", "Stop 0", "09:00", "09:30"),
            make_activity("0", "Stop 0", "10:00", "10:30"),  # duplicate
            make_activity("1", "Stop 1", "11:00", "11:30"),
            make_activity("2", "Stop 2", "12:00", "12:30"),
            make_activity("3", "Stop 3", "13:00", "13:30"),  # exceeds relaxed limit (3)
        ],
    )

    repaired, issues, notes = repair_day(day, places, Pace.RELAXED)

    assert [i for i in issues if i.severity == "error"] == []
    assert [a.provider_id for a in repaired.activities] == ["0", "1", "2"]
    assert any("duplicate" in note for note in notes)
    assert any("pace limit" in note for note in notes)


def test_repair_day_runs_at_most_one_repair_and_reports_unresolved_errors():
    places = [make_place("A", "Colosseum")]
    day = Day(day_number=1, date=date(2026, 11, 24), activities=[make_activity("A", "Colosseum")])
    calls = 0

    def stubborn_validator(_day, _places, _pace):
        nonlocal calls
        calls += 1
        return [
            ValidationIssue(
                code="CUSTOM_FAILURE",
                severity="error",
                activity_index=0,
                message="Forced failure for testing.",
            )
        ]

    repaired, issues, notes = repair_day(
        day,
        places,
        Pace.BALANCED,
        validate_day_fn=stubborn_validator,
    )

    assert calls == 2  # initial validation + single re-validation
    assert repaired.activities == []
    assert [i.code for i in issues] == ["CUSTOM_FAILURE"]
    assert any("unresolved validation issue" in note for note in notes)


def test_repair_day_preserves_generator_warnings_like_not_enough_places():
    places = [make_place("A", "Colosseum")]
    day = Day(
        day_number=1,
        date=date(2026, 11, 24),
        activities=[make_activity("A", "Colosseum")],
        issues=[
            ValidationIssue(
                code="NOT_ENOUGH_PLACES",
                severity="warning",
                message="Only 1 of 4 stops could be planned.",
            )
        ],
    )

    repaired, _, _ = repair_day(day, places, Pace.BALANCED)

    assert [i.code for i in repaired.issues] == ["NOT_ENOUGH_PLACES"]


def test_repair_day_fixes_real_rome_itinerary_opening_hours_errors():
    dataset = load_place_dataset()
    trip = generate_itinerary(
        TripRequest(
            city="Rome",
            days=3,
            start_date=date(2026, 11, 24),
            interests=["history", "art"],
            pace=Pace.BALANCED,
        ),
        dataset.places,
    )

    used_keys: set[tuple[str, str]] = set()
    for day in trip.days:
        repaired_day, issues, _ = repair_day(
            day,
            dataset.places,
            trip.pace,
            excluded_keys=used_keys,
        )
        assert [i for i in issues if i.severity == "error"] == []
        for activity in repaired_day.activities:
            key = (activity.provider.value, activity.provider_id)
            assert key not in used_keys
            used_keys.add(key)
