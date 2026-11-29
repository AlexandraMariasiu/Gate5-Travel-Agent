from datetime import date

import pytest

from src.schemas import Activity, Day, Place, Trip
from src.validation.day_validator import validate_day, validate_trip


def make_place(
    provider_id,
    *,
    hours_status="known",
    opening_hours="Mo-Su 09:00-18:00",
    latitude=41.9,
    longitude=12.5,
):
    return Place(
        provider="openstreetmap",
        provider_id=provider_id,
        name=f"Place {provider_id}",
        city="Rome",
        category="historic",
        interest_tags=["history"],
        lat=latitude,
        lon=longitude,
        source_url=f"https://example.com/{provider_id}",
        opening_hours=opening_hours if hours_status == "known" else None,
        hours_status=hours_status,
        retrieved_at=date(2026, 11, 19),
    )


def make_activity(provider_id, start="09:00", end="10:00"):
    return Activity(
        provider="openstreetmap",
        provider_id=provider_id,
        name=f"Place {provider_id}",
        start=start,
        end=end,
    )


def make_day(*activities, day_date=date(2026, 11, 23)):
    return Day(day_number=1, date=day_date, activities=list(activities))


def issue_codes(issues):
    return [issue.code for issue in issues]


def test_valid_day_has_no_errors():
    place = make_place("A")
    day = make_day(make_activity("A", "09:00", "10:00"))

    issues = validate_day(day, [place], "relaxed")

    assert issues == []


def test_place_missing_from_dataset_is_an_error():
    issues = validate_day(
        make_day(make_activity("missing")),
        [],
        "relaxed",
    )

    assert issue_codes(issues) == ["PLACE_NOT_FOUND"]
    assert issues[0].severity == "error"
    assert issues[0].activity_index == 0


def test_duplicate_place_is_an_error():
    place = make_place("A")
    day = make_day(
        make_activity("A", "09:00", "10:00"),
        make_activity("A", "10:15", "11:00"),
    )

    issues = validate_day(day, [place], "relaxed")

    assert "DUPLICATE_PLACE" in issue_codes(issues)


def test_overlapping_activity_windows_are_an_error():
    places = [make_place("A"), make_place("B")]
    day = make_day(
        make_activity("A", "09:00", "10:30"),
        make_activity("B", "10:00", "11:00"),
    )

    issues = validate_day(day, places, "relaxed")

    assert "OVERLAP" in issue_codes(issues)


def test_activity_must_end_after_it_starts():
    place = make_place("A")

    issues = validate_day(
        make_day(make_activity("A", "10:00", "09:00")),
        [place],
        "relaxed",
    )

    assert "INVALID_TIME_WINDOW" in issue_codes(issues)


def test_non_overlapping_nearby_activities_pass_walking_check():
    places = [make_place("A"), make_place("B", latitude=41.9001)]
    day = make_day(
        make_activity("A", "09:00", "10:00"),
        make_activity("B", "10:30", "11:00"),
    )

    issues = validate_day(day, places, "relaxed")

    assert "INSUFFICIENT_WALKING_TIME" not in issue_codes(issues)


def test_far_apart_activities_need_more_walking_time():
    places = [make_place("A"), make_place("B", latitude=42.0)]
    day = make_day(
        make_activity("A", "09:00", "10:00"),
        make_activity("B", "10:30", "11:00"),
    )

    issues = validate_day(day, places, "relaxed")

    assert "INSUFFICIENT_WALKING_TIME" in issue_codes(issues)


def test_known_opening_hours_allow_an_activity_ending_at_closing():
    place = make_place("A", opening_hours="Mo-Fr 09:00-18:00")
    day = make_day(make_activity("A", "17:00", "18:00"))

    issues = validate_day(day, [place], "relaxed")

    assert "OUTSIDE_OPENING_HOURS" not in issue_codes(issues)


def test_known_opening_hours_reject_closed_weekday_and_time():
    place = make_place("A", opening_hours="Mo-Fr 09:00-18:00")
    sunday = make_day(make_activity("A", "10:00", "11:00"), day_date=date(2026, 11, 22))
    after_close = make_day(make_activity("A", "18:00", "19:00"))

    assert "OUTSIDE_OPENING_HOURS" in issue_codes(
        validate_day(sunday, [place], "relaxed")
    )
    assert "OUTSIDE_OPENING_HOURS" in issue_codes(
        validate_day(after_close, [place], "relaxed")
    )


def test_activity_must_fit_in_one_continuous_opening_window():
    place = make_place("A", opening_hours="Mo-Su 09:00-12:00,13:00-18:00")
    day = make_day(make_activity("A", "11:00", "14:00"))

    issues = validate_day(day, [place], "relaxed")

    assert "OUTSIDE_OPENING_HOURS" in issue_codes(issues)


def test_missing_day_date_warns_about_weekday_specific_hours():
    place = make_place("A", opening_hours="Mo-Fr 09:00-18:00")
    day = make_day(make_activity("A"), day_date=None)

    issues = validate_day(day, [place], "relaxed")

    assert "HOURS_DATE_UNKNOWN" in issue_codes(issues)
    assert "OUTSIDE_OPENING_HOURS" not in issue_codes(issues)


def test_24_hour_opening_does_not_need_a_date():
    place = make_place("A", opening_hours="24/7")
    day = make_day(make_activity("A"), day_date=None)

    assert validate_day(day, [place], "relaxed") == []


def test_unknown_opening_hours_emit_warning_without_error():
    place = make_place("A", hours_status="unknown")

    issues = validate_day(
        make_day(make_activity("A")),
        [place],
        "relaxed",
    )

    assert issue_codes(issues) == ["HOURS_NOT_VERIFIED"]
    assert issues[0].severity == "warning"


def test_unsupported_opening_hours_are_reported_as_unverified():
    place = make_place("A", opening_hours="Oct-May: Tu-Su 10:00-16:00")

    issues = validate_day(
        make_day(make_activity("A")),
        [place],
        "relaxed",
    )

    assert "OPENING_HOURS_UNSUPPORTED" in issue_codes(issues)
    assert "OUTSIDE_OPENING_HOURS" not in issue_codes(issues)


@pytest.mark.parametrize(
    ("pace", "limit"),
    [("relaxed", 3), ("balanced", 4), ("intensive", 5)],
)
def test_pace_limits_allow_configured_number_of_stops(pace, limit):
    places = [make_place(str(index)) for index in range(limit)]
    activities = [
        make_activity(str(index), f"{9 + index:02d}:00", f"{9 + index:02d}:30")
        for index in range(limit)
    ]

    issues = validate_day(make_day(*activities), places, pace)

    assert "PACE_LIMIT_EXCEEDED" not in issue_codes(issues)


def test_pace_limit_exceeded_is_an_error():
    places = [make_place(str(index)) for index in range(4)]
    activities = [
        make_activity(str(index), f"{9 + index:02d}:00", f"{9 + index:02d}:30")
        for index in range(4)
    ]

    issues = validate_day(make_day(*activities), places, "relaxed")

    assert "PACE_LIMIT_EXCEEDED" in issue_codes(issues)


def test_validate_trip_checks_each_day():
    place = make_place("A")
    trip = Trip(
        city="Rome",
        days=[
            make_day(make_activity("A")),
            Day(
                day_number=2,
                date=date(2026, 11, 24),
                activities=[make_activity("missing")],
            ),
        ],
    )

    issues = validate_trip(trip, [place])

    assert "PLACE_NOT_FOUND" in issue_codes(issues)


def test_validate_trip_detects_places_repeated_across_days():
    place = make_place("A")
    trip = Trip(
        city="Rome",
        days=[
            make_day(make_activity("A")),
            Day(
                day_number=2,
                date=date(2026, 11, 24),
                activities=[make_activity("A")],
            ),
        ],
    )

    issues = validate_trip(trip, [place])
    duplicate = next(
        issue for issue in issues if issue.code == "DUPLICATE_PLACE_ACROSS_DAYS"
    )

    assert duplicate.severity == "error"
    assert duplicate.activity_index == 0
    assert "day 1 and day 2" in duplicate.message


def test_validate_trip_allows_places_on_separate_nonduplicate_days():
    places = [make_place("A"), make_place("B")]
    trip = Trip(
        city="Rome",
        days=[
            make_day(make_activity("A")),
            Day(
                day_number=2,
                date=date(2026, 11, 24),
                activities=[make_activity("B")],
            ),
        ],
    )

    assert validate_trip(trip, places) == []
