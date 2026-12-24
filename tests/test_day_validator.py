from datetime import date

import pytest

from src.places.place_service import load_place_dataset
from src.schemas import Activity, Day, Place, Trip
from src.validation.day_validator import (
    PlaceOpeningStatus,
    check_place_opening_hours,
    validate_day,
    validate_edited_trip,
    validate_trip,
)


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


@pytest.mark.parametrize(
    "opening_hours",
    ["10:00-17:00", "Mo-Su 10:00-17:00"],
)
def test_missing_day_date_still_checks_date_independent_hours(opening_hours):
    place = make_place("A", opening_hours=opening_hours)
    day = make_day(make_activity("A", "09:00", "10:00"), day_date=None)

    issues = validate_day(day, [place], "relaxed")

    assert "OUTSIDE_OPENING_HOURS" in issue_codes(issues)
    assert "OPENING_HOURS_UNSUPPORTED" not in issue_codes(issues)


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
    "place_name",
    ["Colosseum", "Palatine Hill"],
)
def test_seasonal_winter_hours_validate_for_december(place_name):
    places = load_place_dataset().places
    place = next(place for place in places if place.name == place_name)
    day = make_day(
        make_activity(place.provider_id, "09:00", "11:00"),
        day_date=date(2026, 12, 10),
    )

    assert validate_day(day, places, "relaxed") == []


@pytest.mark.parametrize(
    "place_name",
    ["Colosseum", "Palatine Hill"],
)
def test_seasonal_winter_closing_time_is_enforced(place_name):
    places = load_place_dataset().places
    place = next(place for place in places if place.name == place_name)
    day = make_day(
        make_activity(place.provider_id, "16:00", "17:00"),
        day_date=date(2026, 12, 10),
    )

    assert "OUTSIDE_OPENING_HOURS" in issue_codes(
        validate_day(day, places, "relaxed")
    )


def test_galleria_spada_is_closed_on_tuesday():
    places = load_place_dataset().places
    place = next(place for place in places if place.name == "Galleria Spada")
    day = make_day(
        make_activity(place.provider_id, "10:00", "11:00"),
        day_date=date(2026, 12, 8),
    )

    issues = validate_day(day, places, "relaxed")

    assert "OUTSIDE_OPENING_HOURS" in issue_codes(issues)
    assert "OPENING_HOURS_UNSUPPORTED" not in issue_codes(issues)


def test_museo_di_roma_holiday_hours_override_weekly_hours():
    places = load_place_dataset().places
    museo = next(place for place in places if place.name == "Museo di Roma")
    open_on_holiday = make_day(
        make_activity(museo.provider_id, "10:00", "12:00"),
        day_date=date(2026, 12, 24),
    )
    closed_on_holiday = make_day(
        make_activity(museo.provider_id, "10:00", "12:00"),
        day_date=date(2027, 1, 1),
    )

    assert validate_day(open_on_holiday, places, "relaxed") == []
    assert "OPENING_HOURS_UNSUPPORTED" not in issue_codes(
        validate_day(open_on_holiday, places, "relaxed")
    )
    assert "OUTSIDE_OPENING_HOURS" in issue_codes(
        validate_day(closed_on_holiday, places, "relaxed")
    )


def test_seasonal_winter_range_wraps_across_new_year():
    places = load_place_dataset().places
    colosseum = next(place for place in places if place.name == "Colosseum")
    day = make_day(
        make_activity(colosseum.provider_id, "15:30", "16:30"),
        day_date=date(2027, 1, 10),
    )

    assert validate_day(day, places, "relaxed") == []


def test_unknown_date_for_seasonal_hours_emits_date_unknown_only():
    places = load_place_dataset().places
    colosseum = next(place for place in places if place.name == "Colosseum")
    day = make_day(
        make_activity(colosseum.provider_id, "09:00", "11:00"),
        day_date=None,
    )

    codes = issue_codes(validate_day(day, places, "relaxed"))
    assert "HOURS_DATE_UNKNOWN" in codes
    assert "OPENING_HOURS_UNSUPPORTED" not in codes


@pytest.mark.parametrize(
    "place_name",
    ["Colosseum", "Palatine Hill", "Galleria Spada", "Museo di Roma"],
)
def test_date_less_valid_seasonal_places_do_not_emit_unsupported(place_name):
    places = load_place_dataset().places
    place = next(place for place in places if place.name == place_name)
    day = make_day(
        make_activity(place.provider_id, "10:00", "11:00"),
        day_date=None,
    )

    codes = issue_codes(validate_day(day, places, "relaxed"))

    assert "HOURS_DATE_UNKNOWN" in codes
    assert "OPENING_HOURS_UNSUPPORTED" not in codes


def test_check_place_opening_hours_gd04_galleria_borghese():
    place = next(
        place
        for place in load_place_dataset().places
        if place.name == "Galleria Borghese"
    )

    assert check_place_opening_hours(
        place, when=date(2026, 12, 7), start="10:00", end="11:00"
    ) == PlaceOpeningStatus.CLOSED
    assert check_place_opening_hours(
        place, when=date(2026, 12, 8), start="10:00", end="11:00"
    ) == PlaceOpeningStatus.OPEN


def test_check_place_opening_hours_gd05_unknown_hours():
    place = next(
        place
        for place in load_place_dataset().places
        if place.name == "Cappella di Sant'Elena"
    )

    assert check_place_opening_hours(
        place, when=date(2026, 12, 10), start="09:00", end="10:00"
    ) == PlaceOpeningStatus.UNKNOWN


def test_check_place_opening_hours_gd24_galleria_colonna():
    place = next(
        place
        for place in load_place_dataset().places
        if place.name == "Galleria Colonna"
    )

    assert check_place_opening_hours(
        place, weekday=3, start="14:00", end="15:00"
    ) == PlaceOpeningStatus.CLOSED


def test_check_place_opening_hours_gd25_midday_closure():
    place = next(
        place
        for place in load_place_dataset().places
        if place.name == "Catacomb of Priscilla"
    )

    assert check_place_opening_hours(
        place, weekday=4, start="13:00", end="14:00"
    ) == PlaceOpeningStatus.CLOSED
    assert check_place_opening_hours(
        place, weekday=4, start="09:30", end="13:00"
    ) == PlaceOpeningStatus.OPEN
    assert check_place_opening_hours(
        place, weekday=4, start="14:00", end="15:00"
    ) == PlaceOpeningStatus.OPEN


def test_exact_opening_and_closing_boundaries_are_inclusive():
    place = make_place("A", opening_hours="Mo-Su 09:00-18:00")

    assert check_place_opening_hours(
        place, weekday=0, start="09:00", end="09:30"
    ) == PlaceOpeningStatus.OPEN
    assert check_place_opening_hours(
        place, weekday=0, start="17:30", end="18:00"
    ) == PlaceOpeningStatus.OPEN
    assert check_place_opening_hours(
        place, weekday=0, start="18:00", end="18:30"
    ) == PlaceOpeningStatus.CLOSED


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


def test_validate_edited_trip_allows_gd06_style_target_day_replacement():
    places = [make_place("A"), make_place("B"), make_place("C")]
    day_one = make_day(make_activity("A"))
    old_trip = Trip(
        city="Rome",
        days=[
            day_one,
            Day(
                day_number=2,
                date=date(2026, 11, 24),
                activities=[make_activity("B", "11:00", "12:00")],
            ),
        ],
    )
    new_trip = old_trip.model_copy(
        update={
            "days": [
                day_one,
                Day(
                    day_number=2,
                    date=date(2026, 11, 24),
                    activities=[make_activity("C", "11:00", "12:00")],
                ),
            ]
        }
    )

    issues = validate_edited_trip(old_trip, new_trip, places, target_day=2)

    assert not any(
        issue.code in {"UNINTENDED_DAY_CHANGE", "PINNED_STOP_MODIFIED"}
        for issue in issues
    )
    assert not any(issue.severity == "error" for issue in issues)


def test_validate_edited_trip_allows_gd07_style_pace_change_without_touching_day_one():
    places = [make_place(str(index)) for index in range(8)]
    day_one = make_day(
        make_activity("0", "09:00", "09:30"),
        make_activity("1", "10:00", "10:30"),
        make_activity("2", "11:00", "11:30"),
    )
    old_trip = Trip(
        city="Rome",
        pace="intensive",
        days=[
            day_one,
            Day(
                day_number=2,
                date=date(2026, 11, 24),
                activities=[
                    make_activity("3", "09:00", "09:30"),
                    make_activity("4", "10:00", "10:30"),
                    make_activity("5", "11:00", "11:30"),
                    make_activity("6", "12:00", "12:30"),
                    make_activity("7", "13:00", "13:30"),
                ],
            ),
        ],
    )
    new_trip = old_trip.model_copy(
        update={
            "pace": "relaxed",
            "days": [
                day_one,
                Day(
                    day_number=2,
                    date=date(2026, 11, 24),
                    activities=[
                        make_activity("3", "09:00", "09:30"),
                        make_activity("4", "10:00", "10:30"),
                    ],
                ),
            ],
        }
    )

    issues = validate_edited_trip(old_trip, new_trip, places, target_day=2)

    assert "UNINTENDED_DAY_CHANGE" not in issue_codes(issues)
    assert not any(issue.severity == "error" for issue in issues)


def test_validate_edited_trip_flags_changed_untouched_day():
    places = [make_place("A"), make_place("B"), make_place("C")]
    old_trip = Trip(
        city="Rome",
        days=[
            make_day(make_activity("A")),
            Day(
                day_number=2,
                date=date(2026, 11, 24),
                activities=[make_activity("B", "11:00", "12:00")],
            ),
        ],
    )
    new_trip = old_trip.model_copy(
        update={
            "days": [
                make_day(make_activity("A", "09:15", "10:15")),
                Day(
                    day_number=2,
                    date=date(2026, 11, 24),
                    activities=[make_activity("C", "11:00", "12:00")],
                ),
            ]
        }
    )

    issues = validate_edited_trip(old_trip, new_trip, places, target_day=2)

    unintended = next(
        issue for issue in issues if issue.code == "UNINTENDED_DAY_CHANGE"
    )
    assert unintended.severity == "error"
    assert "Day 1" in unintended.message


def test_validate_edited_trip_flags_modified_pinned_stop_gd27_style():
    pinned_place = make_place("pinned")
    replacement = make_place("replacement")
    old_activity = make_activity("pinned", "09:00", "10:00").model_copy(
        update={"pinned": True}
    )
    old_trip = Trip(
        city="Rome",
        days=[make_day(old_activity)],
    )
    new_trip = old_trip.model_copy(
        update={
            "days": [
                make_day(
                    make_activity("pinned", "09:15", "10:15").model_copy(
                        update={"pinned": True}
                    ),
                    make_activity("replacement", "10:30", "11:30"),
                )
            ]
        }
    )

    issues = validate_edited_trip(
        old_trip,
        new_trip,
        [pinned_place, replacement],
        target_day=1,
    )

    pinned_issue = next(
        issue for issue in issues if issue.code == "PINNED_STOP_MODIFIED"
    )
    assert pinned_issue.severity == "error"


def test_validate_edited_trip_reports_removed_pinned_stop_without_new_index():
    place = make_place("pinned")
    old_trip = Trip(
        city="Rome",
        days=[
            make_day(
                make_activity("pinned", "09:00", "10:00").model_copy(
                    update={"pinned": True}
                )
            )
        ],
    )
    new_trip = old_trip.model_copy(update={"days": [make_day()]})

    issues = validate_edited_trip(old_trip, new_trip, [place], target_day=1)

    pinned_issue = next(
        issue for issue in issues if issue.code == "PINNED_STOP_MODIFIED"
    )
    assert pinned_issue.activity_index is None


def test_validate_edited_trip_preserves_gd27_pinned_stop_and_other_day():
    places = [
        make_place("pantheon"),
        make_place("piazza"),
        make_place("museum"),
        make_place("colosseum"),
        make_place("replacement"),
    ]
    pinned = make_activity("pantheon", "09:00", "10:00").model_copy(
        update={"pinned": True}
    )
    day_one = make_day(
        pinned,
        make_activity("piazza", "10:15", "10:45"),
        make_activity("museum", "11:00", "12:00"),
    )
    day_two = Day(
        day_number=2,
        date=date(2026, 11, 24),
        activities=[make_activity("colosseum", "09:00", "10:00")],
    )
    old_trip = Trip(city="Rome", days=[day_one, day_two])
    new_trip = old_trip.model_copy(
        update={
            "days": [
                make_day(
                    pinned,
                    make_activity("piazza", "10:15", "10:45"),
                    make_activity("replacement", "11:00", "12:00"),
                ),
                day_two,
            ]
        }
    )

    issues = validate_edited_trip(old_trip, new_trip, places, target_day=1)

    assert "PINNED_STOP_MODIFIED" not in issue_codes(issues)
    assert "UNINTENDED_DAY_CHANGE" not in issue_codes(issues)
    assert not any(issue.severity == "error" for issue in issues)


def test_validate_edited_trip_allows_gd28_style_add_without_other_day_changes():
    places = [make_place("A"), make_place("B"), make_place("C")]
    day_one = make_day(make_activity("A", "09:00", "10:00"))
    day_two = Day(
        day_number=2,
        date=date(2026, 11, 24),
        activities=[make_activity("B", "09:00", "10:00")],
    )
    old_trip = Trip(city="Rome", days=[day_one, day_two])
    new_trip = old_trip.model_copy(
        update={
            "days": [
                make_day(
                    make_activity("A", "09:00", "10:00"),
                    make_activity("C", "10:15", "11:15"),
                ),
                day_two,
            ]
        }
    )

    issues = validate_edited_trip(old_trip, new_trip, places, target_day=1)

    assert "UNINTENDED_DAY_CHANGE" not in issue_codes(issues)
    assert not any(issue.severity == "error" for issue in issues)
