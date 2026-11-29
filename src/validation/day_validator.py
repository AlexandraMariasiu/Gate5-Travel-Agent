import re
from datetime import date
from typing import Iterable

from src.places.geo import walking_time_minutes
from src.schemas import (
    Activity,
    Day,
    HoursStatus,
    Pace,
    Place,
    Trip,
    ValidationIssue,
)


STOPS_PER_DAY = {
    Pace.RELAXED: 3,
    Pace.BALANCED: 4,
    Pace.INTENSIVE: 5,
}

_TIME_RANGE = re.compile(
    r"(?P<start>(?:[01]?\d|2[0-4]):[0-5]\d)"
    r"\s*-\s*"
    r"(?P<end>(?:[01]?\d|2[0-4]):[0-5]\d)"
)
_WEEKDAY = re.compile(r"^(Mo|Tu|We|Th|Fr|Sa|Su)$")
_WEEKDAY_ORDER = ("Mo", "Tu", "We", "Th", "Fr", "Sa", "Su")
_WEEKDAY_NUMBER = {name: index for index, name in enumerate(_WEEKDAY_ORDER)}


def _minutes(value: str) -> int:
    hours, minutes = (int(part) for part in value.split(":"))
    return hours * 60 + minutes


def _parse_weekdays(selector: str) -> set[int] | None:
    """Parse a weekday-only OSM selector, returning None when unsupported."""
    selector = selector.strip().rstrip(":")
    if not selector:
        return set(range(7))

    days: set[int] = set()
    for part in selector.split(","):
        bounds = part.strip().split("-")
        if not all(_WEEKDAY.fullmatch(bound) for bound in bounds):
            return None
        start = _WEEKDAY_NUMBER[bounds[0]]
        end = _WEEKDAY_NUMBER[bounds[-1]]
        index = start
        days.add(index)
        while index != end:
            index = (index + 1) % 7
            days.add(index)
    return days


def _opening_intervals(
    opening_hours: str, when: date | None
) -> list[tuple[int, int]] | None:
    """Parse common OSM weekly-hours syntax; None means syntax is unsupported."""
    if opening_hours.strip() == "24/7":
        return [(0, 24 * 60)]

    weekday = when.weekday() if when is not None else None
    matching_intervals: list[tuple[int, int]] = []
    has_matching_rule = False
    encountered_off_rule = False

    for rule in opening_hours.split(";"):
        rule = rule.strip()
        if not rule:
            continue
        first_range = _TIME_RANGE.search(rule)
        selector = rule[: first_range.start()].strip() if first_range else rule
        selector = re.sub(r"\boff\b", "", selector, flags=re.IGNORECASE).strip()
        weekdays = _parse_weekdays(selector)
        if weekdays is None:
            return None
        applies = weekday is None or weekday in weekdays
        if not applies:
            continue

        if re.search(r"\boff\b", rule, flags=re.IGNORECASE):
            encountered_off_rule = True
            if weekday is not None:
                has_matching_rule = True
                matching_intervals = []
            continue

        has_matching_rule = True
        rule_intervals: list[tuple[int, int]] = []
        for time_range in _TIME_RANGE.finditer(rule):
            start = _minutes(time_range.group("start"))
            end = _minutes(time_range.group("end"))
            if end <= start:
                return None
            rule_intervals.append((start, end))

        if first_range is None and not re.search(
            r"\boff\b", rule, flags=re.IGNORECASE
        ):
            return None
        if weekday is None:
            matching_intervals.extend(rule_intervals)
        else:
            matching_intervals = rule_intervals

    if not has_matching_rule:
        return None if weekday is None and encountered_off_rule else []
    return matching_intervals


def _activity_place_key(activity: Activity) -> tuple[str, str]:
    return activity.provider.value, activity.provider_id


def validate_day(
    day: Day, places: Iterable[Place], pace: Pace | str
) -> list[ValidationIssue]:
    """Validate place grounding, schedule feasibility, hours, and pace for a day."""
    pace = Pace(pace)
    place_by_key = {
        (place.provider.value, place.provider_id): place
        for place in places
    }
    issues: list[ValidationIssue] = []
    seen: set[tuple[str, str]] = set()
    resolved: dict[int, Place] = {}
    schedule: list[tuple[int, int, int]] = []

    if len(day.activities) > STOPS_PER_DAY[pace]:
        issues.append(
            ValidationIssue(
                code="PACE_LIMIT_EXCEEDED",
                severity="error",
                activity_index=STOPS_PER_DAY[pace],
                message=(
                    f"{pace.value.capitalize()} pace allows at most "
                    f"{STOPS_PER_DAY[pace]} stops per day; found {len(day.activities)}."
                ),
            )
        )

    for index, activity in enumerate(day.activities):
        key = _activity_place_key(activity)
        if key in seen:
            issues.append(
                ValidationIssue(
                    code="DUPLICATE_PLACE",
                    severity="error",
                    activity_index=index,
                    message=f"Place {key[0]}:{key[1]} appears more than once today.",
                )
            )
        seen.add(key)

        place = place_by_key.get(key)
        if place is None:
            issues.append(
                ValidationIssue(
                    code="PLACE_NOT_FOUND",
                    severity="error",
                    activity_index=index,
                    message=f"Place {key[0]}:{key[1]} is not in the supplied dataset.",
                )
            )
        else:
            resolved[index] = place
            if place.hours_status == HoursStatus.UNKNOWN:
                issues.append(
                    ValidationIssue(
                        code="HOURS_NOT_VERIFIED",
                        severity="warning",
                        activity_index=index,
                        message=f"Opening hours for {place.name} are not verified.",
                    )
                )
            else:
                intervals = _opening_intervals(place.opening_hours or "", day.date)
                if intervals is None:
                    issues.append(
                        ValidationIssue(
                            code="OPENING_HOURS_UNSUPPORTED",
                            severity="warning",
                            activity_index=index,
                            message=(
                                f"Opening-hours format for {place.name} could not "
                                "be checked automatically."
                            ),
                        )
                    )
                elif not any(
                    opening <= _minutes(activity.start)
                    and _minutes(activity.end) <= closing
                    for opening, closing in intervals
                ):
                    issues.append(
                        ValidationIssue(
                            code="OUTSIDE_OPENING_HOURS",
                            severity="error",
                            activity_index=index,
                            message=(
                                f"{place.name} is scheduled outside its known "
                                "opening hours."
                            ),
                        )
                    )
                if day.date is None and re.search(
                    r"\b(?:Mo|Tu|We|Th|Fr|Sa|Su)\b",
                    place.opening_hours or "",
                ):
                    issues.append(
                        ValidationIssue(
                            code="HOURS_DATE_UNKNOWN",
                            severity="warning",
                            activity_index=index,
                            message=(
                                f"The date for {place.name} is unknown, so "
                                "weekday-specific opening hours cannot be confirmed."
                            ),
                        )
                    )

        start = _minutes(activity.start)
        end = _minutes(activity.end)
        if end <= start:
            issues.append(
                ValidationIssue(
                    code="INVALID_TIME_WINDOW",
                    severity="error",
                    activity_index=index,
                    message="Activity end time must be later than its start time.",
                )
            )
        else:
            schedule.append((start, end, index))

    for position, (start, end, index) in enumerate(schedule):
        for other_start, other_end, other_index in schedule[position + 1 :]:
            if other_start < end and start < other_end:
                issues.append(
                    ValidationIssue(
                        code="OVERLAP",
                        severity="error",
                        activity_index=other_index,
                        message=(
                            f"Activity at index {other_index} overlaps the activity "
                            f"at index {index}."
                        ),
                    )
                )

    chronological = sorted(schedule)
    for previous, following in zip(chronological, chronological[1:]):
        previous_start, previous_end, previous_index = previous
        next_start, _, next_index = following
        if previous_end > next_start:
            continue
        previous_place = resolved.get(previous_index)
        next_place = resolved.get(next_index)
        if previous_place is None or next_place is None:
            continue
        required_minutes = walking_time_minutes(previous_place, next_place)
        available_minutes = next_start - previous_end
        if available_minutes < required_minutes:
            issues.append(
                ValidationIssue(
                    code="INSUFFICIENT_WALKING_TIME",
                    severity="error",
                    activity_index=next_index,
                    message=(
                        f"Only {available_minutes} minutes are available to walk "
                        f"between stops; approximately {required_minutes} minutes "
                        "are needed."
                    ),
                )
            )

    return issues


def validate_trip(trip: Trip, places: Iterable[Place]) -> list[ValidationIssue]:
    """Validate every day and report places repeated across different days."""
    places = list(places)
    issues: list[ValidationIssue] = []
    seen_places: dict[tuple[str, str], int] = {}

    for day in trip.days:
        issues.extend(validate_day(day, places, trip.pace))
        for index, activity in enumerate(day.activities):
            key = _activity_place_key(activity)
            previous_day = seen_places.get(key)
            if previous_day is not None and previous_day != day.day_number:
                issues.append(
                    ValidationIssue(
                        code="DUPLICATE_PLACE_ACROSS_DAYS",
                        severity="error",
                        activity_index=index,
                        message=(
                            f"Place {key[0]}:{key[1]} appears on day "
                            f"{previous_day} and day {day.day_number}."
                        ),
                    )
                )
            else:
                seen_places[key] = day.day_number

    return issues
