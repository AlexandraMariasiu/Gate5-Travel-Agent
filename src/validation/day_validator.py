import re
from datetime import date, timedelta
from enum import Enum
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
MonthDay = tuple[int, int]
DateRange = tuple[MonthDay, MonthDay]
DateSelector = tuple[DateRange, ...]
DateSelectorResult = tuple[bool, DateSelector]
_MONTH_NUMBER = {
    name: index
    for index, name in enumerate(
        ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
        start=1,
    )
}
_DATE_RANGE = re.compile(
    r"^(?P<start_month>[A-Za-z]{3})\s+(?P<start_day>\d{1,2})"
    r"\s*-\s*(?:(?P<end_month>[A-Za-z]{3})\s+)?(?P<end_day>\d{1,2})$",
    re.IGNORECASE,
)
_DATE_LIST = re.compile(
    r"^(?P<month>[A-Za-z]{3})\s+"
    r"(?P<days>\d{1,2}(?:\s*,\s*\d{1,2})*)$",
    re.IGNORECASE,
)


class PlaceOpeningStatus(str, Enum):
    OPEN = "open"
    CLOSED = "closed"
    UNKNOWN = "unknown"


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


def _month_day(month: str, day: str) -> tuple[int, int] | None:
    month_number = _MONTH_NUMBER.get(month.title())
    if month_number is None:
        return None
    day_number = int(day)
    try:
        date(2000, month_number, day_number)
    except ValueError:
        return None
    return month_number, day_number


def _parse_date_selector(
    selector: str,
) -> DateSelectorResult | None:
    """Parse OSM month/day selectors, returning None for non-date selectors."""
    date_range = _DATE_RANGE.fullmatch(selector)
    if date_range:
        start_month = date_range.group("start_month")
        end_month = date_range.group("end_month") or start_month
        start = _month_day(start_month, date_range.group("start_day"))
        end = _month_day(end_month, date_range.group("end_day"))
        if start is None or end is None:
            return False, ()
        return True, ((start, end),)

    date_list = _DATE_LIST.fullmatch(selector)
    if date_list:
        month = date_list.group("month")
        days = date_list.group("days").split(",")
        parsed_days: tuple[MonthDay | None, ...] = tuple(
            _month_day(month, day.strip()) for day in days
        )
        if any(day is None for day in parsed_days):
            return False, ()
        return True, tuple((day, day) for day in parsed_days if day is not None)

    if "," in selector:
        parts = [_parse_date_selector(part.strip()) for part in selector.split(",")]
        if parts and all(part is not None for part in parts):
            date_parts = [part for part in parts if part is not None]
            if any(not is_valid for is_valid, _ in date_parts):
                return False, ()
            return True, tuple(
                item for _, ranges in date_parts for item in ranges
            )

    if re.match(r"^[A-Za-z]{3}\s+\d", selector):
        return False, ()
    return None


def _date_selector_matches(
    selector: DateSelector | None, when: date | None
) -> bool | None:
    """Return whether a month/day selector applies; None means date is unknown."""
    if selector is None:
        return None
    if when is None:
        return None

    current = (when.month, when.day)
    for start, end in selector:
        if start <= end:
            if start <= current <= end:
                return True
        elif current >= start or current <= end:
            return True
    return False


def _opening_intervals_with_date_status(
    opening_hours: str, when: date | None
) -> tuple[list[tuple[int, int]] | None, bool]:
    """Parse OSM hours and report valid month/day rules unresolved without a date."""
    if opening_hours.strip() == "24/7":
        return [(0, 24 * 60)], False

    weekday = when.weekday() if when is not None else None
    matching_intervals: list[tuple[int, int]] = []
    has_matching_rule = False
    encountered_off_rule = False
    has_unresolved_date_rules = False

    for rule in opening_hours.split(";"):
        rule = rule.strip()
        if not rule:
            continue
        first_range = _TIME_RANGE.search(rule)
        selector = rule[: first_range.start()].strip() if first_range else rule
        selector = re.sub(r"\boff\b", "", selector, flags=re.IGNORECASE).strip()
        parsed_date_selector = _parse_date_selector(selector) if selector else None
        if parsed_date_selector is not None:
            is_valid_date_selector, date_selector = parsed_date_selector
            if not is_valid_date_selector:
                return None, has_unresolved_date_rules
            if when is None:
                has_unresolved_date_rules = True
                continue
            applies = _date_selector_matches(date_selector, when)
            if applies is None:
                return None, has_unresolved_date_rules
        else:
            weekdays = _parse_weekdays(selector)
            if weekdays is None:
                return None, has_unresolved_date_rules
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
            if start >= 24 * 60 or end > 24 * 60 or end <= start:
                return None, has_unresolved_date_rules
            rule_intervals.append((start, end))

        if first_range is None and not re.search(
            r"\boff\b", rule, flags=re.IGNORECASE
        ):
            return None, has_unresolved_date_rules
        if weekday is None:
            matching_intervals.extend(rule_intervals)
        else:
            matching_intervals = rule_intervals

    if not has_matching_rule:
        if encountered_off_rule:
            return [], has_unresolved_date_rules
        return [], has_unresolved_date_rules
    return matching_intervals, has_unresolved_date_rules


def _opening_intervals(
    opening_hours: str, when: date | None
) -> list[tuple[int, int]] | None:
    intervals, has_unresolved_date_rules = _opening_intervals_with_date_status(
        opening_hours, when
    )
    if has_unresolved_date_rules:
        return None
    return intervals


def _activity_place_key(activity: Activity) -> tuple[str, str]:
    return activity.provider.value, activity.provider_id


def check_place_opening_hours(
    place: Place,
    *,
    when: date | None = None,
    weekday: int | None = None,
    start: str | None = None,
    end: str | None = None,
) -> PlaceOpeningStatus:
    """Check whether one verified place is open for an optional date/time window."""
    if place.hours_status == HoursStatus.UNKNOWN or not place.opening_hours:
        return PlaceOpeningStatus.UNKNOWN

    check_date = when
    if check_date is None and weekday is not None:
        if not 0 <= weekday <= 6:
            return PlaceOpeningStatus.UNKNOWN
        check_date = date(2024, 1, 1) + timedelta(days=weekday)

    intervals = _opening_intervals(place.opening_hours, check_date)
    if intervals is None:
        return PlaceOpeningStatus.UNKNOWN
    if check_date is None:
        return PlaceOpeningStatus.UNKNOWN
    if not intervals:
        return PlaceOpeningStatus.CLOSED

    if start is None and end is None:
        return PlaceOpeningStatus.OPEN

    try:
        start_min = _minutes(start) if start is not None else intervals[0][0]
        end_min = _minutes(end) if end is not None else start_min + 1
    except (AttributeError, ValueError):
        return PlaceOpeningStatus.UNKNOWN

    if end_min <= start_min:
        return PlaceOpeningStatus.UNKNOWN

    return (
        PlaceOpeningStatus.OPEN
        if any(open_at <= start_min and end_min <= close_at for open_at, close_at in intervals)
        else PlaceOpeningStatus.CLOSED
    )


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
                intervals, has_unresolved_date_rules = (
                    _opening_intervals_with_date_status(
                        place.opening_hours or "", day.date
                    )
                )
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
                elif not has_unresolved_date_rules and not any(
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
                    r"\b(?:Mo|Tu|We|Th|Fr|Sa|Su|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b",
                    place.opening_hours or "",
                ):
                    issues.append(
                        ValidationIssue(
                            code="HOURS_DATE_UNKNOWN",
                            severity="warning",
                            activity_index=index,
                            message=(
                                f"The date for {place.name} is unknown, so "
                                "date-dependent opening hours cannot be confirmed."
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


def validate_edited_trip(
    old_trip: Trip,
    new_trip: Trip,
    places: Iterable[Place],
    target_day: int,
) -> list[ValidationIssue]:
    """Validate an edited itinerary and ensure unrelated days and pinned stops remain unchanged."""
    places = list(places)
    issues = validate_trip(new_trip, places)
    old_days = {day.day_number: day for day in old_trip.days}
    new_days = {day.day_number: day for day in new_trip.days}

    for day_number in sorted(set(old_days) | set(new_days)):
        if day_number == target_day:
            continue
        old_day = old_days.get(day_number)
        new_day = new_days.get(day_number)
        if (
            old_day is None
            or new_day is None
            or old_day.date != new_day.date
            or old_day.activities != new_day.activities
        ):
            issues.append(
                ValidationIssue(
                    code="UNINTENDED_DAY_CHANGE",
                    severity="error",
                    message=(
                        f"Day {day_number} changed even though the requested edit "
                        f"targeted day {target_day}."
                    ),
                )
            )

    for old_day in old_trip.days:
        new_day = new_days.get(old_day.day_number)
        new_activities = list(new_day.activities) if new_day is not None else []
        for activity in old_day.activities:
            if not activity.pinned:
                continue
            try:
                new_index = new_activities.index(activity)
            except ValueError:
                matching_index = next(
                    (
                        index
                        for index, candidate in enumerate(new_activities)
                        if _activity_place_key(candidate) == _activity_place_key(activity)
                    ),
                    None,
                )
                issues.append(
                    ValidationIssue(
                        code="PINNED_STOP_MODIFIED",
                        severity="error",
                        activity_index=matching_index,
                        message=(
                            f"Pinned place {activity.provider.value}:"
                            f"{activity.provider_id} on day {old_day.day_number} "
                            "was removed or modified."
                        ),
                    )
                )
            else:
                new_activities.pop(new_index)

    return issues
