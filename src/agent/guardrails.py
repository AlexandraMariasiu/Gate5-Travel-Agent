from collections.abc import Callable, Iterable, Sequence
from datetime import date

from src.places.geo import haversine_distance_km, walking_time_minutes
from src.planner.itinerary_generator import BREAK_MINUTES, DAY_END, DAY_START, STOPS_PER_DAY
from src.schemas import (
    Activity,
    Day,
    HoursStatus,
    Pace,
    Place,
    Trip,
    ValidationIssue,
)
from src.validation.day_validator import _opening_intervals, validate_day

ValidateDayFn = Callable[[Day, Iterable[Place], Pace | str], list[ValidationIssue]]

_VALIDATOR_ISSUE_CODES = frozenset(
    {
        "PLACE_NOT_FOUND",
        "DUPLICATE_PLACE",
        "DUPLICATE_PLACE_ACROSS_DAYS",
        "OVERLAP",
        "INVALID_TIME_WINDOW",
        "INSUFFICIENT_WALKING_TIME",
        "OUTSIDE_OPENING_HOURS",
        "HOURS_NOT_VERIFIED",
        "OPENING_HOURS_UNSUPPORTED",
        "HOURS_DATE_UNKNOWN",
        "PACE_LIMIT_EXCEEDED",
    }
)


def _place_key(place: Place) -> tuple[str, str]:
    return place.provider.value, place.provider_id


def _activity_key(activity: Activity) -> tuple[str, str]:
    return activity.provider.value, activity.provider_id


def _to_minutes(hhmm: str) -> int:
    hours, minutes = (int(part) for part in hhmm.split(":"))
    return hours * 60 + minutes


def _to_hhmm(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _gap_minutes(previous: Place, current: Place, pace: Pace) -> int:
    return max(BREAK_MINUTES[pace], walking_time_minutes(previous, current))


def _find_valid_start(
    place: Place,
    when: date | None,
    earliest_start: int,
    duration: int,
) -> int | None:
    """Return the earliest feasible start minute for ``place`` before DAY_END."""
    if earliest_start + duration > DAY_END:
        return None

    if place.hours_status == HoursStatus.UNKNOWN:
        return earliest_start

    intervals = _opening_intervals(place.opening_hours or "", when)
    if intervals is None:
        # Unsupported OSM hours syntax produces only a warning, not an error.
        return earliest_start

    for opening, closing in sorted(intervals):
        candidate_start = max(earliest_start, opening)
        if candidate_start + duration <= min(closing, DAY_END):
            return candidate_start
    return None


def _pick_replacement(
    allowed_places: Sequence[Place],
    used_keys: set[tuple[str, str]],
    when: date | None,
    previous_place: Place | None,
    previous_end: int,
    pace: Pace,
) -> tuple[Place, int] | None:
    """Choose the best unused allowed place that fits after ``previous_place``."""
    best: tuple[Place, int] | None = None
    best_sort_key: tuple[int, float, str, str] | None = None

    for candidate in allowed_places:
        key = _place_key(candidate)
        if key in used_keys:
            continue

        if previous_place is None:
            earliest_start = DAY_START
            distance = 0.0
        else:
            earliest_start = previous_end + _gap_minutes(previous_place, candidate, pace)
            distance = haversine_distance_km(
                previous_place.lat, previous_place.lon, candidate.lat, candidate.lon
            )

        start = _find_valid_start(candidate, when, earliest_start, candidate.est_visit_minutes)
        if start is None:
            continue

        # Prefer places with known & parseable opening hours, then nearest to previous stop.
        if candidate.hours_status == HoursStatus.KNOWN and _opening_intervals(
            candidate.opening_hours or "", when
        ) is not None:
            hours_rank = 0
        else:
            hours_rank = 1

        sort_key = (hours_rank, distance, candidate.name, candidate.provider_id)
        if best_sort_key is None or sort_key < best_sort_key:
            best = (candidate, start)
            best_sort_key = sort_key

    return best


def _merge_day_issues(
    original_issues: Sequence[ValidationIssue],
    validator_issues: Sequence[ValidationIssue],
) -> list[ValidationIssue]:
    preserved = [
        issue
        for issue in original_issues
        if issue.severity == "warning" and issue.code not in _VALIDATOR_ISSUE_CODES
    ]
    return [*preserved, *validator_issues]


def enforce_allow_list(
    trip: Trip,
    allowed_places: Iterable[Place],
) -> tuple[Trip, list[str]]:
    """Drop any activity whose (provider, provider_id) is not in ``allowed_places``."""
    allowed_keys = {_place_key(place) for place in allowed_places}
    warnings: list[str] = []
    filtered_days: list[Day] = []

    for day in trip.days:
        kept_activities: list[Activity] = []
        for activity in day.activities:
            key = _activity_key(activity)
            if key in allowed_keys:
                kept_activities.append(activity)
            else:
                warnings.append(
                    f"Day {day.day_number}: removed '{activity.name}' "
                    f"({key[0]}:{key[1]}) because it is not in the verified search results."
                )
        filtered_days.append(day.model_copy(update={"activities": kept_activities}))

    history = list(trip.history)
    if warnings:
        history.append("allow_list_filtered")

    cleaned_trip = trip.model_copy(update={"days": filtered_days, "history": history})
    return cleaned_trip, warnings


def _build_repaired_day(
    day: Day,
    errors: Sequence[ValidationIssue],
    allowed_places: Sequence[Place],
    pace: Pace,
    excluded_keys: set[tuple[str, str]],
) -> tuple[Day, list[str]]:
    """Apply a single repair pass (shift, swap, or drop) to resolve day errors."""
    place_by_key = {_place_key(place): place for place in allowed_places}
    max_stops = STOPS_PER_DAY[pace]
    notes: list[str] = []

    errors_by_index: dict[int, set[str]] = {}
    has_unindexed_error = False
    for issue in errors:
        if issue.activity_index is None:
            has_unindexed_error = True
        else:
            errors_by_index.setdefault(issue.activity_index, set()).add(issue.code)

    # First pass: drop ungrounded/duplicate/excess entries and capture valid entries.
    kept_entries: list[tuple[int, Activity, Place, set[str]]] = []
    seen_keys: set[tuple[str, str]] = set()
    for index, activity in enumerate(day.activities):
        key = _activity_key(activity)
        codes = errors_by_index.get(index, set())

        if key not in place_by_key or "PLACE_NOT_FOUND" in codes:
            notes.append(
                f"Day {day.day_number}: dropped unverified stop '{activity.name}'."
            )
            continue

        if key in seen_keys or "DUPLICATE_PLACE" in codes:
            notes.append(
                f"Day {day.day_number}: dropped duplicate stop '{activity.name}'."
            )
            continue

        # Unknown/custom error codes from a stub validator cannot be shifted locally; drop or swap.
        unknown_codes = codes - _VALIDATOR_ISSUE_CODES
        if unknown_codes:
            seen_keys.add(key)
            kept_entries.append((index, activity, place_by_key[key], codes))
            continue

        seen_keys.add(key)
        kept_entries.append((index, activity, place_by_key[key], codes))

    if len(kept_entries) > max_stops:
        dropped = kept_entries[max_stops:]
        kept_entries = kept_entries[:max_stops]
        for _, activity, _, _ in dropped:
            notes.append(
                f"Day {day.day_number}: dropped '{activity.name}' to stay within "
                f"the {pace.value} pace limit ({max_stops} stops)."
            )

    # Sort chronologically by original start time so sequential reflow resolves overlaps.
    kept_entries.sort(key=lambda item: (_to_minutes(item[1].start), item[0]))

    # If the only error was unindexed and nothing was removed yet, drop the last stop.
    if has_unindexed_error and not notes and not errors_by_index and kept_entries:
        _, removed_activity, _, _ = kept_entries.pop()
        notes.append(
            f"Day {day.day_number}: dropped '{removed_activity.name}' to resolve "
            "a schedule validation error."
        )

    repaired_activities: list[Activity] = []
    used_keys: set[tuple[str, str]] = set(excluded_keys)
    # Reserve keys of stops that are already planned later in the day so swaps don't duplicate them.
    planned_later_keys = {_place_key(place) for _, _, place, _ in kept_entries}
    previous_place: Place | None = None
    previous_end = DAY_START

    for _, activity, place, codes in kept_entries:
        key = _place_key(place)
        planned_later_keys.discard(key)
        original_start = _to_minutes(activity.start)
        original_end = _to_minutes(activity.end)
        duration = (
            original_end - original_start
            if original_end > original_start
            else place.est_visit_minutes
        )

        if previous_place is None:
            earliest_after_prev = DAY_START
        else:
            earliest_after_prev = previous_end + _gap_minutes(previous_place, place, pace)

        has_unknown_error = bool(codes - _VALIDATOR_ISSUE_CODES)
        needs_reschedule = bool(
            codes & {"OUTSIDE_OPENING_HOURS", "INVALID_TIME_WINDOW"}
        )

        new_start: int | None = None
        if not has_unknown_error:
            if needs_reschedule:
                new_start = _find_valid_start(place, day.date, earliest_after_prev, duration)
            else:
                preferred_start = max(original_start, earliest_after_prev)
                new_start = _find_valid_start(place, day.date, preferred_start, duration)
                if new_start is None and preferred_start > earliest_after_prev:
                    new_start = _find_valid_start(place, day.date, earliest_after_prev, duration)

        if new_start is not None:
            new_end = new_start + duration
            if new_start != original_start or new_end != original_end:
                notes.append(
                    f"Day {day.day_number}: shifted '{activity.name}' to "
                    f"{_to_hhmm(new_start)}-{_to_hhmm(new_end)}."
                )
            repaired_activities.append(
                activity.model_copy(
                    update={"start": _to_hhmm(new_start), "end": _to_hhmm(new_end)}
                )
            )
            used_keys.add(key)
            previous_place = place
            previous_end = new_end
            continue

        # Shift failed (or opaque error) -> try swapping with an unused allowed place.
        replacement = _pick_replacement(
            allowed_places,
            used_keys | planned_later_keys | {key},
            day.date,
            previous_place,
            previous_end,
            pace,
        )
        if replacement is not None:
            new_place, rep_start = replacement
            rep_end = rep_start + new_place.est_visit_minutes
            note = "hours not verified" if new_place.hours_status == HoursStatus.UNKNOWN else None
            repaired_activities.append(
                Activity(
                    provider=new_place.provider,
                    provider_id=new_place.provider_id,
                    name=new_place.name,
                    start=_to_hhmm(rep_start),
                    end=_to_hhmm(rep_end),
                    note=note,
                )
            )
            used_keys.add(_place_key(new_place))
            previous_place = new_place
            previous_end = rep_end
            notes.append(
                f"Day {day.day_number}: swapped '{activity.name}' with "
                f"'{new_place.name}' ({_to_hhmm(rep_start)}-{_to_hhmm(rep_end)})."
            )
            continue

        # Neither shift nor swap worked -> drop the offending stop.
        notes.append(
            f"Day {day.day_number}: dropped '{activity.name}' because no valid "
            "time slot or replacement was available."
        )

    repaired_day = day.model_copy(update={"activities": repaired_activities})
    return repaired_day, notes


def repair_day(
    day: Day,
    allowed_places: Sequence[Place],
    pace: Pace | str,
    validate_day_fn: ValidateDayFn = validate_day,
    *,
    excluded_keys: set[tuple[str, str]] | None = None,
) -> tuple[Day, list[ValidationIssue], list[str]]:
    """Validate ``day`` and perform at most one repair pass if errors are found.

    Returns ``(final_day, validator_issues, notes_and_warnings)`` where
    ``final_day.issues`` contains preserved non-validator warnings plus the
    latest validation issues.
    """
    pace_enum = Pace(pace)
    allowed_list = list(allowed_places)
    initial_issues = list(validate_day_fn(day, allowed_list, pace_enum))
    initial_errors = [issue for issue in initial_issues if issue.severity == "error"]

    if not initial_errors:
        clean_day = day.model_copy(
            update={"issues": _merge_day_issues(day.issues, initial_issues)}
        )
        return clean_day, initial_issues, []

    repaired_day, notes = _build_repaired_day(
        day,
        initial_errors,
        allowed_list,
        pace_enum,
        set(excluded_keys or ()),
    )

    revalidated_issues = list(validate_day_fn(repaired_day, allowed_list, pace_enum))
    remaining_errors = [issue for issue in revalidated_issues if issue.severity == "error"]
    if remaining_errors:
        for issue in remaining_errors:
            notes.append(
                f"Day {day.day_number}: unresolved validation issue "
                f"({issue.code}): {issue.message}"
            )

    final_day = repaired_day.model_copy(
        update={"issues": _merge_day_issues(day.issues, revalidated_issues)}
    )
    return final_day, revalidated_issues, notes
