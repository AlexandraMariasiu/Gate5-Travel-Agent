from collections.abc import Callable, Iterable, Sequence
from datetime import date

from src.places.geo import haversine_distance_km, walking_time_minutes
from src.planner.itinerary_generator import BREAK_MINUTES, DAY_END, DAY_START, STOPS_PER_DAY
from src.schemas import Activity, Day, HoursStatus, Pace, Place, Trip, ValidationIssue
from src.validation.day_validator import _opening_intervals, validate_day

ValidateDayFn = Callable[[Day, Iterable[Place], Pace | str], list[ValidationIssue]]

_VALIDATOR_CODES = frozenset({
    "PLACE_NOT_FOUND", "DUPLICATE_PLACE", "DUPLICATE_PLACE_ACROSS_DAYS",
    "OVERLAP", "INVALID_TIME_WINDOW", "INSUFFICIENT_WALKING_TIME",
    "OUTSIDE_OPENING_HOURS", "HOURS_NOT_VERIFIED", "OPENING_HOURS_UNSUPPORTED",
    "HOURS_DATE_UNKNOWN", "PACE_LIMIT_EXCEEDED",
})


def _key(item: Place | Activity) -> tuple[str, str]:
    return item.provider.value, item.provider_id


def _to_minutes(hhmm: str) -> int:
    hours, mins = hhmm.split(":")
    return int(hours) * 60 + int(mins)


def _to_hhmm(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _gap_minutes(previous: Place, current: Place, pace: Pace) -> int:
    return max(BREAK_MINUTES[pace], walking_time_minutes(previous, current))


def _find_valid_start(place: Place, when: date | None, earliest: int, duration: int) -> int | None:
    """Return the earliest feasible start minute before DAY_END, or None."""
    if earliest + duration > DAY_END:
        return None
    if place.hours_status == HoursStatus.UNKNOWN:
        return earliest
    intervals = _opening_intervals(place.opening_hours or "", when)
    if intervals is None:
        return earliest  # Unsupported OSM syntax only produces a warning, not an error.
    for opening, closing in sorted(intervals):
        start = max(earliest, opening)
        if start + duration <= min(closing, DAY_END):
            return start
    return None


def _pick_replacement(
    allowed_places: Sequence[Place],
    used_keys: set[tuple[str, str]],
    when: date | None,
    previous_place: Place | None,
    previous_end: int,
    pace: Pace,
) -> tuple[Place, int] | None:
    """Pick the nearest unused allowed place that fits after previous_place."""
    options: list[tuple[tuple[int, float, str, str], Place, int]] = []
    for place in allowed_places:
        if _key(place) in used_keys:
            continue
        earliest = DAY_START if previous_place is None else previous_end + _gap_minutes(previous_place, place, pace)
        start = _find_valid_start(place, when, earliest, place.est_visit_minutes)
        if start is None:
            continue
        dist = 0.0 if previous_place is None else haversine_distance_km(previous_place.lat, previous_place.lon, place.lat, place.lon)
        known_hours = place.hours_status == HoursStatus.KNOWN and _opening_intervals(place.opening_hours or "", when) is not None
        options.append(((0 if known_hours else 1, dist, place.name, place.provider_id), place, start))
    if not options:
        return None
    _, best_place, best_start = min(options, key=lambda item: item[0])
    return best_place, best_start


def _merge_issues(existing: Sequence[ValidationIssue], latest: Sequence[ValidationIssue]) -> list[ValidationIssue]:
    preserved = [i for i in existing if i.severity == "warning" and i.code not in _VALIDATOR_CODES]
    return [*preserved, *latest]


def enforce_allow_list(trip: Trip, allowed_places: Iterable[Place]) -> tuple[Trip, list[str]]:
    """Drop any activity not present in allowed_places (returns a new Trip copy)."""
    allowed_keys = {_key(p) for p in allowed_places}
    warnings: list[str] = []
    filtered_days: list[Day] = []

    for day in trip.days:
        kept: list[Activity] = []
        for act in day.activities:
            if _key(act) in allowed_keys:
                kept.append(act)
            else:
                warnings.append(
                    f"Day {day.day_number}: removed '{act.name}' ({act.provider.value}:{act.provider_id}) "
                    "because it is not in the verified search results."
                )
        filtered_days.append(day.model_copy(update={"activities": kept}))

    history = [*trip.history, "allow_list_filtered"] if warnings else list(trip.history)
    return trip.model_copy(update={"days": filtered_days, "history": history}), warnings


def _build_repaired_day(
    day: Day,
    errors: Sequence[ValidationIssue],
    allowed_places: Sequence[Place],
    pace: Pace,
    excluded_keys: set[tuple[str, str]],
) -> tuple[Day, list[str]]:
    """Apply one repair pass (filter/trim, then shift, swap, or drop)."""
    place_by_key = {_key(p): p for p in allowed_places}
    max_stops = STOPS_PER_DAY[pace]
    notes: list[str] = []

    errors_by_index: dict[int, set[str]] = {}
    has_unindexed_error = False
    for issue in errors:
        if issue.activity_index is None:
            has_unindexed_error = True
        else:
            errors_by_index.setdefault(issue.activity_index, set()).add(issue.code)

    # 1. Remove unverified/duplicate stops and trim to the pace limit.
    kept: list[tuple[int, Activity, Place, set[str]]] = []
    seen: set[tuple[str, str]] = set()
    for idx, act in enumerate(day.activities):
        key, codes = _key(act), errors_by_index.get(idx, set())
        if key not in place_by_key or "PLACE_NOT_FOUND" in codes:
            notes.append(f"Day {day.day_number}: dropped unverified stop '{act.name}'.")
        elif key in seen or "DUPLICATE_PLACE" in codes:
            notes.append(f"Day {day.day_number}: dropped duplicate stop '{act.name}'.")
        else:
            seen.add(key)
            kept.append((idx, act, place_by_key[key], codes))

    if len(kept) > max_stops:
        for _, act, _, _ in kept[max_stops:]:
            notes.append(f"Day {day.day_number}: dropped '{act.name}' to stay within the {pace.value} pace limit ({max_stops} stops).")
        kept = kept[:max_stops]

    kept.sort(key=lambda item: (_to_minutes(item[1].start), item[0]))
    if has_unindexed_error and not notes and not errors_by_index and kept:
        notes.append(f"Day {day.day_number}: dropped '{kept.pop()[1].name}' to resolve a schedule error.")

    # 2. Reflow chronologically: shift if possible, else swap, else drop.
    repaired: list[Activity] = []
    used_keys = set(excluded_keys)
    later_keys = {_key(p) for _, _, p, _ in kept}
    prev_place: Place | None = None
    prev_end = DAY_START

    for _, act, place, codes in kept:
        key = _key(place)
        later_keys.discard(key)
        orig_start, orig_end = _to_minutes(act.start), _to_minutes(act.end)
        duration = orig_end - orig_start if orig_end > orig_start else place.est_visit_minutes
        if prev_place is None:
            earliest = DAY_START if (codes & {"OUTSIDE_OPENING_HOURS", "INVALID_TIME_WINDOW"}) else min(orig_start, DAY_START)
        else:
            earliest = prev_end + _gap_minutes(prev_place, place, pace)

        new_start: int | None = None
        if not (codes - _VALIDATOR_CODES):
            if codes & {"OUTSIDE_OPENING_HOURS", "INVALID_TIME_WINDOW"}:
                new_start = _find_valid_start(place, day.date, earliest, duration)
            else:
                preferred = max(orig_start, earliest)
                new_start = _find_valid_start(place, day.date, preferred, duration)
                if new_start is None and preferred > earliest:
                    new_start = _find_valid_start(place, day.date, earliest, duration)

        if new_start is not None:
            new_end = new_start + duration
            if new_start != orig_start or new_end != orig_end:
                notes.append(f"Day {day.day_number}: shifted '{act.name}' to {_to_hhmm(new_start)}-{_to_hhmm(new_end)}.")
            repaired.append(act.model_copy(update={"start": _to_hhmm(new_start), "end": _to_hhmm(new_end)}))
            used_keys.add(key)
            prev_place, prev_end = place, new_end
            continue

        replacement = _pick_replacement(allowed_places, used_keys | later_keys | {key}, day.date, prev_place, prev_end, pace)
        if replacement is not None:
            new_place, rep_start = replacement
            rep_end = rep_start + new_place.est_visit_minutes
            note = "hours not verified" if new_place.hours_status == HoursStatus.UNKNOWN else None
            repaired.append(Activity(
                provider=new_place.provider, provider_id=new_place.provider_id, name=new_place.name,
                start=_to_hhmm(rep_start), end=_to_hhmm(rep_end), note=note,
            ))
            used_keys.add(_key(new_place))
            prev_place, prev_end = new_place, rep_end
            notes.append(f"Day {day.day_number}: swapped '{act.name}' with '{new_place.name}' ({_to_hhmm(rep_start)}-{_to_hhmm(rep_end)}).")
        else:
            notes.append(f"Day {day.day_number}: dropped '{act.name}' because no valid slot or replacement was available.")

    return day.model_copy(update={"activities": repaired}), notes


def repair_day(
    day: Day,
    allowed_places: Sequence[Place],
    pace: Pace | str,
    validate_day_fn: ValidateDayFn = validate_day,
    *,
    excluded_keys: set[tuple[str, str]] | None = None,
) -> tuple[Day, list[ValidationIssue], list[str]]:
    """Validate day and run at most one repair + re-validation pass if errors exist."""
    pace_enum = Pace(pace)
    allowed_list = list(allowed_places)
    initial_issues = list(validate_day_fn(day, allowed_list, pace_enum))
    initial_errors = [i for i in initial_issues if i.severity == "error"]

    if not initial_errors:
        merged = _merge_issues(day.issues, initial_issues)
        return day.model_copy(update={"issues": merged}), merged, []

    repaired_day, notes = _build_repaired_day(day, initial_errors, allowed_list, pace_enum, set(excluded_keys or ()))
    revalidated = list(validate_day_fn(repaired_day, allowed_list, pace_enum))
    for issue in revalidated:
        if issue.severity == "error":
            notes.append(f"Day {day.day_number}: unresolved validation issue ({issue.code}): {issue.message}")

    merged = _merge_issues(day.issues, revalidated)
    return repaired_day.model_copy(update={"issues": merged}), merged, notes
