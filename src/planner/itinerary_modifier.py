"""Targeted itinerary edits with a code-enforced edit-locality guard.

modify_trip() changes only one day of a trip (the target day). After the edit,
verify_edit_locality() compares the old and new trip: if any other day or any
pinned stop changed, the edit is rejected and the old trip is kept.
"""

import json
from typing import Callable, Literal, Optional

from pydantic import BaseModel

from src.places.geo import haversine_distance_km, walking_time_minutes
from src.places.place_service import search_places
from src.planner.itinerary_generator import (
    BREAK_MINUTES,
    DAY_END,
    DAY_START,
    STOPS_PER_DAY,
    _to_hhmm,
)
from src.schemas import (
    Activity,
    Day,
    EditAction,
    EditRequest,
    HoursStatus,
    Pace,
    Place,
    TimeSlot,
    Trip,
    ValidationIssue,
)
from src.validation.day_validator import validate_day

NEAR_RADIUS_KM = 1.0
FALLBACK_WALK_MINUTES = 15
# Over MCP a turn allows 8 tool calls: 1-3 searches + at most 5 validations
MAX_VALIDATIONS = 5

SLOT_RANGES = {
    TimeSlot.MORNING: (DAY_START, 12 * 60),
    TimeSlot.AFTERNOON: (12 * 60, 17 * 60),
    TimeSlot.EVENING: (17 * 60, DAY_END),
}
SLOWER_PACE = {
    Pace.INTENSIVE: Pace.BALANCED,
    Pace.BALANCED: Pace.RELAXED,
    Pace.RELAXED: Pace.RELAXED,
}

SearchFn = Callable[..., list[Place]]
ValidateFn = Callable[[Day, list[Place], Pace], list[ValidationIssue]]


class EditResult(BaseModel):
    status: Literal["applied", "not_found", "needs_info", "rejected"]
    trip: Trip
    summary: str
    target_day: Optional[int] = None
    warnings: list[str] = []
    issues: list[ValidationIssue] = []


class _EditFailed(Exception):
    """Raised inside an edit to stop and return an honest message."""

    def __init__(self, message: str, status: str = "rejected"):
        super().__init__(message)
        self.status = status



def _minutes(value: str) -> int:
    hours, mins = value.split(":")
    return int(hours) * 60 + int(mins)


def _key(item: Activity | Place) -> tuple[str, str]:
    return (item.provider.value, item.provider_id)


def _span(activity: Activity) -> str:
    return f"{activity.start}–{activity.end}"


def _slot_of(activity: Activity) -> TimeSlot:
    start = _minutes(activity.start)
    if start < 12 * 60:
        return TimeSlot.MORNING
    if start < 17 * 60:
        return TimeSlot.AFTERNOON
    return TimeSlot.EVENING


def _walk(place_a: Optional[Place], place_b: Optional[Place]) -> int:
    if place_a is None or place_b is None:
        return FALLBACK_WALK_MINUTES
    return walking_time_minutes(place_a, place_b)


def _distance(place_a: Optional[Place], place_b: Optional[Place]) -> float:
    if place_a is None or place_b is None:
        return 0.0
    return haversine_distance_km(place_a.lat, place_a.lon, place_b.lat, place_b.lon)


def _same_name(query: str, name: str) -> bool:
    query = query.casefold().strip()
    name = name.casefold().strip()
    return bool(query) and (query == name or query in name or name in query)


def _new_activity(place: Place, start: int, end: int) -> Activity:
    note = "hours not verified" if place.hours_status == HoursStatus.UNKNOWN else None
    return Activity(
        provider=place.provider,
        provider_id=place.provider_id,
        name=place.name,
        start=_to_hhmm(start),
        end=_to_hhmm(end),
        note=note,
    )


def _issue_keys(day: Day, issues: list[ValidationIssue], severity: str) -> set:
    keys = set()
    for issue in issues:
        if issue.severity != severity:
            continue
        activity_key = None
        if issue.activity_index is not None and issue.activity_index < len(day.activities):
            activity_key = _key(day.activities[issue.activity_index])
        keys.add((issue.code, activity_key))
    return keys


class _Checker:
    """Validates candidate days (each day only once) and compares them with a baseline day."""

    def __init__(self, validate_fn: ValidateFn, places: list[Place], pace: Pace):
        self.validate_fn = validate_fn
        self.places = places
        self.pace = pace
        self.calls = 0
        self._cache: dict[str, list[ValidationIssue]] = {}

    def issues(self, day: Day) -> Optional[list[ValidationIssue]]:
        date = day.date.isoformat() if day.date else None
        key = json.dumps([date] + [a.model_dump(mode="json") for a in day.activities])
        if key not in self._cache:
            if self.calls >= MAX_VALIDATIONS:
                return None
            self.calls += 1
            self._cache[key] = self.validate_fn(day, self.places, self.pace)
        return self._cache[key]

    def tier(self, baseline: Day, candidate: Day) -> Optional[int]:
        before = self.issues(baseline)
        after = self.issues(candidate)
        if before is None or after is None:
            return None
        new_errors = _issue_keys(candidate, after, "error") - _issue_keys(baseline, before, "error")
        if new_errors:
            return None
        new_warnings = _issue_keys(candidate, after, "warning") - _issue_keys(baseline, before, "warning")
        return 1 if new_warnings else 0



def _find_target_activity(day: Day, edit: EditRequest, by_key: dict) -> int:
    activities = day.activities
    if edit.target_place:
        exact = [i for i, a in enumerate(activities) if a.name.casefold() == edit.target_place.casefold()]
        matches = exact or [i for i, a in enumerate(activities) if _same_name(edit.target_place, a.name)]
        if not matches:
            raise _EditFailed(
                f"I couldn't find {edit.target_place} on Day {day.day_number}.", "not_found"
            )
        return matches[0]

    if edit.target_slot:
        matches = [i for i, a in enumerate(activities) if _slot_of(a) == edit.target_slot]
        if not matches:
            raise _EditFailed(
                f"Day {day.day_number} has no {edit.target_slot.value} activity.", "not_found"
            )
        unpinned = [i for i in matches if not activities[i].pinned]
        if not unpinned:
            return matches[0]  
        if edit.indoor is not None:
            opposite = [
                i for i in unpinned
                if by_key.get(_key(activities[i])) is None
                or by_key[_key(activities[i])].indoor is not edit.indoor
            ]
            if opposite:
                return opposite[0]
        return unpinned[0]

    unpinned = [i for i, a in enumerate(activities) if not a.pinned]
    if len(unpinned) == 1:
        return unpinned[0]
    raise _EditFailed(f"Which stop on Day {day.day_number} should I change?", "needs_info")


def _find_place_by_name(name: str, places: list[Place]) -> Optional[Place]:
    exact = [p for p in places if p.name.casefold() == name.casefold().strip()]
    if exact:
        return exact[0]
    partial = [p for p in places if _same_name(name, p.name)]
    return partial[0] if partial else None


def _similar_places(name: str, places: list[Place], limit: int = 3) -> list[str]:
    words = {w for w in name.casefold().split() if len(w) >= 4}
    similar = [p.name for p in places if words & set(p.name.casefold().split())]
    return similar[:limit]


def _search_candidates(
    search_fn: SearchFn, city: str, edit: EditRequest, near: Optional[Place]
) -> list[Place]:
    found = _search_by_filters(search_fn, city, edit, near)
    # "near the Pantheon": the landmark itself is never the place to add
    if near is not None:
        found = [place for place in found if _key(place) != _key(near)]
    return found


def _search_by_filters(
    search_fn: SearchFn, city: str, edit: EditRequest, near: Optional[Place]
) -> list[Place]:
    kwargs = {"indoor": edit.indoor}
    if near is not None:
        kwargs.update(near=near, max_distance_km=NEAR_RADIUS_KM)
    if edit.category:
        found = search_fn(city, category=edit.category, **kwargs)
        if found:
            return found
        # "museum" vs "museums", "indoor museum", or a tag such as "art": compare singular words
        wanted = {word.rstrip("s") for word in edit.category.casefold().split()}
        return [
            place for place in search_fn(city, **kwargs)
            if any(
                value.casefold().rstrip("s") in wanted
                for value in [place.category, *place.interest_tags]
            )
        ]
    return search_fn(city, **kwargs)


def _resolve_near_place(edit: EditRequest, places: list[Place]) -> Optional[Place]:
    if not edit.near_place:
        return None
    landmark = _find_place_by_name(edit.near_place, places)
    if landmark is None:
        raise _EditFailed(
            f"I couldn't find {edit.near_place} in our verified places, "
            "so I can't search near it.",
            "not_found",
        )
    return landmark


def _fit(
    place: Place,
    previous: Optional[tuple[Activity, Optional[Place]]],
    following: Optional[tuple[Activity, Optional[Place]]],
    earliest: int,
    slot: Optional[TimeSlot],
) -> Optional[tuple[int, int]]:
    """Return (start, end) for place between two stops, keeping their times, or None."""
    start = earliest
    if previous is not None:
        start = max(start, _minutes(previous[0].end) + _walk(previous[1], place))
    end = start + place.est_visit_minutes
    if following is not None:
        if end + _walk(place, following[1]) > _minutes(following[0].start):
            return None
    elif end > DAY_END:
        return None
    if slot is not None:
        slot_start, slot_end = SLOT_RANGES[slot]
        if not slot_start <= start < slot_end:
            return None
    return start, end


def _pick_best(options: list[tuple[Optional[int], Day, Place]]) -> Optional[tuple[Day, Place]]:
    """First candidate with no new problems, else the first with only new warnings."""
    for wanted in (0, 1):
        for tier, day, place in options:
            if tier == wanted:
                return day, place
    return None



def _replace(day, edit, ctx):
    index = _find_target_activity(day, edit, ctx["by_key"])
    target = day.activities[index]
    if target.pinned:
        raise _EditFailed(f"{target.name} is pinned, so I left it unchanged. Unpin it first.")

    by_key = ctx["by_key"]
    near = _resolve_near_place(edit, ctx["places"])
    category = edit.category
    if category is None and edit.indoor is None and near is None and edit.place_name is None:
        target_place = by_key.get(_key(target))
        category = target_place.category if target_place else None
    lookup = edit.model_copy(update={"category": category})

    if edit.place_name:
        wanted = _find_place_by_name(edit.place_name, ctx["places"])
        if wanted is None:
            raise _not_found(edit.place_name, ctx["places"])
        candidates = [wanted]
    else:
        candidates = _search_candidates(ctx["search_fn"], ctx["city"], lookup, near)

    used = ctx["used_keys"]
    candidates = [p for p in candidates if _key(p) not in used]
    if not candidates:
        raise _EditFailed(f"I couldn't find a verified place to replace {target.name}.", "not_found")

    previous = (day.activities[index - 1], by_key.get(_key(day.activities[index - 1]))) if index > 0 else None
    following = (
        (day.activities[index + 1], by_key.get(_key(day.activities[index + 1])))
        if index + 1 < len(day.activities) else None
    )
    anchor = near or (previous[1] if previous else by_key.get(_key(target)))
    candidates.sort(key=lambda p: _distance(anchor, p))

    options = []
    for place in candidates:
        times = _fit(place, previous, following, _minutes(target.start), None)
        if times is None:
            continue
        new_day = day.model_copy(deep=True)
        new_day.activities[index] = _new_activity(place, *times)
        tier = ctx["checker"].tier(day, new_day)
        options.append((tier, new_day, place))
        if tier == 0:
            break

    best = _pick_best(options)
    if best is None:
        raise _EditFailed(
            f"No verified replacement for {target.name} fits Day {day.day_number} "
            "(closed, too far, or no time left)."
        )
    new_day, place = best
    new = new_day.activities[index]
    return new_day, f"Day {day.day_number}: {target.name} ({_span(target)}) → {place.name} ({_span(new)})."


def _not_found(name: str, places: list[Place]) -> _EditFailed:
    message = f"I couldn't find {name} in our verified places, so I didn't add it and your trip is unchanged."
    similar = _similar_places(name, places)
    if similar:
        message += " Similar verified places: " + ", ".join(similar) + "."
    return _EditFailed(message, "not_found")


def _add(day, edit, ctx):
    by_key = ctx["by_key"]
    if edit.place_name:
        wanted = _find_place_by_name(edit.place_name, ctx["places"])
        if wanted is None:
            raise _not_found(edit.place_name, ctx["places"])
        if _key(wanted) in ctx["used_keys"]:
            day_number, planned = ctx["planned"][_key(wanted)]
            raise _EditFailed(
                f"{wanted.name} is already in your trip: Day {day_number}, {_span(planned)}."
            )
        candidates = [wanted]
        near = None
    else:
        if not (edit.category or edit.indoor is not None or edit.near_place):
            raise _EditFailed(
                "Which place would you like to add? Tell me its name or the kind of place "
                "(for example an indoor museum near the Pantheon).",
                "needs_info",
            )
        near = _resolve_near_place(edit, ctx["places"])
        candidates = [
            p for p in _search_candidates(ctx["search_fn"], ctx["city"], edit, near)
            if _key(p) not in ctx["used_keys"]
        ]
        if not candidates:
            raise _EditFailed("I couldn't find a verified place that matches this request.", "not_found")
        if near is not None:
            candidates.sort(key=lambda p: _distance(near, p))

    if len(day.activities) >= STOPS_PER_DAY[ctx["pace"]]:
        raise _EditFailed(
            f"Day {day.day_number} already has {len(day.activities)} stops, the most for a "
            f"{ctx['pace'].value} pace. Remove a stop from Day {day.day_number} first, or add it to another day."
        )

    earliest = SLOT_RANGES[edit.target_slot][0] if edit.target_slot else DAY_START
    activities = day.activities
    options = []
    for place in candidates:
        for position in range(len(activities) + 1):
            previous = (activities[position - 1], by_key.get(_key(activities[position - 1]))) if position > 0 else None
            following = (
                (activities[position], by_key.get(_key(activities[position])))
                if position < len(activities) else None
            )
            times = _fit(place, previous, following, earliest, edit.target_slot)
            if times is None:
                continue
            new_day = day.model_copy(deep=True)
            new_day.activities.insert(position, _new_activity(place, *times))
            options.append((ctx["checker"].tier(day, new_day), new_day, place))
            break
        if options and options[-1][0] == 0:
            break

    best = _pick_best(options)
    if best is None:
        where = f"the {edit.target_slot.value} of " if edit.target_slot else ""
        if edit.place_name:
            wanted = candidates[0]
            message = f"{wanted.name} doesn't fit {where}Day {day.day_number}"
            if wanted.opening_hours:
                message += f": it is open {wanted.opening_hours}, or there is no time left to walk there"
            else:
                message += " (no time left to walk there)"
            raise _EditFailed(message + ". Your trip is unchanged.")
        raise _EditFailed(
            f"No matching verified place fits {where}Day {day.day_number} "
            "(closed at that time, or no time left to walk there)."
        )
    new_day, place = best
    added = next(a for a in new_day.activities if _key(a) == _key(place))
    return new_day, f"Day {day.day_number}: added {place.name} ({_span(added)})."


def _remove(day, edit, ctx):
    index = _find_target_activity(day, edit, ctx["by_key"])
    target = day.activities[index]
    if target.pinned:
        raise _EditFailed(f"{target.name} is pinned, so I didn't remove it. Unpin it first.")
    new_day = day.model_copy(deep=True)
    del new_day.activities[index]
    return new_day, f"Day {day.day_number}: removed {target.name} ({_span(target)})."


def _change_pace(day, edit, ctx):
    new_pace = Pace(edit.new_pace) if edit.new_pace else SLOWER_PACE[ctx["pace"]]
    by_key = ctx["by_key"]
    checker = _Checker(ctx["validate_fn"], ctx["places"], new_pace)
    max_stops = STOPS_PER_DAY[new_pace]
    originals = day.activities
    pinned = [a for a in originals if a.pinned]
    if len(pinned) > max_stops:
        raise _EditFailed(
            f"Day {day.day_number} has {len(pinned)} pinned stops, but a {new_pace.value} day has at most "
            f"{max_stops}. Unpin the stops I may remove, then ask again."
        )
    free_slots = max_stops - len(pinned)

    baseline = day.model_copy(update={"activities": list(pinned)}, deep=True)
    kept: list[Activity] = []
    removed: list[str] = []
    previous: Optional[tuple[Activity, Optional[Place]]] = None
    day_start = _minutes(originals[0].start) if originals else DAY_START

    for position, activity in enumerate(originals):
        place = by_key.get(_key(activity))
        if activity.pinned:
            kept.append(activity)
            previous = (activity, place)
            continue
        if sum(not a.pinned for a in kept) >= free_slots or place is None:
            removed.append(activity.name)
            continue

        if previous is None:
            start = day_start
        else:
            gap = max(BREAK_MINUTES[new_pace], _walk(previous[1], place))
            start = _minutes(previous[0].end) + gap
        end = start + (_minutes(activity.end) - _minutes(activity.start))
        next_pinned = next((a for a in originals[position + 1:] if a.pinned), None)
        if next_pinned is not None:
            fits = end + _walk(place, by_key.get(_key(next_pinned))) <= _minutes(next_pinned.start)
        else:
            fits = end <= DAY_END
        if not fits:
            removed.append(activity.name)
            continue

        moved = activity.model_copy(update={"start": _to_hhmm(start), "end": _to_hhmm(end)})
        later_pinned = [a for a in originals[position + 1:] if a.pinned]
        trial = day.model_copy(update={"activities": kept + [moved] + later_pinned}, deep=True)
        if checker.tier(baseline, trial) is None:
            removed.append(activity.name)
            continue
        kept.append(moved)
        previous = (moved, place)

    new_day = day.model_copy(update={"activities": kept}, deep=True)
    summary = (
        f"Day {day.day_number} is now {new_pace.value}: "
        f"{len(originals)} → {len(kept)} stops."
    )
    if removed:
        summary += " Removed: " + ", ".join(removed) + "."
    moved_names = [
        a.name for a in kept
        if not a.pinned and any(_key(a) == _key(o) and a.start != o.start for o in originals)
    ]
    if moved_names:
        summary += " New times for: " + ", ".join(moved_names) + "."
    if not removed and not moved_names:
        summary = (
            f"Day {day.day_number} already fits a {new_pace.value} pace ({len(kept)} stops with enough "
            "breaks), so I didn't change it. Tell me which stop to remove if you want a lighter day."
        )
    ctx["checker"] = checker
    return new_day, summary


ACTIONS = {
    EditAction.REPLACE_ACTIVITY: _replace,
    EditAction.ADD_ACTIVITY: _add,
    EditAction.REMOVE_ACTIVITY: _remove,
    EditAction.CHANGE_PACE: _change_pace,
}



def verify_edit_locality(old_trip: Trip, new_trip: Trip, target_day: int) -> list[str]:
    """Return what changed outside the allowed scope (empty list = the edit is local)."""
    problems = []
    if (old_trip.city, old_trip.pace, old_trip.request) != (new_trip.city, new_trip.pace, new_trip.request):
        problems.append("trip settings (city, pace or request) changed")

    old_days = {day.day_number: day for day in old_trip.days}
    new_days = {day.day_number: day for day in new_trip.days}
    if set(old_days) != set(new_days):
        problems.append("days were added or removed")

    for number, old_day in old_days.items():
        new_day = new_days.get(number)
        if new_day is None:
            continue
        if number != target_day and new_day.model_dump() != old_day.model_dump():
            problems.append(f"Day {number} changed but only Day {target_day} may change")
        new_activities = [a.model_dump() for a in new_day.activities]
        for activity in old_day.activities:
            if activity.pinned and activity.model_dump() not in new_activities:
                problems.append(f"pinned stop {activity.name} on Day {number} changed")
    return problems



def _choose_days(trip: Trip, edit: EditRequest) -> list[int]:
    """The day to edit, or every day in order for an "add" without a day."""
    numbers = [day.day_number for day in trip.days]
    if edit.target_day is not None:
        if edit.target_day not in numbers:
            raise _EditFailed(f"Your trip has no Day {edit.target_day}.")
        return [edit.target_day]
    if edit.target_place:
        found = [
            day.day_number for day in trip.days
            if any(_same_name(edit.target_place, a.name) for a in day.activities)
        ]
        if len(found) == 1:
            return found
    if len(numbers) == 1 or EditAction(edit.action) == EditAction.ADD_ACTIVITY:
        return numbers
    raise _EditFailed("Which day should I change?", "needs_info")


def modify_trip(
    trip: Trip,
    edit_request: EditRequest,
    *,
    search_fn: SearchFn = search_places,
    validate_day_fn: ValidateFn = validate_day,
) -> EditResult:
    """Apply one targeted edit to one day; anything else in the trip stays unchanged."""
    try:
        day_numbers = _choose_days(trip, edit_request)
    except _EditFailed as failed:
        return EditResult(status=failed.status, trip=trip, summary=str(failed))

    places = search_fn(trip.city)
    pace = Pace(trip.pace)
    ctx = {
        "city": trip.city,
        "pace": pace,
        "places": places,
        "by_key": {_key(p): p for p in places},
        "used_keys": {_key(a) for day in trip.days for a in day.activities},
        "planned": {_key(a): (day.day_number, a) for day in trip.days for a in day.activities},
        "search_fn": search_fn,
        "validate_fn": validate_day_fn,
        "checker": _Checker(validate_day_fn, places, pace),
        "warnings": [],
    }
    if len(day_numbers) > 1:
        limit = STOPS_PER_DAY[pace]
        day_numbers = [d.day_number for d in trip.days if len(d.activities) < limit]
        if not day_numbers:
            return EditResult(
                status="rejected",
                trip=trip,
                summary=f"Every day already has {limit} stops, the most for a {pace.value} pace. "
                "Remove a stop first, then ask again.",
            )
    failures: list[str] = []
    for target_day in day_numbers:
        day = next(d for d in trip.days if d.day_number == target_day)
        try:
            new_day, summary = ACTIONS[EditAction(edit_request.action)](day, edit_request, ctx)
            break
        except _EditFailed as failed:
            if len(day_numbers) == 1 or failed.status == "not_found":
                return EditResult(
                    status=failed.status, trip=trip, summary=str(failed), target_day=target_day
                )
            if str(failed) not in failures:
                failures.append(str(failed))
    else:
        return EditResult(
            status="rejected",
            trip=trip,
            summary="I couldn't fit it into any day. " + " ".join(failures),
        )

    issues = ctx["checker"].issues(new_day)
    if issues is None:
        issues = validate_day_fn(new_day, places, ctx["checker"].pace)
    new_day.issues = issues

    new_trip = trip.model_copy(deep=True)
    new_trip.days = [new_day if d.day_number == target_day else d.model_copy(deep=True) for d in trip.days]

    problems = verify_edit_locality(trip, new_trip, target_day)
    if problems:
        return EditResult(
            status="rejected",
            trip=trip,
            summary="I didn't apply this edit because it would have changed more than "
            f"Day {target_day}. Your trip is unchanged.",
            target_day=target_day,
            warnings=["Edit-locality guard: " + p for p in problems],
        )

    new_trip.history = list(trip.history) + [f"{edit_request.action.value}: day {target_day}"]
    others = [str(d.day_number) for d in trip.days if d.day_number != target_day]
    if others:
        summary += f" Day {', '.join(others)} and pinned stops are unchanged."
    elif any(a.pinned for a in day.activities):
        summary += " Pinned stops are unchanged."
    return EditResult(
        status="applied",
        trip=new_trip,
        summary=summary,
        target_day=target_day,
        warnings=ctx["warnings"],
        issues=issues,
    )
