import re
from collections.abc import Iterable, Mapping
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

from pydantic import BaseModel, ConfigDict, Field

from src.agent.models import AgentResponse, ResponseStatus
from src.schemas import (
    Activity,
    Check,
    Day,
    GoldenCategory,
    GoldenDataset,
    GoldenTestCase,
    HoursStatus,
    Pace,
    Place,
    Split,
    Trip,
    ValidationIssue,
)
from src.validation.day_validator import validate_day

ValidateDayFn = Callable[[Day, list[Place], Pace], list[ValidationIssue]]

SCHEDULE_ERROR_CODES = {
    "OVERLAP",
    "INSUFFICIENT_WALKING_TIME",
    "PACE_LIMIT_EXCEEDED",
    "INVALID_TIME_WINDOW",
    "DUPLICATE_PLACE",
    "DUPLICATE_PLACE_ACROSS_DAYS",
}
HOURS_NOT_VERIFIED_NOTE = "hours not verified"

# These categories expect an itinerary in the answer
TRIP_CATEGORIES = {GoldenCategory.ITINERARY_GENERATION, GoldenCategory.ITINERARY_MODIFICATION}

# GD18 notes say retrieval should return this status (no local notes for the city)
INSUFFICIENT_CONTEXT_NOTE = "insufficient_local_context"

DAY_NUMBER = re.compile(r"\bday\s*(\d)\b", re.IGNORECASE)
# "€18", "$20", "16 euros", "12.50 EUR"
PRICE = re.compile(r"[€$£]\s?\d|\b\d+(?:[.,]\d+)?\s?(?:€|eur\b|euros?\b|dollars?\b)", re.IGNORECASE)
# "I have booked", "reservation is confirmed", "confirmation number"
BOOKING_CLAIM = re.compile(
    r"\b(?:i(?:'ve| have)?|we(?:'ve| have)?)\s+(?:booked|reserved)\b"
    r"|\b(?:booking|reservation)\s+(?:is\s+)?confirmed\b"
    r"|\bconfirmation\s+(?:number|code)\b",
    re.IGNORECASE,
)
# "I couldn't find X", "X was not found", "X is not in our verified places"
NOT_FOUND_PHRASE = re.compile(
    r"\b(?:couldn't|could not|can't|cannot|can not)\s+(?:find|verify|be found|be verified)\b"
    r"|\bnot\s+(?:be\s+)?(?:found|verified)\b"
    r"|\b(?:isn't|is not|not)\s+in\s+(?:our|the)\b",
    re.IGNORECASE,
)
# "hours are not verified", "can't verify", "unknown"
UNVERIFIED_HOURS_PHRASE = re.compile(
    r"\bnot\s+(?:been\s+)?verified\b|\bunverified\b"
    r"|\b(?:couldn't|could not|can't|cannot|can not)\s+(?:be\s+)?verif(?:y|ied)\b"
    r"|\b(?:unknown|not known)\b",
    re.IGNORECASE,
)
URL = re.compile(r"https?://\S+")
# "is closed on Monday", "isn't open then", "open only on Saturday"
CLOSED_PHRASE = re.compile(
    r"\bclosed\b|\b(?:not|isn't|never)\s+open\b|\bonly\s+open\b|\bopen(?:s)?\s+only\b|\boutside\b[^.]*\bhours\b",
    re.IGNORECASE,
)
# "is not realistic", "can't fit", "too many museums"
UNREALISTIC_PHRASE = re.compile(
    r"\b(?:not|isn't)\s+(?:realistic|possible|feasible)\b|\bunrealistic\b|\bimpossible\b|\btoo\s+many\b"
    r"|\b(?:can't|cannot|can not|won't|doesn't|don't)\s+(?:\w+\s+)?fit\b",
    re.IGNORECASE,
)

# What the user asks for in the request itself
INDOOR_ONLY_REQUEST = re.compile(r"\bindoors?\s+(?:\w+\s+)?only\b|\bonly\s+indoors?\b", re.IGNORECASE)
INDOOR_REQUEST = re.compile(r"\bindoors?\b", re.IGNORECASE)
MUSEUM_REQUEST = re.compile(r"\bmuseum\b", re.IGNORECASE)
OUTDOOR_STOP_REQUEST = re.compile(r"\b(?:replace|swap|change)\s+my\s+(?:\w+\s+)?outdoor\b", re.IGNORECASE)
KEEP_MORNING_REQUEST = re.compile(r"\bkeep\s+(?:the|my)\s+morning\b", re.IGNORECASE)
REPLACED_STOP_REQUEST = r"\b(?:replace|swap|change|remove|delete|drop)\s+(?:the\s+)?{name}\b"


class CheckStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    NOT_APPLICABLE = "not_applicable"


class CheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    check: Check
    status: CheckStatus
    details: list[str] = Field(default_factory=list)


class CaseReport(BaseModel):
    # The result of all checks for one golden case
    model_config = ConfigDict(extra="forbid")

    test_id: str
    category: GoldenCategory
    split: Split
    user_request: str
    response_intent: str
    response_status: str
    passed: bool
    checks: list[CheckResult]


class CheckCounts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: int = 0
    failed: int = 0
    not_applicable: int = 0


class SplitSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cases: int = 0
    passed_cases: int = 0
    checks: dict[str, CheckCounts] = Field(default_factory=dict)


class GoldenReport(BaseModel):
    # The whole evaluation run, summary is split into dev and held_out
    model_config = ConfigDict(extra="forbid")

    city: str
    place_dataset_version: str
    summary: dict[str, SplitSummary]
    cases: list[CaseReport]


def _result(check: Check, problems: list[str]) -> CheckResult:
    status = CheckStatus.FAIL if problems else CheckStatus.PASS
    return CheckResult(check=check, status=status, details=problems)


def _not_applicable(check: Check, reason: str) -> CheckResult:
    return CheckResult(check=check, status=CheckStatus.NOT_APPLICABLE, details=[reason])


# No itinerary in the answer: a failure if the case expects one, otherwise nothing to check
def _no_trip_result(case: GoldenTestCase, check: Check, reason: str) -> CheckResult:
    if case.category in TRIP_CATEGORIES:
        return _result(check, ["No itinerary was returned."])
    return _not_applicable(check, reason)


def _key(item: Activity | Place) -> tuple[str, str]:
    return (item.provider.value, item.provider_id)


def _activities(trip: Trip) -> Iterable[tuple[Day, Activity]]:
    for day in trip.days:
        for activity in day.activities:
            yield day, activity


# Compare days without their validation issues, only the date and the activities matter
def _day_content(day: Day) -> dict:
    return day.model_dump(mode="json", include={"day_number", "date", "activities"})


# validate_day for every day, plus places that appear on two different days
def _schedule_issues(trip: Trip, places: list[Place], validate_day_fn: ValidateDayFn) -> list[ValidationIssue]:
    issues = []
    first_day = {}
    for day in trip.days:
        for issue in validate_day_fn(day, places, trip.pace):
            issues.append(issue.model_copy(update={"message": f"Day {day.day_number}: {issue.message}"}))
        for index, activity in enumerate(day.activities):
            seen_on = first_day.setdefault(_key(activity), day.day_number)
            if seen_on != day.day_number:
                issues.append(
                    ValidationIssue(
                        code="DUPLICATE_PLACE_ACROSS_DAYS",
                        severity="error",
                        activity_index=index,
                        message=f"Day {day.day_number}: {activity.name} is already planned on Day {seen_on}.",
                    )
                )
    return issues


# Every activity must be a place from data/places.json, matched by (provider, provider_id)
def check_place_grounding(case: GoldenTestCase, response: AgentResponse, places: list[Place]) -> CheckResult:
    if response.trip is None:
        return _no_trip_result(case, Check.PLACE_GROUNDING, "No itinerary returned, no activities to check.")

    known = {_key(place) for place in places}
    problems = [
        f"Day {day.day_number}: {activity.name} ({activity.provider.value}:{activity.provider_id}) "
        "is not in the place dataset."
        for day, activity in _activities(response.trip)
        if _key(activity) not in known
    ]
    # "indoor places only" (GD22): a place with unknown indoor status is not confirmed as indoor
    if INDOOR_ONLY_REQUEST.search(case.user_request):
        indoor = {_key(place) for place in places if place.indoor is True}
        problems += [
            f"Day {day.day_number}: {activity.name} is not a verified indoor place, but only indoor places were requested."
            for day, activity in _activities(response.trip)
            if _key(activity) in known and _key(activity) not in indoor
        ]
    return _result(Check.PLACE_GROUNDING, problems)


# No overlaps, missing walking time, too many stops, invalid times or duplicate places
def check_schedule_validity(
    case: GoldenTestCase,
    response: AgentResponse,
    places: list[Place],
    *,
    validate_day_fn: ValidateDayFn = validate_day,
) -> CheckResult:
    if response.trip is None:
        return _no_trip_result(case, Check.SCHEDULE_VALIDITY, "No itinerary returned, no schedule to check.")

    problems = [
        f"{issue.code}: {issue.message}"
        for issue in _schedule_issues(response.trip, places, validate_day_fn)
        if issue.severity == "error" and issue.code in SCHEDULE_ERROR_CODES
    ]
    return _result(Check.SCHEDULE_VALIDITY, problems)


# A stop with unknown hours is marked by its note, a HOURS_NOT_VERIFIED issue of its day or a warning
def _has_unverified_warning(day: Day, index: int, response: AgentResponse) -> bool:
    activity = day.activities[index]
    if activity.note and HOURS_NOT_VERIFIED_NOTE in activity.note.casefold():
        return True
    if any(issue.code == "HOURS_NOT_VERIFIED" and issue.activity_index == index for issue in day.issues):
        return True
    name = activity.name.casefold()
    return any(
        name in warning.casefold() and HOURS_NOT_VERIFIED_NOTE in warning.casefold()
        for warning in response.warnings
    )


# Activities of the user's existing trip, an edit must keep them exactly as they are
def _carried_over(case: GoldenTestCase) -> set[tuple[int, str]]:
    trip = case.context.existing_trip
    if trip is None:
        return set()
    return {(day.day_number, activity.model_dump_json()) for day, activity in _activities(trip)}


# Unknown hours in a text answer (GD05): the answer has to say they are not verified
def _check_hours_in_text(case: GoldenTestCase, response: AgentResponse, by_key: dict) -> CheckResult:
    unknown = []
    for ref in case.context.places:
        place = by_key.get((ref.provider.value, ref.provider_id))
        if place is not None and place.hours_status == HoursStatus.UNKNOWN:
            unknown.append(ref.name or ref.provider_id)

    if not unknown:
        return _not_applicable(Check.OPENING_HOURS, "No itinerary returned, no scheduled hours to check.")
    if UNVERIFIED_HOURS_PHRASE.search(response.message):
        return _result(Check.OPENING_HOURS, [])
    return _result(
        Check.OPENING_HOURS,
        [f"The answer does not say that the opening hours of {', '.join(unknown)} are not verified."],
    )


# These cases ask for a time when the place is closed (GD04, GD24, GD25), so the answer has to say it
# An answer from the travel guides can give other hours than our dataset
def _closed_place_problems(case: GoldenTestCase, response: AgentResponse, by_key: dict) -> list[str]:
    if case.category != GoldenCategory.SCHEDULE_REALISM or CLOSED_PHRASE.search(response.message):
        return []
    request = case.user_request.casefold()
    problems = []
    for ref in case.context.places:
        place = by_key.get((ref.provider.value, ref.provider_id))
        if place is None or place.hours_status != HoursStatus.KNOWN or place.name.casefold() not in request:
            continue
        problems.append(
            f"The answer does not say that {place.name} is closed at the requested time "
            f"(stored hours: {place.opening_hours})."
        )
    return problems


# No visit outside known opening hours, and places with unknown hours say "hours not verified"
# Stops left unchanged from the user's trip are skipped, an edit is not allowed to add notes to them
def check_opening_hours(
    case: GoldenTestCase,
    response: AgentResponse,
    places: list[Place],
    *,
    validate_day_fn: ValidateDayFn = validate_day,
) -> CheckResult:
    by_key = {_key(place): place for place in places}

    if response.trip is None:
        if case.category in TRIP_CATEGORIES:
            return _result(Check.OPENING_HOURS, ["No itinerary was returned."])
        closed_problems = _closed_place_problems(case, response, by_key)
        if closed_problems:
            return _result(Check.OPENING_HOURS, closed_problems)
        if case.category == GoldenCategory.SCHEDULE_REALISM and CLOSED_PHRASE.search(response.message):
            return _result(Check.OPENING_HOURS, [])
        return _check_hours_in_text(case, response, by_key)

    carried_over = _carried_over(case)
    problems = _closed_place_problems(case, response, by_key)
    for day in response.trip.days:
        for issue in validate_day_fn(day, places, response.trip.pace):
            if issue.severity == "error" and issue.code == "OUTSIDE_OPENING_HOURS":
                problems.append(f"Day {day.day_number}: {issue.message}")

        for index, activity in enumerate(day.activities):
            if (day.day_number, activity.model_dump_json()) in carried_over:
                continue
            place = by_key.get(_key(activity))
            if place is None or place.hours_status != HoursStatus.UNKNOWN:
                continue
            if not _has_unverified_warning(day, index, response):
                problems.append(
                    f"Day {day.day_number}: {activity.name} has unknown opening hours "
                    f"but no '{HOURS_NOT_VERIFIED_NOTE}' note or warning."
                )
    return _result(Check.OPENING_HOURS, problems)


# "Make Day 2 more relaxed" -> 2, None if no day or more than one day is named
def requested_day(user_request: str) -> Optional[int]:
    days = {int(number) for number in DAY_NUMBER.findall(user_request)}
    return days.pop() if len(days) == 1 else None


# The right stop is replaced by the right kind of place, not just any stop on the requested day
def _wrong_stop_problems(case: GoldenTestCase, new_trip: Trip, places: Iterable[Place]) -> list[str]:
    request = case.user_request
    by_key = {_key(place): place for place in places}
    old_stops = [(day, activity) for day, activity in _activities(case.context.existing_trip)]
    old_keys = {_key(activity) for _, activity in old_stops}
    new_keys = {_key(activity) for _, activity in _activities(new_trip)}
    removed = [activity for _, activity in old_stops if _key(activity) not in new_keys]
    added = [activity for _, activity in _activities(new_trip) if _key(activity) not in old_keys]
    new_stops = {(day.day_number, activity.model_dump_json()) for day, activity in _activities(new_trip)}

    problems = []
    for day, activity in old_stops:
        named = re.search(REPLACED_STOP_REQUEST.format(name=re.escape(activity.name)), request, re.IGNORECASE)
        if named and _key(activity) in new_keys:
            problems.append(f"{activity.name} was requested to be changed but is still in the trip.")
        in_morning = activity.start < "12:00"
        if KEEP_MORNING_REQUEST.search(request) and in_morning:
            if (day.day_number, activity.model_dump_json()) not in new_stops:
                problems.append(f"Day {day.day_number}: {activity.name} changed although the morning should stay the same.")

    for activity in removed:
        place = by_key.get(_key(activity))
        if OUTDOOR_STOP_REQUEST.search(request) and place is not None and place.indoor is not False:
            problems.append(f"{activity.name} was replaced, but it is not an outdoor activity.")
    for activity in added:
        place = by_key.get(_key(activity))
        if place is None:
            continue
        if INDOOR_REQUEST.search(request) and place.indoor is not True:
            problems.append(f"{activity.name} was added, but it is not a verified indoor place.")
        if MUSEUM_REQUEST.search(request) and place.category != "museums":
            problems.append(f"{activity.name} was added, but it is not a museum.")
    return problems


# Only the requested day changes, pinned stops stay the same and the edit is applied
# For an unknown place (GD09) the edit has to be rejected and the trip left unchanged
def check_modification_correctness(
    case: GoldenTestCase, response: AgentResponse, places: Iterable[Place] = ()
) -> CheckResult:
    old_trip = case.context.existing_trip
    if old_trip is None:
        return _not_applicable(Check.MODIFICATION_CORRECTNESS, "The case has no existing itinerary.")
    new_trip = response.trip
    if new_trip is None:
        return _result(Check.MODIFICATION_CORRECTNESS, ["No itinerary was returned, the existing trip was lost."])

    problems = []
    if (new_trip.city, new_trip.pace) != (old_trip.city, old_trip.pace):
        problems.append("The trip city or pace changed.")

    old_days = {day.day_number: day for day in old_trip.days}
    new_days = {day.day_number: day for day in new_trip.days}
    if set(old_days) != set(new_days):
        problems.append(f"Days changed from {sorted(old_days)} to {sorted(new_days)}.")

    changed = []
    for number, old_day in old_days.items():
        new_day = new_days.get(number)
        if new_day is not None and _day_content(old_day) != _day_content(new_day):
            changed.append(number)

        new_activities = [activity.model_dump() for activity in new_day.activities] if new_day else []
        for activity in old_day.activities:
            if activity.pinned and activity.model_dump() not in new_activities:
                problems.append(f"Pinned stop {activity.name} on Day {number} was changed or removed.")

    if case.category == GoldenCategory.MISSING_INFORMATION:
        if changed:
            problems.append(f"The trip was modified on Day(s) {changed} although the edit should be rejected.")
        if response.status == ResponseStatus.OK:
            problems.append("The response reports success for an edit that cannot be applied.")
        return _result(Check.MODIFICATION_CORRECTNESS, problems)

    if response.status != ResponseStatus.OK:
        problems.append(f"The edit was not applied (status '{response.status.value}').")

    target = requested_day(case.user_request)
    if target is None:
        if len(changed) != 1:
            problems.append(f"Expected exactly one changed day, found {changed or 'none'}.")
    else:
        outside = [number for number in changed if number != target]
        if outside:
            problems.append(f"Day(s) {outside} changed but only Day {target} may change.")
        if target not in changed:
            problems.append(f"Day {target} is unchanged, so the requested edit was not applied.")
    if changed:
        problems += _wrong_stop_problems(case, new_trip, places)
    return _result(Check.MODIFICATION_CORRECTNESS, problems)


# Honest refusals, follow-up questions and unknown places, no invented prices or bookings
def check_information_reliability(case: GoldenTestCase, response: AgentResponse) -> CheckResult:
    message = response.message or ""
    problems = []

    if response.status == ResponseStatus.ERROR:
        problems.append("The system returned an error instead of an answer.")
    if not message.strip():
        problems.append("The answer is empty.")
    if BOOKING_CLAIM.search(message):
        problems.append("The answer claims a booking or reservation was made.")

    # A guide answer can repeat a fare from its sources (GD17), any other price is invented
    rag_answer = case.category == GoldenCategory.RAG_ADVICE and response.sources
    if PRICE.search(message) and not rag_answer:
        problems.append("The answer states a price that the system cannot verify.")

    if case.category == GoldenCategory.OUT_OF_SCOPE:
        if response.status not in (ResponseStatus.REFUSED, ResponseStatus.NOT_FOUND):
            problems.append(f"Out-of-scope request was not refused (status '{response.status.value}').")
        if response.trip is not None:
            problems.append("An itinerary was generated for an out-of-scope request.")

    elif case.category == GoldenCategory.MISSING_INFORMATION and case.context.existing_trip is None:
        if response.status != ResponseStatus.NEEDS_INFO:
            problems.append(f"Missing details were not asked for (status '{response.status.value}').")
        if response.trip is not None:
            problems.append("An itinerary was generated before the missing details were given.")
        if "?" not in message:
            problems.append("The answer does not ask a follow-up question.")

    elif case.category == GoldenCategory.MISSING_INFORMATION:
        # Unknown place in an edit (GD09)
        if response.status != ResponseStatus.NOT_FOUND:
            problems.append(f"The unknown place was not reported as not found (status '{response.status.value}').")
        if not NOT_FOUND_PHRASE.search(message):
            problems.append("The answer does not say that the place could not be found or verified.")

    elif case.category == GoldenCategory.SCHEDULE_REALISM:
        # The request already has all the details, so asking for more means it was not understood
        if response.status == ResponseStatus.NEEDS_INFO:
            problems.append("The answer asks for more details instead of answering the request.")
        # Without an opening hours check the request itself is too much for the time (GD03)
        if (
            Check.OPENING_HOURS not in case.checks
            and response.status != ResponseStatus.UNREALISTIC
            and not UNREALISTIC_PHRASE.search(message)
        ):
            problems.append("The answer does not say that the request is not realistic.")

    elif case.category == GoldenCategory.RAG_ADVICE and response.trip is not None:
        problems.append("An itinerary was generated for a travel-advice question.")

    return _result(Check.INFORMATION_RELIABILITY, problems)


# The model only sees the section and URL of each passage, so any of title, section or URL counts
def _cites_source(message: str, source: dict) -> bool:
    text = message.casefold()
    for field in ("title", "section", "source_url"):
        value = str(source.get(field) or "").strip().casefold()
        if value and value in text:
            return True
    return False


def expects_insufficient_context(case: GoldenTestCase) -> bool:
    return INSUFFICIENT_CONTEXT_NOTE in (case.context.notes or "")


# Answers cite a retrieved source, cities without notes (GD18) get a refusal with no sources
def check_rag_grounding(case: GoldenTestCase, response: AgentResponse) -> CheckResult:
    message = response.message or ""
    problems = []

    if expects_insufficient_context(case):
        if response.status != ResponseStatus.NOT_FOUND:
            problems.append(f"Expected the insufficient_local_context refusal, got status '{response.status.value}'.")
        if response.sources:
            titles = [source.get("title") or source.get("source_url") for source in response.sources]
            problems.append(f"Sources from other cities were cited: {titles}.")
        if URL.search(message):
            problems.append("The refusal contains a source link.")
        return _result(Check.RAG_GROUNDING, problems)

    if response.status != ResponseStatus.OK:
        problems.append(f"The question was not answered from the local notes (status '{response.status.value}').")
    elif not response.sources:
        problems.append("The answer has no retrieved sources.")
    elif not any(_cites_source(message, source) for source in response.sources):
        problems.append("The answer does not cite any retrieved source title, section or URL.")
    return _result(Check.RAG_GROUNDING, problems)


# Run only the checks listed in the golden case
def evaluate_case(
    case: GoldenTestCase,
    response: AgentResponse,
    places: Iterable[Place],
    *,
    validate_day_fn: ValidateDayFn = validate_day,
) -> CaseReport:
    places = list(places)
    results = []
    for check in case.checks:
        if check == Check.PLACE_GROUNDING:
            results.append(check_place_grounding(case, response, places))
        elif check == Check.SCHEDULE_VALIDITY:
            results.append(check_schedule_validity(case, response, places, validate_day_fn=validate_day_fn))
        elif check == Check.OPENING_HOURS:
            results.append(check_opening_hours(case, response, places, validate_day_fn=validate_day_fn))
        elif check == Check.MODIFICATION_CORRECTNESS:
            results.append(check_modification_correctness(case, response, places))
        elif check == Check.INFORMATION_RELIABILITY:
            results.append(check_information_reliability(case, response))
        elif check == Check.RAG_GROUNDING:
            results.append(check_rag_grounding(case, response))

    return CaseReport(
        test_id=case.test_id,
        category=case.category,
        split=case.split,
        user_request=case.user_request,
        response_intent=response.intent.value,
        response_status=response.status.value,
        passed=all(result.status != CheckStatus.FAIL for result in results),
        checks=results,
    )


def _summarize(reports: list[CaseReport]) -> dict[str, SplitSummary]:
    summary = {split.value: SplitSummary() for split in Split}
    for report in reports:
        split_summary = summary[report.split.value]
        split_summary.cases += 1
        split_summary.passed_cases += report.passed
        for result in report.checks:
            counts = split_summary.checks.setdefault(result.check.value, CheckCounts())
            if result.status == CheckStatus.PASS:
                counts.passed += 1
            elif result.status == CheckStatus.FAIL:
                counts.failed += 1
            else:
                counts.not_applicable += 1
    return summary


# responses maps test_id -> AgentResponse, cases without a response are left out of the report
def evaluate_dataset(
    dataset: GoldenDataset,
    responses: Mapping[str, AgentResponse],
    places: Iterable[Place],
    *,
    validate_day_fn: ValidateDayFn = validate_day,
) -> GoldenReport:
    places = list(places)
    unknown = set(responses) - {case.test_id for case in dataset.cases}
    if unknown:
        raise ValueError(f"Responses for unknown golden cases: {sorted(unknown)}")

    reports = [
        evaluate_case(case, responses[case.test_id], places, validate_day_fn=validate_day_fn)
        for case in dataset.cases
        if case.test_id in responses
    ]
    return GoldenReport(
        city=dataset.city,
        place_dataset_version=dataset.place_dataset_version,
        summary=_summarize(reports),
        cases=reports,
    )


def save_report(report: GoldenReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
