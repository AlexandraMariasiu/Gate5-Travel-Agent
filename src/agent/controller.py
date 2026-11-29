from collections.abc import Callable, Iterable

from src.models.request_extractor import extract_trip_request
from src.places.place_service import search_places
from src.planner.itinerary_generator import generate_itinerary
from src.schemas import Day, Place, Trip, TripRequest, ValidationIssue
from src.validation.day_validator import validate_day

from .edge_cases import (
    SearchPlacesFn,
    check_missing_info,
    check_unrealistic_request,
    search_places_with_fallback,
)
from .guardrails import ValidateDayFn, enforce_allow_list, repair_day
from .intents import classify_intent
from .models import AgentResponse, Intent, ResponseStatus

ExtractFn = Callable[[str], TripRequest]
GenerateFn = Callable[[TripRequest, list[Place]], Trip]
GuideFn = Callable[[str], AgentResponse]
EditFn = Callable[[str, Trip | None], AgentResponse]

OUT_OF_SCOPE_MESSAGE = (
    "I can't check live strikes, protests, real-time schedules, or live prices, "
    "and I can't make bookings or reservations. I can help plan a verified 1–3 day "
    "Rome itinerary or answer general travel questions."
)


def _default_guide_handler(_user_message: str) -> AgentResponse:
    return AgentResponse(
        intent=Intent.GUIDE_QUESTION,
        status=ResponseStatus.NOT_IMPLEMENTED,
        message=(
            "Travel-guide Q&A (RAG) will be connected in Week 10. "
            "For now, I can help you plan a 1–3 day itinerary in Rome."
        ),
    )


def _default_edit_handler(_user_message: str, existing_trip: Trip | None) -> AgentResponse:
    return AgentResponse(
        intent=Intent.EDIT_TRIP,
        status=ResponseStatus.NOT_IMPLEMENTED,
        trip=existing_trip,
        message=(
            "Itinerary editing will be connected in Week 11. "
            "For now, I can generate a new 1–3 day itinerary in Rome."
        ),
    )


def _cross_day_duplicate_issues(days: Iterable[Day]) -> list[ValidationIssue]:
    seen: dict[tuple[str, str], int] = {}
    issues: list[ValidationIssue] = []
    for day in days:
        for index, activity in enumerate(day.activities):
            key = (activity.provider.value, activity.provider_id)
            prev_day = seen.get(key)
            if prev_day is not None and prev_day != day.day_number:
                issues.append(
                    ValidationIssue(
                        code="DUPLICATE_PLACE_ACROSS_DAYS",
                        severity="error",
                        activity_index=index,
                        message=f"Place {key[0]}:{key[1]} appears on day {prev_day} and day {day.day_number}.",
                    )
                )
            else:
                seen[key] = day.day_number
    return issues


class TravelAgentController:
    """Orchestrates intent routing, extraction, place search, generation, and guardrails."""

    def __init__(
        self,
        *,
        extract_fn: ExtractFn = extract_trip_request,
        search_fn: SearchPlacesFn = search_places,
        generate_fn: GenerateFn = generate_itinerary,
        validate_day_fn: ValidateDayFn = validate_day,
        guide_fn: GuideFn | None = None,
        edit_fn: EditFn | None = None,
    ) -> None:
        self.extract_fn = extract_fn
        self.search_fn = search_fn
        self.generate_fn = generate_fn
        self.validate_day_fn = validate_day_fn
        self.guide_fn = guide_fn or _default_guide_handler
        self.edit_fn = edit_fn or _default_edit_handler

    def handle(self, user_message: str, existing_trip: Trip | None = None) -> AgentResponse:
        intent = classify_intent(user_message, existing_trip=existing_trip)

        if intent == Intent.OUT_OF_SCOPE:
            return AgentResponse(intent=intent, status=ResponseStatus.REFUSED, message=OUT_OF_SCOPE_MESSAGE)
        if intent == Intent.GUIDE_QUESTION:
            return self.guide_fn(user_message)
        if intent == Intent.EDIT_TRIP:
            return self.edit_fn(user_message, existing_trip)

        return self._handle_new_trip(user_message)

    def _handle_new_trip(self, user_message: str) -> AgentResponse:
        try:
            request = self.extract_fn(user_message)
        except Exception as exc:
            return AgentResponse(
                intent=Intent.NEW_TRIP,
                status=ResponseStatus.ERROR,
                message=f"I couldn't understand your trip request ({exc}). Please share the city and number of days (1–3).",
            )

        unrealistic = check_unrealistic_request(user_message, request, search_fn=self.search_fn)
        if unrealistic is not None:
            return unrealistic

        missing = check_missing_info(request)
        if missing is not None:
            return missing

        places, warnings, not_found = search_places_with_fallback(request, search_fn=self.search_fn)
        if not_found is not None:
            return not_found

        try:
            trip = self.generate_fn(request, places)
        except ValueError as exc:
            return AgentResponse(
                intent=Intent.NEW_TRIP,
                status=ResponseStatus.ERROR,
                request=request,
                message=str(exc),
            )

        trip, allow_warnings = enforce_allow_list(trip, places)
        warnings.extend(allow_warnings)

        repaired_days: list[Day] = []
        all_issues: list[ValidationIssue] = []
        used_keys: set[tuple[str, str]] = set()
        future_keys_by_day = [
            {(a.provider.value, a.provider_id) for a in day.activities} for day in trip.days
        ]

        for idx, day in enumerate(trip.days):
            other_days_keys = set(used_keys).union(*future_keys_by_day[idx + 1 :])
            repaired_day, day_issues, repair_notes = repair_day(
                day,
                places,
                trip.pace,
                validate_day_fn=self.validate_day_fn,
                excluded_keys=other_days_keys,
            )
            repaired_days.append(repaired_day)
            all_issues.extend(day_issues)
            warnings.extend(repair_notes)
            used_keys.update((a.provider.value, a.provider_id) for a in repaired_day.activities)

        cross_day_issues = _cross_day_duplicate_issues(repaired_days)
        all_issues.extend(cross_day_issues)

        history = list(trip.history)
        if any(note for note in warnings if "shifted" in note or "swapped" in note or "dropped" in note):
            history.append("repaired")
        final_trip = trip.model_copy(update={"days": repaired_days, "history": history})

        has_errors = any(issue.severity == "error" for issue in all_issues)
        total_stops = sum(len(day.activities) for day in final_trip.days)
        summary = (
            f"Planned a {len(final_trip.days)}-day {final_trip.pace.value} itinerary for "
            f"{final_trip.city} with {total_stops} verified stops."
        )
        if has_errors:
            summary += " Some schedule issues could not be automatically resolved; see warnings."

        return AgentResponse(
            intent=Intent.NEW_TRIP,
            status=ResponseStatus.OK,
            message=summary,
            trip=final_trip,
            request=request,
            issues=all_issues,
            warnings=warnings,
        )


def handle_request(user_message: str, existing_trip: Trip | None = None) -> AgentResponse:
    """Convenience entry point using the default wired project components."""
    return TravelAgentController().handle(user_message, existing_trip=existing_trip)
