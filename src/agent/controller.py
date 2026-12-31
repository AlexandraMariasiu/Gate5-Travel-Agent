import inspect
import re
from collections.abc import Callable, Sequence
from typing import Any

from src.config import PROTOTYPE_CITY
from src.models.request_extractor import extract_trip_request
from src.models.slm_client import ask_model
from src.places import place_service
from src.places.place_service import get_place_details, search_places
from src.planner.itinerary_generator import generate_itinerary
from src.rag.retrieval import retrieve_travel_notes
from src.schemas import Day, Pace, Place, Trip, TripRequest, ValidationIssue
from src.validation.day_validator import validate_day

from .edge_cases import (
    SearchPlacesFn,
    _call_search,
    check_missing_info,
    check_unrealistic_request,
    extract_subday_window,
    fit_day_to_window,
    infer_implicit_days,
    is_indoor_only_request,
    resolve_weekday_date,
    search_places_with_fallback,
)
from .guardrails import ValidateDayFn, enforce_allow_list, repair_day
from .guide_qa import AskModelFn, RetrieveNotesFn, answer_guide_question
from .intents import classify_intent
from .itinerary_explainer import build_fallback_summary
from .mcp_client import MCPToolClient, MCPToolError, MCPToolLimitError
from .models import AgentResponse, Intent, ResponseStatus
from .place_hours import GetPlaceDetailsFn, check_single_place_hours_query
from .place_selector import find_excluded_places
from .safety import (
    SafetyFn,
    SafetyVerdict,
    check_input_safety,
    refusal_message_for_verdict,
)

ClassifyFn = Callable[..., Intent]
ExtractFn = Callable[[str], TripRequest]
GenerateFn = Callable[[TripRequest, list[Place]], Trip]
GuideFn = Callable[[str], AgentResponse]
EditFn = Callable[[str, Trip | None], AgentResponse]
SelectPlacesFn = Callable[[str, TripRequest, Sequence[Place]], list[Place]]
ExplainFn = Callable[..., str | tuple[str, list[dict[str, Any]]]]

OUT_OF_SCOPE_MESSAGE = (
    "I can't check live strikes, protests, real-time schedules, or live prices, and I can't make "
    "bookings or reservations. I can help plan a verified 1–3 day Rome itinerary or answer general travel questions."
)


def _format_supported_cities_or() -> str:
    get_cities = getattr(place_service, "get_supported_cities", None)
    cities = [c.strip() for c in get_cities() if c and c.strip()] if get_cities is not None else []
    if not cities:
        cities = [PROTOTYPE_CITY]
    if len(cities) == 1:
        return cities[0]
    if len(cities) == 2:
        return f"{cities[0]} or {cities[1]}"
    return ", ".join(cities[:-1]) + f", or {cities[-1]}"


def _build_out_of_scope_message() -> str:
    cities_label = _format_supported_cities_or()
    return (
        "I can't check live strikes, protests, real-time schedules, or live prices, and I can't make "
        f"bookings or reservations. I can help plan a verified 1–3 day itinerary for {cities_label}, "
        "or answer general travel questions."
    )


_BARE_DAY_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_BARE_DAY_RE = re.compile(r"^\s*(\d+|" + "|".join(_BARE_DAY_WORDS) + r")\s*[.!]?\s*$", re.IGNORECASE)


def _parse_bare_days(user_message: str) -> int | None:
    match = _BARE_DAY_RE.match(user_message)
    if not match:
        return None
    token = match.group(1).casefold()
    return _BARE_DAY_WORDS[token] if token in _BARE_DAY_WORDS else int(token)


def _merge_requests(prior: TripRequest | None, current: TripRequest, user_message: str = "") -> TripRequest:
    """Merge a follow-up TripRequest into an incomplete prior TripRequest."""
    if prior is None:
        return current
    prior_city = (prior.city or "").strip() or None
    if prior_city is not None and prior.days is not None:
        return current

    merged_interests: list[str] = []
    seen_interests: set[str] = set()
    for item in (*prior.interests, *current.interests):
        cleaned = item.strip()
        key = cleaned.casefold()
        if cleaned and key not in seen_interests:
            seen_interests.add(key)
            merged_interests.append(cleaned)

    current_city = (current.city or "").strip() or None
    days = current.days if current.days is not None else prior.days
    if days is None and prior_city is not None and prior.days is None:
        days = _parse_bare_days(user_message)

    return TripRequest(
        city=current_city if current_city is not None else prior_city,
        days=days,
        start_date=current.start_date if current.start_date is not None else prior.start_date,
        interests=merged_interests,
        pace=current.pace if current.pace != Pace.BALANCED else prior.pace,
        budget=current.budget if current.budget is not None else prior.budget,
    )


def _make_turn_search_fn(search_fn: SearchPlacesFn) -> SearchPlacesFn:
    """Deduplicate identical search_places calls within a single turn to protect the 8-call MCP budget."""
    cache: dict[tuple[str, tuple[str, ...], bool | None], list[Place]] = {}

    def cached_search(
        city: str,
        interests: Sequence[str] | None = None,
        *,
        indoor: bool | None = None,
    ) -> list[Place]:
        city_key = city.strip().casefold()
        interest_list = [item.strip() for item in (interests or []) if item and item.strip()]
        interest_key = tuple(item.casefold() for item in interest_list)
        key = (city_key, interest_key, indoor)
        if key in cache:
            return list(cache[key])
        if not interest_key and indoor is not None and (city_key, (), None) in cache:
            filtered = [p for p in cache[(city_key, (), None)] if p.indoor is indoor]
            cache[key] = filtered
            return list(filtered)
        results = _call_search(search_fn, city, interest_list or None, indoor=indoor)
        cache[key] = list(results)
        return list(results)

    return cached_search


def _cross_day_duplicates(days: list[Day]) -> tuple[list[Day], list[ValidationIssue], list[str]]:
    seen: dict[tuple[str, str], int] = {}
    updated_days: list[Day] = []
    issues: list[ValidationIssue] = []
    warnings: list[str] = []
    for day in days:
        day_dups: list[ValidationIssue] = []
        for idx, act in enumerate(day.activities):
            key = (act.provider.value, act.provider_id)
            prev_day = seen.get(key)
            if prev_day is not None and prev_day != day.day_number:
                issue = ValidationIssue(
                    code="DUPLICATE_PLACE_ACROSS_DAYS", severity="error", activity_index=idx,
                    message=f"Place {key[0]}:{key[1]} appears on day {prev_day} and day {day.day_number}.",
                )
                day_dups.append(issue)
                issues.append(issue)
                warnings.append(f"Day {day.day_number}: unresolved validation issue ({issue.code}): {issue.message}")
            else:
                seen[key] = day.day_number
        updated_days.append(day.model_copy(update={"issues": [*day.issues, *day_dups]}) if day_dups else day)
    return updated_days, issues, warnings


class TravelAgentController:
    """Orchestrates intent routing, extraction, place search, generation, and guardrails."""

    def __init__(
        self,
        *,
        classify_fn: ClassifyFn = classify_intent,
        extract_fn: ExtractFn = extract_trip_request,
        search_fn: SearchPlacesFn = search_places,
        get_place_details_fn: GetPlaceDetailsFn = get_place_details,
        generate_fn: GenerateFn = generate_itinerary,
        validate_day_fn: ValidateDayFn = validate_day,
        retrieve_notes_fn: RetrieveNotesFn = retrieve_travel_notes,
        ask_model_fn: AskModelFn = ask_model,
        guide_fn: GuideFn | None = None,
        edit_fn: EditFn | None = None,
        select_places_fn: SelectPlacesFn | None = None,
        explain_fn: ExplainFn | None = None,
        safety_fn: SafetyFn | None = None,
        mcp_client: MCPToolClient | None = None,
    ) -> None:
        self.classify_fn = classify_fn
        self.extract_fn = extract_fn
        self.search_fn = search_fn
        self.get_place_details_fn = get_place_details_fn
        self.generate_fn = generate_fn
        self.validate_day_fn = validate_day_fn
        self.retrieve_notes_fn = retrieve_notes_fn
        self.ask_model_fn = ask_model_fn
        self.guide_fn = guide_fn
        self.edit_fn = edit_fn
        self.select_places_fn = select_places_fn
        self.explain_fn = explain_fn
        self.safety_fn = safety_fn
        self._mcp_client = mcp_client

    @classmethod
    def from_mcp_client(cls, mcp_client: MCPToolClient, **kwargs: Any) -> "TravelAgentController":
        """Build a controller whose core tools run over MCP with per-turn limits."""
        return cls(
            search_fn=mcp_client.search_places,
            get_place_details_fn=getattr(mcp_client, "get_place_details", get_place_details),
            validate_day_fn=mcp_client.validate_day,
            retrieve_notes_fn=mcp_client.search_travel_notes,
            mcp_client=mcp_client,
            **kwargs,
        )

    def _classify(
        self,
        user_message: str,
        existing_trip: Trip | None,
        existing_request: TripRequest | None,
    ) -> Intent:
        try:
            params = inspect.signature(self.classify_fn).parameters.values()
            accepts_req = any(
                p.name == "existing_request" or p.kind == inspect.Parameter.VAR_KEYWORD
                for p in params
            )
        except (TypeError, ValueError):
            accepts_req = False
        if accepts_req:
            return self.classify_fn(user_message, existing_trip, existing_request=existing_request)
        return self.classify_fn(user_message, existing_trip)

    def handle(
        self,
        user_message: str,
        existing_trip: Trip | None = None,
        existing_request: TripRequest | None = None,
    ) -> AgentResponse:
        if self._mcp_client is not None:
            self._mcp_client.reset_turn()
        if not user_message.strip():
            return check_missing_info(existing_request or TripRequest())  # type: ignore[return-value]
        if self.safety_fn is not None:
            try:
                verdict = SafetyVerdict(self.safety_fn(user_message))
            except Exception as exc:
                return AgentResponse(
                    intent=Intent.OUT_OF_SCOPE,
                    status=ResponseStatus.ERROR,
                    trip=existing_trip,
                    request=existing_request,
                    message=f"I couldn't verify the safety of your request ({exc}). Please try again.",
                )
            if verdict != SafetyVerdict.SAFE:
                return AgentResponse(
                    intent=Intent.OUT_OF_SCOPE,
                    status=ResponseStatus.REFUSED,
                    trip=existing_trip,
                    request=existing_request,
                    message=refusal_message_for_verdict(verdict),
                )
        try:
            intent = self._classify(user_message, existing_trip, existing_request)
        except Exception as exc:
            return AgentResponse(
                intent=Intent.NEW_TRIP,
                status=ResponseStatus.ERROR,
                trip=existing_trip,
                request=existing_request,
                message=f"I couldn't classify your request ({exc}). Please try again.",
            )
        if intent == Intent.OUT_OF_SCOPE:
            return AgentResponse(
                intent=intent,
                status=ResponseStatus.REFUSED,
                message=_build_out_of_scope_message(),
            )
        if intent == Intent.GUIDE_QUESTION:
            if self.guide_fn:
                return self.guide_fn(user_message)
            if existing_request is None:
                try:
                    hours_reply = check_single_place_hours_query(
                        user_message,
                        search_fn=_make_turn_search_fn(self.search_fn),
                        get_place_details_fn=self.get_place_details_fn,
                        validate_day_fn=self.validate_day_fn,
                        intent=Intent.GUIDE_QUESTION,
                    )
                    if hours_reply is not None:
                        return hours_reply
                except (ValueError, MCPToolError) as exc:
                    return AgentResponse(
                        intent=Intent.GUIDE_QUESTION,
                        status=ResponseStatus.ERROR,
                        message=str(exc),
                    )
            active_city = (
                existing_trip.city
                if existing_trip is not None
                else (existing_request.city if existing_request is not None else None)
            )
            return answer_guide_question(
                user_message,
                retrieve_fn=self.retrieve_notes_fn,
                ask_fn=self.ask_model_fn,
                default_city=active_city,
            )
        if intent == Intent.EDIT_TRIP:
            if self.edit_fn:
                return self.edit_fn(user_message, existing_trip)
            return AgentResponse(
                intent=intent, status=ResponseStatus.NOT_IMPLEMENTED, trip=existing_trip,
                message=(
                    "Itinerary editing is not connected in this controller. "
                    f"I can generate a new verified 1–3 day itinerary for {_format_supported_cities_or()}."
                ),
            )
        return self._handle_new_trip(user_message, existing_request=existing_request)

    # The SLM already ranked the places, so the generator must keep that order
    def _generate_in_given_order(self, request: TripRequest, places: list[Place]) -> Trip:
        try:
            accepts = "keep_order" in inspect.signature(self.generate_fn).parameters
        except (TypeError, ValueError):
            accepts = False
        if accepts:
            return self.generate_fn(request, places, keep_order=True)
        return self.generate_fn(request, places)

    def _handle_new_trip(
        self,
        user_message: str,
        *,
        existing_request: TripRequest | None = None,
    ) -> AgentResponse:
        turn_search_fn = _make_turn_search_fn(self.search_fn)

        if existing_request is None:
            try:
                hours_reply = check_single_place_hours_query(
                    user_message,
                    search_fn=turn_search_fn,
                    get_place_details_fn=self.get_place_details_fn,
                    validate_day_fn=self.validate_day_fn,
                )
                if hours_reply is not None:
                    return hours_reply
            except (ValueError, MCPToolError) as exc:
                return AgentResponse(
                    intent=Intent.NEW_TRIP,
                    status=ResponseStatus.ERROR,
                    message=str(exc),
                )

        try:
            request = self.extract_fn(user_message)
        except Exception as exc:
            return AgentResponse(
                intent=Intent.NEW_TRIP, status=ResponseStatus.ERROR,
                message=f"I couldn't understand your trip request ({exc}). Please share the city and number of days (1–3).",
            )
        if request.city is not None:
            request = request.model_copy(update={"city": request.city.strip() or None})
        request = _merge_requests(existing_request, request, user_message=user_message)

        try:
            early_reply = check_unrealistic_request(user_message, request, search_fn=turn_search_fn)
            if early_reply is not None:
                return early_reply

            updates: dict[str, Any] = {}
            if request.city and request.days == 0 and extract_subday_window(user_message) is not None:
                updates["days"] = 1
            elif request.city and request.days is None:
                inferred_days = infer_implicit_days(user_message)
                if inferred_days is not None:
                    updates["days"] = inferred_days
            if request.start_date is None:
                weekday_date = resolve_weekday_date(user_message)
                if weekday_date is not None:
                    updates["start_date"] = weekday_date
            if updates:
                request = request.model_copy(update=updates)

            missing_reply = check_missing_info(request)
            if missing_reply is not None:
                return missing_reply

            indoor_only = is_indoor_only_request(user_message)
            indoor_filter = True if indoor_only else None
            subday_window = extract_subday_window(user_message) if request.days == 1 else None

            places, warnings, not_found = search_places_with_fallback(
                request,
                search_fn=turn_search_fn,
                indoor=indoor_filter,
            )
            if not_found is not None:
                return not_found

            user_excluded_keys = find_excluded_places(user_message, places)

            if self.select_places_fn is not None:
                candidate_places = list(places)
                already_broadened = any(
                    "broadened" in w.lower() or "added other verified" in w.lower()
                    for w in warnings
                )
                if request.interests and request.city and not already_broadened:
                    all_city_places = _call_search(turn_search_fn, request.city, None, indoor=indoor_filter)
                    seen_keys = {(p.provider, p.provider_id) for p in candidate_places}
                    candidate_places.extend(
                        p for p in all_city_places if (p.provider, p.provider_id) not in seen_keys
                    )
                user_excluded_keys |= find_excluded_places(user_message, candidate_places)
                places = self.select_places_fn(user_message, request, candidate_places)
                if indoor_only:
                    places = [p for p in places if p.indoor is True]
                if user_excluded_keys:
                    places = [p for p in places if (p.provider.value, p.provider_id) not in user_excluded_keys]
                if not places:
                    return AgentResponse(
                        intent=Intent.NEW_TRIP,
                        status=ResponseStatus.NOT_FOUND,
                        request=request,
                        message=(
                            f"All matching verified places in {request.city} were excluded by your request, "
                            "and I won't invent unverified locations."
                        ),
                    )
                trip = self._generate_in_given_order(request, places)
            else:
                if indoor_only:
                    places = [p for p in places if p.indoor is True]
                if user_excluded_keys:
                    places = [p for p in places if (p.provider.value, p.provider_id) not in user_excluded_keys]
                if not places:
                    return AgentResponse(
                        intent=Intent.NEW_TRIP,
                        status=ResponseStatus.NOT_FOUND,
                        request=request,
                        message=(
                            f"All matching verified places in {request.city} were excluded by your request, "
                            "and I won't invent unverified locations."
                        ),
                    )
                trip = self.generate_fn(request, places)

            trip, allow_warnings = enforce_allow_list(trip, places)
            warnings.extend(allow_warnings)

            if subday_window is not None and len(trip.days) == 1:
                fitted_day = fit_day_to_window(trip.days[0], places, trip.pace, *subday_window)
                trip = trip.model_copy(update={"days": [fitted_day]})

            repaired_days: list[Day] = []
            all_issues: list[ValidationIssue] = []
            used_keys: set[tuple[str, str]] = set()
            future_keys = [{(a.provider.value, a.provider_id) for a in d.activities} for d in trip.days]
            repaired_any = False

            for idx, day in enumerate(trip.days):
                excluded = set(used_keys).union(*future_keys[idx + 1 :]) | user_excluded_keys
                try:
                    repaired_day, day_issues, notes = repair_day(
                        day, places, trip.pace, validate_day_fn=self.validate_day_fn, excluded_keys=excluded,
                    )
                except MCPToolLimitError:
                    repaired_day = day
                    day_issues = list(day.issues)
                    notes = [
                        f"Day {day.day_number}: skipped additional MCP validation because the per-turn tool limit was reached."
                    ]
                if repaired_day.activities != day.activities:
                    repaired_any = True
                repaired_days.append(repaired_day)
                all_issues.extend(day_issues)
                warnings.extend(notes)
                used_keys.update((a.provider.value, a.provider_id) for a in repaired_day.activities)
        except (ValueError, MCPToolError) as exc:
            return AgentResponse(intent=Intent.NEW_TRIP, status=ResponseStatus.ERROR, request=request, message=str(exc))

        repaired_days, dup_issues, dup_warnings = _cross_day_duplicates(repaired_days)
        all_issues.extend(dup_issues)
        warnings.extend(dup_warnings)

        history = [*trip.history, "repaired"] if repaired_any else list(trip.history)
        final_trip = trip.model_copy(update={"days": repaired_days, "history": history})

        summary = build_fallback_summary(final_trip, all_issues)
        sources: list[dict[str, Any]] = []
        if self.explain_fn is not None:
            try:
                explained = self.explain_fn(
                    user_message,
                    final_trip,
                    places,
                    request=request,
                    issues=all_issues,
                )
                if isinstance(explained, tuple):
                    text, explained_sources = explained
                    if isinstance(text, str) and text.strip():
                        summary = text.strip()
                        sources = list(explained_sources or [])
                elif isinstance(explained, str) and explained.strip():
                    summary = explained.strip()
            except Exception:
                summary = build_fallback_summary(final_trip, all_issues)
                sources = []

        return AgentResponse(
            intent=Intent.NEW_TRIP, status=ResponseStatus.OK, message=summary,
            trip=final_trip, request=request, issues=all_issues, warnings=warnings, sources=sources,
        )


def handle_request(user_message: str, existing_trip: Trip | None = None) -> AgentResponse:
    """Run a user message through the default wired controller."""
    return TravelAgentController(safety_fn=check_input_safety).handle(
        user_message, existing_trip=existing_trip
    )
