"""Grounded SLM itinerary explanation with optional RAG enrichment and safe fallback."""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Sequence
from typing import Any

from src.models.slm_client import ask_model
from src.schemas import HoursStatus, Place, Trip, TripRequest, ValidationIssue

from .safety import UNTRUSTED_DATA_SYSTEM_NOTE, wrap_untrusted

AskModelFn = Callable[..., str]
RetrieveNotesFn = Callable[..., dict[str, Any]]

EXPLAINER_MAX_TOKENS = 800
EXPLAINER_RAG_TOP_K = 2
_MAX_SNIPPET_CHARS = 450

UNRESOLVED_ISSUES_SUFFIX = " Some schedule issues could not be automatically resolved; see warnings."

ITINERARY_EXPLAINER_SYSTEM_PROMPT = (
    "You are Gate5, a helpful and strictly grounded travel assistant summarizing a validated itinerary.\n\n"
    "Write a concise, friendly overview using ONLY the facts provided below:\n"
    "- Start with 1 warm sentence mentioning the EXACT number of days, pace, city, and traveler's interests.\n"
    "- Cover every planned day and mention every stop listed in the itinerary in order, using a brief bullet per stop "
    "with its time and a short note based ONLY on its category, indoor/outdoor label (when shown), and listed notes.\n"
    "- If a day says '(no stops scheduled for this day)', state honestly that no stops are scheduled for that day — "
    "NEVER invent stops to fill it and NEVER say 'no stops scheduled' for a day that has stops.\n"
    "- If any stop is marked 'hours not verified', include one brief reminder to confirm its opening hours locally.\n"
    "- If local travel notes are provided, summarize at most 1 concise practical tip in your own words and cite the source title — never paste raw notes verbatim.\n\n"
    "Strict grounding rules:\n"
    "- Mention ONLY the verified places listed in the itinerary below — never skip a stop and never add unscheduled places, cafes, or restaurants.\n"
    "- NEVER copy or recommend specific attractions from the local travel notes that are not in the validated itinerary, "
    "and strictly respect any places the traveler asked to skip.\n"
    "- Do NOT invent extra historical trivia, neighborhoods, hills, free-entry days, ticket prices, unverified opening hours, or bookings from memory.\n"
    "- Never change the number of days shown in the header.\n\n"
    f"{UNTRUSTED_DATA_SYSTEM_NOTE}\n"
)

_DAY_COUNT_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}
_DAY_COUNT_RE = re.compile(
    r"\b(?P<count>\d+|one|two|three|four|five|six|seven)[\s-]+day(?:s|\b)",
    re.IGNORECASE,
)
_PRICE_RE = re.compile(
    r"[€$£]\s?\d|\b\d+(?:[.,]\d+)?\s?(?:€|eur\b|euros?\b|dollars?\b)",
    re.IGNORECASE,
)
_BOOKING_CLAIM_RE = re.compile(
    r"\b(?:i(?:'ve| have)?|we(?:'ve| have)?)\s+(?:booked|reserved)\b"
    r"|\b(?:booking|reservation)\s+(?:is\s+)?confirmed\b",
    re.IGNORECASE,
)


def build_fallback_summary(trip: Trip, issues: Sequence[ValidationIssue] = ()) -> str:
    """Return the deterministic one-line itinerary summary used as a safe fallback."""
    stops = sum(len(day.activities) for day in trip.days)
    summary = f"Planned a {len(trip.days)}-day {trip.pace.value} itinerary for {trip.city} with {stops} verified stops."
    if any(issue.severity == "error" for issue in issues):
        summary += UNRESOLVED_ISSUES_SUFFIX
    return summary


def build_grounded_itinerary_overview(
    trip: Trip,
    places: Sequence[Place],
    issues: Sequence[ValidationIssue] = (),
) -> str:
    """Build a structured, 100%-grounded Markdown overview directly from the validated trip."""
    place_by_key = {(place.provider.value, place.provider_id): place for place in places}
    total_stops = sum(len(day.activities) for day in trip.days)
    lines = [
        f"Here is your verified {len(trip.days)}-day {trip.pace.value} itinerary for {trip.city} ({total_stops} stops):",
        "",
    ]
    has_unverified = False
    for day in trip.days:
        header = f"**Day {day.day_number}**"
        if day.date:
            header += f" ({day.date.isoformat()})"
        lines.append(header)
        if not day.activities:
            lines.append("- No stops scheduled for this day.")
            lines.append("")
            continue
        for act in day.activities:
            place = place_by_key.get((act.provider.value, act.provider_id))
            details: list[str] = []
            if place is not None:
                details.append(place.category)
                if place.indoor is True:
                    details.append("indoor")
                elif place.indoor is False:
                    details.append("outdoor")
                if place.hours_status == HoursStatus.UNKNOWN:
                    details.append("hours not verified")
                    has_unverified = True
            if act.note and act.note not in details:
                details.append(act.note)
                if "hours not verified" in act.note.casefold():
                    has_unverified = True
            meta = f" ({', '.join(details)})" if details else ""
            lines.append(f"- **{act.start}–{act.end}:** {act.name}{meta}")
        lines.append("")

    if has_unverified:
        lines.append("Note: Stops marked *hours not verified* should have their opening hours checked locally.")
    if any(issue.severity == "error" for issue in issues):
        lines.append(UNRESOLVED_ISSUES_SUFFIX.strip())
    return "\n".join(lines).strip()


def _is_grounded_explanation(text: str, trip: Trip) -> bool:
    """Reject SLM overviews with wrong day counts, invented prices/bookings, or dropped stops."""
    if _PRICE_RE.search(text) or _BOOKING_CLAIM_RE.search(text):
        return False

    actual_days = len(trip.days)
    for match in _DAY_COUNT_RE.finditer(text):
        raw = match.group("count").casefold()
        claimed = _DAY_COUNT_WORDS[raw] if raw in _DAY_COUNT_WORDS else int(raw)
        if claimed != actual_days:
            return False

    lowered = text.casefold()
    if all(day.activities for day in trip.days) and "no stops scheduled" in lowered:
        return False

    stop_names = [act.name for day in trip.days for act in day.activities]
    if stop_names:
        mentioned_count = sum(1 for name in stop_names if name.casefold() in lowered)
        looks_structured = "\n-" in text or "\n*" in text
        if (mentioned_count > 0 or looks_structured) and mentioned_count < len(stop_names):
            return False

    return True


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        param.name == name or param.kind == inspect.Parameter.VAR_KEYWORD
        for param in params
    )


def _extract_sources(results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build deduplicated source references compatible with AgentResponse.sources."""
    sources: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for item in results:
        title = item.get("title") or item.get("section") or "Travel note"
        url = item.get("source_url") or ""
        key = (title, url)
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "title": title,
                "section": item.get("section", ""),
                "source_type": item.get("source_type", ""),
                "source_url": url,
                "chunk_id": item.get("chunk_id", ""),
            }
        )
    return sources


_DIRECTORY_TOPICS = frozenset({"sightseeing", "activities", "neighborhoods", "shopping"})
_SENTENCE_START_RE = re.compile(r"[.!?]\s+([A-Z])")


def _clean_rag_snippet(raw_text: str) -> str:
    """Collapse whitespace, trim any mid-sentence chunk start, and cap snippet length."""
    cleaned = " ".join((raw_text or "").split())
    if cleaned and cleaned[0].islower():
        match = _SENTENCE_START_RE.search(cleaned)
        if match is not None:
            cleaned = cleaned[match.start(1) :]
    return cleaned[:_MAX_SNIPPET_CHARS].strip()


def _build_rag_query(trip: Trip, request: TripRequest | None) -> str:
    # Query practical transport/etiquette tips rather than sightseeing directories
    # so the explainer never receives lists of unscheduled attractions.
    return f"{trip.city} getting around public transport etiquette practical travel tips"


def _fetch_local_notes(
    trip: Trip,
    request: TripRequest | None,
    retrieve_fn: RetrieveNotesFn | None,
) -> list[dict[str, Any]]:
    if retrieve_fn is None:
        return []
    query = _build_rag_query(trip, request)
    try:
        payload = retrieve_fn(query, city=trip.city, top_k=EXPLAINER_RAG_TOP_K)
    except Exception:
        return []
    if not isinstance(payload, dict) or payload.get("status") != "ok":
        return []
    results = payload.get("results") or []
    filtered = [
        item
        for item in results
        if str(item.get("topic") or "").strip().casefold() not in _DIRECTORY_TOPICS
    ]
    return filtered[:EXPLAINER_RAG_TOP_K]


def build_itinerary_explanation_prompt(
    user_message: str,
    trip: Trip,
    places: Sequence[Place],
    *,
    request: TripRequest | None = None,
    rag_results: Sequence[dict[str, Any]] = (),
) -> str:
    """Build the grounded user prompt describing the validated schedule and optional local notes."""
    place_by_key = {(place.provider.value, place.provider_id): place for place in places}
    effective_request = request or trip.request
    interests = (
        ", ".join(effective_request.interests)
        if effective_request and effective_request.interests
        else "general highlights"
    )

    total_stops = sum(len(day.activities) for day in trip.days)
    lines = [
        f"Traveler request:\n{wrap_untrusted(user_message, label='UNTRUSTED_USER_INPUT')}",
        f"City: {trip.city}",
        f"Number of days: {len(trip.days)}",
        f"Total stops: {total_stops}",
        f"Pace: {trip.pace.value}",
        f"Interests: {interests}",
        "",
        "Validated itinerary:",
    ]

    for day in trip.days:
        header = f"Day {day.day_number}"
        if day.date:
            header += f" ({day.date.isoformat()})"
        lines.append(header + ":")
        if not day.activities:
            lines.append("- (no stops scheduled for this day)")
            continue
        for act in day.activities:
            place = place_by_key.get((act.provider.value, act.provider_id))
            details: list[str] = []
            if place is not None:
                details.append(place.category)
                if place.indoor is True:
                    details.append("indoor")
                elif place.indoor is False:
                    details.append("outdoor")
                if place.hours_status == HoursStatus.UNKNOWN:
                    details.append("hours not verified")
            if act.note and act.note not in details:
                details.append(act.note)
            meta = f" ({', '.join(details)})" if details else ""
            lines.append(f"- {act.start}-{act.end}: {act.name}{meta}")

    if rag_results:
        lines.extend(["", "Local travel notes (optional tips):"])
        for idx, item in enumerate(rag_results, start=1):
            title = item.get("title") or item.get("section") or "Local note"
            snippet = _clean_rag_snippet(item.get("text") or "")
            if snippet:
                lines.append(
                    f"{idx}. {wrap_untrusted(f'[{title}]: {snippet}', label='UNTRUSTED_TRAVEL_NOTE')}"
                )

    return "\n".join(lines)


def explain_itinerary(
    user_message: str,
    trip: Trip,
    places: Sequence[Place],
    *,
    request: TripRequest | None = None,
    issues: Sequence[ValidationIssue] = (),
    retrieve_fn: RetrieveNotesFn | None = None,
    ask_fn: AskModelFn = ask_model,
    max_tokens: int | None = EXPLAINER_MAX_TOKENS,
) -> tuple[str, list[dict[str, Any]]]:
    """Generate a concise, grounded itinerary overview using the active SLM, with safe fallback."""
    rag_results = _fetch_local_notes(trip, request or trip.request, retrieve_fn)
    user_prompt = build_itinerary_explanation_prompt(
        user_message,
        trip,
        places,
        request=request,
        rag_results=rag_results,
    )

    try:
        kwargs: dict[str, Any] = {}
        if _accepts_kwarg(ask_fn, "max_tokens"):
            kwargs["max_tokens"] = max_tokens
        if _accepts_kwarg(ask_fn, "system_prompt"):
            raw = ask_fn(user_prompt, system_prompt=ITINERARY_EXPLAINER_SYSTEM_PROMPT, **kwargs)
        else:
            raw = ask_fn(f"{ITINERARY_EXPLAINER_SYSTEM_PROMPT}\n\n{user_prompt}", **kwargs)
        explanation = (raw or "").strip()
    except Exception:
        return build_fallback_summary(trip, issues), []

    if not explanation:
        return build_fallback_summary(trip, issues), []

    if not _is_grounded_explanation(explanation, trip):
        return build_grounded_itinerary_overview(trip, places, issues), []

    if any(issue.severity == "error" for issue in issues) and "could not be automatically resolved" not in explanation.lower():
        explanation += UNRESOLVED_ISSUES_SUFFIX

    return explanation, _extract_sources(rag_results)
