"""Grounded SLM itinerary explanation with optional RAG enrichment and safe fallback."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from typing import Any

from src.models.slm_client import ask_model
from src.schemas import HoursStatus, Place, Trip, TripRequest, ValidationIssue

AskModelFn = Callable[..., str]
RetrieveNotesFn = Callable[..., dict[str, Any]]

EXPLAINER_MAX_TOKENS = 800
EXPLAINER_RAG_TOP_K = 2
_MAX_SNIPPET_CHARS = 450

UNRESOLVED_ISSUES_SUFFIX = " Some schedule issues could not be automatically resolved; see warnings."

ITINERARY_EXPLAINER_SYSTEM_PROMPT = (
    "You are Gate5, a helpful and concise travel assistant presenting a validated itinerary.\n\n"
    "Write a friendly, well-structured overview of the planned itinerary:\n"
    "- Start with one sentence explaining how the route fits the traveler's interests and pace.\n"
    "- Cover every planned day and mention every stop listed in the itinerary in order, with a brief 1-sentence highlight explaining what makes each place worth visiting or how it fits the route.\n"
    "- If a day says '(no stops scheduled for this day)', state honestly that no stops are scheduled for that day — NEVER invent stops to fill it.\n"
    "- If local travel notes are provided, weave in at most 1 general practical tip (walking, dress code, transit, timing) and mention the source title.\n"
    "- If any stop is marked 'hours not verified', briefly remind the traveler to double-check its opening hours.\n\n"
    "Strict rules:\n"
    "- Mention ONLY the verified places listed in the itinerary below — do not skip stops and do not add new ones.\n"
    "- NEVER copy or recommend specific attractions from the local travel notes that are not in the validated itinerary, and strictly respect any places the traveler asked to skip.\n"
    "- Do NOT invent extra venues, restaurants, cafes, ticket prices, or unverified opening hours.\n"
    "- Keep each stop description concise and easy to skim (use light Markdown headings or bullets per day).\n"
)


def build_fallback_summary(trip: Trip, issues: Sequence[ValidationIssue] = ()) -> str:
    """Return the deterministic one-line itinerary summary used as a safe fallback."""
    stops = sum(len(day.activities) for day in trip.days)
    summary = f"Planned a {len(trip.days)}-day {trip.pace.value} itinerary for {trip.city} with {stops} verified stops."
    if any(issue.severity == "error" for issue in issues):
        summary += UNRESOLVED_ISSUES_SUFFIX
    return summary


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


def _build_rag_query(trip: Trip, request: TripRequest | None) -> str:
    stop_names = [act.name for day in trip.days for act in day.activities][:4]
    interests = request.interests if request and request.interests else []
    parts = [trip.city, "sightseeing tips", *interests[:3], *stop_names]
    return " ".join(part.strip() for part in parts if part and part.strip())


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
    return list(results[:EXPLAINER_RAG_TOP_K])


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

    lines = [
        f"Traveler request: {user_message}",
        f"City: {trip.city}",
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
            snippet = " ".join((item.get("text") or "").split())[:_MAX_SNIPPET_CHARS]
            if snippet:
                lines.append(f"{idx}. [{title}]: {snippet}")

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

    if any(issue.severity == "error" for issue in issues) and "could not be automatically resolved" not in explanation.lower():
        explanation += UNRESOLVED_ISSUES_SUFFIX

    return explanation, _extract_sources(rag_results)
