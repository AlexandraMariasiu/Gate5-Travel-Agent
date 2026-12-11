"""SLM-driven candidate place ranking with strict allow-list filtering and fallback."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Callable, Sequence

from src.models.slm_client import ask_model
from src.schemas import Place, TripRequest

AskModelFn = Callable[..., str]

PLACE_SELECTOR_SYSTEM_PROMPT = (
    "You are a travel place-ranking assistant.\n\n"
    "Given a user's travel message and a list of verified places "
    "(format: provider_id | name | category | indoor/outdoor | duration), "
    "return ONLY a valid JSON object with two fields:\n"
    '{"ranked_ids": ["..."], "exclude_ids": ["..."]}\n\n'
    "Rules:\n"
    "- ranked_ids: provider_ids from the list that best match the user's interests, "
    "specific landmarks, or themes (e.g. art, churches, hidden gems), ordered best-first.\n"
    "- exclude_ids: provider_ids from the list that the user explicitly wants to skip "
    'or already visited (e.g. "already saw the Colosseum"). Use [] if none.\n'
    "- Use ONLY provider_ids present in the list. Never invent IDs.\n"
    "- Return only JSON, with no explanations or markdown.\n"
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _accepts_system_prompt(ask_fn: AskModelFn) -> bool:
    try:
        params = inspect.signature(ask_fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.name == "system_prompt" or p.kind == inspect.Parameter.VAR_KEYWORD
        for p in params
    )


def format_place_candidates(places: Sequence[Place]) -> str:
    """Format verified places into compact single-line records for the SLM."""
    lines = []
    for place in places:
        setting = "indoor" if place.indoor else "outdoor"
        lines.append(
            f"{place.provider_id} | {place.name} | {place.category} | {setting} | {place.est_visit_minutes}m"
        )
    return "\n".join(lines)


def build_place_selection_prompt(
    user_message: str,
    request: TripRequest,
    places: Sequence[Place],
) -> str:
    """Build the user message for candidate place ranking."""
    interests = ", ".join(request.interests) if request.interests else "general sightseeing"
    candidates = format_place_candidates(places)
    return (
        f"User request: {user_message}\n"
        f"Extracted interests: {interests}\n\n"
        f"Verified places:\n{candidates}"
    )


def _parse_selection_payload(raw: str) -> tuple[list[str], list[str]] | None:
    cleaned = _CODE_FENCE_RE.sub("", (raw or "").strip()).strip()
    if not cleaned:
        return None
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return None

    if isinstance(data, list):
        return [item for item in data if isinstance(item, str)], []

    if isinstance(data, dict):
        ranked_raw = data.get("ranked_ids") or data.get("selected_ids") or data.get("ids") or []
        excluded_raw = data.get("exclude_ids") or data.get("excluded_ids") or []
        if not isinstance(ranked_raw, list) or not isinstance(excluded_raw, list):
            return None
        ranked = [item for item in ranked_raw if isinstance(item, str)]
        excluded = [item for item in excluded_raw if isinstance(item, str)]
        return ranked, excluded

    return None


def select_candidate_places(
    user_message: str,
    request: TripRequest,
    places: Sequence[Place],
    *,
    ask_fn: AskModelFn = ask_model,
) -> list[Place]:
    """Rank and filter verified candidate places using an SLM, with safe fallback."""
    place_list = list(places)
    if not place_list:
        return []

    user_prompt = build_place_selection_prompt(user_message, request, place_list)
    try:
        raw = (
            ask_fn(user_prompt, system_prompt=PLACE_SELECTOR_SYSTEM_PROMPT)
            if _accepts_system_prompt(ask_fn)
            else ask_fn(f"{PLACE_SELECTOR_SYSTEM_PROMPT}\n\n{user_prompt}")
        )
    except Exception:
        return place_list

    parsed = _parse_selection_payload(raw or "")
    if parsed is None:
        return place_list

    ranked_ids, exclude_ids = parsed
    by_id = {place.provider_id: place for place in place_list}
    excluded = {pid for pid in exclude_ids if pid in by_id}

    ordered: list[Place] = []
    seen: set[str] = set()
    for pid in ranked_ids:
        if pid in by_id and pid not in excluded and pid not in seen:
            seen.add(pid)
            ordered.append(by_id[pid])

    if not ordered and not excluded:
        return place_list

    remaining = [
        place for place in place_list
        if place.provider_id not in excluded and place.provider_id not in seen
    ]
    return [*ordered, *remaining]
