"""SLM-driven candidate place ranking with strict allow-list filtering and fallback."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Callable, Sequence

from src.models.slm_client import ask_model
from src.schemas import Place, TripRequest

AskModelFn = Callable[..., str]

MAX_RANKED_PLACES = 15

PLACE_SELECTOR_SYSTEM_PROMPT = (
    "You are a travel place-ranking assistant.\n\n"
    "Given a user's travel message and a numbered list of verified places "
    "(format: index | name | category | indoor/outdoor), "
    "return ONLY a valid JSON object:\n"
    '{"ranked_ids": [0, 1], "exclude_ids": []}\n\n'
    "Rules:\n"
    f"- ranked_ids: up to {MAX_RANKED_PLACES} integer indices from the list that best match "
    "the user's interests, landmarks, or themes (e.g. art, churches, hidden gems), ordered best-first.\n"
    "- exclude_ids: integer indices of places the user explicitly wants to skip "
    'or already visited (e.g. "already saw the Colosseum"). Use [] if none.\n'
    "- Use ONLY valid integer indices from the list. Never invent numbers or names.\n"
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
    """Format verified places into compact indexed lines for the SLM."""
    lines = []
    for idx, place in enumerate(places):
        setting = "indoor" if place.indoor else "outdoor"
        lines.append(f"{idx} | {place.name} | {place.category} | {setting}")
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


def _parse_selection_payload(raw: str) -> tuple[list[int | str], list[int | str]] | None:
    cleaned = _CODE_FENCE_RE.sub("", (raw or "").strip()).strip()
    if not cleaned:
        return None
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return None

    def _valid_items(items: object) -> list[int | str] | None:
        if not isinstance(items, list):
            return None
        return [x for x in items if isinstance(x, (int, str)) and not isinstance(x, bool)]

    if isinstance(data, list):
        parsed_list = _valid_items(data)
        return (parsed_list, []) if parsed_list is not None else None

    if isinstance(data, dict):
        ranked_raw = data.get("ranked_ids")
        if ranked_raw is None:
            ranked_raw = data.get("selected_ids") or data.get("ids") or []
        excluded_raw = data.get("exclude_ids")
        if excluded_raw is None:
            excluded_raw = data.get("excluded_ids") or []
        ranked = _valid_items(ranked_raw)
        excluded = _valid_items(excluded_raw)
        if ranked is None or excluded is None:
            return None
        return ranked, excluded

    return None


def _resolve_provider_id(
    token: int | str,
    place_list: Sequence[Place],
    by_id: dict[str, Place],
) -> str | None:
    if isinstance(token, int):
        return place_list[token].provider_id if 0 <= token < len(place_list) else None
    stripped = token.strip()
    if stripped.isdigit():
        idx = int(stripped)
        return place_list[idx].provider_id if 0 <= idx < len(place_list) else None
    return stripped if stripped in by_id else None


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

    ranked_raw, exclude_raw = parsed
    by_id = {place.provider_id: place for place in place_list}
    excluded = {
        pid
        for token in exclude_raw
        if (pid := _resolve_provider_id(token, place_list, by_id)) is not None
    }

    ordered: list[Place] = []
    seen: set[str] = set()
    for token in ranked_raw:
        pid = _resolve_provider_id(token, place_list, by_id)
        if pid is not None and pid not in excluded and pid not in seen:
            seen.add(pid)
            ordered.append(by_id[pid])
            if len(ordered) >= MAX_RANKED_PLACES:
                break

    if not ordered and not excluded:
        return place_list

    remaining = [
        place for place in place_list
        if place.provider_id not in excluded and place.provider_id not in seen
    ]
    return [*ordered, *remaining]
