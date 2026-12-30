"""SLM-driven candidate place ranking with strict allow-list filtering and fallback."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Callable, Sequence

from src.models.slm_client import ask_model
from src.schemas import Place, TripRequest

from .safety import UNTRUSTED_DATA_SYSTEM_NOTE, wrap_untrusted

AskModelFn = Callable[..., str]

MAX_RANKED_PLACES = 15

PLACE_SELECTOR_SYSTEM_PROMPT = (
    "You are a travel place-ranking assistant for Gate5.\n\n"
    "You receive a traveler's request and a numbered list of verified places:\n"
    "index | name | category | indoor/outdoor/unknown\n\n"
    "Return ONLY valid JSON:\n"
    '{"ranked_ids": [2, 3, 1], "exclude_ids": []}\n\n'
    "Rules:\n"
    f"- ranked_ids: up to {MAX_RANKED_PLACES} integer indices ordered best-first for the user's "
    "interests, landmarks, or themes (e.g. churches/basilicas -> religion; art/galleries -> museums; "
    "ruins/monuments -> historic; squares/piazzas -> cultural).\n"
    "- exclude_ids: ONLY integer indices of places the user EXPLICITLY named to skip, avoid, omit, "
    'or already visited (e.g. "skip the Colosseum", "already saw Vatican Museums"). '
    "Use [] if no specific place was excluded. NEVER put other places in exclude_ids just because "
    "they do not match an interest.\n"
    "- Never put an excluded index in ranked_ids.\n"
    "- Use ONLY valid integer indices from the list. Return JSON only, with no explanations or markdown.\n\n"
    "Example:\n"
    "User request: 2 days in Rome, skip the Colosseum, I love churches and history\n"
    "Verified places:\n"
    "0 | Colosseum | historic | unknown\n"
    "1 | Palatine Hill | historic | outdoor\n"
    "2 | Pantheon | religion | indoor\n"
    "3 | Saint Peter's Basilica | religion | indoor\n"
    'Output: {"ranked_ids": [2, 3, 1], "exclude_ids": [0]}\n\n'
    f"{UNTRUSTED_DATA_SYSTEM_NOTE}\n"
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_EXCLUSION_CUE_RE = re.compile(
    r"\b(?:"
    r"skip(?:ping)?|avoid(?:ing)?|without|exclud(?:e|ing)|omit(?:ting)?|"
    r"leave\s+out|do(?:n't|\s+not)\s+(?:include|visit|want|add)|"
    r"not\s+interested\s+in|"
    r"already\s+(?:seen|saw|visited|did|been\s+to)|"
    r"been\s+to|no"
    r")\b",
    re.IGNORECASE,
)
_CLAUSE_BREAK_RE = re.compile(r"[.;!?]|\b(?:but|however|instead|except|also|i\s+love|i\s+like|i\s+want)\b", re.IGNORECASE)


def find_excluded_places(user_message: str, places: Sequence[Place]) -> set[tuple[str, str]]:
    """Deterministically detect verified places the user asked to skip, avoid, or already visited."""
    text = user_message.strip()
    if not text or not places:
        return set()

    lowered = text.casefold()
    excluded: set[tuple[str, str]] = set()
    # Match longest place names first to avoid partial matches shadowing longer names.
    ordered_places = sorted(places, key=lambda p: len(p.name), reverse=True)

    for cue in _EXCLUSION_CUE_RE.finditer(lowered):
        tail = lowered[cue.end() :]
        boundary = _CLAUSE_BREAK_RE.search(tail)
        segment = tail[: boundary.start()] if boundary else tail
        # Limit window to a concise clause right after the negation cue (up to ~120 chars)
        segment = segment[:120]
        # Stop at a comma unless followed by another place/conjunction inside the exclusion list
        for place in ordered_places:
            name_cf = place.name.casefold()
            pattern = rf"(?<![a-z0-9']){re.escape(name_cf)}(?![a-z0-9'])"
            match = re.search(pattern, segment)
            if not match:
                continue
            # Ensure only short connectors ("the", "and", "or", commas) sit between cue and place
            prefix = segment[: match.start()].strip()
            cleaned_prefix = re.sub(r"\b(?:the|a|an|and|or|any|my|visit|visiting|to)\b", "", prefix)
            cleaned_prefix = re.sub(r"[\s,]+", "", cleaned_prefix)
            # Also allow another already-matched excluded place name in a list ("skip X and Y")
            if cleaned_prefix:
                remaining = prefix
                for other in ordered_places:
                    remaining = re.sub(
                        rf"(?<![a-z0-9']){re.escape(other.name.casefold())}(?![a-z0-9'])",
                        "",
                        remaining,
                    )
                remaining = re.sub(r"\b(?:the|a|an|and|or|any|my|visit|visiting|to)\b", "", remaining)
                cleaned_prefix = re.sub(r"[\s,]+", "", remaining)
            if not cleaned_prefix:
                excluded.add((place.provider.value, place.provider_id))

    return excluded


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
        if place.indoor is True:
            setting = "indoor"
        elif place.indoor is False:
            setting = "outdoor"
        else:
            setting = "unknown"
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
        f"User request:\n{wrap_untrusted(user_message, label='UNTRUSTED_USER_INPUT')}\n"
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
    """Rank and filter verified candidate places using an SLM, with deterministic exclusion guard."""
    place_list = list(places)
    if not place_list:
        return []

    det_excluded_keys = find_excluded_places(user_message, place_list)
    det_excluded_ids = {pid for _, pid in det_excluded_keys}

    def _apply_det_exclusions(items: list[Place]) -> list[Place]:
        if not det_excluded_ids:
            return items
        return [p for p in items if p.provider_id not in det_excluded_ids]

    user_prompt = build_place_selection_prompt(user_message, request, place_list)
    try:
        raw = (
            ask_fn(user_prompt, system_prompt=PLACE_SELECTOR_SYSTEM_PROMPT)
            if _accepts_system_prompt(ask_fn)
            else ask_fn(f"{PLACE_SELECTOR_SYSTEM_PROMPT}\n\n{user_prompt}")
        )
    except Exception:
        return _apply_det_exclusions(place_list)

    parsed = _parse_selection_payload(raw or "")
    if parsed is None:
        return _apply_det_exclusions(place_list)

    ranked_raw, exclude_raw = parsed
    by_id = {place.provider_id: place for place in place_list}
    excluded = {
        pid
        for token in exclude_raw
        if (pid := _resolve_provider_id(token, place_list, by_id)) is not None
    } | det_excluded_ids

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
