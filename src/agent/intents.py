"""Constrained SLM intent classification for Gate5 travel turns."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from typing import Any

from src.models.slm_client import ask_model
from src.schemas import Trip, TripRequest

from .models import Intent

AskModelFn = Callable[..., str]

INTENT_MAX_TOKENS = 16

_VALID_INTENTS = [intent.value for intent in Intent]

INTENT_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "intent_classification",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "intent": {
                    "type": "string",
                    "enum": _VALID_INTENTS,
                }
            },
            "required": ["intent"],
            "additionalProperties": False,
        },
    },
}

INTENT_SYSTEM_PROMPT = (
    "You are an intent classifier for Gate5, a local travel itinerary assistant.\n\n"
    'Classify the user message into exactly one intent and return ONLY JSON: {"intent": "<label>"}.\n\n'
    "Intents:\n"
    "- out_of_scope: asks for live/real-time information (strikes, protests, today's weather, current ticket/flight prices, next train/bus time, live availability) OR asks the assistant to book, reserve, or buy tickets, hotels, flights, or tables.\n"
    "- edit_trip: asks to modify an existing itinerary (replace, swap, add, remove, or change pace/schedule of a day or stop), unless the user explicitly asks to start over or plan a new trip.\n"
    "- guide_question: asks general travel advice or local information (getting around, how to buy tickets, scams, safety, neighborhoods, food customs, tipping, etiquette, church dress codes, rainy-day tips). Asking HOW to buy a ticket is guide_question; asking the assistant TO buy/book one is out_of_scope.\n"
    "- new_trip: asks to plan a new trip or itinerary (even if incomplete like 'plan a trip for me' or unrealistic like '6 museums in 2 hours'), asks to start over with a new trip, or supplies missing trip details (such as a city or number of days) when awaiting missing trip details is yes.\n"
)


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        param.name == name or param.kind == inspect.Parameter.VAR_KEYWORD
        for param in params
    )


def _strip_code_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        cleaned = cleaned[first_newline + 1 :] if first_newline != -1 else cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


def build_intent_user_prompt(
    user_message: str,
    existing_trip: Trip | None = None,
    existing_request: TripRequest | None = None,
) -> str:
    """Format the user message with minimal conversation state for intent routing."""
    has_trip = "yes" if existing_trip is not None else "no"
    awaiting_details = (
        "yes"
        if existing_request is not None
        and (not (existing_request.city or "").strip() or existing_request.days is None)
        else "no"
    )
    return (
        f"Has existing itinerary: {has_trip}\n"
        f"Awaiting missing trip details: {awaiting_details}\n"
        f"User message: {user_message.strip()}"
    )


def parse_intent_response(raw: str) -> Intent:
    """Parse and validate a constrained JSON (or bare label) intent response."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Empty intent classification response")

    cleaned = _strip_code_fences(raw)
    if not cleaned:
        raise ValueError("Empty intent classification response")

    # Accept bare label fallback (e.g. 'guide_question' or '"guide_question"')
    unquoted = cleaned.strip().strip('"').strip("'").casefold()
    if unquoted in _VALID_INTENTS:
        return Intent(unquoted)

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid intent JSON: {cleaned!r}") from exc

    if not isinstance(payload, dict) or set(payload.keys()) != {"intent"}:
        raise ValueError(f"Unexpected intent payload: {payload!r}")

    value = payload.get("intent")
    if not isinstance(value, str) or value not in _VALID_INTENTS:
        raise ValueError(f"Unsupported intent value: {value!r}")

    return Intent(value)


def classify_intent(
    user_message: str,
    existing_trip: Trip | None = None,
    existing_request: TripRequest | None = None,
    *,
    ask_fn: AskModelFn = ask_model,
) -> Intent:
    """Route a message to out_of_scope, edit_trip, guide_question, or new_trip via the SLM."""
    if not user_message.strip():
        return Intent.NEW_TRIP

    user_prompt = build_intent_user_prompt(
        user_message,
        existing_trip=existing_trip,
        existing_request=existing_request,
    )

    kwargs: dict[str, Any] = {}
    if _accepts_kwarg(ask_fn, "max_tokens"):
        kwargs["max_tokens"] = INTENT_MAX_TOKENS
    if _accepts_kwarg(ask_fn, "response_format"):
        kwargs["response_format"] = INTENT_RESPONSE_FORMAT

    if _accepts_kwarg(ask_fn, "system_prompt"):
        raw = ask_fn(user_prompt, system_prompt=INTENT_SYSTEM_PROMPT, **kwargs)
    else:
        raw = ask_fn(f"{INTENT_SYSTEM_PROMPT}\n\n{user_prompt}", **kwargs)

    return parse_intent_response(raw)
