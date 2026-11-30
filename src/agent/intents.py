import re

from src.schemas import Trip

from .models import Intent

# 1. Live world state (strikes, protests, real-time schedules/weather), live prices, or bookings
_OUT_OF_SCOPE = (
    re.compile(r"\b(strikes?|protests?|demonstrations?|riots?|disruptions?|real[- ]?time)\b"),
    re.compile(
        r"\b(live\s+(prices?|pricing|tickets?|schedules?|times?|updates?|availability|traffic|weather|status)"
        r"|next\s+(train|bus|metro|tram|flight)"
        r"|(weather|forecast|temperature|raining)\b.*\b(today|tonight|tomorrow|right now|currently)"
        r"|(today|tonight|tomorrow|right now|currently)\b.*\b(weather|forecast|temperature|raining)"
        r"|(metro|bus|tram|train|airport)\b.*\b(running|open|delayed|cancelled|closed)\b.*\b(today|right now|currently|now))\b"
    ),
    re.compile(
        r"\b((current|today'?s?|exact|latest|live)\s+(?:(?:ticket|flight|hotel|train|bus|metro|entry|admission|museum|room)\s+)?(prices?|cost|costs|fares?|rates?|availability)"
        r"|how\s+much\s+(does|is|are)\b.*\b(ticket|entry|admission|flight|hotel|train|pass|cost)"
        r"|(tickets?|seats?|rooms?|tables?)\s+(available|availability|sold out|left))\b"
    ),
    re.compile(
        r"(?<!how do i )(?<!how can i )(?<!how to )\b("
        r"(book|reserve|purchase|buy)\s+(me\s+|us\s+)?(a\s+|an\s+|my\s+|our\s+|the\s+|some\s+)?"
        r"(hotels?|flights?|tickets?|table|restaurant|rooms?|trains?|tours?|pass|museum)"
        r"|make\s+(a\s+)?(reservation|booking)|can\s+you\s+(book|reserve|buy|purchase))\b"
    ),
)

# 2. Itinerary edits (and explicit "start over" overrides)
_START_OVER = re.compile(r"\b(start\s+over|from\s+scratch|new\s+(trip|itinerary|plan)|plan\s+a\s+new)\b")
_EDIT_VERBS = r"\b(replace|swap|remove|delete|drop|move|reschedule|shorten|reorganize|modify|edit|update)\b"
_STRONG_EDIT = (
    re.compile(rf"{_EDIT_VERBS}.*\b(day\s*\d+|itinerary|schedule|morning|afternoon|evening|stop|activit(?:y|ies))\b"),
    re.compile(r"\badd\b.*\bto\s+(day\s*\d+|my\s+(itinerary|trip|plan|schedule))\b"),
    re.compile(r"\b(keep|without\s+changing)\b.*\b(day\s*\d+|morning|afternoon|evening|unchanged)\b"),
    re.compile(r"\b(day\s*\d+\s+is\s+(too\s+)?(busy|packed|intense|full|hectic|rushed|empty|slow)|make\s+(day\s*\d+|my\s+(itinerary|trip|plan|schedule))\s+(more\s+)?(relaxed|balanced|intensive|lighter|busier|shorter|indoors?))\b"),
)
_CONTEXTUAL_EDIT = (
    re.compile(_EDIT_VERBS),
    re.compile(r"\b(add\s+.+\s+to|make\s+it\s+(more\s+)?(relaxed|balanced|intensive|lighter|busier|shorter|cheaper)|too\s+(busy|packed|rushed)|without\s+changing)\b"),
)

# 3. General travel-guide questions (unless the user is explicitly asking to plan/fit a schedule)
_PLANNING_CUE = re.compile(
    r"\b((plan|create|build|generate|make|give\s+me)\s+(a\s+|an\s+|me\s+a\s+)?.*(trip|itinerary|schedule|route)"
    r"|(plan|itinerary)\s+(for|in|to)|\d+\s*[- ]?\s*days?|(one|two|three|four|five)[- ]day"
    r"|(fit|squeeze)\b.*\binto\b.*\b(hours?|days?|morning|afternoon)|want\s+to\s+visit|going\s+to\s+visit|visiting)\b"
)
_GUIDE_QUESTION = re.compile(
    r"\b(what\s+should\s+i\s+know\s+about|getting\s+around|public\s+transport|how\s+to\s+get\s+(around|to|from)"
    r"|tourist\s+scams?|safety\s+tips?|stay\s+safe|pickpockets?|food\s+customs?|tipping|etiquette|dress\s+code|local\s+customs?"
    r"|rainy\s+day\s+(tips?|ideas?|activities)|what\s+to\s+do\s+(when\s+it\s+rains|on\s+a\s+rainy\s+day)"
    r"|neighbou?rhoods?|districts?|areas?\s+to\s+stay|tips?\s+(for|about|on)|advice\s+(for|about|on)|tell\s+me\s+about|how\s+(do|can|does))\b"
)


def classify_intent(user_message: str, existing_trip: Trip | None = None) -> Intent:
    """Route a message to out_of_scope, edit_trip, guide_question, or new_trip."""
    text = " ".join(user_message.casefold().split())
    if not text:
        return Intent.NEW_TRIP

    if any(p.search(text) for p in _OUT_OF_SCOPE):
        return Intent.OUT_OF_SCOPE

    if not _START_OVER.search(text):
        if any(p.search(text) for p in _STRONG_EDIT):
            return Intent.EDIT_TRIP
        if existing_trip is not None and any(p.search(text) for p in _CONTEXTUAL_EDIT):
            return Intent.EDIT_TRIP

    if not _PLANNING_CUE.search(text) and _GUIDE_QUESTION.search(text):
        return Intent.GUIDE_QUESTION

    return Intent.NEW_TRIP
