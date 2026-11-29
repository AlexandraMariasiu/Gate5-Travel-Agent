import re

from src.schemas import Trip

from .models import Intent

# Requests for live real-world state, live pricing/availability, or executing bookings
_OUT_OF_SCOPE_PATTERNS = (
    # Live strikes, protests, disruptions
    re.compile(r"\b(strikes?|protests?|demonstrations?|riots?|disruptions?)\b"),
    # Live schedules, delays, current open/running status, real-time weather
    re.compile(
        r"\b("
        r"live\s+(prices?|pricing|tickets?|schedules?|times?|updates?|availability|traffic|weather|status)"
        r"|real[- ]?time"
        r"|next\s+(train|bus|metro|tram|flight)"
        r"|(weather|forecast|temperature|raining)\b.*\b(today|tonight|tomorrow|right now|currently)"
        r"|(today|tonight|tomorrow|right now|currently)\b.*\b(weather|forecast|temperature|raining)"
        r"|(metro|bus|tram|train|airport)\b.*\b(running|open|delayed|cancelled|closed)\b.*\b(today|right now|currently|now)"
        r")\b"
    ),
    # Live prices and ticket availability
    re.compile(
        r"\b("
        r"(current|today'?s?|exact|latest|live)\s+"
        r"(?:(?:ticket|flight|hotel|train|bus|metro|entry|admission|museum|room)\s+)?"
        r"(prices?|cost|costs|fares?|rates?|availability)"
        r"|how\s+much\s+(does|is|are)\b.*\b(ticket|entry|admission|flight|hotel|train|pass|cost)"
        r"|(tickets?|seats?|rooms?|tables?)\s+(available|availability|sold out|left)\b"
        r")\b"
    ),
    # Performing bookings, reservations, or purchases (excluding "how do/can I buy/book")
    re.compile(
        r"(?<!how do i )(?<!how can i )(?<!how to )"
        r"\b("
        r"(book|reserve|purchase|buy)\s+(me\s+|us\s+)?(a\s+|an\s+|my\s+|our\s+|the\s+|some\s+)?"
        r"(hotel|hotels|flight|flights|ticket|tickets|table|restaurant|room|rooms|train|trains|tour|tours|pass|museum)"
        r"|make\s+(a\s+)?(reservation|booking)\b"
        r"|can\s+you\s+(book|reserve|buy|purchase)\b"
        r")\b"
    ),
)

# Explicit cues that the user wants to start a fresh trip rather than edit an existing one
_NEW_TRIP_OVERRIDE_PATTERNS = (
    re.compile(r"\b(start\s+over|from\s+scratch|new\s+(trip|itinerary|plan)|plan\s+a\s+new)\b"),
)

# Strong edit signals that identify an itinerary edit even without existing_trip passed in
_STRONG_EDIT_PATTERNS = (
    re.compile(
        r"\b(replace|swap|remove|delete|drop|move|reschedule|shorten|reorganize|modify|edit|update)\b"
        r".*\b(day\s*\d+|itinerary|schedule|morning|afternoon|evening|stop|activity|activities)\b"
    ),
    re.compile(
        r"\badd\b.*\bto\s+(day\s*\d+|my\s+(itinerary|trip|plan|schedule))\b"
    ),
    re.compile(
        r"\b(keep|without\s+changing)\b.*\b(day\s*\d+|morning|afternoon|evening|unchanged)\b"
    ),
    re.compile(
        r"\bday\s*\d+\s+is\s+(too\s+)?(busy|packed|intense|full|hectic|rushed|empty|slow)\b"
    ),
    re.compile(
        r"\bmake\s+(day\s*\d+|my\s+(itinerary|trip|plan|schedule))\s+(more\s+)?(relaxed|balanced|intensive|lighter|busier|shorter|indoor|indoors)\b"
    ),
)

# Broader edit cues used only when an existing_trip is already active
_CONTEXTUAL_EDIT_PATTERNS = (
    re.compile(r"\b(replace|swap|remove|delete|drop|reschedule|move|reorganize|modify|edit|update|shorten)\b"),
    re.compile(r"\badd\s+.+\s+to\b"),
    re.compile(r"\bmake\s+it\s+(more\s+)?(relaxed|balanced|intensive|lighter|busier|shorter|cheaper)\b"),
    re.compile(r"\b(too\s+busy|too\s+packed|too\s+rushed|keep\s+.+\s+unchanged|without\s+changing)\b"),
)

# Explicit cues that the user is asking to build or fit a trip/schedule
_PLANNING_CUE_PATTERNS = (
    re.compile(r"\b(plan|create|build|generate|make|give\s+me)\s+(a\s+|an\s+|me\s+a\s+)?.*(trip|itinerary|schedule|route)\b"),
    re.compile(r"\b(plan|itinerary)\s+(for|in|to)\b"),
    re.compile(r"\b\d+\s*[- ]?\s*days?\b"),
    re.compile(r"\b(one|two|three|four|five)[- ]day\b"),
    re.compile(r"\b(fit|squeeze)\b.*\binto\b.*\b(hours?|days?|morning|afternoon)\b"),
    re.compile(r"\b(want\s+to\s+visit|going\s+to\s+visit|visiting)\b"),
)

# Travel guide / general advice topics (hooked to RAG in Week 10)
_GUIDE_QUESTION_PATTERNS = (
    re.compile(r"\bwhat\s+should\s+i\s+know\s+about\b"),
    re.compile(r"\b(getting\s+around|public\s+transport|how\s+to\s+get\s+(around|to|from))\b"),
    re.compile(r"\b(tourist\s+scams?|safety\s+tips?|stay\s+safe|pickpockets?)\b"),
    re.compile(r"\b(food\s+customs?|tipping|etiquette|dress\s+code|local\s+customs?)\b"),
    re.compile(r"\b(rainy\s+day\s+(tips?|ideas?|activities)|what\s+to\s+do\s+(when\s+it\s+rains|on\s+a\s+rainy\s+day))\b"),
    re.compile(r"\b(neighborhoods?|neighbourhoods?|districts?|areas?\s+to\s+stay)\b"),
    re.compile(r"\b(tips?\s+(for|about|on)|advice\s+(for|about|on)|tell\s+me\s+about|how\s+(do|can|does)\b)"),
)


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _matches_any(text: str, patterns: tuple[re.Pattern[str], ...]) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def classify_intent(
    user_message: str,
    existing_trip: Trip | None = None,
) -> Intent:
    """Classify a user message into one of the four supported agent intents.

    Priority order:
    1. ``out_of_scope`` — live strikes/protests, live prices/schedules, or bookings.
    2. ``edit_trip`` — modifying an existing trip/day (strong cues, or contextual cues
       when ``existing_trip`` is provided, unless the user asks to start over).
    3. ``guide_question`` — general travel advice/guide questions without a planning request.
    4. ``new_trip`` — default trip-planning flow (including missing-info and realism checks).
    """
    text = _normalize(user_message)
    if not text:
        return Intent.NEW_TRIP

    if _matches_any(text, _OUT_OF_SCOPE_PATTERNS):
        return Intent.OUT_OF_SCOPE

    is_explicit_new_trip = _matches_any(text, _NEW_TRIP_OVERRIDE_PATTERNS)
    if not is_explicit_new_trip:
        if _matches_any(text, _STRONG_EDIT_PATTERNS):
            return Intent.EDIT_TRIP
        if existing_trip is not None and _matches_any(text, _CONTEXTUAL_EDIT_PATTERNS):
            return Intent.EDIT_TRIP

    if not _matches_any(text, _PLANNING_CUE_PATTERNS) and _matches_any(
        text, _GUIDE_QUESTION_PATTERNS
    ):
        return Intent.GUIDE_QUESTION

    return Intent.NEW_TRIP
