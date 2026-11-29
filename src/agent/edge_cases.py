import math
import re
from collections.abc import Callable, Iterable, Sequence

from src.config import PROTOTYPE_CITY
from src.places.place_service import search_places
from src.schemas import Place, TripRequest

from .models import AgentResponse, Intent, ResponseStatus

SearchPlacesFn = Callable[[str, Iterable[str] | None], list[Place]]

MIN_TRIP_DAYS = 1
MAX_TRIP_DAYS = 3
MIN_EST_STOP_MINUTES = 45
MIN_GAP_MINUTES = 15

_NUMBER_WORDS: dict[str, float] = {
    "a": 1,
    "an": 1,
    "half": 0.5,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "twenty": 20,
}

_NUMBER_TOKEN = r"(?:\d+(?:\.\d+)?|" + "|".join(_NUMBER_WORDS) + r")"

_STOP_COUNT_PATTERN = re.compile(
    rf"\b(?P<count>{_NUMBER_TOKEN})\s+(?:different\s+|major\s+|top\s+)?"
    r"(?P<kind>museums?|attractions?|places?|stops?|sights?|monuments?|churches?|galleries?|landmarks?|activities)\b"
)

_DURATION_PATTERN = re.compile(
    rf"\b(?:in|into|within|over|for|have)\s+(?P<amount>half\s+an?|{_NUMBER_TOKEN})\s*"
    r"(?P<unit>hours?|hrs?|minutes?|mins?)\b"
)


def _parse_number(token: str) -> float | None:
    cleaned = " ".join(token.casefold().split())
    if cleaned in ("half a", "half an"):
        return 0.5
    if cleaned in _NUMBER_WORDS:
        return _NUMBER_WORDS[cleaned]
    try:
        return float(cleaned)
    except ValueError:
        return None


def _extract_time_window_minutes(text: str) -> int | None:
    match = _DURATION_PATTERN.search(text)
    if not match:
        return None
    amount = _parse_number(match.group("amount"))
    if amount is None or amount <= 0:
        return None
    unit = match.group("unit")
    if unit.startswith(("hour", "hr")):
        return int(round(amount * 60))
    return int(round(amount))


def _extract_requested_stops(text: str) -> tuple[int, str] | None:
    match = _STOP_COUNT_PATTERN.search(text)
    if not match:
        return None
    count = _parse_number(match.group("count"))
    if count is None or count < 1:
        return None
    return int(round(count)), match.group("kind")


def _find_mentioned_places(user_message: str, candidates: Sequence[Place]) -> list[Place]:
    lowered = user_message.casefold()
    mentioned: list[Place] = []
    for place in candidates:
        if place.name.casefold() in lowered:
            mentioned.append(place)
    return mentioned


def _format_window(minutes: int) -> str:
    if minutes % 60 == 0:
        hours = minutes // 60
        return f"{hours} hour" if hours == 1 else f"{hours} hours"
    return f"{minutes} minutes"


def _suggest_grounded_subset(
    candidates: Sequence[Place],
    window_minutes: int,
    max_suggestions: int = 2,
) -> list[Place]:
    """Select up to ``max_suggestions`` shortest verified places fitting the window."""
    ordered = sorted(candidates, key=lambda place: (place.est_visit_minutes, place.name))
    chosen: list[Place] = []
    used_minutes = 0
    for place in ordered:
        extra = place.est_visit_minutes + (MIN_GAP_MINUTES if chosen else 0)
        if chosen and used_minutes + extra > window_minutes:
            continue
        if not chosen and place.est_visit_minutes > window_minutes:
            continue
        chosen.append(place)
        used_minutes += extra
        if len(chosen) >= max_suggestions:
            break
    if not chosen and ordered:
        chosen.append(ordered[0])
    return chosen


def check_unrealistic_request(
    user_message: str,
    request: TripRequest,
    search_fn: SearchPlacesFn = search_places,
) -> AgentResponse | None:
    """Detect obviously impossible schedules (>3 days, <1 day, or packed micro-windows)."""
    if request.days is not None:
        if request.days > MAX_TRIP_DAYS:
            city_label = request.city.strip() if request.city and request.city.strip() else PROTOTYPE_CITY
            return AgentResponse(
                intent=Intent.NEW_TRIP,
                status=ResponseStatus.UNREALISTIC,
                request=request,
                message=(
                    f"A {request.days}-day itinerary is not realistic for my current planner, "
                    f"which supports {MIN_TRIP_DAYS}–{MAX_TRIP_DAYS} days at a time. "
                    f"As a practical alternative, I can build a focused {MAX_TRIP_DAYS}-day "
                    f"itinerary for {city_label} covering your top priorities."
                ),
            )
        if request.days < MIN_TRIP_DAYS:
            return AgentResponse(
                intent=Intent.NEW_TRIP,
                status=ResponseStatus.UNREALISTIC,
                request=request,
                message=(
                    f"A trip of {request.days} days isn't valid — I support trips between "
                    f"{MIN_TRIP_DAYS} and {MAX_TRIP_DAYS} days. Would you like a 1-day plan instead?"
                ),
            )

    text = " ".join(user_message.casefold().split())
    window_minutes = _extract_time_window_minutes(text)
    if window_minutes is None:
        return None

    city_for_lookup = (
        request.city.strip()
        if request.city and request.city.strip()
        else PROTOTYPE_CITY
    )
    city_places = list(search_fn(city_for_lookup, None))
    mentioned_places = _find_mentioned_places(user_message, city_places)
    requested = _extract_requested_stops(text)

    if len(mentioned_places) >= 2:
        total_visit = sum(place.est_visit_minutes for place in mentioned_places)
        total_needed = total_visit + (len(mentioned_places) - 1) * MIN_GAP_MINUTES
        if total_needed > window_minutes:
            suggested = _suggest_grounded_subset(mentioned_places, window_minutes)
            names = ", ".join(place.name for place in suggested)
            spread_days = min(MAX_TRIP_DAYS, max(2, math.ceil(len(mentioned_places) / 3)))
            window_label = _format_window(window_minutes)
            return AgentResponse(
                intent=Intent.NEW_TRIP,
                status=ResponseStatus.UNREALISTIC,
                request=request,
                message=(
                    f"Fitting {len(mentioned_places)} stops into {window_label} is not realistic — "
                    f"the estimated visit times alone add up to about {total_visit} minutes "
                    f"before walking between locations. As a practical alternative, you could "
                    f"visit {names} in {window_label}, or spread all {len(mentioned_places)} "
                    f"stops across {spread_days} days."
                ),
            )

    if requested is not None:
        stop_count, kind = requested
        min_needed = stop_count * MIN_EST_STOP_MINUTES + max(0, stop_count - 1) * MIN_GAP_MINUTES
        if stop_count >= 2 and min_needed > window_minutes:
            window_label = _format_window(window_minutes)
            interest_hint = request.interests or ([kind] if kind else None)
            candidates = list(search_fn(city_for_lookup, interest_hint)) or city_places
            suggested = _suggest_grounded_subset(candidates, window_minutes)
            spread_days = min(MAX_TRIP_DAYS, max(2, math.ceil(stop_count / 3)))
            if suggested:
                names = ", ".join(place.name for place in suggested)
                suggestion_text = (
                    f"you could pick {len(suggested)} stop(s) such as {names} for "
                    f"{window_label}, or spread {stop_count} {kind} across {spread_days} days."
                )
            else:
                suggestion_text = (
                    f"you could pick 1–2 nearby stops for {window_label}, or spread "
                    f"{stop_count} {kind} across {spread_days} days."
                )
            return AgentResponse(
                intent=Intent.NEW_TRIP,
                status=ResponseStatus.UNREALISTIC,
                request=request,
                message=(
                    f"Fitting {stop_count} {kind} into {window_label} is not realistic once "
                    f"visit times and walking are included. As a practical alternative, "
                    f"{suggestion_text}"
                ),
            )

    return None


def check_missing_info(request: TripRequest) -> AgentResponse | None:
    """Return a single concise follow-up question when city or days is missing (GD08)."""
    city = request.city.strip() if request.city else ""
    missing_city = not city
    missing_days = request.days is None

    if not missing_city and not missing_days:
        return None

    if missing_city and missing_days:
        question = (
            "Which city would you like to visit, and how many days "
            f"({MIN_TRIP_DAYS}–{MAX_TRIP_DAYS}) should I plan?"
        )
    elif missing_city:
        question = f"Which city would you like to visit for your {request.days}-day trip?"
    else:
        question = (
            f"How many days ({MIN_TRIP_DAYS}–{MAX_TRIP_DAYS}) would you like me to plan in {city}?"
        )

    return AgentResponse(
        intent=Intent.NEW_TRIP,
        status=ResponseStatus.NEEDS_INFO,
        request=request,
        message=question,
    )


def _unmatched_interests(interests: Sequence[str], places: Sequence[Place]) -> list[str]:
    unmatched: list[str] = []
    for raw in interests:
        token = raw.strip().casefold()
        if not token:
            continue
        matched = any(
            place.category.casefold() == token
            or any(tag.casefold() == token for tag in place.interest_tags)
            for place in places
        )
        if not matched:
            unmatched.append(raw.strip())
    return unmatched


def search_places_with_fallback(
    request: TripRequest,
    search_fn: SearchPlacesFn = search_places,
) -> tuple[list[Place], list[str], AgentResponse | None]:
    """Search verified places, broadening once if interest filters yield no matches."""
    city = (request.city or "").strip()
    if not city:
        return [], [], check_missing_info(request)

    interests = [item.strip() for item in request.interests if item and item.strip()]
    places = list(search_fn(city, interests or None))
    warnings: list[str] = []

    if places:
        missing_interests = _unmatched_interests(interests, places)
        if missing_interests:
            joined = ", ".join(missing_interests)
            warnings.append(
                f"No verified places in {city} matched {joined}, so no unverified venues were added for it."
            )
        return places, warnings, None

    if interests:
        broadened = list(search_fn(city, None))
        if broadened:
            joined = ", ".join(interests)
            warnings.append(
                f"No verified places in {city} matched {joined}; broadened the search "
                f"to other verified places in {city}."
            )
            return broadened, warnings, None

    if city.casefold() != PROTOTYPE_CITY.casefold():
        message = (
            f"I couldn't find verified places for {city} — right now I only have verified "
            f"data for {PROTOTYPE_CITY}, and I won't invent attractions. "
            f"Let me know if you'd like a {PROTOTYPE_CITY} itinerary instead."
        )
    else:
        message = (
            f"I couldn't find any verified places in {city} matching your request, "
            "and I won't invent unverified locations."
        )

    return (
        [],
        [],
        AgentResponse(
            intent=Intent.NEW_TRIP,
            status=ResponseStatus.NOT_FOUND,
            request=request,
            message=message,
        ),
    )
