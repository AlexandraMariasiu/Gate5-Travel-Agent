import math
import re
from collections.abc import Callable, Iterable, Sequence

from src.config import PROTOTYPE_CITY
from src.places.place_service import interest_matches_place, resolve_semantic_category, search_places
from src.planner.itinerary_generator import STOPS_PER_DAY
from src.schemas import Place, TripRequest

from .models import AgentResponse, Intent, ResponseStatus

SearchPlacesFn = Callable[[str, Iterable[str] | None], list[Place]]

MIN_TRIP_DAYS, MAX_TRIP_DAYS = 1, 3
MIN_EST_STOP_MINUTES, MIN_GAP_MINUTES = 45, 15

_WORDS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
_NUMBER_WORDS = {word: i for i, word in enumerate(_WORDS, start=1)}
_NUM = r"(?:\d+(?:\.\d+)?|" + "|".join(_WORDS) + r")"
_STOP_COUNT_RE = re.compile(
    rf"\b(?P<count>{_NUM})\s+(?:different\s+|major\s+|top\s+)?"
    r"(?P<kind>museums?|attractions?|places?|stops?|sights?|monuments?|churches?|galleries?|landmarks?|activities)\b"
)
_DURATION_RE = re.compile(rf"\b(?:in|into|within|over|for|have)\s+(?P<amount>{_NUM})\s*(?P<unit>hours?|hrs?|minutes?|mins?)\b")


def _parse_number(token: str) -> float | None:
    cleaned = token.strip().casefold()
    if cleaned in _NUMBER_WORDS:
        return float(_NUMBER_WORDS[cleaned])
    try:
        return float(cleaned)
    except ValueError:
        return None


def _suggest_grounded_subset(candidates: Sequence[Place], window_minutes: int, limit: int = 2) -> list[Place]:
    """Pick up to ``limit`` shortest verified places that fit in ``window_minutes``."""
    ordered = sorted(candidates, key=lambda p: (p.est_visit_minutes, p.name))
    chosen: list[Place] = []
    used = 0
    for place in ordered:
        extra = place.est_visit_minutes + (MIN_GAP_MINUTES if chosen else 0)
        if used + extra <= window_minutes:
            chosen.append(place)
            used += extra
            if len(chosen) >= limit:
                break
    return chosen


def check_unrealistic_request(
    user_message: str,
    request: TripRequest,
    search_fn: SearchPlacesFn = search_places,
) -> AgentResponse | None:
    """Detect impossible requests (>3 days, <1 day, or too many stops in a short window)."""
    city = (request.city or "").strip() or PROTOTYPE_CITY

    if request.days is not None and not (MIN_TRIP_DAYS <= request.days <= MAX_TRIP_DAYS):
        if request.days > MAX_TRIP_DAYS:
            msg = (
                f"A {request.days}-day itinerary is not realistic right now — I support "
                f"{MIN_TRIP_DAYS}–{MAX_TRIP_DAYS} days. I can build a focused {MAX_TRIP_DAYS}-day "
                f"itinerary for {city} instead."
            )
        else:
            msg = f"A trip of {request.days} days isn't valid — I support {MIN_TRIP_DAYS}–{MAX_TRIP_DAYS} days. Would you like a 1-day plan?"
        return AgentResponse(intent=Intent.NEW_TRIP, status=ResponseStatus.UNREALISTIC, request=request, message=msg)

    text = " ".join(user_message.casefold().split())
    dur_match = _DURATION_RE.search(text)
    amount = _parse_number(dur_match.group("amount")) if dur_match else None
    if not dur_match or amount is None or amount <= 0:
        return None
    window_min = int(round(amount * 60)) if dur_match.group("unit").startswith(("hour", "hr")) else int(round(amount))

    city_places = list(search_fn(city, None))
    mentioned = [p for p in city_places if p.name.casefold() in text]
    stop_match = _STOP_COUNT_RE.search(text)

    if len(mentioned) >= 2:
        count, label = len(mentioned), "stops"
        needed = sum(p.est_visit_minutes for p in mentioned) + (count - 1) * MIN_GAP_MINUTES
        pool = mentioned
    elif stop_match and (parsed_count := _parse_number(stop_match.group("count"))) and parsed_count >= 2:
        count, label = int(round(parsed_count)), stop_match.group("kind")
        needed = count * MIN_EST_STOP_MINUTES + (count - 1) * MIN_GAP_MINUTES
        pool = list(search_fn(city, request.interests or [label])) or city_places
    else:
        return None

    if needed <= window_min:
        return None

    window_label = f"{window_min // 60} hour{'s' if window_min != 60 else ''}" if window_min % 60 == 0 else f"{window_min} minutes"
    spread_days = min(MAX_TRIP_DAYS, max(2, math.ceil(count / 3)))
    suggested = _suggest_grounded_subset(pool, window_min)
    if suggested:
        alt = ", ".join(p.name for p in suggested)
        alternative = f"you could visit {alt} in {window_label}, or spread them across {spread_days} days."
    else:
        alternative = f"allow more time or spread them across {spread_days} days."
    return AgentResponse(
        intent=Intent.NEW_TRIP,
        status=ResponseStatus.UNREALISTIC,
        request=request,
        message=(
            f"Fitting {count} {label} into {window_label} is not realistic once visit times "
            f"and walking are included. As a practical alternative, {alternative}"
        ),
    )


def check_missing_info(request: TripRequest) -> AgentResponse | None:
    """Ask one short follow-up question when city or days is missing (GD08)."""
    city = (request.city or "").strip()
    if city and request.days is not None:
        return None

    if not city and request.days is None:
        question = f"Which city would you like to visit, and how many days ({MIN_TRIP_DAYS}–{MAX_TRIP_DAYS}) should I plan?"
    elif not city:
        question = f"Which city would you like to visit for your {request.days}-day trip?"
    else:
        question = f"How many days ({MIN_TRIP_DAYS}–{MAX_TRIP_DAYS}) would you like me to plan in {city}?"

    return AgentResponse(intent=Intent.NEW_TRIP, status=ResponseStatus.NEEDS_INFO, request=request, message=question)


def search_places_with_fallback(
    request: TripRequest,
    search_fn: SearchPlacesFn = search_places,
) -> tuple[list[Place], list[str], AgentResponse | None]:
    """Search verified places, broadening once if interest filters return nothing."""
    city = (request.city or "").strip()
    if not city:
        return [], [], check_missing_info(request)

    interests = [item.strip() for item in request.interests if item and item.strip()]
    places = list(search_fn(city, interests or None))

    if places:
        unmatched = [
            interest
            for interest in interests
            if not any(interest_matches_place(interest, place) for place in places)
        ]
        warnings = [f"No verified places in {city} matched {', '.join(unmatched)}, so no unverified venues were added."] if unmatched else []

        if interests:
            broad_tags = {t.casefold() for p in places for t in (*p.interest_tags, p.category)}
            has_broad_interest = any(
                i.casefold() in broad_tags
                or (
                    not any(interest_matches_place(i, p, allow_semantic=False) for p in places)
                    and (resolve_semantic_category(i) or "") in broad_tags
                )
                for i in interests
            )
            target_stops = (request.days or 1) * STOPS_PER_DAY[request.pace]
            too_few_for_days = request.days is not None and len(places) < request.days
            too_few_specific = not has_broad_interest and len(places) < target_stops
            if too_few_for_days or too_few_specific:
                all_city = list(search_fn(city, None))
                existing_keys = {(p.provider, p.provider_id) for p in places}
                extras = [p for p in all_city if (p.provider, p.provider_id) not in existing_keys]
                if extras:
                    matched_count = len(places)
                    places = [*places, *extras]
                    warnings.append(
                        f"Only {matched_count} verified place(s) in {city} specifically matched "
                        f"{', '.join(interests)}; added other verified {city} places to complete the itinerary."
                    )

        return places, warnings, None

    if interests:
        broadened = list(search_fn(city, None))
        if broadened:
            warning = f"No verified places in {city} matched {', '.join(interests)}; broadened the search to other verified places in {city}."
            return broadened, [warning], None

    if city.casefold() != PROTOTYPE_CITY.casefold():
        msg = f"I couldn't find verified places for {city} — I currently only support {PROTOTYPE_CITY}, and I won't invent attractions."
    else:
        msg = f"I couldn't find any verified places in {city} matching your request, and I won't invent unverified locations."
    return [], [], AgentResponse(intent=Intent.NEW_TRIP, status=ResponseStatus.NOT_FOUND, request=request, message=msg)
