from datetime import date, timedelta
import inspect
import math
import re
from collections.abc import Callable, Iterable, Sequence

from src.config import PROTOTYPE_CITY
from src.places import place_service
from src.places.geo import walking_time_minutes
from src.places.place_service import interest_matches_place, resolve_semantic_category, search_places
from src.planner.itinerary_generator import BREAK_MINUTES, DAY_END, DAY_START, STOPS_PER_DAY
from src.schemas import Activity, Day, HoursStatus, Pace, Place, TripRequest
from src.validation.day_validator import _opening_intervals

from .models import AgentResponse, Intent, ResponseStatus

SearchPlacesFn = Callable[..., list[Place]]

MIN_TRIP_DAYS, MAX_TRIP_DAYS = 1, 3
MIN_EST_STOP_MINUTES, MIN_GAP_MINUTES = 45, 15
_MIN_SUBDAY_MINUTES, _MAX_SUBDAY_MINUTES = 60, 8 * 60

_WORDS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
_NUMBER_WORDS = {word: i for i, word in enumerate(_WORDS, start=1)}
_NUM = r"(?:\d+(?:\.\d+)?|" + "|".join(_WORDS) + r")"
_STOP_COUNT_RE = re.compile(
    rf"\b(?P<count>{_NUM})\s+(?:different\s+|major\s+|top\s+)?"
    r"(?P<kind>museums?|attractions?|places?|stops?|sights?|monuments?|churches?|galleries?|landmarks?|activities)\b"
)
_DURATION_RE = re.compile(rf"\b(?:in|into|within|over|for|have)\s+(?P<amount>{_NUM})\s*(?P<unit>hours?|hrs?|minutes?|mins?)\b")
_SUBDAY_DURATION_RE = re.compile(
    rf"\b(?:(?:in|into|within|over|for|have|plan|spend|about|around|only|just|a)\s+)?(?P<amount>{_NUM})[\s-]*(?P<unit>hours?|hrs?|minutes?|mins?)\b"
)
_MULTI_DAY_RE = re.compile(r"\b(?:[2-9]|\d{2,}|two|three|four|five|six|seven)\s*[\s-]*days?\b", re.IGNORECASE)
_INDOOR_ONLY_RE = re.compile(
    r"\b(?:indoors?\s+(?:\w+\s+){0,2}only|only\s+indoors?|strictly\s+indoors?|"
    r"all[\s-]+indoors?|indoor[\s-]+only|(?:keep|stay)\s+(?:us\s+|it\s+)?indoors?)\b",
    re.IGNORECASE,
)
_IMPLICIT_ONE_DAY_RE = re.compile(
    r"\b(?:all\s+day|for\s+the\s+day|one[\s-]+day|a\s+day\s+trip|1[\s-]+day|"
    r"this\s+(?:morning|afternoon|evening)|an\s+afternoon)\b",
    re.IGNORECASE,
)
_WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}
_WEEKDAY_RE = re.compile(r"\b(?:(?P<next>next)\s+)?(?P<day>" + "|".join(_WEEKDAYS) + r")\b", re.IGNORECASE)
_INDOOR_NOISE_INTERESTS = frozenset({
    "indoor", "indoors", "indoor places", "indoor only", "indoor places only",
    "indoor activities", "indoor attractions", "rain", "rainy", "rainy day",
})


def is_indoor_only_request(user_message: str) -> bool:
    """Return True when the user explicitly requests indoor-only places for a trip."""
    return _INDOOR_ONLY_RE.search(user_message) is not None


def resolve_weekday_date(user_message: str, reference_date: date | None = None) -> date | None:
    """Resolve a single bare weekday mention (e.g. 'on Wednesday') to the next matching date."""
    matches = list(_WEEKDAY_RE.finditer(user_message))
    unique_days = {m.group("day").casefold() for m in matches}
    if len(unique_days) != 1:
        return None
    ref = reference_date or date.today()
    target_weekday = _WEEKDAYS[next(iter(unique_days))]
    delta = (target_weekday - ref.weekday()) % 7
    if delta == 0 and any(m.group("next") for m in matches):
        delta = 7
    return ref + timedelta(days=delta)


def extract_subday_window(user_message: str) -> tuple[int, int] | None:
    """Return (start_min, end_min) for a feasible sub-day hour request, else None."""
    if _MULTI_DAY_RE.search(user_message):
        return None
    text = " ".join(user_message.casefold().split())
    dur_match = _SUBDAY_DURATION_RE.search(text)
    amount = _parse_number(dur_match.group("amount")) if dur_match else None
    if not dur_match or amount is None or amount <= 0:
        return None
    window_min = (
        int(round(amount * 60))
        if dur_match.group("unit").startswith(("hour", "hr"))
        else int(round(amount))
    )
    if not (_MIN_SUBDAY_MINUTES <= window_min <= _MAX_SUBDAY_MINUTES):
        return None

    if "afternoon" in text:
        start = 14 * 60
        end = min(DAY_END, start + window_min)
    elif "evening" in text:
        start = 17 * 60
        end = min(22 * 60, start + window_min)
    else:
        start = DAY_START
        end = min(DAY_END, start + window_min)
    return (start, end) if end > start else None


def infer_implicit_days(user_message: str) -> int | None:
    """Infer days=1 for explicit single-day or feasible sub-day requests when days was omitted."""
    if _MULTI_DAY_RE.search(user_message):
        return None
    if _IMPLICIT_ONE_DAY_RE.search(user_message) or extract_subday_window(user_message) is not None:
        return 1
    return None


def _to_hhmm(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _fits_opening_hours(place: Place, when: date | None, start: int, end: int) -> bool:
    if place.hours_status == HoursStatus.UNKNOWN:
        return True
    intervals = _opening_intervals(place.opening_hours or "", when)
    if intervals is None:
        return True
    return any(opening <= start and end <= closing for opening, closing in intervals)


def fit_day_to_window(
    day: Day,
    places: Sequence[Place],
    pace: Pace,
    window_start: int,
    window_end: int,
) -> Day:
    """Reflow a 1-day schedule so all stops and walking buffers fit inside [window_start, window_end]."""
    by_key = {(p.provider.value, p.provider_id): p for p in places}
    ordered_candidates: list[Place] = []
    seen: set[tuple[str, str]] = set()
    for act in day.activities:
        key = (act.provider.value, act.provider_id)
        if key in by_key and key not in seen:
            ordered_candidates.append(by_key[key])
            seen.add(key)
    for place in places:
        key = (place.provider.value, place.provider_id)
        if key not in seen:
            ordered_candidates.append(place)
            seen.add(key)

    max_stops = STOPS_PER_DAY[pace]
    fitted: list[Activity] = []
    prev_place: Place | None = None
    prev_end = window_start

    for place in ordered_candidates:
        if len(fitted) >= max_stops:
            break
        start = (
            window_start
            if prev_place is None
            else prev_end + max(BREAK_MINUTES[pace], walking_time_minutes(prev_place, place))
        )
        end = start + place.est_visit_minutes
        if end > window_end:
            continue
        if not _fits_opening_hours(place, day.date, start, end):
            continue
        note = "hours not verified" if place.hours_status == HoursStatus.UNKNOWN else None
        fitted.append(
            Activity(
                provider=place.provider,
                provider_id=place.provider_id,
                name=place.name,
                start=_to_hhmm(start),
                end=_to_hhmm(end),
                note=note,
            )
        )
        prev_place = place
        prev_end = end

    return day.model_copy(update={"activities": fitted})


def _call_search(
    search_fn: SearchPlacesFn,
    city: str,
    interests: list[str] | None = None,
    *,
    indoor: bool | None = None,
) -> list[Place]:
    """Call search_fn with indoor filter when supported, else filter locally for compatibility."""
    if indoor is None:
        return list(search_fn(city, interests))
    try:
        params = inspect.signature(search_fn).parameters.values()
        accepts_indoor = any(
            p.name == "indoor" or p.kind == inspect.Parameter.VAR_KEYWORD
            for p in params
        )
    except (TypeError, ValueError):
        accepts_indoor = False

    if accepts_indoor:
        return list(search_fn(city, interests, indoor=indoor))
    return [place for place in search_fn(city, interests) if place.indoor is indoor]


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

    is_subday_zero = request.days == 0 and extract_subday_window(user_message) is not None
    if request.days is not None and not is_subday_zero and not (MIN_TRIP_DAYS <= request.days <= MAX_TRIP_DAYS):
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
    *,
    indoor: bool | None = None,
) -> tuple[list[Place], list[str], AgentResponse | None]:
    """Search verified places, broadening once if interest filters return nothing."""
    city = (request.city or "").strip()
    if not city:
        return [], [], check_missing_info(request)

    interests = [item.strip() for item in request.interests if item and item.strip()]
    if indoor is True:
        interests = [item for item in interests if item.casefold() not in _INDOOR_NOISE_INTERESTS]

    places = _call_search(search_fn, city, interests or None, indoor=indoor)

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
                all_city = _call_search(search_fn, city, None, indoor=indoor)
                existing_keys = {(p.provider, p.provider_id) for p in places}
                extras = [p for p in all_city if (p.provider, p.provider_id) not in existing_keys]
                if extras:
                    matched_count = len(places)
                    places = [*places, *extras]
                    scope_label = "verified indoor" if indoor is True else "verified"
                    warnings.append(
                        f"Only {matched_count} {scope_label} place(s) in {city} specifically matched "
                        f"{', '.join(interests)}; added other {scope_label} {city} places to complete the itinerary."
                    )

        return places, warnings, None

    if interests:
        broadened = _call_search(search_fn, city, None, indoor=indoor)
        if broadened:
            scope_label = "verified indoor" if indoor is True else "verified"
            warning = f"No {scope_label} places in {city} matched {', '.join(interests)}; broadened the search to other {scope_label} places in {city}."
            return broadened, [warning], None

    supported = (
        list(place_service.get_supported_cities())
        if hasattr(place_service, "get_supported_cities")
        else [PROTOTYPE_CITY]
    ) or [PROTOTYPE_CITY]
    supported_cf = {c.casefold() for c in supported}
    if city.casefold() not in supported_cf:
        if len(supported) == 1:
            cities_clause = f"I currently only support {supported[0]}"
        elif len(supported) == 2:
            cities_clause = f"I currently support {supported[0]} and {supported[1]}"
        else:
            cities_clause = f"I currently support {', '.join(supported[:-1])}, and {supported[-1]}"
        msg = f"I couldn't find verified places for {city} — {cities_clause}, and I won't invent attractions."
    elif indoor is True:
        msg = f"I couldn't find any verified indoor places in {city} matching your request, and I won't invent unverified locations."
    else:
        msg = f"I couldn't find any verified places in {city} matching your request, and I won't invent unverified locations."
    return [], [], AgentResponse(intent=Intent.NEW_TRIP, status=ResponseStatus.NOT_FOUND, request=request, message=msg)
