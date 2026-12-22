"""Single-place opening-hours and availability checks using get_place_details + validate_day."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from datetime import date
from difflib import SequenceMatcher
import re
import unicodedata

from src.config import PROTOTYPE_CITY
from src.models.request_extractor import resolve_start_date
from src.places import place_service
from src.places.place_service import get_place_details, search_places
from src.schemas import Activity, Day, HoursStatus, Pace, Place, Provider
from src.validation.day_validator import _opening_intervals, validate_day

from .edge_cases import SearchPlacesFn, resolve_weekday_date
from .guardrails import ValidateDayFn
from .guide_qa import detect_query_city
from .models import AgentResponse, Intent, ResponseStatus

GetPlaceDetailsFn = Callable[[Provider | str, str], Place | None]

_WEEKDAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

_TRIP_PLAN_RE = re.compile(
    r"\b(?:plan|itinerary|trip|days?|skip|avoid|exclude|without)\b",
    re.IGNORECASE,
)
_HOURS_OR_VISIT_CUE_RE = re.compile(
    r"\b(?:"
    r"open(?:ing)?\s+hours?|hours\s+(?:of|for)|when\s+(?:is|does)|"
    r"(?:is|are)\s+.+\s+(?:open|closed)|open\s+on|closed\s+on|"
    r"can\s+i\s+(?:visit|see|go\s+to|enter|be\s+at)|"
    r"want\s+to\s+(?:visit|see|go\s+to|be\s+at)|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday"
    r")\b",
    re.IGNORECASE,
)
_EXPLICIT_HOURS_WORD_RE = re.compile(r"\b(?:open(?:ing)?|closed|hours?)\b", re.IGNORECASE)
_TIME_TOKEN = r"(?P<h>\d{1,2})(?::(?P<m>[0-5]\d))?\s*(?P<ampm>am|pm|a\.m\.|p\.m\.)?"
_TIME_RANGE_RE = re.compile(
    r"(?:from\s+|between\s+)?"
    r"(?P<h1>\d{1,2})(?::(?P<m1>[0-5]\d))?\s*(?P<ampm1>am|pm|a\.m\.|p\.m\.)?"
    r"\s*(?:-|–|to|and)\s*"
    r"(?P<h2>\d{1,2})(?::(?P<m2>[0-5]\d))?\s*(?P<ampm2>am|pm|a\.m\.|p\.m\.)?",
    re.IGNORECASE,
)
_SINGLE_TIME_RE = re.compile(
    r"\b(?:at|around|by|after)\s+"
    r"(?P<h>\d{1,2})(?::(?P<m>[0-5]\d))?\s*(?P<ampm>am|pm|a\.m\.|p\.m\.)?\b",
    re.IGNORECASE,
)
_PERIOD_DEFAULTS = {
    "morning": (9 * 60, 12 * 60),
    "afternoon": (14 * 60, 17 * 60),
    "evening": (17 * 60, 20 * 60),
}
_CATEGORY_SINGULAR = {
    "museums": "museum",
    "historic": "historic site",
    "religion": "church or religious site",
    "cultural": "cultural site",
    "natural": "park",
    "architecture": "architectural landmark",
}
_NON_WORD_RE = re.compile(r"[^a-z0-9]+")
_GENERIC_STOP_TOKENS = frozenset({
    # Grammar & prepositions (EN/FR/IT)
    "a", "an", "the", "of", "in", "at", "on", "to", "for", "and", "or", "by", "from", "with", "about",
    "de", "du", "des", "la", "le", "les", "d", "l", "di", "del", "della", "dei", "degli", "delle", "da", "e", "et",
    # Common venue & travel words (never unique landmark stems on their own)
    "museum", "museums", "musee", "museo", "gallery", "galleries", "galleria",
    "cathedral", "basilica", "church", "churches", "chiesa", "chapel", "chapelle", "cappella", "abbey", "synagogue",
    "palace", "palazzo", "palais", "piazza", "place", "square", "park", "parks", "garden", "gardens", "jardin",
    "tower", "bridge", "pont", "market", "house", "maison", "monument", "memorial", "statue", "fountain", "fontana",
    "fontaine", "arch", "gate", "porta", "hall", "temple", "site", "road", "street", "rue", "hill", "view", "esplanade",
    "royal", "national", "nationale", "nazionale", "british", "french", "italian", "roman", "ancient", "modern",
    "science", "natural", "history", "historic", "art", "arts", "army", "order", "saint", "san", "santa", "st",
    "king", "queen", "old", "new", "central", "city", "town", "center", "centre",
    # Question / scheduling words
    "can", "could", "would", "should", "want", "like", "visit", "visiting", "see", "enter", "go", "going", "get",
    "getting", "around", "open", "opening", "closed", "close", "hours", "hour", "time", "times", "when", "what",
    "where", "good", "best", "today", "tomorrow", "next", "this", "morning", "afternoon", "evening", "night",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "weekday", "weekend",
    "rainy", "rain", "weather", "indoor", "outdoor", "etiquette", "buses", "bus", "metro", "train", "ticket", "tickets",
})
_FULL_NAME_FUZZY_THRESHOLD = 0.84
_CORE_FUZZY_THRESHOLD = 0.82


def _fold_text(text: str) -> str:
    """Strip diacritics, lowercase, and normalize punctuation to single spaces."""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _NON_WORD_RE.sub(" ", ascii_only.casefold()).strip()


def _distinctive_core(folded_name: str, extra_stop: frozenset[str] = frozenset()) -> str:
    """Return non-generic distinctive tokens of a place name (or empty if none/too short)."""
    stop = _GENERIC_STOP_TOKENS | extra_stop
    tokens = [tok for tok in folded_name.split() if tok not in stop and len(tok) >= 3]
    core = " ".join(tokens)
    return core if len(core) >= 5 else ""


def _to_hhmm(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _parse_clock_minutes(hour_str: str, minute_str: str | None, ampm: str | None) -> int | None:
    hour = int(hour_str)
    minute = int(minute_str) if minute_str else 0
    if not (0 <= minute < 60):
        return None
    if ampm:
        marker = ampm.replace(".", "").casefold()
        if not (1 <= hour <= 12):
            return None
        if marker == "pm" and hour != 12:
            hour += 12
        elif marker == "am" and hour == 12:
            hour = 0
    elif hour > 23:
        return None
    return hour * 60 + minute


def _parse_requested_window(
    user_message: str,
    place: Place,
    check_date: date | None,
) -> tuple[int, int, str, bool]:
    """Return (start_min, end_min, human_label, explicit_time) for a single-place query."""
    range_match = _TIME_RANGE_RE.search(user_message)
    if range_match and (
        range_match.group("m1")
        or range_match.group("ampm1")
        or range_match.group("m2")
        or range_match.group("ampm2")
    ):
        ampm1 = range_match.group("ampm1") or range_match.group("ampm2")
        ampm2 = range_match.group("ampm2")
        start = _parse_clock_minutes(range_match.group("h1"), range_match.group("m1"), ampm1)
        end = _parse_clock_minutes(range_match.group("h2"), range_match.group("m2"), ampm2)
        if start is not None and end is not None and end > start:
            return start, end, f"between {_to_hhmm(start)} and {_to_hhmm(end)}", True

    single_match = _SINGLE_TIME_RE.search(user_message)
    if single_match and (single_match.group("m") or single_match.group("ampm")):
        start = _parse_clock_minutes(
            single_match.group("h"),
            single_match.group("m"),
            single_match.group("ampm"),
        )
        if start is not None:
            duration = max(15, min(place.est_visit_minutes, 60))
            end = min(23 * 60 + 59, start + duration)
            return start, end, f"at {_to_hhmm(start)}", True

    lowered = user_message.casefold()
    for period, (p_start, p_end) in _PERIOD_DEFAULTS.items():
        if re.search(rf"\b{period}\b", lowered):
            duration = min(place.est_visit_minutes, p_end - p_start)
            return p_start, p_start + max(30, duration), f"in the {period}", True

    # No specific time mentioned: pick an open slot on check_date if open, else 10:00-11:00
    if place.hours_status == HoursStatus.KNOWN and place.opening_hours:
        intervals = _opening_intervals(place.opening_hours, check_date)
        if intervals:
            open_start, open_end = intervals[0]
            duration = min(place.est_visit_minutes, max(15, open_end - open_start))
            end = min(open_end, open_start + duration)
            if end > open_start:
                return open_start, end, "", False

    return 10 * 60, 11 * 60, "", False


def _supported_cities() -> list[str]:
    get_cities = getattr(place_service, "get_supported_cities", None)
    if get_cities is not None:
        cities = [c.strip() for c in get_cities() if c and c.strip()]
        if cities:
            return cities
    return [PROTOTYPE_CITY]


def _find_single_mentioned_place(user_message: str, places: Sequence[Place]) -> Place | None:
    folded_msg = _fold_text(user_message)
    if not folded_msg or not places:
        return None

    # Pass 1: accent- and punctuation-insensitive exact full-name match (longest first)
    ordered = sorted(places, key=lambda p: len(p.name), reverse=True)
    matched: list[Place] = []
    occupied: list[tuple[int, int]] = []
    for place in ordered:
        folded_name = _fold_text(place.name)
        if not folded_name:
            continue
        pattern = rf"(?<![a-z0-9]){re.escape(folded_name)}(?![a-z0-9])"
        m = re.search(pattern, folded_msg)
        if not m:
            continue
        span = m.span()
        if any(not (span[1] <= s or span[0] >= e) for s, e in occupied):
            continue
        occupied.append(span)
        matched.append(place)

    if len(matched) == 1:
        return matched[0]
    if len(matched) > 1:
        return None

    # Pass 2: general fuzzy & unique distinctive-core match (handles typos and short names like "the Louvre")
    msg_tokens = folded_msg.split()
    city_stop = frozenset(tok for p in places for tok in _fold_text(p.city).split())
    stop = _GENERIC_STOP_TOKENS | city_stop

    cores_by_place: dict[tuple[str, str], str] = {}
    core_counts: Counter[str] = Counter()
    for place in places:
        core = _distinctive_core(_fold_text(place.name), extra_stop=city_stop)
        if core:
            cores_by_place[(place.provider.value, place.provider_id)] = core
            core_counts[core] += 1

    fuzzy_hits: list[tuple[float, Place]] = []
    for place in places:
        folded_name = _fold_text(place.name)
        name_tokens = folded_name.split()
        best_score = 0.0

        # 2a. Full-name n-gram fuzzy match (e.g. "Westminster Abey", "Coloseum", "Galeria Borghese")
        n = len(name_tokens)
        if n > 0 and len(msg_tokens) >= n:
            for i in range(len(msg_tokens) - n + 1):
                window_tokens = msg_tokens[i : i + n]
                if all(tok in stop for tok in window_tokens):
                    continue
                window = " ".join(window_tokens)
                if abs(len(window) - len(folded_name)) > max(2, len(folded_name) // 5):
                    continue
                ratio = SequenceMatcher(None, folded_name, window).ratio()
                if ratio >= _FULL_NAME_FUZZY_THRESHOLD and ratio > best_score:
                    best_score = ratio

        # 2b. Unique distinctive-core match (e.g. "the Louvre" / "lovre" / "louvr" -> "Louvre Museum")
        core = cores_by_place.get((place.provider.value, place.provider_id), "")
        if core and core_counts[core] == 1:
            core_tokens = core.split()
            cn = len(core_tokens)
            if len(msg_tokens) >= cn:
                for i in range(len(msg_tokens) - cn + 1):
                    window_tokens = msg_tokens[i : i + cn]
                    if any(tok in stop for tok in window_tokens):
                        continue
                    window = " ".join(window_tokens)
                    if window == core:
                        best_score = max(best_score, 1.0)
                        break
                    if abs(len(window) - len(core)) <= 2:
                        ratio = SequenceMatcher(None, core, window).ratio()
                        if ratio >= _CORE_FUZZY_THRESHOLD and ratio > best_score:
                            best_score = ratio

        if best_score > 0.0:
            fuzzy_hits.append((best_score, place))

    if len(fuzzy_hits) == 1:
        return fuzzy_hits[0][1]
    if len(fuzzy_hits) > 1:
        # Only accept if there is a clear unique top winner (avoid ambiguous multi-place queries)
        fuzzy_hits.sort(key=lambda item: item[0], reverse=True)
        if fuzzy_hits[0][0] >= 0.95 and fuzzy_hits[1][0] < 0.88:
            return fuzzy_hits[0][1]
    return None


def _suggest_open_alternatives(
    target: Place,
    city_places: Sequence[Place],
    check_date: date | None,
    start_min: int,
    end_min: int,
    limit: int = 2,
) -> list[Place]:
    """Find verified places in the same category open during [start_min, end_min] on check_date."""
    candidates = [
        p
        for p in city_places
        if (p.provider, p.provider_id) != (target.provider, target.provider_id)
        and p.category.casefold() == target.category.casefold()
        and p.hours_status == HoursStatus.KNOWN
        and p.opening_hours
    ]
    open_alternatives: list[Place] = []
    for place in candidates:
        intervals = _opening_intervals(place.opening_hours or "", check_date)
        if intervals and any(o <= start_min and end_min <= c for o, c in intervals):
            open_alternatives.append(place)
            if len(open_alternatives) >= limit:
                break
    return open_alternatives


def _format_when_phrase(check_date: date | None, time_label: str) -> str:
    parts: list[str] = []
    if check_date is not None:
        parts.append(f"on {_WEEKDAY_NAMES[check_date.weekday()]}")
    if time_label:
        parts.append(time_label)
    return (" " + " ".join(parts)) if parts else ""


def _infer_city_from_local_catalog(text: str) -> str | None:
    """Narrow search_fn to one city when the query uniquely names a place in the local catalog."""
    load_all = getattr(place_service, "load_all_places", None)
    if load_all is None:
        return None
    try:
        catalog = load_all()
    except Exception:
        return None
    match = _find_single_mentioned_place(text, catalog)
    return match.city if match is not None else None


def check_single_place_hours_query(
    user_message: str,
    *,
    search_fn: SearchPlacesFn = search_places,
    get_place_details_fn: GetPlaceDetailsFn = get_place_details,
    validate_day_fn: ValidateDayFn = validate_day,
    reference_date: date | None = None,
    intent: Intent = Intent.NEW_TRIP,
) -> AgentResponse | None:
    """Detect and answer single-place opening-hours queries using get_place_details + validate_day."""
    text = user_message.strip()
    if not text or _TRIP_PLAN_RE.search(text):
        return None
    if not (
        _HOURS_OR_VISIT_CUE_RE.search(text)
        or _TIME_RANGE_RE.search(text)
        or _SINGLE_TIME_RE.search(text)
    ):
        return None

    supported = _supported_cities()
    detected_city = detect_query_city(text)
    if detected_city and any(c.casefold() == detected_city.casefold() for c in supported):
        cities_to_search = [detected_city]
    else:
        inferred_city = _infer_city_from_local_catalog(text)
        cities_to_search = (
            [inferred_city]
            if inferred_city and any(c.casefold() == inferred_city.casefold() for c in supported)
            else supported
        )

    matched_place: Place | None = None
    city_places: list[Place] = []
    for city in cities_to_search:
        pool = list(search_fn(city, None))
        found = _find_single_mentioned_place(text, pool)
        if found is not None:
            if matched_place is not None:
                if (found.provider, found.provider_id) != (matched_place.provider, matched_place.provider_id):
                    return None  # Ambiguous across multiple cities
                continue
            matched_place = found
            city_places = pool

    if matched_place is None:
        return None

    # Fetch canonical verified record via MCP get_place_details
    detailed = get_place_details_fn(matched_place.provider, matched_place.provider_id)
    place = detailed or matched_place

    check_date = resolve_start_date(text, reference_date) or resolve_weekday_date(text, reference_date)
    start_min, end_min, time_label, _ = _parse_requested_window(text, place, check_date)
    when_phrase = _format_when_phrase(check_date, time_label)

    if place.hours_status == HoursStatus.UNKNOWN or not place.opening_hours:
        if (
            intent == Intent.GUIDE_QUESTION
            and not _EXPLICIT_HOURS_WORD_RE.search(text)
            and not _TIME_RANGE_RE.search(text)
            and not _SINGLE_TIME_RE.search(text)
        ):
            return None
        return AgentResponse(
            intent=intent,
            status=ResponseStatus.OK,
            message=(
                f"The opening hours for {place.name} are not verified in our dataset, so I can't confirm "
                f"whether it is open{when_phrase}. Please verify its current hours locally before visiting."
            ),
        )

    temp_day = Day(
        day_number=1,
        date=check_date,
        activities=[
            Activity(
                provider=place.provider,
                provider_id=place.provider_id,
                name=place.name,
                start=_to_hhmm(start_min),
                end=_to_hhmm(end_min),
            )
        ],
    )
    issues = list(validate_day_fn(temp_day, city_places, Pace.BALANCED))
    codes = {issue.code for issue in issues}

    if "OUTSIDE_OPENING_HOURS" in codes:
        same_day_intervals = _opening_intervals(place.opening_hours, check_date) if check_date is not None else None
        if same_day_intervals:
            slot_list = " or ".join(f"{_to_hhmm(o)}-{_to_hhmm(c)}" for o, c in same_day_intervals)
            day_name = _WEEKDAY_NAMES[check_date.weekday()] if check_date is not None else "that day"
            suggestion = f"On {day_name}, you can visit during {slot_list}."
        else:
            alternatives = _suggest_open_alternatives(place, city_places, check_date, start_min, end_min)
            if alternatives:
                cat_label = _CATEGORY_SINGULAR.get(place.category.casefold(), "place")
                alt_names = " or ".join(p.name for p in alternatives)
                suggestion = (
                    f"You could visit during its open hours ({place.opening_hours}), or consider another "
                    f"verified {place.city} {cat_label} open{when_phrase}, such as {alt_names}."
                )
            else:
                suggestion = f"Please plan your visit during its stored open hours ({place.opening_hours})."

        return AgentResponse(
            intent=intent,
            status=ResponseStatus.UNREALISTIC,
            issues=issues,
            message=(
                f"{place.name} is closed{when_phrase} according to our stored opening hours "
                f"({place.opening_hours}). {suggestion}"
            ),
        )

    if "OPENING_HOURS_UNSUPPORTED" in codes:
        return AgentResponse(
            intent=intent,
            status=ResponseStatus.OK,
            issues=issues,
            message=(
                f"Stored opening hours for {place.name} are `{place.opening_hours}`, though this format "
                "could not be checked automatically for your requested time. Please double-check locally."
            ),
        )

    date_note = (
        " Hours vary by weekday, so double-check for your specific day."
        if "HOURS_DATE_UNKNOWN" in codes
        else ""
    )
    return AgentResponse(
        intent=intent,
        status=ResponseStatus.OK,
        issues=issues,
        message=(
            f"Yes — {place.name} is open{when_phrase} according to our stored opening hours "
            f"({place.opening_hours}; estimated visit duration ~{place.est_visit_minutes} minutes).{date_note}"
        ),
    )
