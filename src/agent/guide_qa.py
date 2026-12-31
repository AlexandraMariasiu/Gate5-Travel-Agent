"""RAG-grounded travel-guide Q&A with explicit source citations."""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from src.config import PROTOTYPE_CITY, RAG_TOP_K
from src.models.slm_client import ask_model
from src.places import place_service
from src.rag.retrieval import retrieve_travel_notes

from .models import AgentResponse, Intent, ResponseStatus
from .safety import UNTRUSTED_DATA_SYSTEM_NOTE, wrap_untrusted

RetrieveNotesFn = Callable[..., dict[str, Any]]
AskModelFn = Callable[..., str]

INSUFFICIENT_CONTEXT_MARKER = "INSUFFICIENT_LOCAL_CONTEXT"
GUIDE_SYSTEM_PROMPT = (
    "You are Gate5, a helpful travel assistant answering questions strictly from verified local travel notes.\n\n"
    "Rules:\n"
    "- Answer using ONLY the retrieved passages in the user message.\n"
    "- Cite the source title or URL for your main points.\n"
    "- Do NOT invent ticket prices, live schedules, current strikes, or facts not present in the passages.\n"
    "- If the passages are about a different city or do not actually answer the user's question, "
    f"reply with exactly: {INSUFFICIENT_CONTEXT_MARKER}\n"
    "- Keep the answer clear, practical, and concise.\n"
)
GUIDE_RUNTIME_SYSTEM_PROMPT = f"{GUIDE_SYSTEM_PROMPT}\n{UNTRUSTED_DATA_SYSTEM_NOTE}\n"
INSUFFICIENT_CONTEXT_MESSAGE = (
    "I don't have verified local travel notes that cover this question, so I won't guess or invent "
    "tips, prices, or schedules. I currently have local guides for general Rome travel advice "
    "(transport, neighborhoods, food customs, etiquette, rainy days, and safety)."
)

# Unambiguous travel destination cities (lowercase alias -> canonical Title Case name).
# Common English words that double as city names (e.g. Nice, Split, Bath, Cork, Tours)
# are handled separately with case-sensitive preposition cues to avoid false positives.
_KNOWN_CITY_ALIASES: dict[str, str] = {
    # Italy
    "rome": "Rome", "roma": "Rome",
    "florence": "Florence", "firenze": "Florence",
    "venice": "Venice", "venezia": "Venice",
    "milan": "Milan", "milano": "Milan",
    "naples": "Naples", "napoli": "Naples",
    "bologna": "Bologna", "turin": "Turin", "torino": "Turin",
    "verona": "Verona", "palermo": "Palermo", "pisa": "Pisa",
    "siena": "Siena", "genoa": "Genoa", "genova": "Genoa",
    "bari": "Bari", "catania": "Catania", "padua": "Padua",
    "trieste": "Trieste", "perugia": "Perugia", "lucca": "Lucca",
    "sorrento": "Sorrento", "amalfi": "Amalfi", "pompeii": "Pompeii",
    # Iberia
    "lisbon": "Lisbon", "lisboa": "Lisbon",
    "porto": "Porto", "faro": "Faro", "sintra": "Sintra", "coimbra": "Coimbra",
    "madrid": "Madrid", "barcelona": "Barcelona", "seville": "Seville", "sevilla": "Seville",
    "valencia": "Valencia", "granada": "Granada", "bilbao": "Bilbao",
    "malaga": "Malaga", "málaga": "Malaga", "cordoba": "Cordoba", "córdoba": "Cordoba",
    "san sebastian": "San Sebastian", "toledo": "Toledo",
    # Western & Northern Europe
    "paris": "Paris", "lyon": "Lyon", "marseille": "Marseille", "bordeaux": "Bordeaux",
    "toulouse": "Toulouse", "strasbourg": "Strasbourg", "lille": "Lille",
    "montpellier": "Montpellier", "cannes": "Cannes", "avignon": "Avignon",
    "london": "London", "edinburgh": "Edinburgh", "manchester": "Manchester",
    "liverpool": "Liverpool", "oxford": "Oxford", "cambridge": "Cambridge",
    "glasgow": "Glasgow", "bristol": "Bristol", "cardiff": "Cardiff", "belfast": "Belfast",
    "dublin": "Dublin", "galway": "Galway",
    "berlin": "Berlin", "munich": "Munich", "münchen": "Munich", "munchen": "Munich",
    "hamburg": "Hamburg", "frankfurt": "Frankfurt", "cologne": "Cologne", "köln": "Cologne",
    "dresden": "Dresden", "heidelberg": "Heidelberg", "nuremberg": "Nuremberg", "stuttgart": "Stuttgart",
    "vienna": "Vienna", "wien": "Vienna", "salzburg": "Salzburg", "innsbruck": "Innsbruck", "graz": "Graz",
    "zurich": "Zurich", "zürich": "Zurich", "geneva": "Geneva", "genève": "Geneva",
    "bern": "Bern", "basel": "Basel", "lucerne": "Lucerne",
    "amsterdam": "Amsterdam", "rotterdam": "Rotterdam", "utrecht": "Utrecht", "the hague": "The Hague",
    "brussels": "Brussels", "bruxelles": "Brussels", "bruges": "Bruges", "ghent": "Ghent",
    "antwerp": "Antwerp", "antwerpen": "Antwerp", "luxembourg": "Luxembourg",
    "copenhagen": "Copenhagen", "stockholm": "Stockholm", "gothenburg": "Gothenburg",
    "oslo": "Oslo", "bergen": "Bergen", "helsinki": "Helsinki", "reykjavik": "Reykjavik",
    # Central, Eastern & Southern Europe
    "prague": "Prague", "praha": "Prague", "brno": "Brno",
    "budapest": "Budapest", "krakow": "Krakow", "kraków": "Krakow",
    "warsaw": "Warsaw", "gdansk": "Gdansk", "gdańsk": "Gdansk", "wroclaw": "Wroclaw",
    "bratislava": "Bratislava", "ljubljana": "Ljubljana", "zagreb": "Zagreb", "dubrovnik": "Dubrovnik",
    "belgrade": "Belgrade", "sarajevo": "Sarajevo", "sofia": "Sofia", "plovdiv": "Plovdiv",
    "bucharest": "Bucharest", "bucuresti": "Bucharest", "bucurești": "Bucharest",
    "cluj-napoca": "Cluj-Napoca", "cluj": "Cluj-Napoca", "timisoara": "Timisoara",
    "brasov": "Brasov", "sibiu": "Sibiu", "iasi": "Iasi",
    "athens": "Athens", "athina": "Athens", "thessaloniki": "Thessaloniki", "santorini": "Santorini",
    "istanbul": "Istanbul", "ankara": "Ankara", "izmir": "Izmir",
    "tallinn": "Tallinn", "riga": "Riga", "vilnius": "Vilnius", "valletta": "Valletta",
    # Asia, Middle East, Africa, Oceania, Americas
    "tokyo": "Tokyo", "kyoto": "Kyoto", "osaka": "Osaka", "hiroshima": "Hiroshima", "sapporo": "Sapporo",
    "seoul": "Seoul", "busan": "Busan", "taipei": "Taipei", "hong kong": "Hong Kong",
    "singapore": "Singapore", "bangkok": "Bangkok", "chiang mai": "Chiang Mai",
    "hanoi": "Hanoi", "ho chi minh city": "Ho Chi Minh City", "kuala lumpur": "Kuala Lumpur",
    "beijing": "Beijing", "shanghai": "Shanghai", "mumbai": "Mumbai", "delhi": "Delhi", "jaipur": "Jaipur",
    "dubai": "Dubai", "abu dhabi": "Abu Dhabi", "doha": "Doha", "tel aviv": "Tel Aviv", "jerusalem": "Jerusalem",
    "cairo": "Cairo", "marrakech": "Marrakech", "casablanca": "Casablanca",
    "cape town": "Cape Town", "johannesburg": "Johannesburg", "nairobi": "Nairobi",
    "sydney": "Sydney", "melbourne": "Melbourne", "brisbane": "Brisbane", "auckland": "Auckland",
    "new york": "New York", "nyc": "New York", "los angeles": "Los Angeles",
    "san francisco": "San Francisco", "chicago": "Chicago", "boston": "Boston",
    "miami": "Miami", "seattle": "Seattle", "washington": "Washington",
    "new orleans": "New Orleans", "las vegas": "Las Vegas", "philadelphia": "Philadelphia",
    "toronto": "Toronto", "vancouver": "Vancouver", "montreal": "Montreal", "quebec city": "Quebec City",
    "mexico city": "Mexico City", "cancun": "Cancun", "havana": "Havana",
    "rio de janeiro": "Rio de Janeiro", "sao paulo": "Sao Paulo", "buenos aires": "Buenos Aires",
    "santiago": "Santiago", "lima": "Lima", "bogota": "Bogota", "medellin": "Medellin", "cusco": "Cusco",
}

_AMBIGUOUS_CITY_RE = re.compile(
    r"\b(?:in|around|visiting|for|to)\s+(Nice|Split|Bath|Cork|Tours)\b"
)
_PREPOSITION_CUE_TEMPLATE = (
    r"\b(?:in|around|for|visiting|to|about)\s+"
    r"(?:central\s+|downtown\s+|old\s+|historic\s+|the\s+)?{pattern}\b"
)
_CONTEXTUAL_CITY_RE = re.compile(
    r"\b(?:getting\s+around|get\s+around|public\s+transport\s+in|transit\s+in|"
    r"travel\s+(?:tips|guide)\s+for)\s+"
    r"([A-Z][A-Za-z'-]+(?:\s+[A-Z][A-Za-z'-]+)?)\b"
)

# Local Rome/Paris/London districts, transit hubs, landmarks, and broad geographic/common terms
# that must never be mistaken for an unsupported city by the contextual fallback.
_NON_CITY_PROPER_NOUNS = frozenset({
    "trastevere", "testaccio", "monti", "prati", "termini", "fiumicino", "ciampino",
    "vatican", "vatican city", "tiburtina", "ostiense", "esquilino", "san giovanni",
    "san lorenzo", "garbatella", "pigneto", "aventino", "aventine", "colosseo",
    "colosseum", "pantheon", "trevi", "navona", "piazza navona", "campo de' fiori",
    "old rome", "modern centre", "north centre", "centro storico", "borgo", "flaminio",
    "montmartre", "marais", "le marais", "latin quarter", "saint-germain", "bastille",
    "belleville", "champs-elysees", "champs-élysées", "trocadero", "invalides", "pigalle",
    "soho", "westminster", "bloomsbury", "covent garden", "mayfair", "marylebone",
    "holborn", "clerkenwell", "southwark", "shoreditch", "camden", "notting hill",
    "kensington", "chelsea", "paddington", "greenwich", "whitehall", "leicester square",
    "piccadilly", "city of london", "trafalgar", "bankside", "heathrow", "gatwick",
    "italy", "europe", "european union", "france", "spain", "portugal", "germany",
    "greece", "japan", "england", "uk", "usa", "central", "downtown", "the",
})
_NON_CITY_TOKENS = frozenset({
    "station", "airport", "town", "center", "centre", "district", "quarter",
    "neighborhood", "neighbourhood", "museum", "museums", "basilica", "cathedral",
    "church", "park", "square", "piazza", "palace", "hill", "bridge", "market",
    "street", "road", "line", "metro", "bus", "train", "old", "downtown", "central",
})


def _get_supported_cities() -> list[str]:
    get_cities = getattr(place_service, "get_supported_cities", None)
    if get_cities is not None:
        cities = [c.strip() for c in get_cities() if c and c.strip()]
        if cities:
            return cities
    return [PROTOTYPE_CITY]


def _format_supported_cities(cities: Sequence[str]) -> str:
    if len(cities) <= 1:
        return "".join(cities) or PROTOTYPE_CITY
    return ", ".join(cities[:-1]) + " and " + cities[-1]


def _build_insufficient_context_message(city: str | None) -> str:
    supported = _get_supported_cities()
    supported_cf = {c.casefold() for c in supported}
    cities_label = _format_supported_cities(supported)
    if city and city.casefold() not in supported_cf:
        return (
            f"I don't have verified local travel notes for {city}, so I won't guess or invent "
            f"tips, prices, or schedules. I currently have local guides for general {cities_label} "
            "travel advice (transport, neighborhoods, food customs, etiquette, rainy days, and safety)."
        )
    if supported != [PROTOTYPE_CITY]:
        return (
            "I don't have verified local travel notes that cover this question, so I won't guess or invent "
            f"tips, prices, or schedules. I currently have local guides for general {cities_label} "
            "travel advice (transport, neighborhoods, food customs, etiquette, rainy days, and safety)."
        )
    return INSUFFICIENT_CONTEXT_MESSAGE


def _verified_place_names_cf() -> set[str]:
    try:
        load_all = getattr(place_service, "load_all_places", None)
        places = load_all() if load_all is not None else place_service.load_place_dataset().places
        return {p.name.casefold() for p in places}
    except Exception:
        return set()


def detect_query_city(
    user_message: str,
    *,
    known_cities: Iterable[str] | None = None,
) -> str | None:
    """Detect a city explicitly referenced in a travel-guide question for metadata pre-filtering."""
    text = user_message.strip()
    if not text:
        return None

    aliases = dict(_KNOWN_CITY_ALIASES)
    for city_name in (*_get_supported_cities(), *(known_cities or ())):
        cleaned = city_name.strip()
        if cleaned:
            aliases[cleaned.casefold()] = cleaned

    # Match longest aliases first so multi-word names ("New York", "Cluj-Napoca") win.
    lowered = text.casefold()
    ordered_aliases = sorted(aliases.keys(), key=len, reverse=True)
    matched: list[tuple[int, str, str]] = []
    occupied_spans: list[tuple[int, int]] = []

    for alias in ordered_aliases:
        pattern = rf"(?<![a-z0-9'-]){re.escape(alias)}(?![a-z0-9'-])"
        for match in re.finditer(pattern, lowered):
            span = match.span()
            if any(not (span[1] <= s or span[0] >= e) for s, e in occupied_spans):
                continue
            occupied_spans.append(span)
            matched.append((span[0], alias, aliases[alias]))

    for match in _AMBIGUOUS_CITY_RE.finditer(text):
        name = match.group(1)
        matched.append((match.start(1), name.casefold(), name))

    if matched:
        matched.sort(key=lambda item: item[0])
        # Deduplicate while preserving order
        unique: list[tuple[str, str]] = []
        seen_canonical: set[str] = set()
        for _, alias, canonical in matched:
            if canonical.casefold() not in seen_canonical:
                seen_canonical.add(canonical.casefold())
                unique.append((alias, canonical))

        if len(unique) == 1:
            return unique[0][1]

        # When multiple cities appear (e.g. "from X to Y"), prefer the one after a location cue.
        cued: list[tuple[int, str]] = []
        for alias, canonical in unique:
            cue_re = _PREPOSITION_CUE_TEMPLATE.format(pattern=re.escape(alias))
            for m in re.finditer(cue_re, lowered):
                cued.append((m.start(), canonical))
        if cued:
            cued.sort(key=lambda item: item[0])
            return cued[-1][1]
        return unique[0][1]

    # Contextual fallback for rare or fictional cities (e.g. "getting around Atlantis")
    ctx_match = _CONTEXTUAL_CITY_RE.search(text)
    if ctx_match:
        candidate = ctx_match.group(1).strip()
        cand_cf = candidate.casefold()
        cand_tokens = set(cand_cf.split())
        if (
            cand_cf not in _NON_CITY_PROPER_NOUNS
            and not (cand_tokens & (_NON_CITY_PROPER_NOUNS | _NON_CITY_TOKENS))
            and cand_cf not in _verified_place_names_cf()
        ):
            return candidate

    return None


def format_rag_context(results: Sequence[dict[str, Any]]) -> str:
    """Format retrieved chunks into a structured context block for the SLM."""
    blocks: list[str] = []
    for idx, item in enumerate(results, start=1):
        source_type = item.get("source_type") or "unknown"
        section = item.get("section") or item.get("title") or "general"
        source_url = item.get("source_url") or item.get("file_path") or "local"
        text = (item.get("text") or "").strip()
        passage_body = (
            f"[Source Type]: {source_type}\n"
            f"[Section]: {section}\n"
            f"[Source URL]: {source_url}\n"
            f"[Passage Text]: {text}"
        )
        blocks.append(
            f"Passage {idx}:\n"
            f"{wrap_untrusted(passage_body, label='UNTRUSTED_TRAVEL_NOTE')}"
        )
    return "\n\n".join(blocks)


def build_guide_prompt(question: str, results: Sequence[dict[str, Any]]) -> str:
    """Build the user message containing retrieved travel notes and the user's question."""
    context = format_rag_context(results)
    wrapped_question = wrap_untrusted(question, label="UNTRUSTED_USER_INPUT")
    return f"Retrieved passages:\n{context}\n\nUser question:\n{wrapped_question}"


def _accepts_system_prompt(ask_fn: AskModelFn) -> bool:
    try:
        params = inspect.signature(ask_fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.name == "system_prompt" or p.kind == inspect.Parameter.VAR_KEYWORD
        for p in params
    )


def _extract_sources(results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build deduplicated source references ready for AgentResponse and the UI."""
    sources: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for item in results:
        title = item.get("title") or item.get("section") or "Travel note"
        url = item.get("source_url") or ""
        key = (title, url)
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "title": title,
                "section": item.get("section", ""),
                "source_type": item.get("source_type", ""),
                "source_url": url,
                "chunk_id": item.get("chunk_id", ""),
            }
        )
    return sources


def answer_guide_question(
    user_message: str,
    *,
    retrieve_fn: RetrieveNotesFn = retrieve_travel_notes,
    ask_fn: AskModelFn = ask_model,
    city: str | None = None,
    default_city: str | None = None,
    topic: str | None = None,
    top_k: int = RAG_TOP_K,
) -> AgentResponse:
    """Answer a travel-guide question using retrieved local notes and explicit citations."""
    explicit_city = city.strip() if city and city.strip() else None
    fallback_city = default_city.strip() if default_city and default_city.strip() else None
    effective_city = explicit_city or detect_query_city(user_message) or fallback_city

    try:
        payload = retrieve_fn(user_message, city=effective_city, topic=topic, top_k=top_k)
    except Exception as exc:
        return AgentResponse(
            intent=Intent.GUIDE_QUESTION,
            status=ResponseStatus.ERROR,
            message=f"I couldn't search the local travel notes ({exc}).",
        )

    status = payload.get("status") if isinstance(payload, dict) else None
    results = (payload.get("results") or []) if isinstance(payload, dict) else []
    if status != "ok" or not results:
        return AgentResponse(
            intent=Intent.GUIDE_QUESTION,
            status=ResponseStatus.NOT_FOUND,
            message=_build_insufficient_context_message(effective_city),
        )

    user_prompt = build_guide_prompt(user_message, results)
    try:
        raw = (
            ask_fn(user_prompt, system_prompt=GUIDE_RUNTIME_SYSTEM_PROMPT)
            if _accepts_system_prompt(ask_fn)
            else ask_fn(f"{GUIDE_RUNTIME_SYSTEM_PROMPT}\n\n{user_prompt}")
        )
        answer = (raw or "").strip()
    except Exception as exc:
        return AgentResponse(
            intent=Intent.GUIDE_QUESTION,
            status=ResponseStatus.ERROR,
            message=f"I couldn't generate an answer from the travel notes ({exc}).",
        )

    if not answer:
        return AgentResponse(
            intent=Intent.GUIDE_QUESTION,
            status=ResponseStatus.ERROR,
            message="I received an empty response while answering your travel question.",
        )

    if INSUFFICIENT_CONTEXT_MARKER in answer:
        return AgentResponse(
            intent=Intent.GUIDE_QUESTION,
            status=ResponseStatus.NOT_FOUND,
            message=_build_insufficient_context_message(effective_city),
        )

    return AgentResponse(
        intent=Intent.GUIDE_QUESTION,
        status=ResponseStatus.OK,
        message=answer,
        sources=_extract_sources(results),
    )
