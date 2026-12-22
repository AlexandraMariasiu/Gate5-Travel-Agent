import argparse
from collections import Counter
from collections.abc import Sequence
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import requests

# make "src" importable when the script is run from the repo root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.schemas import HoursStatus, Place, PlaceDataset, Provider  # noqa: E402

# ----------------------------- settings ------------------------------

SOURCE = "openstreetmap"   # "openstreetmap" or "opentripmap"

CITY = "Rome"              # must be the same as PROTOTYPE_CITY in config.py
COUNTRY = "IT"             # two-letter country code of the city
RADIUS_METERS = 5000       # search radius around the city center
MAX_PLACES = 40
MAX_PER_CATEGORY = 10      # for diversity
OUTPUT_FILE = ROOT / "data" / "places.json"
OVERRIDES_FILE = ROOT / "data" / "place_overrides.json"


DATASET_VERSION = date.today().isoformat()

ALLOWED_OVERRIDE_FIELDS = [
    "opening_hours", "hours_status", "est_visit_minutes",
    "indoor", "interest_tags", "category",
]

VISIT_MINUTES = {
    "museums": 90,
    "historic": 45,
    "architecture": 30,
    "religion": 30,
    "natural": 60,
    "cultural": 60,
}
DEFAULT_VISIT_MINUTES = 45

# category -> interest tags
INTEREST_TAGS = {
    "museums": ["museums"],
    "historic": ["history"],
    "architecture": ["architecture"],
    "religion": ["religion"],
    "natural": ["nature"],
    "cultural": ["culture"],
}

INDOOR = {
    "museums": True,
    "religion": True,
    "natural": False,
}

# --- OpenStreetMap settings
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_LOOKUP_URL = "https://nominatim.openstreetmap.org/lookup"
OSM_ELEMENT_API_URL = "https://api.openstreetmap.org/api/0.6"
OVERPASS_URLS = [                      # public servers, tried in this order
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.openstreetmap.fr/api/interpreter",
]
OVERPASS_ROUNDS = 3                    # how many times to go through the list
OVERPASS_TIMEOUT = (15, 90)            # (connect, read) seconds: fail fast, try the next server

CACHE_DIR = ROOT / "data" / "cache"
USE_CACHE = True
USER_AGENT = "Gate5-student-project/0.1 (university project)"  # Nominatim asks for this

# --- OpenTripMap settings
OTM_URL = "https://api.opentripmap.com/0.1/en"
OTM_MIN_RATE = "2"
OTM_KIND_TO_CATEGORY = {
    "museums": "museums", "historic": "historic", "architecture": "architecture",
    "religion": "religion", "natural": "natural", "cultural": "cultural",
}

PAUSE_SECONDS = 1.0        # be polite to the free services


# helpers

def place_key(provider, provider_id):
    """Key used in the overrides file, e.g. 'opentripmap:W123'."""
    return f"{provider}:{provider_id}"


def city_slug(city: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", city.strip().casefold()).strip("_")


def load_overrides(overrides_file: Path = OVERRIDES_FILE):
    """Read an overrides JSON file (empty settings if it does not exist)."""
    if not overrides_file.exists():
        return {"overrides": {}, "exclude": [], "include": []}
    with open(overrides_file, encoding="utf-8") as f:
        data = json.load(f)
    return {
        "overrides": data.get("overrides", {}),
        "exclude": data.get("exclude", []),
        "include": data.get("include", []),
    }


def make_place(provider, provider_id, name, category, lat, lon,
               source_url, opening_hours=None, *, city=None, indoor=None):
    """Build a validated Place. Hours are 'known' only if we have the text."""
    if opening_hours:
        hours_status = HoursStatus.KNOWN
    else:
        hours_status = HoursStatus.UNKNOWN
        opening_hours = None
    resolved_indoor = indoor if indoor is not None else INDOOR.get(category)
    return Place(
        provider=provider,
        provider_id=provider_id,
        name=name,
        city=city or CITY,
        category=category,
        interest_tags=INTEREST_TAGS.get(category, []),
        indoor=resolved_indoor,
        lat=lat,
        lon=lon,
        source_url=source_url,
        opening_hours=opening_hours,
        hours_status=hours_status,
        est_visit_minutes=VISIT_MINUTES.get(category, DEFAULT_VISIT_MINUTES),
        retrieved_at=date.today(),
    )


def apply_overrides(places, overrides):
    """Apply the manual changes and validate the result with the schema."""
    by_key = {place_key(p.provider.value, p.provider_id): p for p in places}

    for key in overrides:
        if key not in by_key:
            print("WARNING: override for", key, "ignored - place not in the dataset")

    result = []
    for key, place in by_key.items():
        changes = overrides.get(key, {})
        allowed = {k: v for k, v in changes.items() if k in ALLOWED_OVERRIDE_FIELDS}
        # rebuilding the Place runs the schema checks again
        result.append(Place(**{**place.model_dump(), **allowed}))
    return result


def print_summary(places):
    print("Places:", len(places))
    print("By category:", dict(Counter(p.category for p in places)))
    unknown = sum(1 for p in places if p.hours_status == HoursStatus.UNKNOWN)
    print("Opening hours unknown:", unknown, "of", len(places))


def choose_places(candidates, forced, exclude, provider):
    """
    candidates: list of (score, Place), forced: list of Place.
    Keeps the best places, with a limit per category and no duplicate names.
    """
    chosen = list(forced)
    names = {p.name.lower() for p in chosen}
    per_category = Counter(p.category for p in chosen)

    candidates.sort(key=lambda pair: pair[0], reverse=True)
    for score, place in candidates:
        if len(chosen) >= MAX_PLACES:
            break
        if place_key(provider, place.provider_id) in exclude:
            continue
        if place.name.lower() in names:
            continue
        if per_category[place.category] >= MAX_PER_CATEGORY:
            continue
        chosen.append(place)
        names.add(place.name.lower())
        per_category[place.category] += 1
    return chosen


# ------------------------- OpenStreetMap source ----------------------

def geocode_city(city, country):
    """Return (lat, lon) of the city using Nominatim."""
    params = {"q": city, "countrycodes": country.lower(), "format": "json", "limit": 1}
    headers = {"User-Agent": USER_AGENT}
    response = requests.get(NOMINATIM_URL, params=params, headers=headers, timeout=30)
    response.raise_for_status()
    time.sleep(PAUSE_SECONDS)
    results = response.json()
    if not results:
        raise SystemExit("Nominatim could not find the city: " + city)
    return float(results[0]["lat"]), float(results[0]["lon"])


def overpass_query(query):
    cache_file = CACHE_DIR / ("overpass_" + hashlib.sha1(query.encode("utf-8")).hexdigest()[:12] + ".json")
    if USE_CACHE and cache_file.exists():
        print("Using cached answer:", cache_file.name)
        with open(cache_file, encoding="utf-8") as f:
            return json.load(f)

    headers = {"User-Agent": USER_AGENT}
    last_error = None
    for attempt in range(OVERPASS_ROUNDS):
        for url in OVERPASS_URLS:
            try:
                response = requests.post(url, data={"data": query},
                                         headers=headers, timeout=OVERPASS_TIMEOUT)
                response.raise_for_status()
                elements = response.json()["elements"]
                time.sleep(PAUSE_SECONDS)
                if USE_CACHE:
                    CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    with open(cache_file, "w", encoding="utf-8") as f:
                        json.dump(elements, f, ensure_ascii=False)
                return elements
            except (requests.RequestException, ValueError, KeyError) as error:
                last_error = error
                print("Overpass failed on", url, "->", error)
        wait = 15 * (attempt + 1)
        print("All servers failed, waiting", wait, "seconds and retrying...")
        time.sleep(wait)
    raise SystemExit("Overpass is not available right now: " + str(last_error))


def build_overpass_query(lat, lon):
    """Named tourist places near the city center (nodes, ways and relations)."""
    around = f"(around:{RADIUS_METERS},{lat},{lon})"
    return f"""[out:json][timeout:90];
(
  nwr["tourism"~"^(attraction|museum|gallery|viewpoint)$"]["name"]{around};
  nwr["historic"~"^(monument|castle|ruins|archaeological_site|memorial|fort|city_gate|building)$"]["name"]{around};
  nwr["amenity"="place_of_worship"]["wikidata"]["name"]{around};
  nwr["leisure"="park"]["wikidata"]["name"]{around};
);
out center tags 500;"""


def element_coords(element):
    """Ways and relations have a 'center', nodes have lat/lon directly."""
    if "center" in element:
        return element["center"]["lat"], element["center"]["lon"]
    if "lat" in element:
        return element["lat"], element["lon"]
    return None


def osm_category(tags):
    if tags.get("tourism") in ("museum", "gallery"):
        return "museums"
    if tags.get("amenity") == "place_of_worship":
        return "religion"
    if tags.get("leisure") == "park":
        return "natural"
    if "historic" in tags:
        return "historic"
    return "cultural"


def osm_score(tags):
    """OSM has no ratings. Places with Wikipedia/Wikidata links are notable."""
    score = 0
    if "wikipedia" in tags:
        score += 2
    if "wikidata" in tags:
        score += 1
    if "tourism" in tags:
        score += 1
    return score


def osm_indoor(tags, category):
    raw = str(tags.get("indoor", "")).strip().casefold()
    if raw in {"yes", "true"}:
        return True
    if raw in {"no", "false"}:
        return False
    return INDOOR.get(category)


def osm_to_place(element, *, city=None):
    """Convert an OSM element to a Place (or None if it is not usable)."""
    tags = element.get("tags", {})
    coords = element_coords(element)
    name = tags.get("name:en") or tags.get("name")
    if not name or coords is None:
        return None
    osm_type = element["type"]
    osm_id = element["id"]
    category = osm_category(tags)
    return make_place(
        provider=Provider.OPENSTREETMAP,
        provider_id=f"{osm_type}/{osm_id}",
        name=name,
        category=category,
        lat=coords[0],
        lon=coords[1],
        source_url=f"https://www.openstreetmap.org/{osm_type}/{osm_id}",
        opening_hours=tags.get("opening_hours"),
        city=city or CITY,
        indoor=osm_indoor(tags, category),
    )


def _fetch_forced_via_osm_api(keys):
    """Fetch exact OSM elements via official OSM API v0.6 + Nominatim lookup (avoids Overpass 502s)."""
    headers = {"User-Agent": USER_AGENT}
    pairs = [k.split(":", 1)[1].split("/") for k in keys]
    nom_ids = ",".join(f"{osm_type[0].upper()}{osm_id}" for osm_type, osm_id in pairs)
    nom_resp = requests.get(
        NOMINATIM_LOOKUP_URL,
        params={"osm_ids": nom_ids, "format": "json"},
        headers=headers,
        timeout=30,
    )
    nom_resp.raise_for_status()
    coords_by_id = {
        f"{item['osm_type']}/{item['osm_id']}": (float(item["lat"]), float(item["lon"]))
        for item in nom_resp.json()
        if "osm_type" in item and "osm_id" in item and "lat" in item and "lon" in item
    }

    elements = []
    for osm_type, osm_id in pairs:
        elem_resp = requests.get(
            f"{OSM_ELEMENT_API_URL}/{osm_type}/{osm_id}.json",
            headers=headers,
            timeout=20,
        )
        elem_resp.raise_for_status()
        elem = elem_resp.json()["elements"][0]
        coords = coords_by_id.get(f"{osm_type}/{osm_id}")
        if coords is not None:
            if osm_type == "node":
                elem.setdefault("lat", coords[0])
                elem.setdefault("lon", coords[1])
            else:
                elem["center"] = {"lat": coords[0], "lon": coords[1]}
        elements.append(elem)
        time.sleep(0.2)
    return elements


def load_forced_places(include_keys, *, city=None):
    """Load all included places (using cache, OSM API v0.6, or Overpass fallback)."""
    keys = [k for k in dict.fromkeys(include_keys) if k.startswith("openstreetmap:")]
    if not keys:
        return []

    parts = ""
    for key in keys:
        osm_type, osm_id = key.split(":", 1)[1].split("/")
        parts += f"{osm_type}({osm_id});"
    query = f"[out:json][timeout:60];({parts});out center tags;"
    cache_file = CACHE_DIR / ("overpass_" + hashlib.sha1(query.encode("utf-8")).hexdigest()[:12] + ".json")

    if USE_CACHE and cache_file.exists():
        print("Using cached answer:", cache_file.name)
        with open(cache_file, encoding="utf-8") as f:
            elements = json.load(f)
    else:
        try:
            elements = _fetch_forced_via_osm_api(keys)
            if USE_CACHE:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                with open(cache_file, "w", encoding="utf-8") as f:
                    json.dump(elements, f, ensure_ascii=False)
        except (requests.RequestException, ValueError, KeyError, IndexError):
            elements = overpass_query(query)

    by_key = {f"openstreetmap:{e['type']}/{e['id']}": e for e in elements}
    forced = []
    for key in keys:
        place = osm_to_place(by_key[key], city=city) if key in by_key else None
        if place:
            forced.append(place)
        else:
            print("WARNING: could not load forced place", key)
    return forced


def collect_osm(settings, *, city=None, country=None):
    """Collect places from OpenStreetMap."""
    target_city = city or CITY
    target_country = country or COUNTRY
    lat, lon = geocode_city(target_city, target_country)
    print("City center:", lat, lon)

    forced = load_forced_places(settings["include"], city=target_city)

    elements = overpass_query(build_overpass_query(lat, lon))
    print("OSM elements found:", len(elements))

    candidates = []
    for element in elements:
        tags = element.get("tags", {})
        if "wikidata" not in tags and "wikipedia" not in tags:
            continue                      # keep only notable places
        place = osm_to_place(element, city=target_city)
        if place:
            candidates.append((osm_score(tags), place))

    return choose_places(candidates, forced, settings["exclude"], "openstreetmap")


# ------------------------- OpenTripMap source ------------------------

def otm_get(path, params):
    """Send one GET request to OpenTripMap and return the JSON answer."""
    api_key = os.environ.get("OPENTRIPMAP_API_KEY")
    if not api_key:
        raise SystemExit("Set the OPENTRIPMAP_API_KEY environment variable first.")
    params = dict(params)
    params["apikey"] = api_key
    response = requests.get(OTM_URL + path, params=params, timeout=30)
    response.raise_for_status()
    time.sleep(PAUSE_SECONDS)
    return response.json()


def otm_category(kinds_text):
    """Choose one simple category from the comma-separated kinds."""
    for kind in kinds_text.split(","):
        if kind in OTM_KIND_TO_CATEGORY:
            return OTM_KIND_TO_CATEGORY[kind]
    return "other"


def otm_to_place(detail):
    """Convert an OpenTripMap record to a Place (or None if not usable)."""
    if not (detail.get("xid") and detail.get("name") and "point" in detail):
        return None
    xid = detail["xid"]
    return make_place(
        provider=Provider.OPENTRIPMAP,
        provider_id=xid,
        name=detail["name"],
        category=otm_category(detail.get("kinds", "")),
        lat=detail["point"]["lat"],
        lon=detail["point"]["lon"],
        source_url=detail.get("otm") or "https://opentripmap.com/en/card/" + xid,
    )


def collect_otm(settings):
    """Collect places from OpenTripMap."""
    geo = otm_get("/places/geoname", {"name": CITY, "country": COUNTRY})
    print("City center:", geo["lat"], geo["lon"])

    forced = []
    for key in settings["include"]:
        if key.startswith("opentripmap:"):
            place = otm_to_place(otm_get("/places/xid/" + key.split(":", 1)[1], {}))
            if place:
                forced.append(place)

    params = {"radius": RADIUS_METERS, "lat": geo["lat"], "lon": geo["lon"],
              "kinds": "interesting_places", "rate": OTM_MIN_RATE,
              "format": "json", "limit": 200}
    short_records = [r for r in otm_get("/places/radius", params) if r.get("name")]
    short_records.sort(key=lambda r: r.get("rate", 0), reverse=True)
    print("Candidates found:", len(short_records))

    # fetch details only for the best ones (one request per place)
    candidates = []
    for record in short_records[: MAX_PLACES * 2]:
        place = otm_to_place(otm_get("/places/xid/" + record["xid"], {}))
        if place:
            candidates.append((record.get("rate", 0), place))
    return choose_places(candidates, forced, settings["exclude"], "opentripmap")


# ----------------------------- main ----------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect verified places for a city into data/places*.json.")
    parser.add_argument("--city", default=CITY, help=f"City name to collect (default: {CITY}).")
    parser.add_argument("--country", default=COUNTRY, help=f"Two-letter ISO country code (default: {COUNTRY}).")
    parser.add_argument("--source", choices=("openstreetmap", "opentripmap"), default=SOURCE)
    parser.add_argument("--radius", type=int, default=RADIUS_METERS, help="Search radius in meters.")
    parser.add_argument("--max-places", type=int, default=MAX_PLACES, help="Maximum places to keep.")
    parser.add_argument("--max-per-category", type=int, default=MAX_PER_CATEGORY, help="Maximum places per category.")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path (default: data/places.json for Rome or data/places_<city>.json).")
    parser.add_argument("--overrides", type=Path, default=None, help="Optional overrides JSON path.")
    parser.add_argument("--no-cache", action="store_true", help="Ignore cached Overpass responses.")
    args = parser.parse_args(argv)

    slug = city_slug(args.city)
    if args.output is None:
        args.output = OUTPUT_FILE if slug == "rome" else ROOT / "data" / f"places_{slug}.json"
    if args.overrides is None:
        args.overrides = OVERRIDES_FILE if slug == "rome" else ROOT / "data" / f"place_overrides_{slug}.json"
    return args


def main(argv: Sequence[str] | None = None):
    global CITY, COUNTRY, RADIUS_METERS, MAX_PLACES, MAX_PER_CATEGORY, USE_CACHE
    args = parse_args(argv)
    CITY = args.city
    COUNTRY = args.country
    RADIUS_METERS = args.radius
    MAX_PLACES = args.max_places
    MAX_PER_CATEGORY = args.max_per_category
    USE_CACHE = not args.no_cache

    settings = load_overrides(args.overrides)

    if args.source == "openstreetmap":
        places = collect_osm(settings, city=args.city, country=args.country)
    elif args.source == "opentripmap":
        places = collect_otm(settings)
    else:
        raise SystemExit("SOURCE must be 'openstreetmap' or 'opentripmap'")

    places = apply_overrides(places, settings["overrides"])

    dataset = PlaceDataset(city=args.city, version=DATASET_VERSION, places=places)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(dataset.model_dump(mode="json"), f, indent=2, ensure_ascii=False)

    print_summary(places)
    print("Saved to", args.output)


if __name__ == "__main__":
    main()