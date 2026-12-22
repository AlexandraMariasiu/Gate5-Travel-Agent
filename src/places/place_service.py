from functools import lru_cache
import json
import math
import re
from pathlib import Path
from typing import Iterable

from src.places.geo import distance_from_place_km
from src.schemas import Place, PlaceDataset, Provider


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DATASET_PATH = DATA_DIR / "places.json"

SEMANTIC_CATEGORY_PROTOTYPES: dict[str, str] = {
    "museums": "museums art galleries exhibitions paintings sculptures",
    "historic": "historic sites ancient ruins monuments castles archaeological heritage history",
    "religion": "churches basilicas cathedrals chapels temples religious places of worship",
    "cultural": "cultural landmarks piazzas squares fountains neighborhoods viewpoints sightseeing",
    "natural": "parks gardens nature outdoor green spaces",
    "architecture": "architecture historic buildings palaces bridges iconic structures",
}
SEMANTIC_CATEGORY_MIN_SCORE = 0.45

_CATEGORY_EMBEDDINGS_CACHE: tuple[tuple[str, ...], list[list[float]]] | None = None
_DATASET_CACHE: dict[Path, tuple[int, int, PlaceDataset]] = {}

_INTEREST_STOPWORDS = frozenset({
    "city", "town", "area", "district", "quarter", "neighborhood", "neighbourhood",
    "trip", "tour", "visit", "place", "places", "local", "good", "best", "nice",
    "the", "and", "for", "with", "near", "around", "about",
    "rome", "paris", "london", "barcelona", "florence", "vienna",
})
_WORD_RE = re.compile(r"[a-z0-9']+")


def _semantic_category_embeddings() -> tuple[tuple[str, ...], list[list[float]]] | None:
    """Lazily compute and cache L2-normalized prototype vectors for the 6 place categories."""
    global _CATEGORY_EMBEDDINGS_CACHE
    if _CATEGORY_EMBEDDINGS_CACHE is not None:
        return _CATEGORY_EMBEDDINGS_CACHE
    try:
        from src.rag.ingestion import embed_texts

        categories = tuple(SEMANTIC_CATEGORY_PROTOTYPES.keys())
        vectors = embed_texts([SEMANTIC_CATEGORY_PROTOTYPES[c] for c in categories])
        _CATEGORY_EMBEDDINGS_CACHE = (categories, vectors)
        return _CATEGORY_EMBEDDINGS_CACHE
    except Exception:
        return None


@lru_cache(maxsize=256)
def resolve_semantic_category(interest: str) -> str | None:
    """Map a free-form interest phrase to one of the 6 dataset categories via cosine similarity."""
    cleaned = interest.strip().casefold()
    if not cleaned:
        return None
    if cleaned in SEMANTIC_CATEGORY_PROTOTYPES:
        return cleaned

    cached = _semantic_category_embeddings()
    if cached is None:
        return None
    categories, proto_vectors = cached
    try:
        from src.rag.ingestion import embed_texts

        query_vec = embed_texts([cleaned])[0]
    except Exception:
        return None

    best_category: str | None = None
    best_score = -1.0
    for category, proto_vec in zip(categories, proto_vectors):
        score = sum(a * b for a, b in zip(query_vec, proto_vec))
        if score > best_score:
            best_score = score
            best_category = category

    return best_category if best_score >= SEMANTIC_CATEGORY_MIN_SCORE else None


def _interest_matches_place_literal(interest: str, place: Place) -> bool:
    """Return True if an interest matches a place by category, tag, name, or meaningful word token."""
    cleaned = interest.strip().casefold()
    if not cleaned:
        return False
    tags = {tag.casefold() for tag in place.interest_tags}
    category = place.category.casefold()
    name = place.name.casefold()
    if cleaned == category or cleaned in tags or re.search(rf"\b{re.escape(cleaned)}\b", name) is not None:
        return True

    tokens = _WORD_RE.findall(cleaned)
    if len(tokens) < 2:
        return False

    name_words = set(_WORD_RE.findall(name))
    meaningful = [tok for tok in tokens if len(tok) >= 4 and tok not in _INTEREST_STOPWORDS]
    return any(tok in tags or tok in name_words for tok in meaningful)


def _has_literal_match_in_dataset(interest: str) -> bool:
    try:
        places = load_all_places()
    except Exception:
        return False
    return any(_interest_matches_place_literal(interest, place) for place in places)


def interest_matches_place(interest: str, place: Place, *, allow_semantic: bool = True) -> bool:
    """Return True if an interest matches a place literally or via semantic category similarity."""
    if _interest_matches_place_literal(interest, place):
        return True
    if not allow_semantic or _has_literal_match_in_dataset(interest):
        return False
    resolved = resolve_semantic_category(interest)
    return resolved is not None and place.category.casefold() == resolved


def discover_place_dataset_paths(data_dir: Path | None = None) -> list[Path]:
    """Return data/places.json (if present) followed by sorted data/places_*.json files."""
    base = data_dir or DATA_DIR
    paths: list[Path] = []
    primary = base / "places.json"
    if primary.exists():
        paths.append(primary)
    for extra in sorted(base.glob("places_*.json")):
        if extra not in paths:
            paths.append(extra)
    return paths


def load_place_dataset(path: Path | None = None) -> PlaceDataset:
    target = Path(path) if path is not None else (DATA_DIR / "places.json")
    resolved = target.resolve()
    stat = resolved.stat()
    cached = _DATASET_CACHE.get(resolved)
    if cached is not None and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
        return cached[2]
    with resolved.open(encoding="utf-8") as file:
        dataset = PlaceDataset.model_validate(json.load(file))
    _DATASET_CACHE[resolved] = (stat.st_mtime_ns, stat.st_size, dataset)
    return dataset


def load_all_place_datasets(data_dir: Path | None = None) -> list[PlaceDataset]:
    """Load and validate all verified city place datasets in data_dir."""
    return [load_place_dataset(path) for path in discover_place_dataset_paths(data_dir)]


def load_all_places(data_dir: Path | None = None) -> list[Place]:
    """Return all verified places across every supported city dataset."""
    return [place for dataset in load_all_place_datasets(data_dir) for place in dataset.places]


def get_supported_cities(data_dir: Path | None = None) -> list[str]:
    """Return the ordered list of cities with verified place datasets."""
    cities: list[str] = []
    seen: set[str] = set()
    for dataset in load_all_place_datasets(data_dir):
        key = dataset.city.strip().casefold()
        if key and key not in seen:
            seen.add(key)
            cities.append(dataset.city.strip())
    return cities


def search_places(
    city: str,
    interests: Iterable[str] | None = None,
    *,
    category: str | Iterable[str] | None = None,
    indoor: bool | None = None,
    near: Place | tuple[float, float] | None = None,
    max_distance_km: float | None = None,
) -> list[Place]:
    """Find city places matching optional interest, category, and location filters.

    ``near`` accepts a Place or a (latitude, longitude) pair. Distance filtering
    requires both ``near`` and ``max_distance_km``; omitting either disables it.
    """
    requested_interests = {
        interest.strip().casefold()
        for interest in (interests or [])
        if interest and interest.strip()
    }
    requested_city = city.strip().casefold()
    category_values = [category] if isinstance(category, str) else (category or [])
    requested_categories = {
        value.strip().casefold()
        for value in category_values
        if value and value.strip()
    }

    if max_distance_km is not None and (
        not math.isfinite(max_distance_km) or max_distance_km < 0
    ):
        raise ValueError("max_distance_km must be a finite, non-negative number")
    if (near is None) != (max_distance_km is None):
        raise ValueError("near and max_distance_km must be provided together")

    if isinstance(near, Place):
        coordinates = (near.lat, near.lon)
    else:
        coordinates = near
    if coordinates is not None:
        if (
            len(coordinates) != 2
            or not -90 <= coordinates[0] <= 90
            or not -180 <= coordinates[1] <= 180
        ):
            raise ValueError("near must contain a valid (latitude, longitude) pair")

    city_places = [
        place
        for dataset in load_all_place_datasets()
        if dataset.city.strip().casefold() == requested_city
        for place in dataset.places
    ]
    if not city_places:
        return []

    semantic_categories: set[str] = set()
    literal_interests: set[str] = set()
    for interest in requested_interests:
        if any(_interest_matches_place_literal(interest, place) for place in city_places):
            literal_interests.add(interest)
        else:
            resolved = resolve_semantic_category(interest)
            if resolved is not None:
                semantic_categories.add(resolved)

    return [
        place
        for place in city_places
        if (
            (
                not requested_interests
                or any(_interest_matches_place_literal(interest, place) for interest in literal_interests)
                or place.category.casefold() in semantic_categories
            )
            and (
                not requested_categories
                or place.category.casefold() in requested_categories
            )
            and (indoor is None or place.indoor is indoor)
            and (
                coordinates is None
                or distance_from_place_km(place, coordinates) <= max_distance_km
            )
        )
    ]


def get_place_details(provider: Provider | str, provider_id: str) -> Place | None:
    try:
        requested_provider = Provider(provider)
    except ValueError:
        return None

    return next(
        (
            place
            for place in load_all_places()
            if place.provider == requested_provider
            and place.provider_id == provider_id
        ),
        None,
    )
