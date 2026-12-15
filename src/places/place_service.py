import json
import math
import re
from pathlib import Path
from typing import Iterable

from src.places.geo import distance_from_place_km
from src.schemas import Place, PlaceDataset, Provider


ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "data" / "places.json"

_INTEREST_STOPWORDS = frozenset({
    "city", "town", "area", "district", "quarter", "neighborhood", "neighbourhood",
    "trip", "tour", "visit", "place", "places", "local", "good", "best", "nice",
    "the", "and", "for", "with", "near", "around", "about", "rome",
})
_WORD_RE = re.compile(r"[a-z0-9']+")


def interest_matches_place(interest: str, place: Place) -> bool:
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


def load_place_dataset(path: Path = DATASET_PATH) -> PlaceDataset:
    with path.open(encoding="utf-8") as file:
        return PlaceDataset.model_validate(json.load(file))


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
    dataset = load_place_dataset()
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

    if requested_city != dataset.city.casefold():
        return []

    return [
        place
        for place in dataset.places
        if (
            (
                not requested_interests
                or any(interest_matches_place(interest, place) for interest in requested_interests)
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
            for place in load_place_dataset().places
            if place.provider == requested_provider
            and place.provider_id == provider_id
        ),
        None,
    )
