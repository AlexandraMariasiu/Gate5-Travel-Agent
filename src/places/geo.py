import math
from datetime import date

from src.schemas import Place


EARTH_RADIUS_KM = 6371.0
WALKING_SPEED_KMH = 4.0
STREET_FACTOR = 1.3
WALK_BUFFER_MINUTES = 5


def haversine_distance_km(
    latitude_a: float,
    longitude_a: float,
    latitude_b: float,
    longitude_b: float,
) -> float:
    """Return the great-circle distance between two latitude/longitude points."""
    lat_a = math.radians(latitude_a)
    lat_b = math.radians(latitude_b)
    delta_lat = lat_b - lat_a
    delta_lon = math.radians(longitude_b - longitude_a)
    haversine = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat_a) * math.cos(lat_b) * math.sin(delta_lon / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(haversine))


def walking_time_minutes(place_a: Place, place_b: Place) -> int:
    """Estimate a conservative walk using the project's shared travel assumptions."""
    street_distance_km = (
        haversine_distance_km(place_a.lat, place_a.lon, place_b.lat, place_b.lon)
        * STREET_FACTOR
    )
    return math.ceil(street_distance_km / WALKING_SPEED_KMH * 60) + WALK_BUFFER_MINUTES


def distance_from_place_km(
    place: Place, coordinates: tuple[float, float]
) -> float:
    """Return the distance from a place to a (latitude, longitude) pair."""
    latitude, longitude = coordinates
    return haversine_distance_km(place.lat, place.lon, latitude, longitude)
