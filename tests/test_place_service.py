import pytest

from src.places.place_service import get_place_details, search_places
from src.schemas import Provider


def test_search_places_filters_by_interest_tag():
    places = search_places("Rome", ["history"])

    assert places
    assert all(
        place.category == "historic"
        or "history" in place.interest_tags
        for place in places
    )
    assert any(place.name == "Colosseum" for place in places)


def test_search_places_matches_categories_case_insensitively():
    places = search_places("rome", ["MUSEUMS"])

    assert places
    assert all(place.category == "museums" for place in places)


def test_search_places_matches_names_case_insensitively():
    vatican_places = search_places("Rome", ["vatican"])
    vatican_city_places = search_places("Rome", ["Vatican City"])
    pantheon = search_places("Rome", ["PANTHEON"])

    assert {place.name for place in vatican_places} == {
        "Vatican Museums",
        "Saint Peter's Basilica",
    }
    assert {place.name for place in vatican_city_places} == {
        "Vatican Museums",
        "Saint Peter's Basilica",
    }
    assert [place.name for place in pantheon] == ["Pantheon"]


def test_search_places_without_interests_returns_city_dataset():
    places = search_places("Rome", [])

    assert len(places) == 35
    assert all(place.city == "Rome" for place in places)


def test_search_places_returns_empty_for_unknown_city_or_interest():
    assert search_places("Paris", ["history"]) == []
    assert search_places("Rome", ["space travel"]) == []


def test_search_places_filters_by_category_and_indoor_status():
    places = search_places("Rome", category="historic", indoor=False)

    assert places
    assert all(place.category == "historic" and place.indoor is False for place in places)


def test_blank_category_does_not_add_a_filter():
    assert search_places("Rome", category=" ") == search_places("Rome")


def test_search_places_filters_by_distance_from_coordinates():
    places = search_places(
        "Rome",
        category="historic",
        indoor=False,
        near=(41.8893064, 12.4871093),
        max_distance_km=0.1,
    )

    assert [place.name for place in places] == ["Palatine Hill"]


def test_search_places_accepts_place_as_distance_origin():
    origin = get_place_details("openstreetmap", "node/365475871")
    assert origin is not None

    places = search_places(
        "Rome",
        near=origin,
        max_distance_km=0,
    )

    assert places == [origin]


def test_search_places_requires_distance_origin_and_nonnegative_radius():
    with pytest.raises(ValueError):
        search_places("Rome", max_distance_km=1)
    with pytest.raises(ValueError):
        search_places("Rome", near=(41.9, 12.5))
    with pytest.raises(ValueError):
        search_places("Rome", near=(41.9, 12.5), max_distance_km=-1)
    with pytest.raises(ValueError):
        search_places("Rome", near=(91, 12.5), max_distance_km=1)


def test_get_place_details_returns_matching_provider_record():
    place = get_place_details(Provider.OPENSTREETMAP, "relation/1834818")

    assert place is not None
    assert place.name == "Colosseum"
    assert place.provider == Provider.OPENSTREETMAP


def test_get_place_details_returns_none_for_unknown_provider_or_id():
    assert get_place_details("unknown-provider", "relation/1834818") is None
    assert get_place_details("openstreetmap", "does-not-exist") is None
