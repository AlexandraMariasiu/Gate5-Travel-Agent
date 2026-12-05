"""FastMCP server exposing the project's core travel tools over stdio."""

from typing import Any

from mcp.server.fastmcp import FastMCP

from src.config import PROTOTYPE_CITY, RAG_TOP_K
from src.places.place_service import (
    get_place_details as get_place_details_from_dataset,
    load_place_dataset,
    search_places as search_places_in_dataset,
)
from src.rag.retrieval import search_travel_notes as retrieve_travel_notes
from src.schemas import Day, Pace
from src.validation.day_validator import validate_day as validate_day_for_places


mcp = FastMCP("Gate5 Travel Agent")


@mcp.tool()
def search_places(
    city: str,
    interests: list[str] | None = None,
    category: str | None = None,
    indoor: bool | None = None,
    near_lat: float | None = None,
    near_lon: float | None = None,
    max_distance_km: float | None = None,
) -> list[dict[str, Any]]:
    """Search verified places by city and optional interest/category/location."""
    location_args = (near_lat, near_lon, max_distance_km)
    if any(value is not None for value in location_args) and any(
        value is None for value in location_args
    ):
        raise ValueError(
            "near_lat, near_lon, and max_distance_km must be provided together"
        )

    near = (near_lat, near_lon) if near_lat is not None else None
    places = search_places_in_dataset(
        city=city,
        interests=interests,
        category=category,
        indoor=indoor,
        near=near,
        max_distance_km=max_distance_km,
    )
    return [place.model_dump(mode="json") for place in places]


@mcp.tool()
def get_place_details(provider: str, provider_id: str) -> dict[str, Any] | None:
    """Get one verified place by its provider and provider-specific ID."""
    place = get_place_details_from_dataset(provider, provider_id)
    return place.model_dump(mode="json") if place is not None else None


@mcp.tool()
def validate_day(day: dict[str, Any], pace: str) -> list[dict[str, Any]]:
    """Validate a serialized day against the verified place dataset."""
    parsed_day = Day.model_validate(day)
    places = load_place_dataset().places
    issues = validate_day_for_places(parsed_day, places, Pace(pace))
    return [issue.model_dump(mode="json") for issue in issues]


@mcp.tool()
def search_travel_notes(
    query: str,
    city: str | None = None,
    topic: str | None = None,
    top_k: int = RAG_TOP_K,
) -> dict[str, Any]:
    """Retrieve travel notes and return them with an explicit status."""
    if city is not None and city.strip().casefold() != PROTOTYPE_CITY.casefold():
        return {"status": "insufficient_local_context", "results": []}

    results = retrieve_travel_notes(query=query, top_k=top_k)
    if topic is not None:
        requested_topic = topic.strip().casefold()
        results = [
            result
            for result in results
            if str(result.get("topic", "")).casefold() == requested_topic
        ]

    normalized_results = [
        {
            "chunk_id": result.get("chunk_id", ""),
            "text": result.get("text", ""),
            "score": float(result.get("score", 0.0)),
            "title": result.get("title", ""),
            "section": result.get("section", ""),
            "source_type": result.get("source_type", ""),
            "topic": result.get("topic", ""),
            "source_url": result.get("source_url", ""),
        }
        for result in results
    ]
    return {
        "status": "ok" if normalized_results else "insufficient_local_context",
        "results": normalized_results,
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
