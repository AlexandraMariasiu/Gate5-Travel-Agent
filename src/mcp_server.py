import argparse
from collections.abc import Sequence
import os
from typing import Any

from mcp.server.fastmcp import FastMCP

from src.config import RAG_TOP_K
from src.places.place_service import (
    get_place_details as get_place_details_from_dataset,
    load_place_dataset,
    search_places as search_places_in_dataset,
)
from src.rag.retrieval import retrieve_travel_notes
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
    """Search verified places in the curated dataset by city, interests, category, indoor flag, or distance."""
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
    """Return full verified details for a single place identified by its provider and provider_id."""
    place = get_place_details_from_dataset(provider, provider_id)
    return place.model_dump(mode="json") if place is not None else None


@mcp.tool()
def validate_day(day: dict[str, Any], pace: str) -> list[dict[str, Any]]:
    """Validate one itinerary day against verified places, opening hours, walking times, overlaps, and pace limits."""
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
    """Retrieve grounded travel-guide passages from local ChromaDB notes with source metadata and relevance status."""
    retrieval = retrieve_travel_notes(
        query=query,
        city=city,
        topic=topic,
        top_k=top_k,
    )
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
        for result in retrieval["results"]
    ]
    return {
        "status": retrieval["status"],
        "results": normalized_results,
    }


def warm_rag_resources() -> None:
    """Pre-load ChromaDB and the embedding model before accepting stdio requests."""
    from src.rag.ingestion import get_chroma_collection, get_embedding_model

    get_chroma_collection()
    get_embedding_model()


def _prewarm_requested(args: argparse.Namespace) -> bool:
    if args.prewarm:
        return True
    flag = os.getenv("GATE5_MCP_PREWARM", "").strip().casefold()
    return flag in {"1", "true", "yes"}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the Gate5 FastMCP stdio server.")
    parser.add_argument(
        "--prewarm",
        action="store_true",
        help="Pre-load ChromaDB and embedding weights before starting stdio transport.",
    )
    parsed = parser.parse_args(argv)
    if _prewarm_requested(parsed):
        warm_rag_resources()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
