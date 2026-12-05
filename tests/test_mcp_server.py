import asyncio
import json
import os
from pathlib import Path
import sys

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from src import mcp_server


ROOT = Path(__file__).resolve().parents[1]


def _read_json_result(result):
    assert not result.isError
    structured = result.structuredContent
    if structured is not None:
        if set(structured) == {"result"}:
            return structured["result"]
        return structured
    assert result.content
    parsed = json.loads(result.content[0].text)
    return json.loads(parsed) if isinstance(parsed, str) else parsed


async def _exercise_server_over_stdio():
    environment = os.environ.copy()
    existing_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        str(ROOT)
        if not existing_pythonpath
        else str(ROOT) + os.pathsep + existing_pythonpath
    )
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp_server"],
        env=environment,
        cwd=ROOT,
    )

    async with stdio_client(server) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            listed_tools = await session.list_tools()
            tools = {tool.name: tool for tool in listed_tools.tools}

            assert set(tools) == {
                "search_places",
                "get_place_details",
                "validate_day",
                "search_travel_notes",
            }
            assert all(
                tools[name].inputSchema["type"] == "object"
                for name in tools
            )
            assert {"city", "interests", "category", "indoor"} <= set(
                tools["search_places"].inputSchema["properties"]
            )
            assert set(tools["search_places"].inputSchema["required"]) == {
                "city"
            }
            assert {"near_lat", "near_lon", "max_distance_km"} <= set(
                tools["search_places"].inputSchema["properties"]
            )
            assert set(tools["get_place_details"].inputSchema["required"]) == {
                "provider",
                "provider_id",
            }
            assert {"day", "pace"} <= set(
                tools["validate_day"].inputSchema["properties"]
            )
            assert set(tools["validate_day"].inputSchema["required"]) == {
                "day",
                "pace",
            }
            assert {"query", "city", "topic", "top_k"} <= set(
                tools["search_travel_notes"].inputSchema["properties"]
            )
            assert set(tools["search_travel_notes"].inputSchema["required"]) == {
                "query"
            }

            found_places = _read_json_result(
                await session.call_tool(
                    "search_places",
                    {"city": "Rome", "interests": ["history"]},
                )
            )
            assert found_places
            assert all(place["city"] == "Rome" for place in found_places)

            nearby_places = _read_json_result(
                await session.call_tool(
                    "search_places",
                    {
                        "city": "Rome",
                        "category": "historic",
                        "indoor": False,
                        "near_lat": 41.8893064,
                        "near_lon": 12.4871093,
                        "max_distance_km": 0.1,
                    },
                )
            )
            assert [place["name"] for place in nearby_places] == ["Palatine Hill"]

            incomplete_location = await session.call_tool(
                "search_places",
                {"city": "Rome", "near_lat": 41.9},
            )
            assert incomplete_location.isError

            unknown_city = _read_json_result(
                await session.call_tool(
                    "search_places",
                    {"city": "Atlantis"},
                )
            )
            assert unknown_city == []

            place = _read_json_result(
                await session.call_tool(
                    "get_place_details",
                    {
                        "provider": "openstreetmap",
                        "provider_id": "relation/1834818",
                    },
                )
            )
            assert place["name"] == "Colosseum"
            assert place["provider_id"] == "relation/1834818"

            missing_place = await session.call_tool(
                "get_place_details",
                {"provider": "openstreetmap", "provider_id": "unknown"},
            )
            assert not missing_place.isError
            assert _read_json_result(missing_place) is None

            validation_issues = _read_json_result(
                await session.call_tool(
                    "validate_day",
                    {
                        "day": {
                            "day_number": 1,
                            "date": "2026-12-01",
                            "activities": [
                                {
                                    "provider": "openstreetmap",
                                    "provider_id": "not-in-the-dataset",
                                    "name": "Unverified place",
                                    "start": "09:00",
                                    "end": "10:00",
                                }
                            ],
                        },
                        "pace": "balanced",
                    },
                )
            )
            assert validation_issues[0]["code"] == "PLACE_NOT_FOUND"
            assert validation_issues[0]["severity"] == "error"

            unsupported_city_notes = _read_json_result(
                await session.call_tool(
                    "search_travel_notes",
                    {
                        "query": "local transit tips",
                        "city": "Atlantis",
                        "topic": "getting_around",
                        "top_k": 4,
                    },
                )
            )
            assert unsupported_city_notes == {
                "status": "insufficient_local_context",
                "results": [],
            }


def test_mcp_server_exposes_and_runs_all_tools_over_stdio():
    asyncio.run(_exercise_server_over_stdio())


def test_search_travel_notes_normalizes_results_and_filters_topic(monkeypatch):
    monkeypatch.setattr(
        mcp_server,
        "retrieve_travel_notes",
        lambda query, top_k: [
            {
                "chunk_id": "chunk-1",
                "text": "Validate bus tickets.",
                "score": 0.9,
                "title": "Rome Transit",
                "section": "Bus",
                "source_type": "official_guide",
                "topic": "getting_around",
                "source_url": "https://example.org/transit",
                "file_path": "ignored-by-contract.md",
            },
            {
                "chunk_id": "chunk-2",
                "text": "Beware of common scams.",
                "score": 0.8,
                "title": "Rome Safety",
                "section": "Safety",
                "source_type": "travel_blog",
                "topic": "safety",
                "source_url": "https://example.org/safety",
            },
        ],
    )

    result = mcp_server.search_travel_notes(
        query="bus tickets",
        city="Rome",
        topic="GETTING_AROUND",
        top_k=4,
    )

    assert result == {
        "status": "ok",
        "results": [
            {
                "chunk_id": "chunk-1",
                "text": "Validate bus tickets.",
                "score": 0.9,
                "title": "Rome Transit",
                "section": "Bus",
                "source_type": "official_guide",
                "topic": "getting_around",
                "source_url": "https://example.org/transit",
            }
        ],
    }


def test_search_travel_notes_returns_insufficient_status_when_empty(monkeypatch):
    monkeypatch.setattr(mcp_server, "retrieve_travel_notes", lambda query, top_k: [])

    assert mcp_server.search_travel_notes("query", city="Rome") == {
        "status": "insufficient_local_context",
        "results": [],
    }
