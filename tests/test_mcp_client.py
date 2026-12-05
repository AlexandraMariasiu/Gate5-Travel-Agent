import asyncio
from contextlib import asynccontextmanager
import json
from types import SimpleNamespace

import pytest

from src.agent import Intent, ResponseStatus, TravelAgentController
from src.agent.mcp_client import (
    MCPToolClient,
    MCPToolError,
    MCPToolLimitError,
    MCPToolTimeoutError,
)
from src.places.place_service import load_place_dataset
from src.schemas import Day, Pace, Place, TripRequest, ValidationIssue


def _text_result(payload, *, is_error: bool = False):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return SimpleNamespace(
        isError=is_error,
        structuredContent=None,
        content=[SimpleNamespace(type="text", text=text)],
    )


def _structured_result(payload):
    return SimpleNamespace(isError=False, structuredContent={"result": payload}, content=[])


class _FakeSession:
    """Minimal async double matching the official MCP ClientSession interface."""

    def __init__(self, handlers: dict, tools: list | None = None, delay: float = 0.0):
        self.handlers = handlers
        self.tools = tools or []
        self.delay = delay
        self.calls: list[tuple[str, dict]] = []

    async def list_tools(self):
        if self.delay:
            await asyncio.sleep(self.delay)
        return SimpleNamespace(tools=self.tools)

    async def call_tool(self, name: str, arguments: dict):
        self.calls.append((name, arguments))
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.handlers[name](arguments)


def _make_factory(session: _FakeSession):
    @asynccontextmanager
    async def factory():
        yield session

    return factory


def test_mcp_client_lists_tools_and_calls_all_four_contract_tools():
    places = load_place_dataset().places[:3]
    place_dicts = [p.model_dump(mode="json") for p in places]
    issue_dict = ValidationIssue(
        code="HOURS_NOT_VERIFIED",
        severity="warning",
        activity_index=0,
        message="Opening hours are not verified.",
    ).model_dump(mode="json")

    session = _FakeSession(
        tools=[
            SimpleNamespace(name="search_places", description="Search places", inputSchema={"type": "object"}),
            SimpleNamespace(name="get_place_details", description="Place details", inputSchema={"type": "object"}),
            SimpleNamespace(name="validate_day", description="Validate day", inputSchema={"type": "object"}),
            SimpleNamespace(name="search_travel_notes", description="Search notes", inputSchema={"type": "object"}),
        ],
        handlers={
            "search_places": lambda args: _structured_result(place_dicts),
            "get_place_details": lambda args: _text_result(
                place_dicts[0] if args["provider_id"] == places[0].provider_id else None
            ),
            "validate_day": lambda args: _text_result([issue_dict]),
            "search_travel_notes": lambda args: _text_result(
                {
                    "status": "ok",
                    "results": [{"chunk_id": "c1", "text": "Use ATAC.", "score": 0.8, "title": "Rome", "source_url": "https://example.org"}],
                }
            ),
        },
    )
    client = MCPToolClient(session_factory=_make_factory(session))

    tools = client.list_tools()
    assert [t["name"] for t in tools] == [
        "search_places",
        "get_place_details",
        "validate_day",
        "search_travel_notes",
    ]

    found = client.search_places("Rome", ["history"], indoor=True, near=places[0], max_distance_km=2.0)
    assert len(found) == 3 and isinstance(found[0], Place)
    assert session.calls[0][1]["near_lat"] == places[0].lat
    assert session.calls[0][1]["near_lon"] == places[0].lon
    assert session.calls[0][1]["max_distance_km"] == 2.0

    detail = client.get_place_details(places[0].provider, places[0].provider_id)
    assert detail is not None and detail.name == places[0].name
    assert client.get_place_details("openstreetmap", "node/missing") is None

    day = Day(day_number=1, activities=[])
    issues = client.validate_day(day, places, Pace.BALANCED)
    assert len(issues) == 1 and isinstance(issues[0], ValidationIssue)
    assert session.calls[-1][1]["pace"] == "balanced"

    notes = client.search_travel_notes("getting around Rome", city="Rome", topic="getting_around", top_k=3)
    assert notes["status"] == "ok" and notes["results"][0]["chunk_id"] == "c1"


def test_mcp_client_enforces_max_tool_calls_per_turn_and_resets():
    session = _FakeSession(handlers={"search_travel_notes": lambda _: _text_result({"status": "ok", "results": []})})
    client = MCPToolClient(session_factory=_make_factory(session), max_calls_per_turn=8)

    for _ in range(8):
        client.search_travel_notes("Rome")

    assert client.turn_call_count == 8
    with pytest.raises(MCPToolLimitError):
        client.search_travel_notes("Rome")

    client.reset_turn()
    assert client.turn_call_count == 0
    assert client.search_travel_notes("Rome")["status"] == "ok"


def test_mcp_client_enforces_per_tool_timeout():
    session = _FakeSession(
        handlers={"search_places": lambda _: _text_result([])},
        delay=0.2,
    )
    client = MCPToolClient(session_factory=_make_factory(session), timeout_seconds=0.05)

    with pytest.raises(MCPToolTimeoutError):
        client.search_places("Rome")


def test_mcp_client_raises_on_server_error_flag():
    session = _FakeSession(
        handlers={"search_places": lambda _: _text_result("Tool crashed", is_error=True)},
    )
    client = MCPToolClient(session_factory=_make_factory(session))

    with pytest.raises(MCPToolError, match="Tool crashed"):
        client.search_places("Rome")


def test_controller_from_mcp_client_runs_new_trip_and_guide_question():
    places = [p.model_dump(mode="json") for p in load_place_dataset().places]
    session = _FakeSession(
        handlers={
            "search_places": lambda _: _text_result(places),
            "validate_day": lambda _: _text_result([]),
            "search_travel_notes": lambda _: _text_result(
                {
                    "status": "ok",
                    "results": [
                        {
                            "chunk_id": "wiki::1",
                            "text": "Rome has metro lines A, B, and C.",
                            "score": 0.78,
                            "title": "Rome Wikivoyage",
                            "section": "Metro",
                            "source_type": "official_guide",
                            "topic": "getting_around",
                            "source_url": "https://en.wikivoyage.org/wiki/Rome",
                        }
                    ],
                }
            ),
        }
    )
    client = MCPToolClient(session_factory=_make_factory(session))
    ctrl = TravelAgentController.from_mcp_client(
        client,
        extract_fn=lambda _: TripRequest(city="Rome", days=1, interests=["history"], pace=Pace.RELAXED),
        ask_model_fn=lambda _: "Use Rome metro lines A, B, and C (Rome Wikivoyage).",
    )

    trip_res = ctrl.handle("Plan a 1-day relaxed Rome trip focused on history.")
    assert trip_res.intent == Intent.NEW_TRIP and trip_res.status == ResponseStatus.OK and trip_res.trip is not None
    assert [name for name, _ in session.calls] == ["search_places", "validate_day"]

    # Turn counter resets on the next controller turn
    guide_res = ctrl.handle("What should I know about getting around Rome?")
    assert guide_res.intent == Intent.GUIDE_QUESTION and guide_res.status == ResponseStatus.OK
    assert client.turn_call_count == 1
    assert guide_res.sources[0]["title"] == "Rome Wikivoyage"


def test_controller_from_mcp_client_handles_timeout_gracefully():
    session = _FakeSession(handlers={"search_places": lambda _: _text_result([])}, delay=0.2)
    client = MCPToolClient(session_factory=_make_factory(session), timeout_seconds=0.05)
    ctrl = TravelAgentController.from_mcp_client(
        client,
        extract_fn=lambda _: TripRequest(city="Rome", days=1, pace=Pace.RELAXED),
    )

    res = ctrl.handle("Plan 1 day in Rome.")
    assert res.intent == Intent.NEW_TRIP
    assert res.status == ResponseStatus.ERROR
    assert "timed out" in res.message.lower()
