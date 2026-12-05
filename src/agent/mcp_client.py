"""MCP stdio client adapter connecting TravelAgentController to FastMCP tools."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
import sys
from typing import Any

from src.config import MCP_MAX_TOOL_CALLS_PER_TURN, MCP_TOOL_TIMEOUT_SECONDS, RAG_TOP_K
from src.schemas import Day, Pace, Place, Provider, ValidationIssue

DEFAULT_SERVER_COMMAND = sys.executable
DEFAULT_SERVER_ARGS: tuple[str, ...] = ("-m", "src.mcp_server")


class MCPToolError(RuntimeError):
    """Raised when an MCP tool call fails or the server cannot be reached."""


class MCPToolLimitError(MCPToolError):
    """Raised when a single turn exceeds the max tool call limit."""


class MCPToolTimeoutError(MCPToolError, TimeoutError):
    """Raised when an MCP tool call exceeds the per-tool timeout."""


def _run_async(coro: Any) -> Any:
    """Run an async coroutine from sync code, even if an event loop is already active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _make_stdio_session_factory(command: str, args: Sequence[str]) -> Callable[[], Any]:
    """Build an async context manager that opens an initialized MCP stdio session."""

    @asynccontextmanager
    async def _session():
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError as exc:
            raise MCPToolError(
                "The 'mcp' package is required for live MCP stdio calls. Install it with `pip install mcp`."
            ) from exc

        params = StdioServerParameters(command=command, args=list(args))
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                yield session

    return _session


def _parse_tool_result(result: Any) -> Any:
    """Extract plain Python data from an MCP CallToolResult."""
    if getattr(result, "isError", False):
        content = getattr(result, "content", None) or []
        texts = [getattr(item, "text", str(item)) for item in content]
        raise MCPToolError("; ".join(texts) or "MCP tool returned an error.")

    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        if isinstance(structured, dict) and set(structured.keys()) == {"result"}:
            return structured["result"]
        return structured

    content = getattr(result, "content", None)
    if content is None:
        return result
    if not content:
        return None

    texts = [
        item["text"] if isinstance(item, dict) and "text" in item else getattr(item, "text", None)
        for item in content
    ]
    texts = [t for t in texts if t is not None]
    if not texts:
        return None

    def _loads(raw: str) -> Any:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw

    if len(texts) == 1:
        return _loads(texts[0])
    return [_loads(text) for text in texts]


class MCPToolClient:
    """Synchronous MCP tool adapter enforcing per-tool timeouts and per-turn call limits."""

    def __init__(
        self,
        *,
        server_command: str = DEFAULT_SERVER_COMMAND,
        server_args: Sequence[str] = DEFAULT_SERVER_ARGS,
        timeout_seconds: float = MCP_TOOL_TIMEOUT_SECONDS,
        max_calls_per_turn: int = MCP_MAX_TOOL_CALLS_PER_TURN,
        session_factory: Callable[[], Any] | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if max_calls_per_turn <= 0:
            raise ValueError("max_calls_per_turn must be positive.")
        self.server_command = server_command
        self.server_args = tuple(server_args)
        self.timeout_seconds = timeout_seconds
        self.max_calls_per_turn = max_calls_per_turn
        self._session_factory = session_factory or _make_stdio_session_factory(server_command, server_args)
        self.turn_call_count = 0

    def reset_turn(self) -> None:
        """Reset the per-turn tool-call counter before a new user turn."""
        self.turn_call_count = 0

    def list_tools(self) -> list[dict[str, Any]]:
        """Query the MCP server for available tools and their JSON Schemas."""

        async def _list() -> list[dict[str, Any]]:
            async with self._session_factory() as session:
                response = await session.list_tools()
                tools = getattr(response, "tools", response) or []
                return [
                    {
                        "name": getattr(tool, "name", ""),
                        "description": getattr(tool, "description", "") or "",
                        "inputSchema": getattr(tool, "inputSchema", {}) or {},
                    }
                    for tool in tools
                ]

        try:
            return _run_async(asyncio.wait_for(_list(), timeout=self.timeout_seconds))
        except asyncio.TimeoutError as exc:
            raise MCPToolTimeoutError(f"MCP list_tools timed out after {self.timeout_seconds}s.") from exc

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        """Invoke one MCP tool with per-turn call cap and timeout enforcement."""
        if self.turn_call_count >= self.max_calls_per_turn:
            raise MCPToolLimitError(
                f"Reached the maximum of {self.max_calls_per_turn} MCP tool calls for this turn."
            )
        self.turn_call_count += 1

        async def _call() -> Any:
            async with self._session_factory() as session:
                return await session.call_tool(name, arguments or {})

        try:
            raw = _run_async(asyncio.wait_for(_call(), timeout=self.timeout_seconds))
        except asyncio.TimeoutError as exc:
            raise MCPToolTimeoutError(
                f"MCP tool '{name}' timed out after {self.timeout_seconds}s."
            ) from exc
        return _parse_tool_result(raw)

    # --- Typed adapters matching the Pre-Week 4-Tool JSON Contract ---

    def search_places(
        self,
        city: str,
        interests: Iterable[str] | None = None,
        *,
        category: str | None = None,
        indoor: bool | None = None,
        near: Place | tuple[float, float] | None = None,
        max_distance_km: float | None = None,
    ) -> list[Place]:
        args: dict[str, Any] = {
            "city": city,
            "interests": list(interests) if interests is not None else None,
            "category": category,
            "indoor": indoor,
            "near_lat": None,
            "near_lon": None,
            "max_distance_km": max_distance_km,
        }
        if isinstance(near, Place):
            args["near_lat"], args["near_lon"] = near.lat, near.lon
        elif near is not None:
            args["near_lat"], args["near_lon"] = near[0], near[1]

        records = self.call_tool("search_places", args) or []
        return [Place.model_validate(item) for item in records]

    def get_place_details(self, provider: Provider | str, provider_id: str) -> Place | None:
        prov = provider.value if isinstance(provider, Provider) else str(provider)
        record = self.call_tool("get_place_details", {"provider": prov, "provider_id": provider_id})
        return None if record is None else Place.model_validate(record)

    def validate_day(
        self,
        day: Day,
        places: Any = None,
        pace: Pace | str | None = None,
    ) -> list[ValidationIssue]:
        # Supports both controller's (day, places, pace) and contract's (day, pace)
        resolved_pace = places if pace is None and isinstance(places, (Pace, str)) else (pace or Pace.BALANCED)
        pace_str = resolved_pace.value if isinstance(resolved_pace, Pace) else str(resolved_pace)
        records = self.call_tool("validate_day", {"day": day.model_dump(mode="json"), "pace": pace_str}) or []
        return [ValidationIssue.model_validate(item) for item in records]

    def search_travel_notes(
        self,
        query: str,
        *,
        city: str | None = None,
        topic: str | None = None,
        top_k: int = RAG_TOP_K,
    ) -> dict[str, Any]:
        payload = self.call_tool(
            "search_travel_notes",
            {"query": query, "city": city, "topic": topic, "top_k": top_k},
        )
        if isinstance(payload, dict) and "status" in payload:
            return payload
        results = list(payload) if isinstance(payload, list) else []
        return {"status": "ok" if results else "insufficient_local_context", "results": results}
