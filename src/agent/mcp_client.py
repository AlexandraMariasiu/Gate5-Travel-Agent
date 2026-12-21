"""MCP stdio client adapter connecting TravelAgentController to FastMCP tools."""

from __future__ import annotations

import asyncio
import atexit
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any
import weakref

from src.config import (
    BASE_DIR,
    MCP_MAX_TOOL_CALLS_PER_TURN,
    MCP_STARTUP_TIMEOUT_SECONDS,
    MCP_TOOL_TIMEOUT_SECONDS,
    RAG_TOP_K,
)
from src.schemas import Day, Pace, Place, Provider, ValidationIssue

DEFAULT_SERVER_COMMAND = sys.executable
DEFAULT_SERVER_ARGS: tuple[str, ...] = ("-m", "src.mcp_server")
_SHUTDOWN_TIMEOUT_SECONDS = 5.0


class MCPToolError(RuntimeError):
    """Raised when an MCP tool call fails or the server cannot be reached."""


class MCPToolLimitError(MCPToolError):
    """Raised when a single turn exceeds the max tool call limit."""


class MCPToolTimeoutError(MCPToolError, TimeoutError):
    """Raised when an MCP tool call or server startup exceeds its timeout."""


def _build_server_env(
    extra_env: Mapping[str, str] | None = None,
    *,
    prewarm: bool = False,
) -> dict[str, str]:
    """Build subprocess environment ensuring repo root is importable on PYTHONPATH."""
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)

    root_str = str(BASE_DIR)
    existing = env.get("PYTHONPATH", "")
    parts = [part for part in existing.split(os.pathsep) if part] if existing else []
    if root_str not in parts:
        env["PYTHONPATH"] = os.pathsep.join([root_str, *parts]) if parts else root_str

    if prewarm:
        env["GATE5_MCP_PREWARM"] = "1"
    return env


def _make_stdio_session_factory(
    command: str,
    args: Sequence[str],
    *,
    cwd: Path | str = BASE_DIR,
    env: Mapping[str, str] | None = None,
    prewarm: bool = False,
) -> Callable[[], Any]:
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

        params = StdioServerParameters(
            command=command,
            args=list(args),
            cwd=str(cwd),
            env=_build_server_env(env, prewarm=prewarm),
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                yield session

    return _session


async def _session_runner(
    session_factory: Callable[[], Any],
    ready: asyncio.Future[Any],
    close_event: asyncio.Event,
) -> None:
    """Enter and exit the MCP session in a single task so anyio cancel scopes stay balanced."""
    try:
        async with session_factory() as session:
            if not ready.done():
                ready.set_result(session)
            await close_event.wait()
    except BaseException as exc:
        if not ready.done():
            ready.set_exception(exc)


def _make_atexit_cleanup(client_ref: weakref.ReferenceType["MCPToolClient"]) -> Callable[[], None]:
    def _cleanup() -> None:
        client = client_ref()
        if client is not None:
            client.close()

    return _cleanup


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
    """Synchronous persistent MCP client enforcing per-tool timeouts and per-turn call limits."""

    def __init__(
        self,
        *,
        server_command: str = DEFAULT_SERVER_COMMAND,
        server_args: Sequence[str] = DEFAULT_SERVER_ARGS,
        timeout_seconds: float = MCP_TOOL_TIMEOUT_SECONDS,
        startup_timeout_seconds: float = MCP_STARTUP_TIMEOUT_SECONDS,
        max_calls_per_turn: int = MCP_MAX_TOOL_CALLS_PER_TURN,
        session_factory: Callable[[], Any] | None = None,
        cwd: Path | str = BASE_DIR,
        env: Mapping[str, str] | None = None,
        prewarm: bool = False,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if startup_timeout_seconds <= 0:
            raise ValueError("startup_timeout_seconds must be positive.")
        if max_calls_per_turn <= 0:
            raise ValueError("max_calls_per_turn must be positive.")

        self.server_command = server_command
        self.server_args = tuple(server_args)
        self.timeout_seconds = timeout_seconds
        self.startup_timeout_seconds = startup_timeout_seconds
        self.max_calls_per_turn = max_calls_per_turn
        self.prewarm = prewarm
        self._session_factory = session_factory or _make_stdio_session_factory(
            server_command,
            server_args,
            cwd=cwd,
            env=env,
            prewarm=prewarm,
        )
        self.turn_call_count = 0

        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._runner_task: asyncio.Task[None] | None = None
        self._close_event: asyncio.Event | None = None
        self._session: Any = None

        self._atexit_cb = _make_atexit_cleanup(weakref.ref(self))
        atexit.register(self._atexit_cb)

    def __enter__(self) -> "MCPToolClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def start(self) -> None:
        """Eagerly start and initialize the persistent MCP server session."""
        with self._lock:
            self._ensure_session_locked()

    def close(self) -> None:
        """Gracefully close the persistent MCP session and stop its background event loop."""
        with self._lock:
            self._close_locked()

    def _ensure_session_locked(self) -> Any:
        if (
            self._session is not None
            and self._loop is not None
            and self._loop.is_running()
            and self._runner_task is not None
            and not self._runner_task.done()
        ):
            return self._session

        # Clean up any prior dead/exited loop before starting a fresh session
        self._close_locked()

        loop = asyncio.new_event_loop()
        loop_started = threading.Event()

        def _run_loop() -> None:
            asyncio.set_event_loop(loop)
            loop.call_soon(loop_started.set)
            loop.run_forever()

        thread = threading.Thread(target=_run_loop, name="mcp-client-loop", daemon=True)
        thread.start()
        loop_started.wait()

        self._loop = loop
        self._thread = thread

        async def _spawn() -> tuple[asyncio.Future[Any], asyncio.Event, asyncio.Task[None]]:
            ready: asyncio.Future[Any] = loop.create_future()
            close_event = asyncio.Event()
            task = loop.create_task(_session_runner(self._session_factory, ready, close_event))
            return ready, close_event, task

        try:
            ready, close_event, task = asyncio.run_coroutine_threadsafe(_spawn(), loop).result()
            self._close_event = close_event
            self._runner_task = task

            async def _wait_ready() -> Any:
                return await asyncio.wait_for(asyncio.shield(ready), timeout=self.startup_timeout_seconds)

            session = asyncio.run_coroutine_threadsafe(_wait_ready(), loop).result()
        except asyncio.TimeoutError as exc:
            self._close_locked()
            raise MCPToolTimeoutError(
                f"MCP server failed to start within {self.startup_timeout_seconds}s."
            ) from exc
        except MCPToolError:
            self._close_locked()
            raise
        except Exception as exc:
            self._close_locked()
            raise MCPToolError(f"Failed to start MCP server: {exc}") from exc

        self._session = session
        return session

    def _close_locked(self) -> None:
        loop = self._loop
        thread = self._thread
        runner_task = self._runner_task
        close_event = self._close_event
        had_session = self._session is not None

        self._session = None
        self._runner_task = None
        self._close_event = None
        self._thread = None
        self._loop = None

        if loop is not None and loop.is_running():
            if runner_task is not None and not runner_task.done():
                async def _shutdown_runner() -> None:
                    if had_session and close_event is not None:
                        close_event.set()
                        try:
                            await asyncio.wait_for(
                                asyncio.shield(runner_task),
                                timeout=_SHUTDOWN_TIMEOUT_SECONDS,
                            )
                            return
                        except asyncio.TimeoutError:
                            pass
                    runner_task.cancel()
                    try:
                        await asyncio.wait_for(runner_task, timeout=_SHUTDOWN_TIMEOUT_SECONDS)
                    except (asyncio.CancelledError, asyncio.TimeoutError, BaseException):
                        pass

                try:
                    asyncio.run_coroutine_threadsafe(_shutdown_runner(), loop).result(
                        timeout=_SHUTDOWN_TIMEOUT_SECONDS + 1.0
                    )
                except Exception:
                    pass
            loop.call_soon_threadsafe(loop.stop)

        if thread is not None and thread.is_alive():
            thread.join(timeout=_SHUTDOWN_TIMEOUT_SECONDS)

        if loop is not None and not loop.is_running() and not loop.is_closed():
            loop.close()

    def _run_on_session(self, timeout_message: str, operation: Callable[[Any], Any]) -> Any:
        with self._lock:
            session = self._ensure_session_locked()
            loop = self._loop
            assert loop is not None

            async def _invoke() -> Any:
                return await asyncio.wait_for(operation(session), timeout=self.timeout_seconds)

            try:
                return asyncio.run_coroutine_threadsafe(_invoke(), loop).result()
            except asyncio.TimeoutError as exc:
                self._close_locked()
                raise MCPToolTimeoutError(timeout_message) from exc
            except MCPToolError:
                raise
            except Exception as exc:
                self._close_locked()
                raise MCPToolError(f"MCP session error: {exc}") from exc

    def reset_turn(self) -> None:
        """Reset the per-turn tool-call counter before a new user turn."""
        self.turn_call_count = 0

    @property
    def remaining_turn_calls(self) -> int:
        """Return how many MCP tool calls remain in the current turn budget."""
        return max(0, self.max_calls_per_turn - self.turn_call_count)

    def list_tools(self) -> list[dict[str, Any]]:
        """Query the MCP server for available tools and their JSON Schemas."""
        response = self._run_on_session(
            f"MCP list_tools timed out after {self.timeout_seconds}s.",
            lambda session: session.list_tools(),
        )
        tools = getattr(response, "tools", response) or []
        return [
            {
                "name": getattr(tool, "name", ""),
                "description": getattr(tool, "description", "") or "",
                "inputSchema": getattr(tool, "inputSchema", {}) or {},
            }
            for tool in tools
        ]

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        """Invoke one MCP tool with per-turn call cap and per-call timeout enforcement."""
        if self.turn_call_count >= self.max_calls_per_turn:
            raise MCPToolLimitError(
                f"Reached the maximum of {self.max_calls_per_turn} MCP tool calls for this turn."
            )
        self.turn_call_count += 1

        raw = self._run_on_session(
            f"MCP tool '{name}' timed out after {self.timeout_seconds}s.",
            lambda session: session.call_tool(name, arguments or {}),
        )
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
