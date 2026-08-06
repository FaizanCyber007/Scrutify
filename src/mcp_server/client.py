"""Lightweight MCP client for talking to `src/mcp_server/server.py`.

This is the other half of the MCP contract: `server.py` exposes Resources
and Tools over stdio; this module is a small, reusable wrapper around the
official SDK's `stdio_client` + `ClientSession` that spawns that server as a
subprocess, speaks MCP to it, and gives back plain Python results. Nothing
here is Scrutify-specific — `MCPClient` would work against *any* stdio MCP
server by pointing it at a different script — which is the point of the
protocol being standardized: the same client code doesn't change based on
which server (or which framework the server happens to be written in) it's
talking to.

NEXT PHASE: this wrapper is meant to be handed to a LangGraph worker node
as-is — `await client.call_tool(...)` inside a node function is enough to
give an agent access to every tool this (or any other) MCP server exposes,
without hand-writing a LangChain `@tool` shim per MCP tool.
"""

import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

# The server this client talks to by default: the sibling `server.py` in
# this same package, run with the *same* interpreter this client is running
# under (`sys.executable`) so it shares the current virtualenv/dependencies
# rather than whatever "python" happens to resolve to on PATH.
_DEFAULT_SERVER_SCRIPT = Path(__file__).parent / "server.py"


class MCPClient:
    """Async context manager wrapping one stdio-connected MCP server session.

    Usage:
        async with MCPClient() as client:
            tools = await client.list_tools()
            result = await client.call_tool(
                "calculate_vendor_risk_score",
                {"vendor_name": "Acme Corp", "breach_history": True},
            )
    """

    def __init__(self, server_script: str | Path = _DEFAULT_SERVER_SCRIPT) -> None:
        self._server_script = str(server_script)
        self._exit_stack: AsyncExitStack | None = None
        self.session: ClientSession | None = None

    async def __aenter__(self) -> "MCPClient":
        # `AsyncExitStack` holds both the subprocess transport (`stdio_client`)
        # and the `ClientSession` open for the lifetime of this `MCPClient`,
        # and unwinds both cleanly (closing the session, then killing the
        # subprocess) on `__aexit__` regardless of which step failed.
        self._exit_stack = AsyncExitStack()
        try:
            server_params = StdioServerParameters(
                command=sys.executable,
                args=[self._server_script],
            )
            read_stream, write_stream = await self._exit_stack.enter_async_context(
                stdio_client(server_params)
            )
            self.session = await self._exit_stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            # The MCP handshake: negotiates protocol version and capabilities
            # before any list_tools/call_tool/read_resource request is valid.
            await self.session.initialize()
        except Exception:
            await self._exit_stack.aclose()
            raise
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
        self.session = None
        self._exit_stack = None

    def _require_session(self) -> ClientSession:
        if self.session is None:
            raise RuntimeError(
                "MCPClient is not connected. Use 'async with MCPClient() as client:'."
            )
        return self.session

    async def list_tools(self) -> list[dict[str, Any]]:
        """Return this server's advertised tools as plain dicts (name + schema)."""
        result = await self._require_session().list_tools()
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
            for tool in result.tools
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """Invoke a tool by name and return its structured result if present,
        otherwise the raw text/content blocks the server returned.
        """
        result = await self._require_session().call_tool(name, arguments)
        if result.is_error:
            raise RuntimeError(f"Tool '{name}' returned an error: {result.content}")
        # Tools with a Pydantic return type (see `VendorRiskScoreResult` in
        # server.py) populate `structured_content` with the validated,
        # already-parsed result; fall back to the raw content blocks for
        # tools that only return unstructured text.
        if result.structured_content is not None:
            return result.structured_content
        return result.content

    async def read_resource(self, uri: str) -> Any:
        """Read a resource by URI and return its decoded contents."""
        result = await self._require_session().read_resource(uri)
        contents = result.contents
        if len(contents) == 1 and hasattr(contents[0], "text"):
            return contents[0].text
        return contents


async def _smoke_test() -> None:
    """Manual end-to-end check: connect, list capabilities, call the tool,
    read the resource. Run with `python -m src.mcp_server.client`.
    """
    async with MCPClient() as client:
        tools = await client.list_tools()
        print("Tools:", [t["name"] for t in tools])

        risk = await client.call_tool(
            "calculate_vendor_risk_score",
            {"vendor_name": "Acme Corp", "breach_history": True},
        )
        print("Risk score result:", risk)

        policies = await client.read_resource("resource://compliance/policies")
        print("Compliance policies:", policies)


if __name__ == "__main__":
    import anyio

    anyio.run(_smoke_test)
