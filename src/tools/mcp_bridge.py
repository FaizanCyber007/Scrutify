"""Bridges an MCP tool into a LangChain tool the Data Analyst worker can call.

This is the seam between two different "tool" worlds: `src/mcp_server/`
speaks the Model Context Protocol (any MCP-aware client, from any vendor,
can call it); `src/agent/workers.py`'s ReAct agents speak LangChain's
`@tool` interface (a plain callable with a schema `create_agent` binds to
the model). Nothing about `calculate_vendor_risk_score` itself changes
here — this module only adapts the calling convention, spinning up
`MCPClient` (built in Phase 1) for the duration of one call.

WHY A FRESH SUBPROCESS PER TOOL CALL:
  `MCPClient` connects by spawning `server.py` as a subprocess for the
  lifetime of its `async with` block, then tears it down. That is a few
  hundred milliseconds of overhead per call — acceptable for an
  occasional risk-scoring lookup inside an agent loop, and it keeps this
  bridge stateless: no persistent subprocess to leak, restart, or go stale
  across a long-running Streamlit session. A latency-sensitive, high-volume
  caller would instead hold one `MCPClient` connection open and reuse it;
  this tool intentionally stays simple over optimized.

WHY SYNC, NOT ASYNC:
  `create_agent`/`StateGraph.stream` in this codebase are driven
  synchronously (`graph.stream(...)`, not `.astream(...)`) so that
  `app.py`'s `st.write_stream(stream_agent(...))` call keeps working
  unchanged. `MCPClient` itself is async-only (the MCP SDK is built on
  `anyio`), so this tool bridges the gap with `anyio.run(...)`, giving the
  tool a synchronous call signature — the shape LangChain's `@tool` and the
  rest of this codebase's tools (`python_executor`, `web_search_tool`)
  already use — while running the actual MCP round trip on its own event
  loop underneath.
"""

import anyio
from langchain_core.tools import tool

from src.mcp_server.client import MCPClient

# Tool names backed by an MCP round trip, not a plain in-process function —
# `src/utils/callbacks.py`'s tracing layer checks this set to tag an
# `[ACTION]` line with "(via MCP)" so the sidebar makes MCP interactions
# visibly distinct from ordinary tool calls, not just another line in the
# trace. A set (not a single constant) since a future MCP tool would only
# need to add its name here, not touch callbacks.py.
MCP_BRIDGE_TOOL_NAMES = frozenset({"calculate_vendor_risk_score_tool"})


async def _call_risk_score(vendor_name: str, breach_history: bool) -> dict:
    async with MCPClient() as client:
        return await client.call_tool(
            "calculate_vendor_risk_score",
            {"vendor_name": vendor_name, "breach_history": breach_history},
        )


@tool
def calculate_vendor_risk_score_tool(vendor_name: str, breach_history: bool) -> str:
    """Get a vendor's mock 0-100 risk score from the internal compliance MCP server.

    Use this for vendor due-diligence risk scoring specifically. It is not
    a general calculator — use `python_executor` for arithmetic or data
    manipulation instead.

    Args:
        vendor_name: The vendor's name.
        breach_history: True if the vendor has a known prior data breach.

    Returns:
        The risk assessment as text, or an error description if the MCP
        server call failed (e.g. it isn't reachable) — the agent should
        read the error and decide whether to retry or report it.
    """
    try:
        result = anyio.run(_call_risk_score, vendor_name, breach_history)
    except Exception as exc:  # a broken/unreachable MCP server shouldn't
        # kill the agent loop — hand the error back so the LLM can retry
        # or report it, same resilience pattern as the other tools.
        return f"MCP tool call failed: {exc!r}"
    return str(result)
