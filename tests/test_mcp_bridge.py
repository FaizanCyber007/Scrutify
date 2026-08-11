"""Tests for src/tools/mcp_bridge.py's LangChain <-> MCP adapter.

Runs against the *real* `src/mcp_server/server.py` subprocess — no mocking,
and no LLM API key needed, since `calculate_vendor_risk_score` (the MCP
tool being bridged) needs none either. Slower than a pure unit test (each
call spins up and tears down a subprocess, consistent with
`src/mcp_server/client.py`'s documented "simple over optimized" tradeoff),
but it's what actually proves the bridge works end-to-end.
"""

from src.mcp_server.client import MCPClient
from src.tools.mcp_bridge import calculate_vendor_risk_score_tool


def test_bridge_degrades_gracefully_when_the_mcp_server_cannot_start(monkeypatch):
    # Simulates the MCP server subprocess failing to start (Phase 4's
    # "if the MCP server fails to start, the app should NOT crash"). Points
    # MCPClient at a nonexistent script instead of touching real app code.
    original_init = MCPClient.__init__

    def broken_init(self, server_script="/nonexistent/path/to/server.py"):
        original_init(self, server_script=server_script)

    monkeypatch.setattr(MCPClient, "__init__", broken_init)

    result = calculate_vendor_risk_score_tool.invoke(
        {"vendor_name": "Acme Corp", "breach_history": True}
    )

    assert "MCP tool call failed" in result


def test_bridge_returns_a_risk_score_for_a_valid_vendor():
    result = calculate_vendor_risk_score_tool.invoke(
        {"vendor_name": "Acme Corp", "breach_history": True}
    )

    assert "Acme Corp" in result
    assert "risk_score" in result


def test_bridge_reflects_breach_history_in_the_result():
    result = calculate_vendor_risk_score_tool.invoke(
        {"vendor_name": "Acme Corp", "breach_history": False}
    )

    assert "'breach_history_flagged': False" in result
