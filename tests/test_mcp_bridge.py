"""Tests for src/tools/mcp_bridge.py's LangChain <-> MCP adapter.

Runs against the *real* `src/mcp_server/server.py` subprocess — no mocking,
and no LLM API key needed, since `calculate_vendor_risk_score` (the MCP
tool being bridged) needs none either. Slower than a pure unit test (each
call spins up and tears down a subprocess, consistent with
`src/mcp_server/client.py`'s documented "simple over optimized" tradeoff),
but it's what actually proves the bridge works end-to-end.
"""

from src.tools.mcp_bridge import calculate_vendor_risk_score_tool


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
