"""Tests for src/mcp_server/server.py's tool logic and resource content.

`@mcp_server.tool()` / `@mcp_server.resource(...)` register the decorated
function with the server but return it unmodified, so
`calculate_vendor_risk_score` and `get_compliance_policies` are still plain,
directly callable Python functions here — no subprocess or MCP session
needed to unit test their logic. End-to-end wiring (stdio transport, schema
validation, JSON-RPC round trip) is covered by running
`python -m src.mcp_server.client`, which exercises the real subprocess.
"""

from src.mcp_server.server import (
    VendorRiskScoreResult,
    calculate_vendor_risk_score,
    get_compliance_policies,
)


def test_breach_history_scores_higher_than_no_breach_history():
    with_breach = calculate_vendor_risk_score("Consistent Vendor", True)
    without_breach = calculate_vendor_risk_score("Consistent Vendor", False)

    assert with_breach.risk_score > without_breach.risk_score


def test_result_is_a_vendor_risk_score_result():
    result = calculate_vendor_risk_score("Acme Corp", False)

    assert isinstance(result, VendorRiskScoreResult)
    assert result.vendor_name == "Acme Corp"
    assert result.breach_history_flagged is False


def test_risk_score_is_always_within_bounds():
    for vendor_name in ["", "A", "A very long vendor name " * 5, "特殊字符"]:
        for breach_history in (True, False):
            result = calculate_vendor_risk_score(vendor_name, breach_history)
            assert 0 <= result.risk_score <= 100


def test_score_is_deterministic_for_the_same_inputs():
    first = calculate_vendor_risk_score("Globex Corporation", True)
    second = calculate_vendor_risk_score("Globex Corporation", True)

    assert first.risk_score == second.risk_score
    assert first.risk_level == second.risk_level


def test_risk_level_is_consistent_with_risk_score():
    for vendor_name in ["A", "Bravo", "Charlie Delta", "Echo Foxtrot Golf"]:
        for breach_history in (True, False):
            result = calculate_vendor_risk_score(vendor_name, breach_history)
            score = result.risk_score
            if score >= 80:
                assert result.risk_level == "critical"
            elif score >= 60:
                assert result.risk_level == "high"
            elif score >= 30:
                assert result.risk_level == "medium"
            else:
                assert result.risk_level == "low"


def test_compliance_policies_resource_shape():
    policies = get_compliance_policies()

    assert policies["company"] == "Scrutify Inc."
    assert isinstance(policies["policies"], list)
    assert len(policies["policies"]) > 0
    for policy in policies["policies"]:
        assert {"id", "title", "category", "summary", "severity_if_violated"} <= set(
            policy.keys()
        )
