"""Scrutify's first MCP server — Week 5, Agentic Swarms & Model Context Protocol.

WHAT MCP IS, AND WHY THIS FILE EXISTS
======================================
Every agent framework used to invent its own way to wire an LLM up to tools
and data: LangChain has `@tool`, LlamaIndex has its own tool spec, and so
on — a hand-written adapter per framework, per data source. The Model
Context Protocol (MCP) standardizes that connection instead: a small
JSON-RPC contract that any client (Claude Desktop, a LangGraph agent, this
repo's own `src/mcp_server/client.py`) can speak to any server, regardless
of what language or framework the server is written in. Write the server
once here; every future MCP-aware client — including next phase's LangGraph
workers — gets `read_internal_documents`-style access to it for free,
without a bespoke integration.

MCP servers expose three kinds of capability. This server uses two of them:

  - **Resources** — read-only, addressable data (think: a GET endpoint
    identified by a URI). A client lists them, then fetches one by URI.
    Analogous to a file the model can read, not an action it can take.
  - **Tools**      — callable functions with a declared input schema and a
    side effect or computation. Analogous to a POST endpoint: the model
    decides to invoke it with specific arguments and gets a result back.
  - **Prompts**    — reusable prompt templates (not used in this file).

TRANSPORT: STDIO
=================
This server speaks MCP over stdio: the client that wants to use it spawns
this script as a subprocess and exchanges JSON-RPC messages over that
subprocess's stdin/stdout pipes (see `src/mcp_server/client.py`, which does
exactly that). No network port, no auth handshake — the OS process boundary
IS the transport. This is the standard choice for a server that lives
alongside its client on the same machine (as opposed to `sse` or
`streamable-http`, which are for a server reachable over a network).

WHY `MCPServer` AND NOT THE LOW-LEVEL `mcp.server.lowlevel.Server`:
  The SDK also exposes a low-level `Server` class where you hand-register
  raw JSON-RPC method handlers (`list_tools`, `call_tool`, ...) yourself.
  `MCPServer` (this module's `mcp.server.mcpserver.MCPServer`) is the
  ergonomic layer on top of it: decorate a plain, type-hinted Python
  function and it derives the MCP-required JSON Schema for you — via
  Pydantic, by introspecting the function's parameter and return type
  annotations (see `mcp.server.mcpserver.utilities.func_metadata`). That is
  what "strict Pydantic schemas for input validation" means in practice
  here: every tool call's arguments are validated against a Pydantic model
  built from `calculate_vendor_risk_score`'s own signature before the
  function body ever runs — a malformed call (wrong type, missing field)
  is rejected by MCP itself, not by hand-written `if` checks inside the
  tool.
"""

from typing import Annotated

from pydantic import BaseModel, Field

from mcp.server.mcpserver import MCPServer

# ---------------------------------------------------------------------------
# Server instance
# ---------------------------------------------------------------------------
# The `name` becomes this server's identity in the MCP `initialize` handshake
# — it's what a connecting client (e.g. this repo's own `client.py`, or a
# future LangGraph worker) sees when it lists available servers.
mcp_server = MCPServer(
    name="scrutify-compliance",
    version="0.1.0",
    instructions=(
        "Provides Scrutify's internal compliance data and a mock vendor "
        "risk-scoring tool for B2B due-diligence workflows."
    ),
)


# ---------------------------------------------------------------------------
# Resource: resource://compliance/policies
# ---------------------------------------------------------------------------
# A Resource is read-only, addressable data — no arguments, no side effects.
# Returning a `dict` here is deliberate: `MCPServer` serializes any non-str/
# non-bytes return value to JSON automatically (see the `resource()`
# decorator's docstring), so the client always receives well-formed JSON
# without this module needing to call `json.dumps` itself.
#
# This is a MOCK dataset for the Week 5 exercise — standing in for what
# would, in a real deployment, be pulled from an internal policy database
# or document store.
_MOCK_COMPLIANCE_POLICIES = {
    "company": "Scrutify Inc.",
    "policy_set_version": "2026.1",
    "policies": [
        {
            "id": "POL-001",
            "title": "Third-Party Vendor Due Diligence",
            "category": "vendor_risk",
            "summary": (
                "All vendors handling company or customer data must undergo "
                "a risk assessment before contract signature, and annually "
                "thereafter."
            ),
            "severity_if_violated": "high",
        },
        {
            "id": "POL-002",
            "title": "Data Breach Disclosure Requirement",
            "category": "incident_response",
            "summary": (
                "Vendors with a history of data breaches must disclose all "
                "incidents from the trailing 36 months during onboarding."
            ),
            "severity_if_violated": "critical",
        },
        {
            "id": "POL-003",
            "title": "Minimum Encryption Standard",
            "category": "data_security",
            "summary": (
                "Vendors storing company data at rest must use AES-256 "
                "encryption or an equivalent NIST-approved standard."
            ),
            "severity_if_violated": "high",
        },
        {
            "id": "POL-004",
            "title": "Sub-Processor Disclosure",
            "category": "vendor_risk",
            "summary": (
                "Vendors must disclose any sub-processors they share "
                "company data with before those sub-processors are engaged."
            ),
            "severity_if_violated": "medium",
        },
    ],
}


@mcp_server.resource(
    "resource://compliance/policies",
    name="internal_compliance_policies",
    title="Internal Company Compliance Policies",
    description=(
        "Mock dataset of Scrutify's internal compliance policies relevant "
        "to vendor due diligence (data security, breach disclosure, "
        "sub-processor rules)."
    ),
    mime_type="application/json",
)
def get_compliance_policies() -> dict:
    """Return the current internal compliance policy set."""
    return _MOCK_COMPLIANCE_POLICIES


# ---------------------------------------------------------------------------
# Tool: calculate_vendor_risk_score
# ---------------------------------------------------------------------------
# A Tool is a callable action with a declared input schema. Unlike the
# Resource above, a Tool takes arguments the *model* supplies, so those
# arguments need validation — this is the "strict Pydantic schema" the task
# calls for. Two Pydantic mechanisms do that here:
#
#   1. Each parameter is `Annotated[<type>, Field(...)]`. `MCPServer`
#      derives a Pydantic model from the function signature at registration
#      time (via `func_metadata`), so `Field(min_length=..., ...)`
#      constraints are enforced on every incoming `tools/call` request
#      before this function body runs — an empty or 300-character
#      `vendor_name` is rejected by MCP itself, not by an `if` statement
#      here.
#   2. The return type, `VendorRiskScoreResult`, is itself a `BaseModel`.
#      `MCPServer` uses it to advertise a structured *output* schema too
#      (auto-detected from the return annotation), so a calling client
#      knows the exact shape of the result ahead of time instead of having
#      to parse free-text.


class VendorRiskScoreResult(BaseModel):
    """Structured result of a vendor risk assessment."""

    vendor_name: str
    risk_score: int = Field(
        ge=0, le=100, description="0 (no risk) - 100 (critical risk)."
    )
    risk_level: str = Field(description="One of: low, medium, high, critical.")
    breach_history_flagged: bool
    notes: str


def _score_from_vendor_name(vendor_name: str) -> int:
    """Deterministic 0-19 "jitter" derived from the vendor name.

    A mock stand-in for whatever a real implementation would compute from
    actual signals (financial health, security posture, geography). Kept
    deterministic (not `random`) so the same vendor name always yields the
    same score — useful for demos and for writing reproducible tests.
    """
    return sum(ord(char) for char in vendor_name.strip().lower()) % 20


def _risk_level_for(score: int) -> str:
    if score >= 80:
        return "critical"
    if score >= 60:
        return "high"
    if score >= 30:
        return "medium"
    return "low"


@mcp_server.tool(
    name="calculate_vendor_risk_score",
    title="Calculate Vendor Risk Score",
    description=(
        "Compute a mock 0-100 risk score for a third-party vendor, given "
        "whether it has a known data-breach history. Higher is riskier."
    ),
)
def calculate_vendor_risk_score(
    vendor_name: Annotated[
        str,
        Field(
            min_length=1,
            max_length=200,
            description="Legal or common name of the vendor being assessed.",
        ),
    ],
    breach_history: Annotated[
        bool,
        Field(description="True if the vendor has a known prior data breach."),
    ],
) -> VendorRiskScoreResult:
    """Return a mock vendor risk assessment.

    MOCK SCORING LOGIC (not a real risk model): a vendor with a breach
    history starts from a high baseline (65), one without starts from a low
    baseline (15); a small deterministic per-vendor "jitter" (0-19,
    `_score_from_vendor_name`) is added on top and the total is clamped to
    [0, 100]. Good enough to exercise the MCP plumbing end-to-end; a real
    implementation would pull financial, security, and compliance signals
    from actual data sources — plausibly via other MCP Resources/Tools.
    """
    baseline = 65 if breach_history else 15
    risk_score = min(100, baseline + _score_from_vendor_name(vendor_name))

    return VendorRiskScoreResult(
        vendor_name=vendor_name,
        risk_score=risk_score,
        risk_level=_risk_level_for(risk_score),
        breach_history_flagged=breach_history,
        notes=(
            "Prior breach on record — treat as elevated risk pending " "further review."
            if breach_history
            else "No prior breach on record."
        ),
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
# Guarded by `if __name__ == "__main__":` for the same reason `run.py` is
# (see that file's comment): this module gets *imported* by tests and
# tooling without wanting to start the server, and it must behave correctly
# whether it is imported normally or, on some platforms, re-imported by
# machinery like `multiprocessing`'s spawn bootstrap. `client.py` spawns
# this exact file as `python src/mcp_server/server.py`, which is what makes
# `__name__ == "__main__"` true and actually starts the stdio server loop.
if __name__ == "__main__":
    mcp_server.run(transport="stdio")
