"""Tests for src/utils/callbacks.py's agent-attribution and emoji mapping.

`_agent_from_metadata` is pure and tested directly against the exact
`langgraph_checkpoint_ns` shapes confirmed by inspecting real callback
events from a compiled swarm graph (see the module's own docstring) —
no live LLM call needed. The emoji map is cross-checked against the
actual tools wired into the workers, so a renamed/added tool that forgets
to update `_TOOL_EMOJIS` is a test failure, not a silent "falls back to
the generic wrench emoji" in production.
"""

import io
import sys

from src.memory.vector_store import read_internal_documents
from src.tools.mcp_bridge import calculate_vendor_risk_score_tool
from src.tools.python_repl import python_executor
from src.tools.web_search import web_search_tool
from src.utils.callbacks import (
    _DEFAULT_TOOL_EMOJI,
    _TOOL_EMOJIS,
    _agent_from_metadata,
    _safe_print,
)


def test_agent_from_metadata_with_no_metadata_is_supervisor():
    assert _agent_from_metadata(None) == "Supervisor"
    assert _agent_from_metadata({}) == "Supervisor"


def test_agent_from_metadata_for_a_top_level_supervisor_call():
    # The Supervisor's own model call has a namespace, but it's not nested
    # under any worker subgraph.
    metadata = {"langgraph_checkpoint_ns": "Supervisor:2b603523-c8fb-892f"}
    assert _agent_from_metadata(metadata) == "Supervisor"


def test_agent_from_metadata_for_a_tool_call_inside_a_worker_subgraph():
    # Confirmed shape from a real callback event: a tool call the
    # Researcher's internal ToolNode makes.
    metadata = {
        "langgraph_checkpoint_ns": "Researcher:9adaba39-0c03|tools:6c962dd4-cf8a"
    }
    assert _agent_from_metadata(metadata) == "Researcher"


def test_agent_from_metadata_for_a_model_call_inside_a_worker_subgraph():
    metadata = {
        "langgraph_checkpoint_ns": "Data_Analyst:1683909f-7cb1|model:563bdcaf-3ff9"
    }
    assert _agent_from_metadata(metadata) == "Data_Analyst"


def test_every_real_tool_has_a_specific_emoji_not_the_default():
    real_tool_names = {
        web_search_tool.name,
        python_executor.name,
        calculate_vendor_risk_score_tool.name,
        read_internal_documents.name,
    }
    for tool_name in real_tool_names:
        assert tool_name in _TOOL_EMOJIS, f"{tool_name} has no specific trace emoji"
        assert _TOOL_EMOJIS[tool_name] != _DEFAULT_TOOL_EMOJI


def test_safe_print_does_not_raise_on_emoji_with_a_restrictive_codec(monkeypatch):
    # Reproduces the exact failure found by actually running the tracing
    # handler on this Windows machine: a console using a legacy codepage
    # (cp1252 and similar) raises UnicodeEncodeError on a bare
    # `print(emoji_string)`. `_safe_print` must fall back instead of
    # propagating that exception — which, before this was fixed, aborted
    # `_record` before it ever wrote the line to session_state, silently
    # breaking the *sidebar* trace too, not just the terminal.
    buffer = io.BytesIO()
    restrictive_stdout = io.TextIOWrapper(buffer, encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", restrictive_stdout)

    _safe_print("[ACTION 12:00:00] \U0001f310 Researcher executing web_search_tool")
    restrictive_stdout.flush()

    written = buffer.getvalue().decode("cp1252", errors="replace")
    assert "Researcher executing web_search_tool" in written
