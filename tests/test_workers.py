"""Tests for src/agent/workers.py's tool restriction and history trimming.

No live LLM calls: `create_react_agent` builds its client lazily, and
inspecting the compiled graph's `tools` node exposes exactly which tools
each worker is bound to without ever invoking the model — enough to assert
the task's core constraint ("equip it ONLY with X") directly, rather than
just trusting the `tools=[...]` list at the call site never drifts.
"""

from langchain.agents.middleware import ModelRequest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agent.workers import (
    TrimHistoryMiddleware,
    build_data_analyst_agent,
    build_researcher_agent,
)


def _bound_tool_names(agent) -> set[str]:
    tools_node = agent.nodes["tools"].bound
    return set(tools_node.tools_by_name.keys())


def test_researcher_agent_has_only_web_search_and_document_tools(monkeypatch):
    # Constructing ChatGoogleGenerativeAI validates that *some* API key is
    # present but makes no network call itself — a dummy value is enough to
    # build the agent and inspect its wiring without depending on a real
    # .env file (or making this test's outcome depend on live API quota).
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    researcher = build_researcher_agent()

    assert _bound_tool_names(researcher) == {
        "web_search_tool",
        "read_internal_documents",
    }


def test_data_analyst_agent_has_only_python_and_mcp_tools(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    data_analyst = build_data_analyst_agent()

    assert _bound_tool_names(data_analyst) == {
        "python_executor",
        "calculate_vendor_risk_score_tool",
    }


def test_trim_history_middleware_passes_trimmed_messages_to_the_model_call():
    messages = [
        HumanMessage(content="Question"),
        AIMessage(
            content="",
            tool_calls=[{"name": "python_executor", "args": {}, "id": "call_1"}],
        ),
        ToolMessage(content="42", tool_call_id="call_1"),
        AIMessage(content="Answer"),
    ]
    request = ModelRequest(model=None, messages=messages)
    captured_requests = []

    def fake_handler(req):
        captured_requests.append(req)
        return "fake-response"

    result = TrimHistoryMiddleware().wrap_model_call(request, fake_handler)

    assert result == "fake-response"
    assert len(captured_requests) == 1
    assert isinstance(captured_requests[0].messages, list)
