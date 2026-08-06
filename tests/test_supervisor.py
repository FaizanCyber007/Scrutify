"""Tests for src/agent/supervisor.py's routing decision and error handling.

No live Groq call here — `route_next` is tested against a stub router so
the suite stays fast, free, and independent of API keys/quota, matching
this repo's existing testing style (`test_python_repl.py`,
`test_mcp_server.py`, etc. don't hit live LLM APIs either). Live routing
behavior (does the real model pick the right worker) was verified manually
against the actual Groq API while building this feature — see
`supervisor.py`'s module docstring for that comparison.
"""

import groq
import httpx
import pytest
from langchain_core.messages import HumanMessage

from src.agent.supervisor import Route, SupervisorRoutingError, route_next


class _StubRouter:
    """Stands in for `build_supervisor_router()`'s return value."""

    def __init__(self, result_or_exception):
        self._result_or_exception = result_or_exception
        self.received_messages = None

    def invoke(self, messages):
        self.received_messages = messages
        if isinstance(self._result_or_exception, BaseException):
            raise self._result_or_exception
        return self._result_or_exception


def test_route_next_returns_the_router_result():
    router = _StubRouter(Route(next_worker="Researcher"))

    result = route_next(router, [HumanMessage(content="What's the news on Acme?")])

    assert result == Route(next_worker="Researcher")


def test_route_next_prepends_the_system_prompt():
    router = _StubRouter(Route(next_worker="FINISH"))
    human_message = HumanMessage(content="Thanks, that's all I needed.")

    route_next(router, [human_message])

    assert router.received_messages[0].content.startswith("You are a Manager.")
    assert router.received_messages[1] is human_message


def test_route_next_wraps_groq_errors_in_supervisor_routing_error():
    # Simulates the documented `tool_use_failed` failure mode (see
    # supervisor.py's module docstring) surviving `with_retry`'s attempts.
    response = httpx.Response(
        400, request=httpx.Request("POST", "https://example.test")
    )
    groq_exception = groq.BadRequestError(
        message="tool_use_failed", response=response, body=None
    )
    router = _StubRouter(groq_exception)

    with pytest.raises(SupervisorRoutingError):
        route_next(router, [HumanMessage(content="Calculate 2 + 2")])


def test_route_model_only_accepts_the_three_valid_workers():
    with pytest.raises(ValueError):
        Route(next_worker="SomethingElse")

    assert Route(next_worker="Researcher").next_worker == "Researcher"
    assert Route(next_worker="Data_Analyst").next_worker == "Data_Analyst"
    assert Route(next_worker="FINISH").next_worker == "FINISH"
