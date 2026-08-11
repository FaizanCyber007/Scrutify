"""Regression tests for trim_conversation's tool-call-safe trimming.

`trim_messages(strategy="last")` without `start_on="human"` can slice a
conversation so the surviving window starts mid-tool-exchange — e.g. with a
`ToolMessage` whose issuing `AIMessage` (the one carrying the matching
`tool_calls` entry) got trimmed away. Gemini's API rejects a request shaped
like that. These tests build a conversation that exceeds the token budget
and mixes Human, AI, AI-with-tool-call, and ToolMessage turns, then assert
the trimmed result always starts on a Human turn and never contains an
orphaned ToolMessage.
"""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.memory.chat_memory import trim_conversation


def _build_conversation_with_tool_calls(turns: int) -> list:
    """Build Human -> AI(tool_call) -> ToolMessage -> AI per turn, with
    enough padding text that many turns exceed a small token budget."""
    padding = "padding word " * 20
    messages = []
    for i in range(turns):
        messages.append(HumanMessage(content=f"User question {i}. {padding}"))
        messages.append(
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "python_executor",
                        "args": {"code": f"print({i})"},
                        "id": f"call_{i}",
                    }
                ],
            )
        )
        messages.append(
            ToolMessage(content=f"Tool result {i}. {padding}", tool_call_id=f"call_{i}")
        )
        messages.append(AIMessage(content=f"Final answer {i}. {padding}"))
    return messages


def test_trimmed_conversation_exceeding_budget_is_actually_trimmed():
    messages = _build_conversation_with_tool_calls(turns=30)

    trimmed = trim_conversation(messages, max_tokens=300)

    assert len(trimmed) < len(messages)


def test_trimmed_conversation_starts_with_human_message():
    messages = _build_conversation_with_tool_calls(turns=30)

    trimmed = trim_conversation(messages, max_tokens=300)

    assert isinstance(trimmed[0], HumanMessage)


def test_trimmed_conversation_never_leaves_an_orphaned_tool_message():
    messages = _build_conversation_with_tool_calls(turns=30)

    trimmed = trim_conversation(messages, max_tokens=300)

    issued_tool_call_ids: set[str] = set()
    for message in trimmed:
        if isinstance(message, AIMessage) and message.tool_calls:
            issued_tool_call_ids.update(call["id"] for call in message.tool_calls)
        if isinstance(message, ToolMessage):
            assert message.tool_call_id in issued_tool_call_ids, (
                f"ToolMessage {message.tool_call_id!r} has no matching "
                "AIMessage tool_call in the trimmed window"
            )


def test_trimmed_conversation_is_a_noop_under_budget():
    messages = _build_conversation_with_tool_calls(turns=1)

    trimmed = trim_conversation(messages, max_tokens=6000)

    assert len(trimmed) == len(messages)
