"""Tests for src/memory/chat_memory.py's context-window trimming."""

from langchain_core.messages import AIMessage, HumanMessage

from src.memory.chat_memory import trim_conversation


def _build_long_conversation(turns: int) -> list:
    messages = []
    for i in range(turns):
        messages.append(
            HumanMessage(content=f"User message {i} with some padding text for length.")
        )
        messages.append(
            AIMessage(content=f"Assistant reply {i} also padded with extra words.")
        )
    return messages


def test_trim_conversation_keeps_most_recent_messages():
    messages = _build_long_conversation(turns=50)

    trimmed = trim_conversation(messages, max_tokens=200)

    assert len(trimmed) < len(messages)
    # The last message in the trimmed list must be the actual last message
    # of the original conversation — trimming keeps the tail, not the head.
    assert trimmed[-1].content == messages[-1].content


def test_trim_conversation_is_a_noop_under_budget():
    messages = _build_long_conversation(turns=2)

    trimmed = trim_conversation(messages, max_tokens=6000)

    assert len(trimmed) == len(messages)
