"""Regression tests for graph.py's Gemini streaming content normalization.

`langchain_google_genai` doesn't always stream a chat chunk's `.content` as
a plain string. Chunks that follow a tool call (observed on the first
chunk of the planner's final answer in a multi-hop run) can arrive as a
list of content blocks instead, e.g.
`[{"type": "text", "text": "...", "extras": {...}}]`, sometimes mixed with
non-text blocks. The original `stream_agent` did `yield chunk.content`
directly, which handed a `list` straight to `st.write_stream` / string
concatenation and raised `TypeError: can only concatenate str (not "list")
to str` — silently breaking every multi-hop streamed answer. Found by
inspecting the raw `(chunk, metadata)` pairs `graph.stream()` actually
yields for a real multi-hop query, not by guessing from the docs.
"""

from src.agent.graph import _extract_text


def test_plain_string_passes_through():
    assert _extract_text("hello") == "hello"


def test_extracts_text_from_content_block_list():
    content = [{"type": "text", "text": "hello", "extras": {"signature": "abc"}}]
    assert _extract_text(content) == "hello"


def test_concatenates_multiple_text_blocks():
    content = [{"type": "text", "text": "foo"}, {"type": "text", "text": "bar"}]
    assert _extract_text(content) == "foobar"


def test_ignores_non_text_blocks():
    content = [
        {"type": "thinking", "thinking": "internal reasoning"},
        {"type": "text", "text": "visible answer"},
    ]
    assert _extract_text(content) == "visible answer"


def test_empty_list_returns_empty_string():
    assert _extract_text([]) == ""


def test_none_returns_empty_string():
    assert _extract_text(None) == ""
