"""LangGraph ReAct engine: Planner -> Executor -> Memory state machine."""

import os
import uuid

import streamlit as st
from langchain_core.messages import SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.memory.chat_memory import trim_conversation
from src.memory.vector_store import read_internal_documents
from src.tools.python_repl import python_executor
from src.tools.web_search import web_search_tool
from src.utils.callbacks import ToolTracingCallbackHandler

# Configurable via env var so a future Gemini model change doesn't need a
# code edit. `gemini-1.5-pro` was the original default but Google has since
# retired it (confirmed via a live `client.models.list()` call — it no
# longer appears at all). `gemini-2.5-flash` is current, fast, and has a much
# more generous free-tier request quota than the `-pro` tier, which matters
# for a project that must run entirely on free API keys.
DEFAULT_MODEL = "gemini-2.5-flash"

SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are Scrutify, a B2B agentic research assistant. You have three "
        "tools available: `read_internal_documents` (search the user's "
        "uploaded files), `web_search_tool` (search the live web), and "
        "`python_executor` (run Python code for calculations or data "
        "manipulation).\n\n"
        "Many questions require MULTI-HOP reasoning: break the question "
        "into steps, call one tool, read its result, and decide whether "
        "you need another tool call before you can answer. For example: "
        "search the web for a figure, then use `python_executor` to "
        "compute with it; or check an internal document first and use "
        "`web_search_tool` to fill in whatever it didn't cover. Do not "
        "stop after a single tool result if it does not fully answer the "
        "question — chain as many tool calls as you need. Only give a "
        "final answer once you have gathered everything required, and be "
        "explicit about which tools you used and why."
    )
)

TOOLS = [read_internal_documents, python_executor, web_search_tool]


def _build_model() -> ChatGoogleGenerativeAI:
    model_name = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    return ChatGoogleGenerativeAI(model=model_name, temperature=0, max_retries=2)


def _format_tool_error(e: Exception) -> str:
    """LLM-facing message for a failed tool call.

    Fires for ANY exception a tool call raises — most importantly a
    Pydantic validation failure when the LLM hallucinates a tool's input
    shape (wrong argument name, wrong type, missing required field), which
    LangGraph's `ToolNode` would otherwise let propagate and crash the run.
    Returning a `ToolMessage` instead means the planner sees the failure on
    its next turn and can retry with corrected arguments.
    """
    return (
        f"Tool call failed with {type(e).__name__}: {e}. "
        "Re-read the tool's expected arguments and retry with corrected input."
    )


def build_agent_graph():
    """Compile the Planner -> Executor -> Memory LangGraph state machine.

    - **Planner**: the LLM node. Given the full conversation so far, it
      decides whether to answer directly or call one of the three tools.
    - **Executor**: a `ToolNode` that runs whatever tool call(s) the planner
      requested, then hands control back to the planner. This loop (rather
      than a single planner -> executor -> END pass) is what allows
      multi-hop reasoning across several chained tool calls.
    - **Memory**: a `MemorySaver` checkpointer, so the graph's message-state
      persists across invocations sharing the same `thread_id` instead of
      resetting on every call — this is what lets the agent remember
      earlier turns in the same chat session.
    """
    base_model = _build_model()
    tool_model = base_model.bind_tools(TOOLS)

    def planner(state: MessagesState) -> dict:
        # Trim before every call, not just once — a long-running session
        # keeps growing state["messages"], so the budget has to be
        # re-applied each turn rather than assumed to still hold.
        trimmed_history = trim_conversation(state["messages"])
        messages = [SYSTEM_PROMPT, *trimmed_history]

        # We can rely directly on standard tool calling for Gemini.
        # No more Groq-specific tool_choice="required" retry loop needed.
        response = tool_model.invoke(messages)
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("planner", planner)
    graph.add_node("executor", ToolNode(TOOLS, handle_tool_errors=_format_tool_error))

    graph.add_edge(START, "planner")
    graph.add_conditional_edges(
        "planner",
        tools_condition,
        {"tools": "executor", END: END},
    )
    graph.add_edge("executor", "planner")

    return graph.compile(checkpointer=MemorySaver())


def run_agent(graph, user_input: str, thread_id: str) -> str:
    """Send one user message through the graph and return the final reply.

    The `ToolTracingCallbackHandler` is attached per-call (not baked into
    the graph) so every invocation gets a fresh set of PRE/POST-ACTION
    tracing lines.
    """
    config = {
        "configurable": {"thread_id": thread_id},
        "callbacks": [ToolTracingCallbackHandler()],
    }
    result = graph.invoke(
        {"messages": [{"role": "user", "content": user_input}]},
        config=config,
    )
    return result["messages"][-1].content


def _extract_text(content) -> str:
    """Normalize a chat chunk's `.content` into plain text.

    Gemini (via `langchain_google_genai`) doesn't always stream `.content`
    as a plain string: some chunks — observed on the first chunk of a
    response that follows a tool call — arrive as a list of content blocks,
    e.g. `[{"type": "text", "text": "...", "extras": {...}}]`, with
    non-text blocks (thinking/signature metadata) mixed in. Concatenating
    such a list directly (`"" + [...]`) raises `TypeError`, which silently
    broke every multi-hop streamed answer until this was found by
    inspecting the raw chunks LangGraph actually yields, not just the
    non-streaming `.invoke()` path.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


def stream_agent(graph, user_input: str, thread_id: str):
    """Yield the final answer's text chunk-by-chunk as the model generates it.

    Uses LangGraph's `stream_mode="messages"`, which yields `(chunk,
    metadata)` pairs for every token any node's chat model produces —
    including the planner's tool-selection turns, which typically carry
    `tool_call_chunks` and no visible `content`. Those are filtered out so
    only genuine answer text reaches the UI; tool execution itself (the
    executor node) still happens synchronously between planner turns, so a
    multi-hop answer will have a silent gap while a tool runs, then resume
    streaming once the planner responds again.
    """
    config = {
        "configurable": {"thread_id": thread_id},
        "callbacks": [ToolTracingCallbackHandler()],
    }
    for chunk, metadata in graph.stream(
        {"messages": [{"role": "user", "content": user_input}]},
        config=config,
        stream_mode="messages",
    ):
        if metadata.get("langgraph_node") != "planner":
            continue
        if chunk.tool_call_chunks:
            continue
        text = _extract_text(chunk.content)
        if text:
            yield text


_GRAPH_KEY = "scrutify_agent_graph"
_THREAD_ID_KEY = "scrutify_thread_id"


def get_agent_graph():
    """Return this session's compiled graph, building it once and caching it.

    Rebuilding on every Streamlit rerun would recreate the `ChatGoogleGenerativeAI`
    client for no reason and, more importantly, would throw away the
    `MemorySaver` checkpointer holding this session's conversation state.
    """
    if _GRAPH_KEY not in st.session_state:
        st.session_state[_GRAPH_KEY] = build_agent_graph()
    return st.session_state[_GRAPH_KEY]


def get_thread_id() -> str:
    """Return a stable thread id for this browser session's checkpointed memory."""
    if _THREAD_ID_KEY not in st.session_state:
        st.session_state[_THREAD_ID_KEY] = str(uuid.uuid4())
    return st.session_state[_THREAD_ID_KEY]


def reset_thread() -> None:
    """Start a fresh checkpointed thread, orphaning the old conversation state.

    `MemorySaver` has no per-thread delete — the old thread's messages just
    become unreachable once nothing references that `thread_id` again.
    Without calling this, "Clear conversation" only wipes the *display*
    history (`chat_memory.py`); the agent itself, via `get_agent_graph()`'s
    cached graph + `MemorySaver`, would keep silently remembering the
    "cleared" conversation on its next reply since `get_thread_id()` would
    keep returning the same id.
    """
    st.session_state[_THREAD_ID_KEY] = str(uuid.uuid4())
