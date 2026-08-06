"""LangGraph Week 5 swarm: Supervisor -> {Researcher, Data Analyst} -> Memory.

Replaces the single-agent Planner/Executor loop from Week 4 with a
supervisor-routed multi-agent swarm: a fast Groq-backed Supervisor
(`src/agent/supervisor.py`) reads the conversation and decides, turn by
turn, whether the Researcher or the Data Analyst (`src/agent/workers.py`)
should act next, or whether the request is fully answered. Each worker is
itself a compiled LangGraph ReAct agent, added here as a *subgraph node* —
that's what makes "conversation state shared globally" true: the same
`state["messages"]` list flows into whichever worker runs, and that
worker's own tool calls and reply are appended back onto it before control
returns to the Supervisor, so the next worker (or the Supervisor itself)
sees everything that happened so far, not just its own turn.

WHY THIS GRAPH STAYS SYNCHRONOUS (`.stream()`, not `.astream()`):
  Considered during a performance audit: could tool execution or the
  Supervisor/worker LLM calls run concurrently via `async`/`await`? Two
  reasons this graph deliberately stays sync end-to-end:
  1. `app.py` renders the response with `st.write_stream(stream_agent(...))`,
     a plain synchronous generator consumer — making the graph async would
     mean bridging an event loop into every Streamlit script rerun (each
     one single-threaded and already fighting for the same UI thread), for
     a real risk of subtly breaking the token streaming this file already
     verified works, in exchange for a benefit that doesn't materialize
     here: this app's turns are inherently sequential (Supervisor decides,
     *then* a worker acts, *then* Supervisor decides again — nothing to
     parallelize across that dependency chain), and LangGraph's own
     `ToolNode` already executes multiple simultaneous tool calls within
     one turn concurrently via its internal thread pool regardless of
     whether the tool function itself is `def` or `async def`.
  2. Every tool this swarm uses is either inherently synchronous at its
     core (`python_executor`'s `multiprocessing.Process.join()`,
     `web_search_tool`'s blocking HTTP call) or explicitly bridges an
     async dependency to a sync call *on purpose*
     (`src/tools/mcp_bridge.py`'s `anyio.run(...)` — see that file's own
     "WHY SYNC, NOT ASYNC" note). Converting them to native `async def`
     would not remove that underlying blocking work, only relocate it.
"""

import uuid

import streamlit as st
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph

from src.agent.supervisor import (
    SupervisorRoutingError,
    build_supervisor_router,
    route_next,
)
from src.agent.workers import build_data_analyst_agent, build_researcher_agent
from src.utils.callbacks import ToolTracingCallbackHandler

_RESEARCHER = "Researcher"
_DATA_ANALYST = "Data_Analyst"
_SUPERVISOR = "Supervisor"

# LangGraph's own default recursion limit is 10007 (`langgraph._internal
# ._config.DEFAULT_RECURSION_LIMIT`) — a safety net against a truly infinite
# loop, but far too high to be a *practical* one for a Supervisor <-> Worker
# routing loop backed by rate-limited free-tier keys: a pathological loop
# (the Supervisor and a worker handing control back and forth without ever
# reaching FINISH) would burn thousands of real Groq/Gemini calls — this
# project has already hit both a per-minute Groq rate limit and Gemini's
# 20-requests-*per day* free-tier ceiling in normal use — before this
# "safety net" ever triggered. A much lower explicit limit (see
# `stream_agent`) fails fast instead, at the cost of a legitimate,
# unusually long multi-hop answer needing a rephrase into smaller steps.
_MAX_SWARM_STEPS = 20


class SwarmState(MessagesState):
    """Shared graph state.

    `messages` (inherited from `MessagesState`) is the conversation every
    node reads and appends to. `next_worker` is *not* conversation content
    — it's the Supervisor's latest routing decision, read only by
    `_route_from_supervisor` below to pick the next edge. It never reaches
    a worker's model or the user.
    """

    next_worker: str


def _supervisor_node(router):
    """Build the Supervisor node function, closing over its compiled router.

    On a routing failure that survives `build_supervisor_router()`'s
    retries (see `supervisor.py` — a persistent rate limit or the
    `tool_use_failed`-class error that isn't worth retrying), this ends the
    turn gracefully with a user-facing explanation instead of letting the
    exception propagate and hit `app.py`'s generic `except Exception`
    handler, which would have shown a much less informative
    "Agent error: ..." message.
    """

    def supervisor(state: SwarmState) -> dict:
        try:
            route = route_next(router, state["messages"])
        except SupervisorRoutingError as exc:
            return {
                "messages": [
                    AIMessage(
                        content=(
                            "I'm having trouble reaching the routing model right "
                            f"now ({exc}). Please try again in a moment."
                        )
                    )
                ],
                "next_worker": "FINISH",
            }
        return {"next_worker": route.next_worker}

    return supervisor


def _route_from_supervisor(state: SwarmState) -> str:
    """Conditional-edge function: send control wherever the Supervisor said."""
    next_worker = state["next_worker"]
    if next_worker == "FINISH":
        return END
    return next_worker


def build_agent_graph():
    """Compile the Supervisor -> {Researcher, Data Analyst} routing loop.

    - **Supervisor**: reads the shared conversation and outputs a strict
      `Route` (never free text — see `supervisor.py`), which
      `_route_from_supervisor` turns into an edge to one of the workers or
      to `END`.
    - **Researcher** / **Data_Analyst**: compiled `create_agent` subgraphs
      (`workers.py`), each restricted to its own tools. Added as nodes
      directly (not wrapped), so LangGraph treats them as real subgraphs —
      their internal tool-call/tool-result messages become part of this
      graph's own `messages` state, and (see `stream_agent` below) their
      token-level streaming is visible to the parent's
      `.stream(..., subgraphs=True)` call.
    - **Memory**: a `MemorySaver` checkpointer, unchanged from Week 4 — the
      swarm's shared state persists across turns sharing a `thread_id`.

    After either worker runs, control returns to the Supervisor (not
    `END`), so the loop can continue — e.g. Researcher finds a figure,
    Supervisor routes to Data Analyst to compute with it, Data Analyst
    finishes, Supervisor sees the request is fully answered and outputs
    `FINISH`.
    """
    router = build_supervisor_router()
    researcher = build_researcher_agent(name=_RESEARCHER)
    data_analyst = build_data_analyst_agent(name=_DATA_ANALYST)

    graph = StateGraph(SwarmState)
    graph.add_node(_SUPERVISOR, _supervisor_node(router))
    graph.add_node(_RESEARCHER, researcher)
    graph.add_node(_DATA_ANALYST, data_analyst)

    graph.add_edge(START, _SUPERVISOR)
    graph.add_conditional_edges(
        _SUPERVISOR,
        _route_from_supervisor,
        {_RESEARCHER: _RESEARCHER, _DATA_ANALYST: _DATA_ANALYST, END: END},
    )
    graph.add_edge(_RESEARCHER, _SUPERVISOR)
    graph.add_edge(_DATA_ANALYST, _SUPERVISOR)

    return graph.compile(checkpointer=MemorySaver())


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
    """Yield the final answer's text chunk-by-chunk as a worker generates it.

    The Researcher and Data Analyst are subgraph nodes (see
    `build_agent_graph`), so their own token-level streaming only reaches
    this top-level `.stream()` call with `subgraphs=True` — each yielded
    item is `(namespace, (chunk, metadata))` instead of the single-agent
    graph's `(chunk, metadata)`; `namespace` (a subgraph-path tuple) is
    unused here, but required to unpack the shape correctly.

    `metadata["langgraph_node"] == "model"` is `create_agent`'s own, fixed
    internal node name for the node that calls its chat model (confirmed by
    inspecting a built worker's `.nodes` — NOT "agent", which was the older
    `create_react_agent`'s node name before workers.py migrated off it).
    Filtering on it is what selects "a worker's answer text" while skipping
    both the Supervisor's structured-output call (its node is named
    "Supervisor") and a worker's intermediate tool-selection chunks (still
    node "model", but carrying `tool_call_chunks` instead of visible answer
    text — filtered out the same way the single-agent graph did).

    A `GraphRecursionError` (the Supervisor and a worker handing control
    back and forth without ever reaching `FINISH` — see `_MAX_SWARM_STEPS`)
    ends the turn with an explanation instead of propagating as a raw
    exception up to `app.py`'s generic `except Exception` handler.
    """
    config = {
        "configurable": {"thread_id": thread_id},
        "callbacks": [ToolTracingCallbackHandler()],
        "recursion_limit": _MAX_SWARM_STEPS,
    }
    try:
        for _namespace, (chunk, metadata) in graph.stream(
            {"messages": [{"role": "user", "content": user_input}]},
            config=config,
            stream_mode="messages",
            subgraphs=True,
        ):
            if metadata.get("langgraph_node") != "model":
                continue
            if chunk.tool_call_chunks:
                continue
            text = _extract_text(chunk.content)
            if text:
                yield text
    except GraphRecursionError:
        yield (
            "\n\n_This request needed more back-and-forth between agents "
            f"than expected ({_MAX_SWARM_STEPS} steps) and was stopped to "
            "avoid a runaway loop. Try rephrasing, or breaking it into "
            "smaller questions._"
        )


_GRAPH_KEY = "scrutify_agent_graph"
_THREAD_ID_KEY = "scrutify_thread_id"


def get_agent_graph():
    """Return this session's compiled graph, building it once and caching it.

    Rebuilding on every Streamlit rerun would recreate every chat client
    (Groq for the Supervisor, Gemini for each worker) for no reason and,
    more importantly, would throw away the `MemorySaver` checkpointer
    holding this session's conversation state.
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
