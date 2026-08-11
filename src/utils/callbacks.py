"""Distributed tracing for the Supervisor/Worker swarm.

One `ToolTracingCallbackHandler` is attached per turn (see
`src/agent/graph.py`'s `stream_agent`) and produces three kinds of log
line, each with its own emoji so the sidebar reads at a glance instead of
as a wall of identical-looking text, streamed live to the terminal and the
sidebar's "Agent trace" panel:

  - `[THINKING HH:MM:SS] 🧠 Researcher is thinking...` — whenever a real LLM
    call starts, for the Supervisor or a worker (see `on_chat_model_start`).
    Uses the dedicated per-model-call hook, not `on_chain_start` — verified
    directly that `on_chat_model_start` fires exactly once per actual model
    invocation, whereas `on_chain_start` fires several times for the same
    logical call (LangGraph wraps one node execution in multiple nested
    internal chains), which would have produced duplicate "thinking" lines.
  - `[ROUTING HH:MM:SS] 🧭 Supervisor delegated to Data_Analyst` — whenever
    the Supervisor's routing decision resolves (see `on_chain_end`).
  - `[ACTION HH:MM:SS] 🐍 Data_Analyst executing python_executor` /
    `... finished python_executor` — whenever a tool call starts/finishes
    inside a worker subgraph, naming exactly which worker owns it (see
    `on_tool_start`/`on_tool_end` and `_agent_from_metadata`), with a
    tool-specific emoji (`_TOOL_EMOJIS`) so "using web search" reads
    differently from "using the Python REPL" at a glance. A call to an
    MCP-backed tool (`src/tools/mcp_bridge.py`) is also tagged "(via MCP)"
    for a plain-text signal in terminals/screen readers that don't render
    emoji distinctions.

WHY A PLACEHOLDER, NOT JUST `st.session_state`:
  Earlier versions of this handler only appended to
  `st.session_state[TRACE_LOG_KEY]`, and the sidebar only reflected new
  entries after `app.py` called `st.rerun()` once the *entire* turn had
  finished — so a long multi-hop swarm run showed nothing in the sidebar
  until it was already over, despite the task explicitly wanting trace
  lines to "stream ... in real-time". Streamlit session-state writes don't
  retroactively update a widget that already rendered earlier in the same
  script run; an `st.empty()` placeholder's `.markdown(...)` *does* update
  in place, even when called later in the same run (including from the
  background thread LangGraph executes node callbacks on — confirmed via
  the same `add_script_run_ctx` mechanism this file already used for
  `print`/session-state writes). `render_trace_placeholder()` creates that
  placeholder; `_record` redraws it on every new line.
"""

import sys
import threading
from datetime import datetime
from typing import Any
from uuid import UUID

import streamlit as st
from langchain_core.callbacks import BaseCallbackHandler

from src.tools.mcp_bridge import MCP_BRIDGE_TOOL_NAMES

TRACE_LOG_KEY = "scrutify_tool_trace"
_TRACE_PLACEHOLDER_KEY = "scrutify_trace_placeholder"
_TRACE_DISPLAY_LIMIT = 30

_THINKING_EMOJI = "🧠"
_ROUTING_EMOJI = "🧭"
_TOOL_EMOJIS = {
    "web_search_tool": "🌐",
    "read_internal_documents": "📄",
    "python_executor": "🐍",
    "calculate_vendor_risk_score_tool": "🛡️",
}
_DEFAULT_TOOL_EMOJI = "🔧"


def render_trace_placeholder() -> None:
    """Create the sidebar's live-updating trace container for this script run.

    Call once per script run, in the exact spot the trace panel should
    appear (see `src/ui/sidebar.py`), before any turn that will attach a
    `ToolTracingCallbackHandler` — the handler looks up this placeholder by
    session-state key and redraws it as new lines arrive, rather than
    waiting for `st.rerun()`.
    """
    st.session_state[_TRACE_PLACEHOLDER_KEY] = st.empty()
    _redraw_trace_placeholder()


def _redraw_trace_placeholder() -> None:
    placeholder = st.session_state.get(_TRACE_PLACEHOLDER_KEY)
    if placeholder is None:
        return
    try:
        entries = st.session_state.get(TRACE_LOG_KEY, [])
        if not entries:
            placeholder.caption("No tool calls yet.")
            return
        lines = "".join(
            f'<div class="scrutify-log-entry">{entry}</div>'
            for entry in reversed(entries[-_TRACE_DISPLAY_LIMIT:])
        )
        placeholder.markdown(
            f'<div class="scrutify-log-box">{lines}</div>', unsafe_allow_html=True
        )
    except Exception:
        # Tracing UI is a diagnostic nicety, not part of the agent loop —
        # a stale/torn-down placeholder (e.g. a Streamlit rerun raced this
        # callback) should never take down the actual conversation turn.
        pass


def _safe_print(line: str) -> None:
    """Print a trace line without crashing on a codepage that can't encode it.

    `print(line)` alone raises `UnicodeEncodeError` on a Windows console
    using a legacy codepage (cp1252 and similar) for any of the emoji this
    module adds to trace lines — reproduced directly, not assumed. Falls
    back to replacing the unencodable characters rather than losing the
    line (or, before `_record` was reordered around this, silently losing
    the *sidebar* update the exception aborted before it ran).
    """
    try:
        print(line)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "ascii"
        print(line.encode(encoding, errors="replace").decode(encoding))


def _agent_from_metadata(metadata: dict[str, Any] | None) -> str:
    """Resolve which agent (Supervisor/Researcher/Data_Analyst) a callback
    event belongs to, from LangGraph's own subgraph-namespace metadata.

    Every node invocation's `metadata["langgraph_checkpoint_ns"]` encodes
    the full subgraph path as `|`-separated `"<node_name>:<run_id>"`
    segments, e.g. a tool call made by the Researcher worker's internal
    `ToolNode` carries `"Researcher:<id>|tools:<id>"` — confirmed by
    directly inspecting real callback events from a compiled swarm graph,
    not assumed from documentation. The *first* segment's node name is
    always the top-level graph's own node (i.e. which worker owns this
    subgraph), regardless of how many internal nodes ("model", "tools",
    ...) the event is nested under. A callback event with no namespace at
    all (nothing nested under a worker subgraph) belongs to the Supervisor.
    """
    if not metadata:
        return "Supervisor"
    namespace = metadata.get("langgraph_checkpoint_ns", "")
    first_segment = namespace.split("|", 1)[0]
    agent_name = first_segment.split(":", 1)[0]
    return agent_name or "Supervisor"


class ToolTracingCallbackHandler(BaseCallbackHandler):
    """Logs `[THINKING ...]` / `[ROUTING ...]` / `[ACTION ...]` lines across
    the swarm — see this module's docstring for the exact format and why it
    exists.
    """

    def __init__(self) -> None:
        super().__init__()
        # `on_tool_end` doesn't reliably receive `metadata` (unlike
        # `on_tool_start` — see the two methods' signatures in
        # `langchain_core.callbacks.BaseCallbackHandler`), so both the tool
        # name AND its owning agent are captured at start time, keyed by
        # `run_id`, for `on_tool_end` to look back up.
        self._tool_calls_by_run: dict[UUID, tuple[str, str]] = {}

        # Capture the Streamlit context so we can inject it into background
        # threads where LangChain might execute callbacks, avoiding "missing
        # ScriptRunContext" warnings. Imported from the public
        # `streamlit.runtime.scriptrunner` package (not the internal
        # `scriptrunner_utils.script_run_context` submodule some versions
        # define this in — that path doesn't exist in every Streamlit
        # release and importing it directly breaks across versions).
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        self.ctx = get_script_run_ctx()

    @staticmethod
    def _timestamp() -> str:
        return datetime.now().strftime("%H:%M:%S")

    def _record(self, line: str) -> None:
        # If running in a background thread without a Streamlit context,
        # inject the one we captured in __init__.
        from streamlit.runtime.scriptrunner import (
            add_script_run_ctx,
            get_script_run_ctx,
        )

        if get_script_run_ctx() is None and self.ctx is not None:
            add_script_run_ctx(threading.current_thread(), self.ctx)

        # Sidebar first, terminal print second — deliberately in this
        # order. Reproduced directly: on a Windows console whose default
        # codepage can't encode emoji (cp1252 etc.), `print(line)` raises
        # `UnicodeEncodeError`. LangChain's callback manager swallows that
        # (logs "Error in ... callback" and moves on), but with the old
        # print-first ordering the exception aborted `_record` before the
        # session-state write ever ran — an emoji that couldn't print to
        # the terminal silently broke the *sidebar* trace too, on every
        # single line, on any such machine. Doing the session-state
        # update first means the sidebar always gets the line regardless
        # of what the terminal's codepage can render; `_safe_print` below
        # then makes the terminal itself resilient too, instead of just
        # reordering around the crash.
        if TRACE_LOG_KEY not in st.session_state:
            st.session_state[TRACE_LOG_KEY] = []
        st.session_state[TRACE_LOG_KEY].append(line)
        st.session_state[TRACE_LOG_KEY] = st.session_state[TRACE_LOG_KEY][
            -_TRACE_DISPLAY_LIMIT:
        ]
        _redraw_trace_placeholder()
        _safe_print(line)

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Log "thinking" the moment a real LLM call starts.

        Deliberately hooked here, not `on_chain_start`: `on_chat_model_start`
        fires exactly once per actual model invocation, confirmed directly
        against a mock swarm run — `on_chain_start` fires several times for
        the same logical call (LangGraph wraps one node execution in nested
        internal chains) and would have produced duplicate lines.
        """
        agent = _agent_from_metadata(metadata)
        self._record(
            f"[THINKING {self._timestamp()}] {_THINKING_EMOJI} {agent} is thinking..."
        )

    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        """Detect the Supervisor's routing decision.

        Only the Supervisor node's own return value has this shape
        (`{"next_worker": ...}`, optionally alongside a `messages` key on
        the graceful-failure path in `graph.py`) — every other node in the
        graph returns a list of messages, a raw `AIMessage`, or a plain
        string, so this check can't misfire on some other node's output.
        Confirmed directly: LangGraph wraps a single logical node execution
        in several nested internal chains, but only the outermost one
        yields the node's actual return value here — the inner wrapper
        chains' `outputs` are never a dict shaped like this.
        """
        if not isinstance(outputs, dict) or "next_worker" not in outputs:
            return
        next_worker = outputs["next_worker"]
        if next_worker == "FINISH":
            self._record(
                f"[ROUTING {self._timestamp()}] {_ROUTING_EMOJI} Supervisor "
                "decided: FINISH"
            )
        else:
            self._record(
                f"[ROUTING {self._timestamp()}] {_ROUTING_EMOJI} Supervisor delegated "
                f"to {next_worker}"
            )

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        tool_name = serialized.get("name", "unknown_tool")
        agent = _agent_from_metadata(metadata)
        self._tool_calls_by_run[run_id] = (tool_name, agent)
        emoji = _TOOL_EMOJIS.get(tool_name, _DEFAULT_TOOL_EMOJI)
        via_mcp = " (via MCP)" if tool_name in MCP_BRIDGE_TOOL_NAMES else ""
        self._record(
            f"[ACTION {self._timestamp()}] {emoji} {agent} executing "
            f"{tool_name}{via_mcp}"
        )

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        tool_name, agent = self._tool_calls_by_run.pop(run_id, ("unknown_tool", "?"))
        emoji = _TOOL_EMOJIS.get(tool_name, _DEFAULT_TOOL_EMOJI)
        via_mcp = " (via MCP)" if tool_name in MCP_BRIDGE_TOOL_NAMES else ""
        self._record(
            f"[ACTION {self._timestamp()}] {emoji} {agent} finished "
            f"{tool_name}{via_mcp}"
        )
