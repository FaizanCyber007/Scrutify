"""Pre/post tool-call tracing hook.

Streams a timestamped line to the terminal and to the Streamlit sidebar
every time the agent starts and finishes a tool call, so the user can watch
its multi-hop reasoning happen live instead of waiting on a single opaque
response.
"""

from datetime import datetime
from typing import Any
from uuid import UUID

import streamlit as st
from langchain_core.callbacks import BaseCallbackHandler

TRACE_LOG_KEY = "scrutify_tool_trace"


class ToolTracingCallbackHandler(BaseCallbackHandler):
    """Logs `[PRE-ACTION ...] Starting: <tool>` / `[POST-ACTION ...] Finished`."""

    def __init__(self) -> None:
        super().__init__()
        # on_tool_end only receives `run_id` + `output`, not the tool name,
        # so the name captured at start has to be stashed here, keyed by
        # run_id, for on_tool_end to look back up.
        self._tool_names_by_run: dict[UUID, str] = {}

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
        import threading

        from streamlit.runtime.scriptrunner import (
            add_script_run_ctx,
            get_script_run_ctx,
        )

        if get_script_run_ctx() is None and self.ctx is not None:
            add_script_run_ctx(threading.current_thread(), self.ctx)

        # Terminal — visible in whatever console `streamlit run` was
        # launched from.
        print(line)
        # Sidebar — visible in the running app itself.
        if TRACE_LOG_KEY not in st.session_state:
            st.session_state[TRACE_LOG_KEY] = []
        st.session_state[TRACE_LOG_KEY].append(line)

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        tool_name = serialized.get("name", "unknown_tool")
        self._tool_names_by_run[run_id] = tool_name
        self._record(f"[PRE-ACTION {self._timestamp()}] Starting: {tool_name}")

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        tool_name = self._tool_names_by_run.pop(run_id, "unknown_tool")
        self._record(f"[POST-ACTION {self._timestamp()}] Finished: {tool_name}")
