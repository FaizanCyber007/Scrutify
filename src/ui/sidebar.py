"""Sidebar: Knowledge Base (primary action) + collapsible Agent Diagnostics."""

import os
from datetime import datetime

import streamlit as st

from src.agent.supervisor import DEFAULT_SUPERVISOR_MODEL
from src.agent.workers import DEFAULT_WORKER_MODEL
from src.utils.callbacks import render_trace_placeholder

LOG_KEY = "scrutify_diagnostic_logs"
INGESTED_FILES_KEY = "scrutify_ingested_files"
INGESTED_HASHES_KEY = "scrutify_ingested_hashes"
FAILED_UPLOADS_KEY = "scrutify_failed_uploads"


def log_event(message: str) -> None:
    """Append a timestamped line to the diagnostics log shown in the sidebar."""
    if LOG_KEY not in st.session_state:
        st.session_state[LOG_KEY] = []
    timestamp = datetime.now().strftime("%H:%M:%S")
    st.session_state[LOG_KEY].append(f"[{timestamp}] {message}")


def _render_status_row(all_keys_present: bool) -> None:
    status_label = "Connected" if all_keys_present else "No API key"
    status_class = "scrutify-badge-ok" if all_keys_present else "scrutify-badge-warn"
    st.markdown(
        f"""
        <div class="scrutify-status-row">
            <span class="scrutify-status-dot {status_class}"></span>
            <span class="scrutify-status-text">{status_label}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_log_lines(entries: list[str], empty_caption: str, limit: int) -> None:
    if not entries:
        st.caption(empty_caption)
        return
    lines = "".join(
        f'<div class="scrutify-log-entry">{entry}</div>'
        for entry in reversed(entries[-limit:])
    )
    st.markdown(f'<div class="scrutify-log-box">{lines}</div>', unsafe_allow_html=True)


def render_sidebar(all_keys_present: bool, message_count: int) -> list:
    """Render the sidebar and return whatever files are currently selected in
    the uploader widget (caller is responsible for embedding/ingesting them).

    Layout is deliberately upload-first: the file uploader used to sit below
    two potentially long, ever-growing panels (Agent Trace, Logs), which
    pushed it far enough down that using it required scrolling every time.
    Diagnostics are still here, just tucked into a collapsed expander so the
    most common action (upload a document) is immediately visible instead.
    """
    with st.sidebar:
        _render_status_row(all_keys_present)

        st.markdown("#### 📎 Knowledge base")
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=["pdf", "txt", "csv"],
            accept_multiple_files=True,
            key="scrutify_file_uploader",
            label_visibility="collapsed",
        )

        indexed = st.session_state.get(INGESTED_FILES_KEY, [])
        if indexed:
            with st.expander(f"✅ {len(indexed)} document(s) indexed", expanded=False):
                for name in indexed:
                    st.markdown(f"- `{name}`")
        else:
            st.caption("No documents indexed yet — PDF, TXT, or CSV.")

        failed = st.session_state.get(FAILED_UPLOADS_KEY, {})
        if failed:
            with st.expander(
                f"⚠️ {len(failed)} file(s) failed to embed", expanded=False
            ):
                for info in failed.values():
                    st.markdown(f"- `{info['name']}` — {info['error']}")
                st.caption(
                    "Re-upload the file after fixing the issue, or click "
                    "'Clear conversation' to retry."
                )

        if st.button("🗑️  Clear conversation", use_container_width=True):
            st.session_state["_clear_requested"] = True

        st.markdown(
            "<div class='scrutify-sidebar-spacer'></div>", unsafe_allow_html=True
        )

        with st.expander("⚙️ Agent diagnostics & logs", expanded=False):
            worker_model = os.getenv("GEMINI_MODEL", DEFAULT_WORKER_MODEL)
            supervisor_model = os.getenv("GROQ_MODEL", DEFAULT_SUPERVISOR_MODEL)
            st.markdown(f"**Supervisor** &nbsp;·&nbsp; Groq {supervisor_model}")
            st.markdown(f"**Workers** &nbsp;·&nbsp; Gemini {worker_model}")
            st.markdown(f"**Messages exchanged** &nbsp;·&nbsp; {message_count}")

            st.markdown("**Agent trace** (routing + tool actions, live)")
            render_trace_placeholder()

            st.markdown("**Activity log**")
            _render_log_lines(
                st.session_state.get(LOG_KEY, []),
                empty_caption="No activity yet.",
                limit=20,
            )

    return uploaded_files or []
