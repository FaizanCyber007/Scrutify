"""Dark-mode visual theme for the Scrutify Streamlit app."""

import streamlit as st

_CSS = """
<style>
    :root {
        --scrutify-bg: #0e1117;
        --scrutify-surface: #131722;
        --scrutify-border: #232838;
        --scrutify-border-soft: #1f2436;
        --scrutify-text-dim: #8b93a7;
        --scrutify-text-dimmer: #6b7280;
        --scrutify-accent: #7dd3fc;
        --scrutify-accent-2: #a78bfa;
        --scrutify-ok: #4ade80;
        --scrutify-warn: #facc15;
    }

    /* Base colors (background/text/sidebar) come from .streamlit/config.toml's
       [theme] section — Streamlit's native theming applies consistently to
       its own chrome (header, chat input, buttons, uploader) in a way that
       reverse-engineered CSS overrides on internal data-testids can't
       reliably match and tend to break across Streamlit versions. This
       stylesheet only adds the custom, app-specific pieces Streamlit has no
       theme hook for: the gradient title, status pills, and log boxes. */

    /* ---------- Sidebar shell ---------- */

    [data-testid="stSidebar"] {
        border-right: 1px solid var(--scrutify-border);
    }

    [data-testid="stSidebar"] h4 {
        margin: 0.9rem 0 0.5rem 0;
        font-size: 0.95rem;
        color: var(--scrutify-accent);
        letter-spacing: 0.01em;
    }

    [data-testid="stSidebar"] hr {
        margin: 0.6rem 0;
        border-color: var(--scrutify-border-soft);
    }

    .scrutify-sidebar-spacer {
        height: 0.4rem;
    }

    /* ---------- Header (main content) ---------- */

    .scrutify-header {
        display: flex;
        align-items: baseline;
        gap: 0.6rem;
        margin-bottom: 0.2rem;
    }

    .scrutify-header h1 {
        font-size: 2.1rem;
        margin: 0;
        background: linear-gradient(
            90deg, var(--scrutify-accent), var(--scrutify-accent-2)
        );
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .scrutify-subtitle {
        color: var(--scrutify-text-dim);
        margin-bottom: 1.5rem;
        font-size: 0.95rem;
    }

    /* ---------- Status badges / pills ---------- */

    .scrutify-badge {
        display: inline-block;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }

    .scrutify-badge-ok {
        background: rgba(74, 222, 128, 0.15);
        color: var(--scrutify-ok);
        border: 1px solid rgba(74, 222, 128, 0.35);
    }

    .scrutify-badge-warn {
        background: rgba(250, 204, 21, 0.15);
        color: var(--scrutify-warn);
        border: 1px solid rgba(250, 204, 21, 0.35);
    }

    /* Compact connection-status row pinned to the top of the sidebar */
    .scrutify-status-row {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.35rem 0.1rem 0.9rem 0.1rem;
    }

    .scrutify-status-dot {
        width: 0.55rem;
        height: 0.55rem;
        border-radius: 50%;
        flex-shrink: 0;
    }

    .scrutify-status-dot.scrutify-badge-ok {
        background: var(--scrutify-ok);
        box-shadow: 0 0 6px rgba(74, 222, 128, 0.7);
        border: none;
    }

    .scrutify-status-dot.scrutify-badge-warn {
        background: var(--scrutify-warn);
        box-shadow: 0 0 6px rgba(250, 204, 21, 0.7);
        border: none;
    }

    .scrutify-status-text {
        font-size: 0.85rem;
        color: var(--scrutify-text-dim);
        font-weight: 500;
    }

    /* ---------- Diagnostic / trace logs ---------- */

    .scrutify-log-box {
        max-height: 220px;
        overflow-y: auto;
        border: 1px solid var(--scrutify-border-soft);
        border-radius: 8px;
        padding: 0.4rem 0.6rem;
        margin-bottom: 0.5rem;
    }

    .scrutify-log-entry {
        font-family: "SFMono-Regular", Consolas, monospace;
        font-size: 0.75rem;
        color: var(--scrutify-text-dim);
        padding: 0.2rem 0;
        border-bottom: 1px solid var(--scrutify-border-soft);
    }

    .scrutify-log-entry:last-child {
        border-bottom: none;
    }

    /* ---------- File uploader ---------- */

    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background-color: rgba(125, 211, 252, 0.04);
        border: 1.5px dashed var(--scrutify-border);
        border-radius: 10px;
        transition: border-color 0.15s ease;
    }

    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--scrutify-accent);
    }

    /* ---------- Buttons ---------- */

    [data-testid="stSidebar"] .stButton button {
        border-radius: 8px;
        border: 1px solid var(--scrutify-border);
        background-color: transparent;
        transition: border-color 0.15s ease, color 0.15s ease;
    }

    [data-testid="stSidebar"] .stButton button:hover {
        border-color: #f87171;
        color: #f87171;
    }

    /* ---------- Expanders ---------- */

    [data-testid="stSidebar"] [data-testid="stExpander"] {
        border: 1px solid var(--scrutify-border-soft);
        border-radius: 10px;
        background-color: rgba(255, 255, 255, 0.015);
    }

    /* ---------- Chat area ---------- */

    [data-testid="stChatMessage"] {
        border-radius: 12px;
        border: 1px solid var(--scrutify-border);
    }

    .scrutify-empty-state {
        text-align: center;
        color: var(--scrutify-text-dimmer);
        padding: 3rem 1rem;
        font-size: 0.95rem;
        line-height: 1.7;
    }

    .scrutify-empty-state .scrutify-empty-emoji {
        font-size: 2rem;
        display: block;
        margin-bottom: 0.75rem;
    }
</style>
"""


def inject_theme() -> None:
    """Apply Scrutify's dark, glassy visual identity to the current page."""
    st.markdown(_CSS, unsafe_allow_html=True)


def render_header() -> None:
    """Render the branded page title and subtitle."""
    st.markdown(
        """
        <div class="scrutify-header">
            <h1>Scrutify</h1>
            <span class="scrutify-badge scrutify-badge-ok">B2B AGENTIC AI</span>
        </div>
        <div class="scrutify-subtitle">
            Agentic due-diligence copilot — ask questions, upload documents,
            search the web, and run Python, all from one chat.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state() -> None:
    """Render a friendly placeholder in the main chat area before any messages exist."""
    st.markdown(
        """
        <div class="scrutify-empty-state">
            <span class="scrutify-empty-emoji">🔎</span>
            Ask a question, or upload a PDF / TXT / CSV from the sidebar first
            for document-grounded answers.<br>
            Scrutify can also search the live web and run Python for you —
            just ask.
        </div>
        """,
        unsafe_allow_html=True,
    )
