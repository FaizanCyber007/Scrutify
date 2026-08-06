"""Conversational memory bound to Streamlit's session state.

Display-only bookkeeping (`get_display_history`) plus the shared
`trim_conversation` budget used across the swarm — see that function's
docstring. The swarm's *actual* conversation history is LangGraph's own
`MemorySaver` checkpointer, keyed by `thread_id` (`src/agent/graph.py`);
this module never feeds it directly.
"""

import streamlit as st
from langchain_core.messages import BaseMessage, trim_messages

HISTORY_KEY = "scrutify_display_history"

# Conservative token budget for what actually gets sent to the model each
# turn. Gemini's context window is much larger than this, but a long-running
# chat that keeps accumulating full web-search / document excerpts in tool
# messages can otherwise grow unboundedly — trimming keeps a hard ceiling
# regardless of how long the session runs.
DEFAULT_MAX_HISTORY_TOKENS = 6000


def get_display_history() -> list[dict]:
    """Return the list of {role, content} dicts used to render the chat UI.

    Streamlit reruns the entire script top-to-bottom on every user
    interaction (every widget click, every chat submission). A plain local
    variable would therefore be recreated empty on each rerun. Stashing the
    list in `st.session_state` is what makes it survive those reruns for as
    long as the browser tab's session is alive.
    """
    if HISTORY_KEY not in st.session_state:
        st.session_state[HISTORY_KEY] = []
    return st.session_state[HISTORY_KEY]


def add_user_message(content: str) -> None:
    """Record a user turn in the display log."""
    get_display_history().append({"role": "user", "content": content})


def add_ai_message(content: str) -> None:
    """Record an assistant turn in the display log."""
    get_display_history().append({"role": "assistant", "content": content})


def clear_memory() -> None:
    """Wipe conversation state, e.g. when the user clicks "New chat"."""
    st.session_state[HISTORY_KEY] = []


def trim_conversation(
    messages: list[BaseMessage],
    max_tokens: int = DEFAULT_MAX_HISTORY_TOKENS,
) -> list[BaseMessage]:
    """Trim a message list to the most recent `max_tokens` worth of history.

    Keeps the newest messages (`strategy="last"`) and drops the oldest ones
    once the approximate token count would exceed `max_tokens`, so a very
    long conversation degrades gracefully — the model always sees *some*
    coherent recent context — instead of the request eventually failing
    outright once the model's context window is exceeded.

    Uses LangChain's built-in `"approximate"` token counter (a ~4-chars/token
    heuristic) rather than a real tokenizer, since counting exactly would
    require pinning a tokenizer per model and calling out to it on every
    turn — overkill for a soft safety margin, not a hard billing/quota limit.

    `start_on="human"` matters here: without it, `strategy="last"` can cut
    the window mid-tool-exchange, leaving a `ToolMessage` (or an `AIMessage`
    tool call) as the first surviving message with nothing before it. Gemini
    rejects a request shaped like that. Setting `start_on="human"` makes the
    trimmer keep dropping older messages until the first one it keeps is a
    `HumanMessage`, which always lands on a clean turn boundary.

    `include_system=False` is set for clarity even though `graph.py` never
    stores `SYSTEM_PROMPT` in `state["messages"]` (it prepends it fresh on
    every call) — this list never actually contains a system message, so the
    flag is a no-op today, but makes the trimmer's behavior explicit rather
    than relying on that invariant holding silently.
    """
    return trim_messages(
        messages,
        max_tokens=max_tokens,
        token_counter="approximate",
        strategy="last",
        start_on="human",
        include_system=False,
    )
