"""Scrutify — B2B Agentic AI prototype. Streamlit entry point."""

# ---------------------------------------------------------------------------
# Python 3.14 / Windows AppControl workaround — MUST stay at the very top.
#
# Python 3.14 moved several hash algorithms into a native extension module
# (`hashing.pyd`). It is loaded lazily on the first call to a hash function.
# LangChain, google-auth, ChromaDB and langsmith all invoke hash functions,
# but they do so inside `concurrent.futures.ThreadPoolExecutor` worker threads.
# Windows Application Control (AppLocker / WDAC) policies on managed machines
# commonly block DLL loading from non-main threads, producing:
#   "DLL load failed while importing hashing: An Application Control policy
#    has blocked this file."
#
# The fix: force a dummy hash computation here, in the main thread, before
# Streamlit has had a chance to create any thread pools. Once `hashing.pyd`
# is mapped into the process by the main thread, every subsequent load request
# (from any thread) hits the already-loaded module and skips the DLL open —
# so AppControl is never triggered again for the rest of the process lifetime.
# ---------------------------------------------------------------------------
import hashlib as _hashlib

_hashlib.sha256(b"warmup_hashing_dll")  # loads hashing.pyd in the main thread
del _hashlib

import os  # noqa: E402

import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from src.agent.graph import (  # noqa: E402
    get_agent_graph,
    get_thread_id,
    reset_thread,
    stream_agent,
)
from src.memory.chat_logger import clear_chat_log, save_chat_log  # noqa: E402
from src.memory.chat_memory import (  # noqa: E402
    add_ai_message,
    add_user_message,
    clear_memory,
    get_display_history,
)
from src.memory.vector_store import (  # noqa: E402
    ingest_documents,
    is_already_ingested,
    load_ingested_registry,
    register_ingested_file,
)
from src.tools.document_processor import DocumentProcessor, content_hash  # noqa: E402
from src.ui.sidebar import (  # noqa: E402
    FAILED_UPLOADS_KEY,
    INGESTED_FILES_KEY,
    INGESTED_HASHES_KEY,
    log_event,
    render_sidebar,
)
from src.ui.theme import inject_theme, render_empty_state, render_header  # noqa: E402

load_dotenv()

st.set_page_config(
    page_title="Scrutify",
    page_icon="🕵️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()
render_header()

gemini_key_present = bool(os.getenv("GEMINI_API_KEY"))
groq_key_present = bool(os.getenv("GROQ_API_KEY"))
# The Week 5 swarm needs both: Gemini powers the Researcher/Data Analyst
# workers, Groq powers the Supervisor's routing decision (see
# src/agent/graph.py). Missing either one means every turn would fail at
# some point in the graph, so the chat input stays gated on both rather
# than just Gemini as in the single-agent Week 4 version.
required_keys_present = gemini_key_present and groq_key_present

# ---------------------------------------------------------------------------
# Boot: restore persisted knowledge base into session state
# ---------------------------------------------------------------------------
# On every fresh page load (new browser session or full restart) the
# session_state starts empty, but the ChromaDB + registry on disk may already
# contain documents from previous sessions. Read them back so the sidebar
# "Knowledge base" panel is populated immediately — the user should never see
# "No documents indexed yet" for files they already uploaded in a prior run.
if (
    INGESTED_FILES_KEY not in st.session_state
    or INGESTED_HASHES_KEY not in st.session_state
):
    registry = load_ingested_registry()
    st.session_state[INGESTED_FILES_KEY] = registry["files"]
    st.session_state[INGESTED_HASHES_KEY] = set(registry["hashes"])

# ---------------------------------------------------------------------------
# Handle "Clear conversation" request
# ---------------------------------------------------------------------------
if st.session_state.get("_clear_requested"):
    clear_memory()
    # Also start a fresh LangGraph checkpoint thread — otherwise the agent's
    # own MemorySaver-backed memory would keep the "cleared" conversation
    # and quietly reuse it on the next turn, even though the display history
    # (chat_memory.py) is now empty.
    reset_thread()
    # Also forget failed uploads, giving the user an explicit way to retry
    # a file that failed (e.g. after a bug fix) without restarting the app.
    st.session_state[FAILED_UPLOADS_KEY] = {}
    st.session_state["_clear_requested"] = False
    # Remove the chat log when the conversation is cleared so the file always
    # reflects the most recent session — not a mixture of two conversations.
    clear_chat_log()
    log_event("Conversation cleared by user.")

history = get_display_history()
uploaded_files = render_sidebar(
    all_keys_present=required_keys_present, message_count=len(history)
)

ingested_names = st.session_state.setdefault(INGESTED_FILES_KEY, [])
ingested_hashes = st.session_state.setdefault(INGESTED_HASHES_KEY, set())
failed_uploads = st.session_state.setdefault(FAILED_UPLOADS_KEY, {})

# ---------------------------------------------------------------------------
# Embed newly uploaded files
# ---------------------------------------------------------------------------
# Dedupe by content hash, not filename. If a previously failed upload is selected
# again, clear its failure entry so the newly updated embedding model can try it.
hashed_uploads = [(f, content_hash(f)) for f in uploaded_files]
for f, h in hashed_uploads:
    if h in failed_uploads:
        del failed_uploads[h]

new_files = [(f, h) for f, h in hashed_uploads if not is_already_ingested(h)]
if new_files:
    processor = DocumentProcessor()
    for uploaded, file_hash in new_files:
        with st.spinner(f"Embedding '{uploaded.name}'..."):
            try:
                chunks = processor.process(uploaded)
                chunk_count = ingest_documents(chunks)
                # Persist to disk registry AND mirror into session_state.
                register_ingested_file(uploaded.name, file_hash)
                log_event(f"Ingested '{uploaded.name}' ({chunk_count} chunks).")
            except Exception as exc:  # surfaces bad/corrupt uploads instead
                # of crashing the whole app on one unreadable file. Recorded
                # by hash (not just logged) so it's excluded from `new_files`
                # on the next rerun instead of retrying forever.
                failed_uploads[file_hash] = {"name": uploaded.name, "error": str(exc)}
                st.sidebar.error(f"Failed to process '{uploaded.name}': {exc}")
                log_event(f"Failed to ingest '{uploaded.name}': {exc}")
    # Refresh the sidebar's "indexed documents" / "failed" lists immediately
    # rather than waiting for the next unrelated rerun.
    st.rerun()

if not required_keys_present:
    missing = []
    if not gemini_key_present:
        missing.append(
            "**GEMINI_API_KEY** (Researcher/Data Analyst workers) — free key at "
            "https://aistudio.google.com/app/apikey"
        )
    if not groq_key_present:
        missing.append(
            "**GROQ_API_KEY** (Supervisor routing) — free key at "
            "https://console.groq.com/keys"
        )
    st.warning(
        "**Missing API key(s).** Scrutify's Week 5 swarm needs both a Gemini "
        "and a Groq key to run.\n\n"
        + "\n".join(f"- {m}" for m in missing)
        + "\n\nCopy `.env.example` to `.env`, set the key(s) above, and "
        "restart the app.",
        icon="⚠️",
    )

if not history:
    render_empty_state()

for message in history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input(
    (
        "Ask Scrutify anything..."
        if required_keys_present
        else "Add the missing API key(s) to enable chat"
    ),
    disabled=not required_keys_present,
)

if user_input:
    add_user_message(user_input)
    log_event(f"User message received ({len(user_input)} chars).")
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        try:
            graph = get_agent_graph()
            with st.spinner("Thinking..."):
                # st.write_stream renders each chunk as it arrives (a
                # typing effect) instead of blocking on the full reply, and
                # returns the fully concatenated text once the generator
                # is exhausted.
                response_text = st.write_stream(
                    stream_agent(graph, user_input, thread_id=get_thread_id())
                )
        except Exception as exc:  # a Gemini/tool failure shouldn't crash the
            # whole app — surface it as the assistant's reply so the
            # conversation can continue.
            response_text = f"Agent error: {exc}"
            st.markdown(response_text)
            log_event(f"Agent invocation failed: {exc}")

    add_ai_message(response_text)
    log_event("Agent response returned.")

    # Persist the full conversation to chat_log.json so it survives browser
    # tab closes and app restarts. Written after every AI reply so the file
    # is always up-to-date with the most recent exchange.
    save_chat_log(get_display_history())

    # Rerun so the sidebar's live Agent Trace panel reflects the PRE/POST
    # -ACTION lines the callback hook just recorded, instead of waiting for
    # the next unrelated interaction.
    st.rerun()
