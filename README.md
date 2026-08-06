# Scrutify

Scrutify is an agentic B2B research copilot: a single Streamlit chat backed
by a LangGraph ReAct agent that can search your uploaded documents, search
the live web, and run Python — chaining all three together across one
question when it needs to. Everything runs on free-tier services (Google
Gemini for chat, a local HuggingFace model for embeddings, DuckDuckGo for
search) — no paid APIs required, and document embedding never touches a
rate-limited API at all.

For *why* things are built the way they are (design decisions, bugs found
and fixed, what was tried and rejected), see [`prompts.md`](prompts.md) —
this file is just the "how do I run and use it" guide.

## What it can do

| Capability | How |
|---|---|
| Answer questions about documents you upload | `.pdf` / `.txt` / `.csv` → chunked → embedded **locally** (HuggingFace `all-MiniLM-L6-v2`, no API calls) → stored in a local Chroma vector DB |
| Search the live web | DuckDuckGo, no API key needed |
| Run Python | for calculations, data wrangling, anything better solved by code than by reasoning in words |
| Chain all three in one answer | e.g. "what's our Q3 revenue per the memo, in EUR at today's rate?" — reads the memo, searches the exchange rate, computes the conversion |
| Remember the conversation | per-session memory via LangGraph's checkpointer, with automatic trimming so long conversations don't blow the model's context window |
| Show its work | a live "Agent Trace" panel + terminal log shows exactly which tool fired and when |

## Concepts covered

Scrutify is a hands-on demonstration of core agentic-AI concepts. Quick
map from concept → where it lives in this repo:

| Concept | Where in Scrutify |
|---|---|
| **Agents vs. chatbots vs. copilots** | A chatbot only replies with text; a copilot assists inside another tool. Scrutify is an *agent*: given a goal, it decides on its own whether it needs a tool, which one, and how many times, before producing a final answer — see the system prompt in `src/agent/graph.py`. |
| **Agent architecture: planner → executor → memory** | `src/agent/graph.py`'s `build_agent_graph()` is a literal LangGraph state machine with a `planner` node (the LLM decides what to do next), an `executor` node (a `ToolNode` that runs whatever tool the planner picked), and a `MemorySaver` checkpointer (memory) that persists conversation state across turns. |
| **Skills (tools/functions)** | `src/tools/python_repl.py`, `src/tools/web_search.py`, `src/memory/vector_store.py`'s `read_internal_documents` — each is a plain Python function decorated with LangChain's `@tool`, giving it a name/description/schema the model can call. |
| **Function calling** | `base_model.bind_tools(TOOLS)` in `graph.py` registers the three skills above with Gemini's native function-calling API (the same tool-calling contract OpenAI-compatible APIs use — a JSON schema per tool, a structured `tool_call` in the model's response). |
| **Hooks: pre/post-action interceptors** | `src/utils/callbacks.py`'s `ToolTracingCallbackHandler` overrides `on_tool_start`/`on_tool_end` to log a `[PRE-ACTION]`/`[POST-ACTION]` line (with timestamp) around every tool call, visible live in the sidebar and the terminal. |
| **Memory types** | *In-context*: `src/memory/chat_memory.py` (session message list + `trim_conversation`'s context-window budget). *Vector*: `src/memory/vector_store.py` (ChromaDB, for document retrieval). *Key-value / persistent*: `src/memory/chat_logger.py` writes each session's full transcript to `chat_log.json` on disk. |
| **Plugins extending the agent** | Web search (`web_search.py`), code execution (`python_repl.py`), file I/O (`document_processor.py` for PDF/TXT/CSV ingestion) — each is a self-contained plugin the planner can invoke. |
| **Multi-step reasoning / ReAct pattern** | The `planner ⇄ executor` loop in `graph.py` *is* ReAct: **Re**ason (planner decides), **Act** (executor runs a tool), observe the result, repeat until no more tool calls are needed. The system prompt explicitly instructs the model to chain multiple tool calls rather than stopping after one. |
| **LangChain (agents & retrieval)** | The whole agent is built on `langchain-core`/`langgraph` primitives (`@tool`, `bind_tools`, `StateGraph`, `ToolNode`) and `langchain-chroma` for retrieval. LlamaIndex isn't used here — LangGraph's explicit state-machine model was a better fit for hand-rolling a visible planner/executor loop than LlamaIndex's higher-level agent abstractions. |
| **Agentic coding tools (Cursor, Windsurf, Claude Code)** | Not part of Scrutify's runtime — these are IDE-integrated coding agents (as opposed to Scrutify, a domain-specific research agent). Scrutify itself was built with Claude Code; see `prompts.md` for the prompt-by-prompt build log that produced it. |

**Note on the web-search skill:** the brief suggests SerpAPI or Brave;
Scrutify uses DuckDuckGo instead (via `langchain_community`'s
`DuckDuckGoSearchRun`) because it needs no API key or billing account at
all, keeping the entire stack runnable on zero paid services.

## Setup

**Requirements:** Python 3.11+, a free [Gemini API key](https://aistudio.google.com/app/apikey).

```bash
python -m venv .venv
# Windows (Git Bash):
source .venv/Scripts/activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
# edit .env and set GEMINI_API_KEY=<your key>
```

## Running it

```bash
python run.py
```

Open the URL it prints (defaults to `http://localhost:8501`). If the
sidebar shows a yellow **"No API key"** badge instead of green
**"Connected"**, double-check `.env` has a real key and restart — `.env` is
only read at startup.

> **Always run `python run.py`, not `streamlit run app.py` directly.**
> `run.py` does two things a plain `streamlit run` doesn't:
> 1. Pre-loads native hash-algorithm DLLs in the true OS main thread —
>    required on Python 3.14 + Windows machines with Application Control
>    policies, which otherwise block the embedding model's first hash call
>    from a background thread.
> 2. Passes `--server.fileWatcherType=none`, which disables Streamlit's
>    file-change watcher. Without this, Streamlit's dev-mode module
>    scanner triggers hundreds of harmless-but-noisy `ModuleNotFoundError:
>    No module named 'torchvision'` tracebacks from `transformers`' lazy
>    import system on every rerun. Trade-off: editing source files no
>    longer auto-reloads the running app — press "R" in the browser (or
>    just restart `run.py`) to pick up code changes.

## Getting the most out of it

**Upload before you ask.** The file uploader is the first thing in the
sidebar. Upload a PDF, TXT, or CSV *before* asking about it — the agent
can only find what's already been embedded into the vector store.

**Be explicit about multi-step questions.** The agent does its own
planning, but a clearly-scoped question gets a more reliable chain of tool
calls than a vague one. Compare:
- Weak: *"tell me about our finances and compare to the market"*
- Strong: *"what was our Q3 revenue per the uploaded memo? Then search the
  web for [Competitor]'s latest reported revenue and tell me which is
  bigger."*

**Ask it to use Python explicitly for anything numeric.** If you want a
calculation done in code (rather than the model doing arithmetic in its
head), say so — e.g. *"use Python to compute..."*. This also gives you a
visibly correct, re-checkable result in the Agent Trace panel.

**Watch the Agent Trace panel.** Expand "⚙️ Agent diagnostics & logs" in
the sidebar to see `[PRE-ACTION]` / `[POST-ACTION]` lines for every tool
call, live, as the agent works through a question. The same lines print to
the terminal you launched `run.py` from.

**Start a fresh thread with "Clear conversation" when changing topics.**
This resets both the visible chat *and* the agent's own memory (not just
the display) — useful when switching to an unrelated question so old
context doesn't bleed into the new answer.

**A tool not firing isn't necessarily a bug.** The model decides for
itself whether a question needs a tool call. If it answers from its own
knowledge instead of searching/checking a document when you expected it
to, try rephrasing more explicitly ("use `read_internal_documents` to
check the uploaded file" / "search the web for this, don't guess").

## Project layout

```
run.py                       Startup wrapper — DLL warmup + launches Streamlit (use this, not `streamlit run`)
app.py                       Streamlit entry point — chat loop, sidebar wiring
src/
  agent/graph.py             LangGraph ReAct engine (Planner -> Executor -> Memory)
  memory/
    chat_memory.py            Display history + context-window trimming (in-context memory)
    vector_store.py           Chroma + local HuggingFace embeddings, read_internal_documents tool
    chat_logger.py            Persists the current session's transcript to chat_log.json
  tools/
    document_processor.py     PDF/TXT/CSV loading + chunking
    python_repl.py            python_executor tool
    web_search.py             web_search_tool
  ui/
    sidebar.py                 Sidebar layout
    theme.py                   Custom CSS (badges, log boxes, empty state)
  utils/callbacks.py          Pre/post tool-call tracing hook
.streamlit/config.toml       Native dark theme (do not fight this with CSS overrides)
prompts.md                    Engineering decision log — read this for "why"
MULTI_HOP_TEST.md             Step-by-step multi-tool test script
```

## Troubleshooting

- **`GEMINI_API_KEY not found` warning stays up** — confirm `.env` (not
  `.env.example`) exists in the project root with a real key, then restart
  the app.
- **A Gemini/model error appears in chat instead of a crash** — this is
  intentional: tool and model failures are caught and surfaced as a chat
  message so the conversation can continue. If it keeps happening for the
  same question, try rephrasing.
- **`429 RESOURCE_EXHAUSTED` when uploading a document** — this means
  something is still routing embeddings through Gemini's API instead of
  the local HuggingFace model; embeddings should never call an external
  API in the current code (`src/memory/vector_store.py`'s `get_embeddings()`
  uses `HuggingFaceEmbeddings` locally). If you see this, check you're on
  the latest code and haven't reverted that file.
- **Chat answers ignore an uploaded file** — confirm it shows under
  "N document(s) indexed" in the sidebar (upload can take a few seconds
  to embed on the very first use, while the embedding model loads).
- **Gemini deprecates the pinned model in the future** — set `GEMINI_MODEL`
  in `.env` to override `src/agent/graph.py`'s `DEFAULT_MODEL` (currently
  `gemini-2.5-flash`) without a code change. See `.env.example` for a
  one-liner that lists every model currently available on your key.
- **Hundreds of `ModuleNotFoundError: No module named 'torchvision'` lines
  in the terminal** — only happens if you launch with
  `streamlit run app.py` directly instead of `python run.py`; the latter
  passes `--server.fileWatcherType=none`, which prevents this entirely.

## Known limitations (by design, for a local prototype)

- `python_executor` has no real sandboxing beyond execution errors being
  caught — don't expose this app to untrusted end users without adding
  container/subprocess isolation first.
- No auto-reload while `run.py` is running (see Setup) — restart to pick
  up code changes.
- Session state (chat history, indexed documents for the running process)
  resets on a hard browser navigation/refresh — this is normal Streamlit
  session behavior, not a bug. Uploaded documents and their embeddings
  persist on disk (`.chroma_db/`) across restarts; only the chat display
  resets.
