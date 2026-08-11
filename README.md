# Scrutify

Scrutify is an agentic B2B research copilot: a Streamlit chat backed by a
LangGraph multi-agent swarm — a Groq-backed Supervisor routes each turn to
one of two specialist workers, a Researcher (web + your uploaded documents)
or a Data Analyst (Python execution + a Model Context Protocol server for
vendor risk scoring) — chaining tool calls and worker hand-offs together
across one question when it needs to. Everything runs on free-tier services
(Google Gemini for the workers, Groq for routing, a local HuggingFace model
for embeddings, DuckDuckGo for search) — no paid APIs required, and document
embedding never touches a rate-limited API at all.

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
| **Agents vs. chatbots vs. copilots** | A chatbot only replies with text; a copilot assists inside another tool. Scrutify is an *agent swarm*: a Supervisor decides, turn by turn, which specialist should act, and each specialist decides on its own whether it needs a tool, which one, and how many times, before handing back control. |
| **Multi-agent orchestration: Supervisor → Workers** | `src/agent/graph.py`'s `build_agent_graph()` is a LangGraph state machine with a `Supervisor` node (`src/agent/supervisor.py` — reads the conversation, outputs a strict routing decision), and two worker nodes (`src/agent/workers.py`) — `Researcher` and `Data_Analyst` — each themselves a compiled ReAct subgraph restricted to its own tools. A `MemorySaver` checkpointer persists the shared conversation state across turns. |
| **Structured output** | The Supervisor must not output free text: `src/agent/supervisor.py`'s `Route` is a Pydantic model (`next_worker: Literal["Researcher", "Data_Analyst", "FINISH"]`) bound via `ChatGroq(...).with_structured_output(Route)`, so every routing decision is schema-validated before it can drive a graph edge. |
| **Model Context Protocol (MCP)** | `src/mcp_server/server.py` is a standalone MCP server (stdio transport) exposing one Resource (mock compliance policies) and one Tool (`calculate_vendor_risk_score`, strict Pydantic input/output schemas). `src/mcp_server/client.py` is the reusable client wrapper; `src/tools/mcp_bridge.py` adapts the MCP tool into a LangChain tool the Data Analyst can call — the same MCP server would work with any other MCP-aware client, not just this one. |
| **Skills (tools/functions)** | `src/tools/python_repl.py`, `src/tools/web_search.py`, `src/memory/vector_store.py`'s `read_internal_documents`, `src/tools/mcp_bridge.py`'s MCP-backed risk-scoring tool — each is a plain Python function decorated with LangChain's `@tool`, giving it a name/description/schema the model can call. |
| **Function calling** | Each worker's `create_react_agent(...)` in `workers.py` binds its restricted tool list to Gemini's native function-calling API (the same tool-calling contract OpenAI-compatible APIs use — a JSON schema per tool, a structured `tool_call` in the model's response). The Supervisor uses the same mechanism on Groq, constrained to a single `Route` schema instead of open-ended tool choice. |
| **Hooks: pre/post-action interceptors** | `src/utils/callbacks.py`'s `ToolTracingCallbackHandler` overrides `on_tool_start`/`on_tool_end` to log a `[PRE-ACTION]`/`[POST-ACTION]` line (with timestamp) around every tool call, visible live in the sidebar and the terminal. |
| **Memory types** | *In-context*: `src/memory/chat_memory.py` (session message list + `trim_conversation`'s context-window budget, also used as each worker's `pre_model_hook` so a long swarm run stays bounded). *Vector*: `src/memory/vector_store.py` (ChromaDB, for document retrieval). *Key-value / persistent*: `src/memory/chat_logger.py` writes each session's full transcript to `chat_log.json` on disk. |
| **Plugins extending the agent** | Web search (`web_search.py`), code execution (`python_repl.py`), file I/O (`document_processor.py` for PDF/TXT/CSV ingestion), MCP-backed risk scoring (`mcp_bridge.py`) — each is a self-contained plugin a worker can invoke. |
| **Multi-step reasoning / ReAct pattern** | Each worker's internal `agent ⇄ tools` loop *is* ReAct: **Re**ason (the worker's model decides), **Act** (its `ToolNode` runs a tool), observe the result, repeat until no more tool calls are needed — then hand control back to the Supervisor, which can route to the *other* worker if the request needs both (e.g. Researcher finds a figure, Data Analyst computes with it). |
| **LangChain (agents & retrieval)** | The whole swarm is built on `langchain-core`/`langgraph` primitives (`@tool`, `bind_tools`, `with_structured_output`, `StateGraph`, `create_react_agent`) and `langchain-chroma` for retrieval. LlamaIndex isn't used here — LangGraph's explicit state-machine model was a better fit for a visible, inspectable Supervisor/Worker routing loop than LlamaIndex's higher-level agent abstractions. |
| **Agentic coding tools (Cursor, Windsurf, Claude Code)** | Not part of Scrutify's runtime — these are IDE-integrated coding agents (as opposed to Scrutify, a domain-specific research agent). Scrutify itself was built with Claude Code; see `prompts.md` for the prompt-by-prompt build log that produced it. |

**Note on the web-search skill:** the brief suggests SerpAPI or Brave;
Scrutify uses DuckDuckGo instead (via `langchain_community`'s
`DuckDuckGoSearchRun`) because it needs no API key or billing account at
all, keeping the entire stack runnable on zero paid services.

## Setup

**Requirements:** Python 3.11+, a free
[Gemini API key](https://aistudio.google.com/app/apikey) (powers the
Researcher/Data Analyst workers), and a free
[Groq API key](https://console.groq.com/keys) (powers the Supervisor's
routing decision).

```bash
python -m venv .venv
# Windows (Git Bash):
source .venv/Scripts/activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
# edit .env and set GEMINI_API_KEY=<your key> and GROQ_API_KEY=<your key>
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
  agent/
    graph.py                  LangGraph swarm (Supervisor -> {Researcher, Data Analyst} -> Memory)
    supervisor.py              Groq-backed Supervisor: Route schema, routing + retry/error handling
    workers.py                  Gemini-backed Researcher/Data Analyst ReAct agents
  mcp_server/
    server.py                  Standalone MCP server (stdio) — compliance policies Resource + risk-scoring Tool
    client.py                  Reusable MCP client wrapper (spawns server.py as a subprocess)
  memory/
    chat_memory.py            Display history + context-window trimming (in-context memory)
    vector_store.py           Chroma + local HuggingFace embeddings, read_internal_documents tool
    chat_logger.py            Persists the current session's transcript to chat_log.json
  tools/
    document_processor.py     PDF/TXT/CSV loading + chunking
    python_repl.py            python_executor tool (isolated worker process, 10s timeout)
    web_search.py             web_search_tool
    mcp_bridge.py              Adapts the MCP risk-scoring tool into a LangChain tool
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
- **`GROQ_API_KEY not found` warning stays up** — same as above but for
  `.env`'s `GROQ_API_KEY` — required for the Supervisor's routing decision;
  without it every turn fails at the first Supervisor call.
- **Gemini deprecates the pinned model in the future** — set `GEMINI_MODEL`
  in `.env` to override `src/agent/workers.py`'s `DEFAULT_WORKER_MODEL`
  (currently `gemini-2.5-flash`) without a code change. See `.env.example`
  for a one-liner that lists every model currently available on your key.
- **Groq deprecates the pinned model, or you hit `tool_use_failed`** — set
  `GROQ_MODEL` in `.env` to override `src/agent/supervisor.py`'s
  `DEFAULT_SUPERVISOR_MODEL`. See that module's docstring for a live
  comparison of current Groq models against the Supervisor's routing task.
- **Hundreds of `ModuleNotFoundError: No module named 'torchvision'` lines
  in the terminal** — only happens if you launch with
  `streamlit run app.py` directly instead of `python run.py`; the latter
  passes `--server.fileWatcherType=none`, which prevents this entirely.

## Known limitations (by design, for a local prototype)

- `python_executor` runs in an isolated `multiprocessing` worker process
  with a 10-second timeout (killed and reported back if exceeded), so a
  hallucinated infinite loop can't hang the app — but it's still not a real
  security sandbox (no filesystem/network isolation). Don't expose this app
  to untrusted end users without adding container-level isolation first.
- `calculate_vendor_risk_score` (via the MCP server) returns a mock score —
  it isn't a real risk model, just enough to exercise the MCP plumbing
  end-to-end.
- No auto-reload while `run.py` is running (see Setup) — restart to pick
  up code changes.
- Session state (chat history, indexed documents for the running process)
  resets on a hard browser navigation/refresh — this is normal Streamlit
  session behavior, not a bug. Uploaded documents and their embeddings
  persist on disk (`.chroma_db/`) across restarts; only the chat display
  resets.
