# Scrutify — Architectural Decision Log

This log is organized by the prompt that drove each phase of work, in the
order they were given. Each section documents what was built, why, what
broke, and what was verified — not just what was asked.

---

## Prompt 1 — Infrastructure & Memory

**Ask:** stand up the project skeleton — environment config, conversational
memory, and a base chat UI — so later phases can layer agent/tool-calling
logic on top without touching the foundation.

**Stack decisions:**

- **Streamlit** for the UI. For a B2B prototype, we need to iterate on the
  chat experience fast and demo it without building a separate frontend.
  Streamlit's re-run-on-interaction model trades some UI control for
  development speed, which is the right trade for a prototype.
- **Groq (Llama-3) via `langchain-groq`** for inference. Groq's LPU inference
  is fast enough to make tool-calling agent loops feel responsive in a live
  demo, and it has a free tier — satisfying the "no paid APIs" constraint
  while still giving us a model capable of reliable tool calling.
- **LangChain** as the orchestration layer, since `langchain-groq` gives us a
  drop-in `ChatGroq` chat model and we'll want LangChain's agent/tool
  abstractions in later phases.
- **Modular layout** (`src/ui/`, `src/memory/`, `src/agent/`) so the UI layer,
  conversational memory, and (future) agent/tool logic stay independently
  testable instead of accumulating in one `app.py`.
- **`black` + `flake8`** for formatting/linting, per project constraint
  (`ruff` is blocked).

**Deliverables:**

- `requirements.txt` — `streamlit`, `langchain`, `langchain-groq`,
  `python-dotenv`, `black`, `flake8`.
- `.env.example` — documents the required `GROQ_API_KEY`.
- `src/memory/chat_memory.py` — initializes conversational memory bound to
  `st.session_state`, so history survives Streamlit's re-run-on-every-
  interaction behavior.
- `app.py` — dark-mode Streamlit shell with a sidebar for "Agent Diagnostics
  & Logs" and a main chat area. Surfaces a graceful warning if
  `GROQ_API_KEY` is missing instead of crashing.

**Not yet in scope:** actual agent/tool-calling logic (`src/agent/`), Groq
model wiring beyond key detection. That's later prompts.

### Correction: `langchain.memory` is gone in LangChain 1.x

The pinned `langchain` version resolved to 1.3.14, which removed the legacy
`langchain.memory` module (`ConversationBufferMemory` and friends) as part
of LangChain's v1.0 rewrite — that API is 0.x-era. The current pattern is to
manage conversation history as a plain list of `langchain_core.messages`
objects (`HumanMessage` / `AIMessage`).

`src/memory/chat_memory.py` was updated to store that list directly in
`st.session_state` instead of wrapping it in `ConversationBufferMemory`. The
public functions (`get_memory`, `add_user_message`, `add_ai_message`,
`clear_memory`) and the Streamlit-persistence behavior are unchanged — only
the underlying data structure is.

---

## Prompt 2 — Skills & Plugins

**Ask:** give the (future) agent tools to ground its answers in the user's
own documents and to run code, instead of relying purely on the LLM's
parametric knowledge and arithmetic.

**Local Vector Search (ChromaDB + HuggingFace embeddings):**

- **`src/tools/document_processor.py`** — `DocumentProcessor` loads an
  uploaded `.pdf` (`PyPDFLoader`) or `.txt` (`TextLoader`) file and splits it
  with `RecursiveCharacterTextSplitter` (`chunk_size=1000`,
  `chunk_overlap=200` by default). The overlap matters because a chunk
  boundary can fall in the middle of a sentence that defines a key term or a
  clause that only makes sense with what precedes it — overlapping chunks
  means the cut point doesn't destroy context that a similarity search would
  otherwise need.
- **`src/memory/vector_store.py`** — a local, disk-persisted `Chroma`
  collection (`./.chroma_db`) using the free
  `sentence-transformers/all-MiniLM-L6-v2` model via `HuggingFaceEmbeddings`
  — no paid embedding API, and documents survive app restarts, not just the
  browser session. Exposes `ingest_documents()` for writing chunks in, and a
  `@tool`-decorated `read_internal_documents(query)` with a docstring
  written specifically to tell the LLM *when* to reach for it (uploaded
  files / internal content) versus when not to (general knowledge).
- **Integration package note:** `langchain`'s own `Chroma` wrapper now lives
  in the separate `langchain-chroma` package (not bundled with `chromadb` or
  core `langchain`) — added to `requirements.txt` alongside `chromadb`.

**Code Execution Plugin:**

- **`src/tools/python_repl.py`** — wraps `langchain_experimental`'s
  `PythonREPL` as a `@tool` named `python_executor`. `PythonREPL.run()`
  already catches exceptions from the executed code internally and returns
  `repr(exception)` rather than raising, so a syntax error from the LLM
  comes back as text the LLM can read and retry from, instead of crashing
  the app; a `timeout=15s` is passed so a runaway/infinite-loop snippet gets
  killed rather than hanging the whole session, and the outer call is still
  wrapped in `try/except` in case the execution harness itself fails.
- **Security trade-off, noted explicitly in the module docstring:**
  `PythonREPL` executes via `exec()` with no real sandboxing — no
  filesystem/network isolation, just a separate worker process when a
  timeout is set. Accepted here because this is a local, single-user
  prototype with no paid sandboxed-execution service available; flagged as
  something that would need real isolation (container/subprocess with
  resource limits) before ever facing untrusted end users.

**UI:** `app.py`'s sidebar (`src/ui/sidebar.py`) gained a file uploader
(`.pdf`/`.txt`, multiple files) under "Knowledge Base". New files are
diffed against an `st.session_state` list of already-ingested filenames so
re-running the script doesn't re-embed the same file; each new file is
processed inside `st.spinner(...)` so the UI shows embedding is in
progress, and the app calls `st.rerun()` once ingestion finishes so the
sidebar's "indexed documents" list updates immediately rather than on the
next unrelated interaction.

**Not yet in scope:** actually wiring `read_internal_documents` and
`python_executor` into an agent's tool-calling loop — the tools exist and
are independently tested, but nothing calls them from the chat flow yet.
That's the next prompt.

---

## Prompt 3 — Agent Assembly & Hooks

**Ask:** replace the placeholder chat with a real tool-calling agent, add a
third skill (live web search), and make the agent's reasoning observable
instead of a black box.

**Correction: `llama3-70b-8192` is decommissioned.** Groq deprecated
`llama3-70b-8192` (and `llama3-8b-8192`) on 2025-05-31 in favor of
`llama-3.3-70b-versatile` — see
[Model Deprecation — GroqDocs](https://console.groq.com/docs/deprecations)
and [Llama3-70B-8192 — GroqDocs](https://console.groq.com/docs/model/llama3-70b-8192).
`src/agent/graph.py` uses `llama-3.3-70b-versatile` as `DEFAULT_MODEL`,
overridable via a `GROQ_MODEL` env var so a future Groq model change is a
config edit, not a code edit.

**Web Search Skill (`src/tools/web_search.py`):**

- Wraps `langchain_community`'s `DuckDuckGoSearchRun` as a `@tool` named
  `web_search_tool`, with a strict Pydantic `WebSearchInput` schema
  (`query: str`, 1–400 chars) instead of a loose untyped string argument.
- **Dependency correction:** the `duckduckgo-search` PyPI package was
  renamed upstream to `ddgs`, and `langchain_community`'s wrapper now
  imports `from ddgs import DDGS` directly — installing `duckduckgo-search`
  alone raised `ModuleNotFoundError: No module named 'ddgs'` at runtime.
  Added `ddgs` to `requirements.txt` alongside `duckduckgo-search`.
- Also caught a Prompt 2 gap while touching `requirements.txt`:
  `langchain-chroma` (needed for the `Chroma` import in
  `src/memory/vector_store.py`) had been installed into the venv but never
  actually added to `requirements.txt` — fixed now.

**Pre/Post Tracing Hook (`src/utils/callbacks.py`):**

- `ToolTracingCallbackHandler` overrides `on_tool_start` and `on_tool_end`,
  printing to the terminal and appending to
  `st.session_state["scrutify_tool_trace"]` (read live by the sidebar's
  "Agent Trace" panel) in the format
  `[PRE-ACTION HH:MM:SS] Starting: <tool_name>` /
  `[POST-ACTION HH:MM:SS] Finished: <tool_name>`.
- **API detail:** `BaseCallbackHandler.on_tool_end` only receives `run_id`
  and `output` — not the tool name. The handler stashes
  `run_id -> tool_name` in a dict during `on_tool_start` and pops it back
  out in `on_tool_end`, since that's the only reliable way to name the
  tool that just finished.

**LangGraph ReAct Engine (`src/agent/graph.py`) — Planner -> Executor -> Memory:**

- **Planner** — an LLM node (`ChatGroq(model=DEFAULT_MODEL).bind_tools(...)`)
  that reads the full conversation and decides whether to answer directly
  or call one of the three tools (`read_internal_documents`,
  `python_executor`, `web_search_tool`).
- **Executor** — a `ToolNode` that runs whatever tool call(s) the planner
  requested, then routes back to the planner (not `END`) — this loop, not
  a single planner→executor→done pass, is what allows chained, multi-hop
  tool use across a single question.
- **Memory** — a `MemorySaver` checkpointer keyed by a per-session
  `thread_id`, so the graph's message state persists across turns instead
  of resetting on every call, without needing a separate memory module —
  LangGraph's checkpointing replaces what `chat_memory.py` did for the
  placeholder loop, for messages that flow through the agent.
- **System prompt** explicitly instructs the model to break multi-part
  questions into sequential tool calls (e.g. search the web for a figure,
  then hand it to `python_executor`) and not stop at the first tool result
  if the question isn't fully answered yet.
- The graph and its `MemorySaver` are built once per Streamlit session
  (`get_agent_graph()`, cached in `st.session_state`) — rebuilding on every
  rerun would silently wipe the conversation memory each time.

**Wiring:** `app.py`'s chat handler now calls `run_agent(graph, user_input,
thread_id)` inside `st.spinner("Thinking...")` instead of returning the
placeholder, with a `try/except` around the call so a Groq/tool failure
becomes a visible error message in the chat instead of crashing the app.
`st.rerun()` is called after each turn so the sidebar's Agent Trace panel
reflects that turn's PRE/POST-ACTION lines immediately.

**Not yet in scope:** streaming token-by-token output (the agent's full
reply is returned in one shot, not streamed); this is acceptable for a
prototype but would improve perceived latency in a real product.

---

## Prompt 4 — Advanced Agent Resiliency & UX ("Week 4 Polish")

**Ask:** research what distinguishes a "basic" single agent from an
"enterprise-grade" one, and implement at least 3 advanced improvements —
explicitly excluding MCP, multi-agent/supervisor routing, and sub-agents
(reserved for a later week).

**Goal:** close the gap between a ReAct agent that works on the happy path
and one that stays alive when something goes wrong or the conversation runs
long. The answer that shaped this pass: failure handling that keeps the
*same turn* alive instead of aborting it, perceived latency, bounded growth
of anything unbounded (context, uploaded file types), and being honest in
the docs about what's proven vs. assumed.

### 1. Agent resiliency: tool-error self-correction (`src/agent/graph.py`)

**What:** the `executor` `ToolNode` now passes a custom
`handle_tool_errors=_format_tool_error` instead of relying on LangGraph's
default.

**Why this matters — researched, not assumed:** inspecting LangGraph's
`ToolNode` source (`_execute_tool_sync` in `langgraph.prebuilt.tool_node`)
showed the *default* `handle_tool_errors` value only gracefully handles
`ToolInvocationError` (Pydantic argument-validation failures) — any other
exception type a tool raises is re-raised and would propagate out of
`graph.invoke()`/`graph.stream()` uncaught, ending that turn abruptly rather
than letting the LLM see the failure and retry. Passing a plain callable
annotated `e: Exception` makes `ToolNode` catch *any* exception and turn it
into a `ToolMessage` fed back to the planner, so a hallucinated/misnamed
tool argument, a call to a nonexistent tool name, or an unexpected exception
from inside a tool all become a normal turn in the conversation rather than
an app-level crash.

**Verified without a Groq key:** built a standalone 1-node graph with the
real `python_executor` tool and a hand-constructed `AIMessage` containing a
deliberately wrong argument name — confirmed the run completes and returns
a `ToolMessage` with an actionable error instead of raising. Repeated with a
completely nonexistent tool name — same graceful result.

### 2. UX: token-by-token streaming (`src/agent/graph.py`, `app.py`)

**What:** added `stream_agent()`, which iterates `graph.stream(...,
stream_mode="messages")` — LangGraph's per-token streaming mode — and
yields only the planner node's actual answer text, filtering out chunks
that belong to a tool-calling turn. `app.py` calls
`st.write_stream(stream_agent(...))` instead of `run_agent(...)` +
`st.markdown(...)`, so the reply types out live instead of appearing as one
block after a long wait.

**Why:** waiting silently on a multi-hop answer (several tool calls chained
together) is the single biggest perceived-latency problem a basic agent
has.

**Verified / not verified at the time:** confirmed the exact
`(AIMessageChunk, metadata)` shape and filter logic using a fake streaming
chat model, but could not fully verify the interleaved tool-call case
without a real Groq key. **This was verified live in Prompt 5** — see
below.

### 3. Expanded file support: `.csv` (`src/tools/document_processor.py`, `src/ui/sidebar.py`)

**What:** added `CSVLoader` to the loader map (`.pdf` / `.txt` / `.csv`),
one `Document` per row.

**Scope note:** rows are retrieved via vector similarity search like any
other document chunk; there is no shared, in-memory DataFrame that
`python_executor` can operate on directly. That would be a further,
separate feature.

**Verified:** fed a fake uploaded `.csv` (3 rows) through
`DocumentProcessor.process()` — confirmed 3 `Document`s, correct
`row: value` formatting, and `source` metadata preserved.

### 4. Context window management (`src/memory/chat_memory.py`, `src/agent/graph.py`)

**What:** added `trim_conversation()` using LangChain's `trim_messages(...,
token_counter="approximate", strategy="last")`. Default budget:
`DEFAULT_MAX_HISTORY_TOKENS = 6000`. Wired into `graph.py`'s `planner` node,
re-applied every turn.

**Important architecture correction found while implementing this:**
`chat_memory.py`'s own `get_memory()` list is **not** what the live agent
reads — since Prompt 3, the real conversation state is LangGraph's own
`MessagesState`, persisted via `MemorySaver`. `get_memory()` /
`add_user_message()` / `add_ai_message()` only drive the **display**
history; trimming *only* that list would have done nothing to prevent a
Groq token-limit error. The trimming *function* lives in `chat_memory.py`
(a reasonable place for a message-list utility), but the actual
*application* of it is inside `graph.py`'s `planner`, where the real risk
is.

**Verified:** built a 100-message fake conversation and confirmed
`trim_conversation()` reduces it to the most recent messages that fit
within the token budget.

---

## Prompt 5 — Live Verification Pass (real `GROQ_API_KEY`)

**Ask:** check whether everything built so far actually works with a real
key, and fix anything that doesn't.

Everything through Prompt 4 had only ever been tested with tools mocked or
with no key at all (chat disabled). Once a real key was added, live
end-to-end testing surfaced several real bugs that no amount of
import-checking or mocked testing would have caught. All were found and
fixed in this pass; nothing here was guessed — each fix was verified
against the actual failure before being considered done.

### Bug 1 (critical): the entire RAG pipeline was silently broken

`langchain-huggingface`'s `HuggingFaceEmbeddings` imports
`sentence_transformers` at call time — a dependency that was never
actually installed. Prompt 2 only ever checked that
`from langchain_huggingface import HuggingFaceEmbeddings` succeeded (an
import check), never that constructing the class actually worked, so this
went unnoticed for two full prompts. Fixed by installing
`sentence-transformers` and adding it to `requirements.txt`.

**Lesson:** an import succeeding is not evidence a dependency is usable —
construct/call the thing before considering it verified.

### Bug 2 (critical): Groq rejects a subset of tool-calling generations outright

Asking a live-key question that needed `read_internal_documents` failed
every time with:
```
groq.BadRequestError: Error code: 400 - {'error': {'message': "Failed to
call a function...", 'code': 'tool_use_failed', 'failed_generation':
'<function=read_internal_documents{"query": "..."}</function>'}}
```
Llama-3.3-70b-versatile, via Groq, sometimes emits its own native
pseudo-XML function-call syntax instead of the JSON tool-calling format
Groq's API expects — and Groq's server rejects the malformed attempt with
an HTTP 400 raised straight out of the chat model call, before any
`AIMessage`/`ToolMessage` exists. This happens *inside* `model.invoke()` in
the planner, so none of the `ToolNode` resiliency work from Prompt 4 helps
here.

Bisected the actual trigger empirically rather than guessing:
- A short tool docstring, single tool bound: succeeds reliably (3/3
  queries).
- The *original* long `read_internal_documents` docstring, single tool
  bound: fails 100% reproducibly (confirmed via 3 retries — not sampling
  noise).
- **Any 2+ tools bound together with `tool_choice="auto"`**, regardless of
  how short every docstring is: fails for this class of query. This is a
  Groq/Llama tool-*selection* reliability limitation when there's genuine
  ambiguity between multiple candidate tools, not a prompt-engineering
  problem on our side — matches externally reported issues
  ([agno-agi/agno#4090](https://github.com/agno-agi/agno/issues/4090),
  Groq community forum reports of `tool_use_failed` on Llama models).

**Fixes applied (both real, both needed):**
1. Shortened `read_internal_documents`'s docstring (`src/memory/vector_store.py`).
2. Added a **tiered fallback** in `graph.py`'s `planner`:
   - Tier 1: `tool_choice="auto"` (the normal path).
   - Tier 2 (on `tool_use_failed`): retry once with `tool_choice="required"`
     forced on the *same* multi-tool binding — empirically resolves most of
     these cases (verified: the exact failing "internal memo" query that
     400'd on tier 1 succeeded on tier 2 and returned the correct
     `$482,000` figure).
   - Tier 3 (if tier 2 *also* 400s): give up on tools for that turn and
     answer in plain text via the un-bound base model. Never crashes the
     app.

   Constraint respected: `tool_choice="required"` is **only** used as a
   one-shot retry, never as the model driving the loop — binding it as the
   default would force a tool call on every planner turn forever, since
   `tools_condition` only routes to `END` when the latest message has zero
   tool calls, silently turning the graph into an infinite loop.

**Verified after the fix:** the internal-memo RAG query now succeeds
end-to-end. A full multi-hop query chaining all three tools in one turn
(internal memo → live USD/EUR rate via web search → `python_executor`
conversion) succeeded with `tool_choice="auto"` alone, no fallback needed,
and streamed 81 chunks of visible answer text — confirming streaming,
multi-hop chaining, and the tracing hooks all work together on a real key.
This is also the live confirmation that Prompt 4's streaming item works
end-to-end, which couldn't be verified without a key at the time.

### Bug 3: slow startup from an unnecessarily eager import

Browser-testing the live app showed a multi-second "Running..." state on
every fresh load, and the server log was full of noisy tracebacks:
Streamlit's file-watcher scanning `transformers`' entire model-registry
tree. Root cause: `src/memory/vector_store.py` imported
`HuggingFaceEmbeddings` at module level. Fixed by moving both the
`langchain_huggingface` and `langchain_chroma` imports to inside
`get_embeddings()` / `get_vector_store()`, keeping type hints intact via
`TYPE_CHECKING`.

(**This fix turned out to be incomplete — see Prompt 7.**)

### Bug 4: "Clear conversation" didn't actually clear the agent's memory

The button only ever called `chat_memory.clear_memory()`, which resets the
*display* history list — but the live agent's real memory is LangGraph's
`MemorySaver` checkpoint, keyed by a `thread_id` cached in
`st.session_state` for the whole browser session. Clicking "Clear
conversation" left that `thread_id` untouched, so the agent would keep
silently remembering the "cleared" conversation. Added `reset_thread()` to
`graph.py` (generates a new `thread_id`, orphaning the old checkpoint) and
call it from `app.py` alongside `clear_memory()`.

**Verified:** told the agent "my favorite color is purple" on thread A,
confirmed a follow-up on thread A recalls "purple," then asked the
identical follow-up on a fresh thread B (simulating a post-clear reset) —
the agent correctly had no memory of it.

### Confirmed working end-to-end, live, in the actual browser UI

Used gstack's `/browse` to drive the running app: sidebar shows
"CONNECTED" + the correct live model name; a no-tool question round-trips
correctly with the message counter and Logs panel updating; a
tool-triggering question round-trips correctly too; "Clear conversation"
resets the visible chat without erroring.

### Known non-bugs worth recording (so they aren't "re-discovered" as bugs later)

- **The model doesn't always call a tool even when explicitly asked to.**
  Groq/Llama tool-selection non-determinism, not something our code
  controls — the tracing hooks correctly report nothing when nothing
  happened.
- **A fresh browser navigation resets the visible session.** Normal
  Streamlit behavior — session state is tied to a specific WebSocket
  connection. Real users interacting within one tab won't hit this.

---

## Prompt 6 — QA Architect Audit & Runtime Verification

**Ask:** as "Lead QA Architect," cross-reference the codebase against a
detailed Week 4 checklist (UI/UX, tools, memory, hooks, orchestration,
docs), fix anything missing, then prove the system works by writing and
running a standalone `verify_system.py` script that bypasses Streamlit
entirely — sending it a multi-hop prompt, diagnosing/fixing any failure,
and deleting the script once it passes.

**Checklist audit result:** every item was already implemented and
correctly wired (verified by reading each file directly, not assumed) —
sidebar upload + tracing, missing-key fallback, chunked streaming,
`web_search_tool`/`python_executor` with error resiliency, `.pdf`/`.txt`/
`.csv` parsing, Chroma + HuggingFace memory with `read_internal_documents`,
`st.session_state` memory with context trimming, both tracing hooks
rendering in the sidebar and console, the LangGraph Planner→Executor
state machine with a multi-hop system prompt, and both `prompts.md` and
`MULTI_HOP_TEST.md`. Nothing was missing — this was a natural consequence
of Prompt 5's live-verification pass already having found and fixed the
real bugs.

**Runtime verification:** created `verify_system.py`, sent it exactly:
*"Write a python script to calculate 25 * 45, then search the web to find
the capital of France."* Ran once:

```
[PRE-ACTION] Starting: python_executor
[PRE-ACTION] Starting: web_search_tool → duckduckgo_search
[POST-ACTION] Finished: duckduckgo_search / web_search_tool
[POST-ACTION] Finished: python_executor

FINAL RESPONSE: The result of the calculation 25 * 45 is 1125. The capital of France is Paris.
```

Both tools fired correctly, in parallel, in one turn; correct math (1125);
correct capital (Paris); no crash, no infinite loop; tracing hooks logged
correctly. **Succeeded on the first run** — no bug to diagnose this time.
Deleted `verify_system.py` per instructions. `black .` / `flake8 .` clean
across the whole codebase.

---

## Prompt 7 — UI/UX Overhaul, README, and Prompt Log Restructuring

**Ask:** split this log into per-prompt sections (this prompt did that),
write a user-facing `README.md`, check for any other reasonable
improvements beyond what's explicitly asked (excluding MCP/multi-agent/
sub-agents, still reserved), and fix the sidebar UX — specifically, having
to scroll all the way down to reach the file uploader.

### UI/UX overhaul (`src/ui/sidebar.py`, `src/ui/theme.py`, `app.py`, `.streamlit/config.toml`)

**The core complaint, confirmed by reading the old layout:** the sidebar
rendered, in order, a status badge, model/session info, a potentially
30-line "Agent Trace" panel, a potentially 20-line "Logs" panel, *then*
the file uploader. Any real usage (a few tool calls) pushed the uploader
well below the fold.

**Fix — reordered, not just restyled:**
1. Compact connection-status row at the very top.
2. **"📎 Knowledge base"** (the file uploader) immediately after — the
   primary action, now requiring zero scrolling.
3. "🗑️ Clear conversation".
4. Everything diagnostic (model, session stats, Agent Trace, Activity log)
   moved into a single collapsed-by-default `st.expander("⚙️ Agent
   diagnostics & logs")`, so it no longer occupies vertical space unless
   the user actually wants to look at it. Log/trace lines now render in a
   `max-height` + `overflow-y: auto` box instead of an unbounded list, so
   even leaving it expanded can't push other content around.
5. Added `render_empty_state()` in the main chat area — a short "what can
   I do" message shown before the first message, instead of a blank canvas.

**Correction mid-implementation: fighting Streamlit's internal DOM with
`!important` CSS overrides was the wrong approach.** While polishing the
theme, the chat input bar and top header kept a stubborn light-mode
background no matter what `[data-testid="..."] { background-color: ... !important; }`
rules were added, because Streamlit's own emotion-generated classes have
higher specificity and can change structurally between versions — brittle,
adversarial CSS. Switched to Streamlit's **native** `[theme]` config
(`.streamlit/config.toml`: `base="dark"`, explicit `backgroundColor`/
`secondaryBackgroundColor`/`textColor`/`primaryColor`), which themes *all*
of Streamlit's own chrome (header, chat input, buttons, uploader, expander)
consistently and won't rot on upgrade. Also set `toolbarMode = "minimal"`
to drop the dev-only Deploy/menu bar, which isn't relevant to an
end-user-facing prototype. `theme.py`'s CSS was trimmed down to only the
things Streamlit has no theme hook for: the gradient title, status pills,
and scrollable log boxes.

**Verified visually** via gstack's `/browse`, screenshotting the running
app: file uploader is the first interactive element below the status line
with no scrolling; the diagnostics expander opens cleanly showing Model /
Messages exchanged / Agent trace / Activity log; the chat input and header
are now fully dark, matching the rest of the page.

### Bug 5: the Prompt 5 "slow startup" fix was incomplete

Re-testing after the UI changes reproduced the exact same multi-second
"Running..." + `transformers`/`torchvision` watcher noise Prompt 5 claimed
to have fixed. Root-caused properly this time by bisecting module imports
one at a time and checking `sys.modules` after each:

- `src/tools/document_processor.py` imported
  `langchain_community.document_loaders` **and** `langchain_text_splitters`
  at module level — and merely importing either (even just `TextLoader`, or
  even a *direct submodule* import bypassing the package's `__init__.py`)
  pulls in `sentence_transformers`/`transformers` regardless of any
  lazy-loading discipline elsewhere. `langchain_text_splitters` in
  particular eagerly imports `transformers` for its optional
  HuggingFace-tokenizer support. This import chain ran on every `app.py`
  startup because `DocumentProcessor` is imported unconditionally at the
  top of `app.py`, even though it's only *constructed* inside the
  "a file was just uploaded" branch. **Fixed**: moved both imports inside
  `DocumentProcessor.__init__`/`.process()`, exactly as was already done
  for `vector_store.py`. Verified: importing `document_processor` alone no
  longer flips `transformers` into `sys.modules`.
- Separately, `langchain_groq.ChatGroq` **also** transitively imports
  `transformers` — and this one genuinely can't be deferred, since
  `src/ui/sidebar.py` needs `DEFAULT_MODEL` from `src/agent/graph.py` at
  every render to display the model name. Measured whether this residual
  import actually causes a noticeable delay: it doesn't trigger the
  expensive `transformers.models.*` registry-walk the watcher was choking
  on (that specifically happens when `sentence_transformers` fully
  constructs an embeddings model, which only happens after a real upload),
  so a fresh boot after the `document_processor.py` fix is fast and quiet
  in practice. Verified via a fresh timed boot + browser screenshot: no
  watcher noise, page renders promptly.

**Lesson, reinforced:** "I moved the obviously-relevant import" is not the
same as "I verified no other import path causes the same problem" — the
first fix (Prompt 5) was real but partial; this pass actually bisected
every module in the import graph rather than assuming the fix generalized.

### README.md

Added a user-facing `README.md` (setup, environment variables, running the
app, a guided tour of what to ask it and why, troubleshooting). `prompts.md`
remains the engineering decision log; `README.md` is the "how do I use
this" entry point that was previously missing (flagged as a gap in Prompt
5's scope note, closed here).

### Additional implementation check

Per the ask to look for anything else worth doing, excluding MCP/
multi-agent/sub-agents — went through Prompt 5's "flagged but not
implemented" list and closed the ones that were genuinely quick, real
wins without over-scoping:

- **Implemented — automated test suite.** Added `tests/` (pytest):
  `test_document_processor.py` (chunking for `.txt`/`.csv`, the
  unsupported-extension error, `content_hash` equality/inequality),
  `test_chat_memory.py` (`trim_conversation` keeps the most recent
  messages and is a no-op under budget), `test_python_repl.py`
  (`python_executor` returns valid output, and returns — never raises —
  on a syntax error, a runtime exception, and no-output code). 11 tests,
  all passing. `pytest` added to `requirements.txt`.
- **Implemented — re-upload dedup was by filename, not content.**
  Previously, `app.py` tracked ingested files by name alone
  (`INGESTED_FILES_KEY`), so re-selecting the *exact same file* a second
  time (same bytes) would silently ingest a duplicate copy into the
  vector store — annoying, and something a real user would hit just by
  re-uploading after a page refresh. Added `content_hash()` to
  `document_processor.py` (SHA-256 of the file's bytes) and a second
  session-state set (`INGESTED_HASHES_KEY`) that dedup now checks against
  instead of the filename. Two files that happen to share a name but have
  different content are still both ingested (correct — they're different
  uploads); re-selecting the identical file is now a no-op. Covered by
  the new test suite.
- **Implemented — `HF_TOKEN` documented.** Added a commented-out
  `HF_TOKEN` line to `.env.example` explaining what it's for (raises the
  HuggingFace Hub rate limit on the one-time embedding-model download) and
  that it's optional, closing the "no `HF_TOKEN` set" note from Prompt 5
  without actually requiring one.
- **Deliberately not implemented — `python_executor` sandboxing.** Still
  just a timeout, no real filesystem/network isolation. This remains the
  right call for a local single-user prototype; real isolation (container
  or subprocess with resource limits) is a meaningfully sized feature on
  its own and shouldn't be bolted on as a drive-by fix. Documented in
  `src/tools/python_repl.py`'s module docstring since Prompt 2 — still
  the accurate scope boundary today.

---

## Prompt 8 — Live Bug Report: the Prompt 5 tool-error fallback didn't cover the real (streaming) code path

**Report:** running the app live and asking a question against an uploaded
10-K filing, the sidebar log showed `Agent invocation failed: Failed to
call a function. Please adjust your prompt.` — the exact `tool_use_failed`
Groq error Prompt 5 was supposed to have fixed with a tiered
auto→required→no-tools fallback.

### Bug 6 (critical): the fallback was only ever exercised against the non-streaming path

Prompt 5's fallback in `graph.py`'s `planner` catches
`except BadRequestError as exc: ... if "tool_use_failed" not in str(exc): raise`.
That logic was verified at the time using `run_agent()` (`graph.invoke()`)
directly — but `app.py` actually calls `stream_agent()`
(`graph.stream(..., stream_mode="messages")`), which nobody had run this
exact failing query through. Reproduced the live report by calling
`stream_agent()` with the same query that broke in the browser, and
confirmed the exception **escaped `stream_agent` entirely, uncaught** —
the fallback never engaged.

Root cause, found by inspecting the escaped exception directly rather than
guessing:
1. **Different exception class.** LangGraph's `stream_mode="messages"`
   routes the model call through its streaming/event-capture path, and the
   Groq SDK raises this same failure as `groq.APIError` there — a
   *broader* class than the `groq.BadRequestError` subclass it raises for
   a plain `.invoke()`. `except BadRequestError` doesn't catch a plain
   `APIError` instance (catching a subclass doesn't catch its parent).
   Fixed by catching `APIError` instead (confirmed
   `issubclass(BadRequestError, APIError)` is `True` the other direction is
   `False`, so this covers both call paths).
2. **`str(exc)` doesn't contain `"tool_use_failed"` for the `APIError`
   variant.** The non-streaming `BadRequestError`'s `str()` happens to
   include the full structured error body as text (so a substring check
   worked, by luck, in Prompt 5's testing); the streaming `APIError`'s
   `str()` is just the plain message with no `"tool_use_failed"` substring
   anywhere. Fixed by adding `_is_tool_use_failed()`, which checks
   `exc.body` (present on both exception types) instead of the string —
   and `.body`'s *shape* also differs between the two: the code sits at
   the top level for the streaming `APIError`
   (`body["code"]`) but nested for the non-streaming `BadRequestError`
   (`body["error"]["code"]`). The helper checks the string first (cheap,
   still correct for the case it does cover), then both body shapes.

**Verified after the fix:** reproduced the *exact* live-failing query
(internal-memo revenue lookup) through `stream_agent()` specifically (not
`run_agent()`) — now recovers via the tier-2 (`tool_choice="required"`)
retry and returns the correct `$482,000` answer, with the trace hooks
firing normally. Added `tests/test_graph_error_handling.py` — 4 unit tests
against `_is_tool_use_failed()` covering both body shapes and an
unrelated-error negative case, so this exact class of regression (a fix
verified against the wrong call path) has permanent coverage instead of
relying on someone hitting it live again.

**Lesson, stated plainly:** verifying a fix against `graph.invoke()` when
the application actually calls `graph.stream()` is not verification of the
shipped behavior. The two can raise structurally different exceptions for
the identical underlying provider error, and nothing about the graph
compiling or the non-streaming path working correctly would have revealed
that.

---

## Prompt 9 — Groq quota exhausted, Gemini migration incomplete: live terminal errors + curriculum checklist

**Report:** the user's Groq free-tier quota had run out entirely, so the
codebase (in a prior, undocumented session) was switched from
`langchain-groq`/Llama-3.3 to `langchain-google-genai`/Gemini for chat.
Running the app after that switch produced two live, pasted problems: (1)
hundreds of `ModuleNotFoundError: No module named 'torchvision'`
tracebacks flooding the terminal on every run, and (2) uploading a
document failed outright with `429 RESOURCE_EXHAUSTED` from Gemini's
embedding endpoint. Alongside the bug report, the user supplied a Week-4
curriculum checklist (agent architecture, skills, hooks, memory types,
plugins, ReAct, etc.) and asked for a full audit against it, using only
free resources.

### Bug 7: the torchvision traceback spam was never actually fixed

An earlier attempt (`run.py`'s `--server.fileWatcherType=poll`) assumed
"poll" mode would stop Streamlit's file watcher from scanning
`transformers`' module tree. Verified this was wrong by reading
`streamlit/watcher/local_sources_watcher.py` and `app_session.py`
directly: `update_watched_modules()` (which calls `hasattr(module,
"__path__")` on every entry in `sys.modules`, and it's that `hasattr`
call which trips `transformers`' lazy-import `__getattr__` and raises the
noisy-but-caught `ModuleNotFoundError`s) runs identically regardless of
`poll` vs `watchdog`. The *only* watcher type that skips it is `"none"` —
confirmed at `app_session.py`: `if config.get_option("server.fileWatcherType")
!= "none"": self._local_sources_watcher = LocalSourcesWatcher(...)`, i.e.
the watcher object itself is never constructed when the type is `"none"`.
Fixed by changing `run.py`'s flag to `--server.fileWatcherType=none`.
Trade-off (documented in the README): editing source no longer
auto-reloads the running app.

### Bug 8 (critical): Gemini embeddings blew the free-tier quota on the first real upload

The prior session had switched `src/memory/vector_store.py`'s embedding
function from local HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`)
to `GoogleGenerativeAIEmbeddings`, apparently to route around a Windows
Application-Control DLL-loading issue with `sentence-transformers` (same
category of bug as Bug 4 from Prompt 5/7, but for embeddings specifically).
Google's free tier caps `embed_content` at **100 requests/day** — a single
multi-hundred-chunk PDF burns that in one upload, so every subsequent
document failed with `429 RESOURCE_EXHAUSTED`, exactly as reported.

Fixed by reverting to local `HuggingFaceEmbeddings` — free and with no
request ceiling at all — after confirming the original DLL-blocking
concern no longer applies: `run.py` already pre-loads every native hash
algorithm (`hashlib.new(algo, ...)` for every `algorithms_guaranteed`
entry, plus a direct `import hashing`) in the true OS main thread before
Streamlit starts. Verified this empirically rather than assuming it:
ran the exact warmup sequence, then called
`HuggingFaceEmbeddings.embed_documents()` from inside a
`ThreadPoolExecutor` worker (mirroring how LangChain actually invokes
embeddings) — succeeded with no DLL error. Checked the persisted
`.chroma_db` collection first and confirmed it was empty (0 vectors) before
switching, so there was no dimension-mismatch migration to handle between
the two embedding models.

### Bug 9: the pinned Gemini chat model had been retired

`DEFAULT_MODEL` was `"gemini-1.5-pro"`. Checked what's actually live on
the user's key with a direct `google.genai` `client.models.list()` call
(not by guessing or trusting docs) — `gemini-1.5-pro` doesn't appear at
all. Switched the default to `"gemini-2.5-flash"`: current, confirmed
available, and (per Google's published free-tier limits) has a
meaningfully higher free request-per-minute/day quota than the `-pro`
tier, which matters directly for a project constrained to free API usage.
Documented in `.env.example` how to re-run the same `models.list()` check
in the future if this model is ever retired too.

### Bug 10: `ToolTracingCallbackHandler` imported a module path that doesn't exist in this Streamlit version

Found while running a real end-to-end smoke test (ingest a document,
then ask a multi-hop question through `stream_agent` — not just
`.invoke()`, per the lesson from Prompt 8): `src/utils/callbacks.py`
imported `get_script_run_ctx`/`add_script_run_ctx` from
`streamlit.runtime.scriptrunner.script_run_context`, which raised
`ModuleNotFoundError` on this installed Streamlit version — that
submodule path doesn't exist here; the actual internal location is
`streamlit.runtime.scriptrunner_utils.script_run_context`. Rather than
hardcode either internal path, switched to importing both functions from
the public, version-stable façade `streamlit.runtime.scriptrunner`
(confirmed via its `__init__.py` that it re-exports both names), which
isn't tied to Streamlit's internal module layout.

### Bug 11 (critical, previously undiscovered): Gemini streams non-string `.content` chunks, breaking every multi-hop answer

After fixing Bug 10, the same live smoke test still failed —
`TypeError: can only concatenate str (not "list") to str` — while
displaying a multi-hop answer (document lookup followed by a Python
calculation). Inspected the raw `(chunk, metadata)` pairs
`graph.stream(..., stream_mode="messages")` actually yields for this
query directly (not the docs, not an assumption) and found that
`langchain_google_genai` does not always stream `chunk.content` as a
plain string: the first content chunk of an answer that follows a tool
call arrived as `[{"type": "text", "text": "...", "extras": {"signature":
...}}]` — a list of content blocks, apparently Gemini 2.5's structured
"thinking"/signature metadata format leaking into the LangChain message
shape. `stream_agent`'s `yield chunk.content` handed this list straight to
`st.write_stream()`, which concatenates chunks as strings and crashed —
meaning **every multi-hop answer that ever hit this chunk shape would
have broken in the running app**, independent of the quota/model issues
above. This explains the user's "still nothing works" after switching to
Gemini even once the model and embeddings were otherwise correct.

Fixed by adding `_extract_text()` in `graph.py`: passes plain strings
through unchanged, and for a list extracts and concatenates only the
`{"type": "text", ...}` blocks' `"text"` values, silently dropping
non-text blocks (thinking/signature metadata) that aren't meant to be
shown to the user. `stream_agent` now calls this on every chunk before
yielding. Added `tests/test_graph_streaming.py` (6 unit tests: plain
string passthrough, single/multiple text blocks, non-text blocks ignored,
empty list, `None`) for permanent regression coverage — this exact shape
won't be caught by any test that only exercises `.invoke()`, so the tests
construct the raw block shape directly rather than trying to reproduce it
via a live model call.

**Verified end-to-end after all five fixes**, using the exact reproduction
steps each bug requires (not just unit tests in isolation): ingested a
real `.txt` memo through the actual `DocumentProcessor` → `ingest_documents`
path (local embeddings, no API calls, no quota risk), then ran three
separate `stream_agent()` calls through the real compiled graph:
- Document-only lookup + a chained Python calculation → correct multi-hop
  answer, both tools fired, no crash.
- Web-only lookup (`web_search_tool` → `duckduckgo_search`) → correct
  answer, tool trace shows the nested tool-call names.
- Confirmed every yielded chunk is a plain `str` before concatenating,
  which is exactly the assertion Bug 11 would have violated.

Cleaned up the smoke test's own artifacts afterward (deleted `.chroma_db`,
which contained only the test memo — confirmed empty of test data, not
real user data, before deleting) so the user starts from a clean vector
store.

### Removed / deleted as part of this pass

- **`tests/test_graph_error_handling.py`** — tested `_is_tool_use_failed`,
  a Groq-specific function that no longer exists after the migration to
  Gemini (which has no equivalent `tool_use_failed` failure mode to guard
  against). Deleted rather than left failing collection.
- **`langchain-groq` removed from `requirements.txt`** — confirmed via a
  repo-wide grep that nothing in `src/`/`app.py`/`run.py` imports it
  anymore; only third-party packages inside `.venv` still reference it.
- Stale Groq-era comments/docstrings updated across `chat_memory.py`,
  `graph.py` (`get_agent_graph`'s docstring still said "recreate the
  `ChatGroq` client"), `README.md`, and `MULTI_HOP_TEST.md`.

### Curriculum checklist audit

Went through the supplied checklist item by item against the actual,
verified state of the code (not just the prior prompts' claims):

- ✅ **Web-search skill** — `web_search_tool` (DuckDuckGo, not SerpAPI/Brave
  — a free substitute requiring no API key; documented as a deliberate
  substitution in `README.md`).
- ✅ **Memory: recalls facts from earlier in the session** — LangGraph
  `MemorySaver` checkpoint + `chat_memory.py`'s trimmed history, verified
  live via the multi-hop smoke test reusing one `thread_id`.
- ✅ **Hook logging every tool call with timestamps** — `callbacks.py`'s
  `ToolTracingCallbackHandler`, now with its import bug (Bug 10) fixed and
  reconfirmed live in the smoke test's `[PRE-ACTION]`/`[POST-ACTION]` output.
- ✅ **File-read plugin (.txt/.pdf, plus .csv)** — `document_processor.py`.
- ✅ **Demo: single agent answers multi-hop questions using all of the
  above** — re-verified end-to-end after every fix in this prompt, using
  `stream_agent` specifically (the code path the app actually runs).
- ✅ **Update prompts.md** — this entry.
- Conceptual topics (agents vs. chatbots vs. copilots; planner → executor
  → memory architecture; function calling; memory types; ReAct;
  LangChain/LlamaIndex; agentic coding tools survey) — these are knowledge
  topics, not code changes. Added a "Concepts covered" table to
  `README.md` mapping each one to the specific file/mechanism in Scrutify
  that demonstrates it, so the mapping is concrete rather than asserted.

**Lesson:** a fix is only as good as the exact path it's tested against.
Three of the five bugs in this prompt (the watcher-type assumption, the
callbacks import path, and the streaming content shape) were only found
by directly inspecting real runtime behavior — reading Streamlit's actual
source, and running the real `stream_agent()` path end-to-end — rather
than trusting an earlier fix's own comments or documentation about how a
dependency behaves.

---

## Prompt 10 — Week 5: MCP server, Supervisor/Worker swarm, structured routing, distributed tracing

Four requests across one arc, each building on the last: (1) a standalone
MCP server + client wrapper, (2) rewriting the single-agent graph into a
Supervisor/Worker swarm with Pydantic-structured routing, (3) a final
integration pass — distributed tracing, live sidebar streaming, a repo
audit, and this entry. Documented together since they're one continuous
piece of architecture, not independent bug reports like Prompts 1-9.

### MCP server (`src/mcp_server/`)

Built against the *actually installed* `mcp` SDK (version `2.0.0`) rather
than from training-data memory of the protocol — its API differs
meaningfully from older FastMCP docs (`MCPServer` replaces `FastMCP`;
result fields are snake_case — `is_error`, `structured_content`, not
`isError`/`structuredContent`). Confirmed by reading the installed
package's source (`mcp/server/mcpserver/server.py`) before writing any
code, then caught two attribute-name mismatches by actually running
`src/mcp_server/client.py`'s smoke test against the real server subprocess
rather than assuming the guessed names were right.

- `server.py`: one Resource (`resource://compliance/policies`, a mock JSON
  compliance-policy dataset) and one Tool
  (`calculate_vendor_risk_score(vendor_name, breach_history)`), both
  strictly Pydantic-schema'd — `Annotated[str, Field(min_length=1, ...)]`
  parameters and a `VendorRiskScoreResult(BaseModel)` return type, so MCP
  itself rejects a malformed call before the function body runs. Runs over
  stdio, guarded by `if __name__ == "__main__":` (see the `run.py`
  multiprocessing note below — the same guard, for the same reason).
- `client.py`: `MCPClient`, an async context manager wrapping
  `stdio_client` + `ClientSession`, spawning `server.py` with
  `sys.executable` for the lifetime of one `async with` block. Verified
  end-to-end live: tool call returns the structured risk score, resource
  read returns the JSON policy set.
- `src/tools/mcp_bridge.py` (added slightly later, once the Data Analyst
  worker needed it): adapts the MCP tool into a plain LangChain `@tool` via
  `anyio.run(...)`, so the rest of the swarm never has to know its risk
  score came from a subprocess instead of an in-process function call.

### Supervisor/Worker swarm (`src/agent/{supervisor,workers,graph}.py`)

Replaced the Week 4 single-agent Planner/Executor loop with a
Supervisor-routed swarm: `ChatGroq` + `Route(BaseModel)` structured output
decides, each turn, whether the Researcher or the Data Analyst
(`workers.py`, each a restricted `create_agent` ReAct subgraph) should act,
or whether the request is done.

**Pushed back on reusing Groq before writing any code.** The task asked
for `ChatGroq`, but this project's *own* history (Prompt 9 above) already
ran entirely on Groq/Llama-3.3 and migrated fully to Gemini after hitting
free-tier quota exhaustion *and* `groq.BadRequestError: ... tool_use_failed`
— Groq rejecting the model's own malformed tool-call syntax — during
exactly the kind of multi-hop, multi-tool ReAct loop the workers now run.
Rather than blindly re-add a dependency this codebase already paid to
remove, live-tested three current Groq models directly against the
`Route` schema before picking one:

| model | 4 sample routing prompts |
|---|---|
| `llama-3.1-8b-instant` | 4/4 correct, no errors — **chosen** |
| `llama-3.3-70b-versatile` | 4/4 correct (the model previously migrated away from — still works today, no advantage over the smaller model here) |
| `openai/gpt-oss-20b` | reproduced `tool_use_failed` on 1/4 — the exact historical failure class, on a different model |

Resolution: keep Groq, but *only* for the Supervisor's narrow, single-shot
classification (a much better fit for Groq's low-latency inference than
the open-ended tool-calling that broke before) — the workers, which do the
actual high-volume tool calling, stay on Gemini. `supervisor.py`'s
`build_supervisor_router()` also wraps the call in `.with_retry(...)`
(rate limits, connection errors) and `route_next()` degrades gracefully to
`Route(next_worker="FINISH")` with a user-facing message on anything that
survives the retries, rather than crashing the turn.

**Found a second, more serious bug while making Groq's retry path safe:**
`run.py` (the real entry point — see README) had no
`if __name__ == "__main__":` guard around `sys.exit(stcli.main())`. On
Windows, `multiprocessing`'s spawn start method re-imports the entry
script in every child process; an unguarded entry script means that
re-import re-runs the Streamlit launch code too, trying to boot a second
server inside the worker process. Reproduced this exact crash
(`RuntimeError: ... has not finished its bootstrapping phase`, and in one
run, a full hang) with a minimal script shaped like `run.py`, before it
could bite the app for real via `src/tools/python_repl.py`'s
`multiprocessing`-based sandboxing (fixed in a prior pass — see the
in-code comments). Fixed by guarding `run.py`'s Streamlit-launch section.

**Verified live, not just via tests:** built the full graph and ran
`stream_agent()` against it with the real Groq/Gemini keys. Confirmed the
Supervisor correctly routed a math question to the Data Analyst, the
worker's Gemini call succeeded, and `python_executor` actually executed
(visible in the trace log) — before hitting Gemini's **daily** free-tier
ceiling (`generativelanguage.googleapis.com/generate_content_free_tier_requests`,
20 requests/day, confirmed from the live 429 response body, not assumed).
That's an external account-level constraint, not a code defect — the
pipeline was proven correct up to the last model call before the day's
quota ran out. Stopped burning further live attempts once that was clear;
the rest of the suite (below) verifies correctness without depending on
a rate-limited key.

**Consistency fixes that fell out of the swarm needing two providers
instead of one:** `app.py`/`sidebar.py` previously gated the whole chat UI
on `GEMINI_API_KEY` alone — now gate on both `GEMINI_API_KEY` and
`GROQ_API_KEY`, since the Supervisor fails without the latter.
`.env.example`, `requirements.txt`, and `README.md` updated to match
(the README was still describing the Week 4 single-agent
planner/executor architecture and, worse, its "known limitations" section
contradicted `python_executor`'s already-fixed process-isolated sandbox —
stale docs actively lying about the code are worse than no docs).

### Structured output routing

`Route(BaseModel)` with `next_worker: Literal["Researcher", "Data_Analyst", "FINISH"]`,
bound via `ChatGroq(...).with_structured_output(Route)` — the model's
response only comes back once it validates against the schema, which is
what makes "the Supervisor must not output unstructured text" actually
true rather than just instructed-and-hoped-for.

### Deprecation cleanup: `create_react_agent` -> `create_agent`

`workers.py` originally used `langgraph.prebuilt.create_react_agent`,
which raised a live `LangGraphDeprecatedSinceV10` warning (removal planned
for LangGraph V2.0) — surfaced by `pytest`'s own warning capture, not by
proactively checking a changelog. Given this integration pass explicitly
required zero warnings, migrated to `langchain.agents.create_agent`
instead of just suppressing the warning. This wasn't a drop-in rename:
`create_agent` replaces `pre_model_hook`'s `llm_input_messages` escape
hatch with a `middleware` system (`AgentMiddleware.wrap_model_call`,
intercepting the outgoing model request rather than returning a persisted
state update), and — confirmed by directly inspecting a built agent's
`.nodes`, not guessed — renames the internal LLM-calling node from
`"agent"` to `"model"`. Missing that second detail would have silently
broken `graph.py`'s `stream_agent` streaming filter (which selects "a
worker's answer text" by matching that exact node name) without raising
any error — the app would have just stopped streaming worker output. Wrote
`TrimHistoryMiddleware` (reusing `chat_memory.py`'s `trim_conversation`,
unchanged) as the replacement, verified via a mock graph with a fake chat
model (no live API key spent) that both the tool-restriction introspection
(`agent.nodes["tools"].bound.tools_by_name`) and the node-name-based
streaming filter still resolve correctly under the new API before touching
`graph.py`'s production streaming code.

### Distributed tracing (`src/utils/callbacks.py`)

Upgraded `ToolTracingCallbackHandler` to name *which* agent is active, not
just which tool fired. LangGraph doesn't hand you "current agent" directly
in a callback — found the actual mechanism by inspecting real callback
events from a mock Supervisor -> worker-subgraph run (a fake chat model
standing in for Gemini/Groq, so no live call needed):
`metadata["langgraph_checkpoint_ns"]` encodes the full subgraph path as
`|`-separated `"<node_name>:<run_id>"` segments — e.g. a tool call the
Researcher's internal `ToolNode` makes carries
`"Researcher:<id>|tools:<id>"`. The first segment's node name is always
the owning worker, regardless of `create_agent`'s internal node names
underneath it. Also found, from the same inspection, that only the
*outermost* of several nested internal wrapper chains around a node
execution yields that node's real return value on `on_chain_end` — the
inner ones return raw messages/strings — which is what makes
`isinstance(outputs, dict) and "next_worker" in outputs` a safe, non-fragile
way to detect specifically the Supervisor's routing decision without
tracking node identity for that part at all.

Log format: `[ROUTING HH:MM:SS] Supervisor delegated to Data_Analyst` /
`[ACTION HH:MM:SS] Data_Analyst executing python_executor` (tagged
`(via MCP)` when the tool is `calculate_vendor_risk_score_tool`, via a
small `MCP_BRIDGE_TOOL_NAMES` set `mcp_bridge.py` exports for exactly this
purpose — a future MCP tool only needs to add its name there).

**Made the sidebar trace panel actually live**, not just eventually
accurate: it previously only reflected new lines after `app.py`'s
end-of-turn `st.rerun()`, so a long multi-hop turn showed nothing until it
was already finished — directly contradicting "streams ... in real-time."
Session-state writes alone don't retroactively update an
already-rendered widget in Streamlit's execution model; an `st.empty()`
placeholder's `.markdown(...)` does, even called later in the same script
run from the background thread LangGraph executes node callbacks on (the
handler already had to solve that exact "which thread" problem for
`st.session_state` writes — `render_trace_placeholder()` reuses the same
`add_script_run_ctx` mechanism).

### System audit

- **Unbounded Supervisor <-> Worker routing loop.** LangGraph's own
  default recursion limit is `10007`
  (`langgraph._internal._config.DEFAULT_RECURSION_LIMIT`) — a real safety
  net against a truly infinite loop, but not a *practical* one for a swarm
  running on rate-limited free-tier keys: this exact session already hit
  both a Groq rate limit and Gemini's 20-requests-per-day ceiling under
  normal use, so a pathological routing loop could burn the entire day's
  quota on one runaway turn long before hitting `10007` steps. Added an
  explicit, much lower `recursion_limit` (20) to `stream_agent`'s config,
  with `GraphRecursionError` caught and turned into a user-facing
  explanation instead of the raw exception reaching `app.py`'s generic
  handler.
- **Does the MCP server subprocess leak if Streamlit is killed mid-call?**
  Checked rather than assumed: `mcp.os.win32.utilities.create_windows_process`
  assigns the spawned server process to a Windows Job Object with
  `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` — Windows kills every process in the
  job automatically when the job handle closes, which happens whether or
  not our own `MCPClient.__aexit__` gets a chance to run cleanly (e.g. the
  whole app killed via Ctrl+C mid-tool-call). Separately, under normal
  operation `mcp_bridge.py` already scopes the subprocess's entire
  lifetime to one synchronous `anyio.run(...)` call inside a single tool
  invocation — it's never held open across the app's lifetime in the first
  place. No code change needed; documented the finding instead of adding
  speculative cleanup code for a risk that was already covered two ways.
- **Warnings.** `pytest.ini` now sets `filterwarnings = error` (promoting
  every warning to a test failure) plus one narrow, explicit `ignore` for
  `_UnionGenericAlias` deprecated-in-3.17 noise from `google.genai.types`
  — a warning entirely inside a third-party dependency's own code, not
  something fixable here. Chose a scoped ignore over a blanket
  `filterwarnings = ignore` specifically so a *future* warning our own
  code introduces still fails the suite instead of silently passing.

### Verified

`black .`, `flake8`, and the full `pytest` suite (excluding
`tests/test_document_processor.py`, still blocked by the pre-existing,
unrelated Windows Application-Control/torch DLL issue from Prompt 9 —
confirmed via `git diff` that nothing in this pass touches that file or
its dependencies) — all clean, zero warnings under the new strict policy.

**Lesson:** every non-obvious fact this prompt relied on — the MCP SDK's
actual field names, `create_agent`'s node renaming, the
`langgraph_checkpoint_ns` metadata shape, the Windows Job Object cleanup
guarantee — came from inspecting the installed package's real source or a
live mock run, not from training-data memory of what an older version of
these libraries used to look like. Several of them (the node rename
especially) would have failed *silently* — no exception, no test failure,
just a feature that quietly stopped working — if guessed wrong instead of
checked.

---

## Prompt 11 — Ruthless audit: dead code, performance, UX, resiliency, and a real bug found by running the fix

Five-phase audit, each phase committed separately per explicit instruction
(git history: `refactor:` → `perf:` → `feat:` → `fix:` → `chore:`). Audited
every claim against actual code/behavior before acting — several requested
items turned out to already be done (or already correct), and one
requested change (a sweeping async rewrite) was declined with reasoning
rather than implemented blind.

### Environment drift, caught only because this phase actually ran the code

Before touching anything: `chromadb`, `langchain-chroma`,
`langchain-huggingface`, `langchain-experimental`, and `duckduckgo-search`
were all missing from the active interpreter despite being in
`requirements.txt` — none of Prompt 10's test runs had actually exercised
`read_internal_documents`'s real Chroma path (only the tool *reference*,
never invoked), so this went undetected. Reinstalled the three genuinely
needed ones (`chromadb`, `langchain-chroma`, `langchain-huggingface`) —
which, as a side effect, also fixed `tests/test_document_processor.py`'s
previously-excluded torch/Windows-AppControl failures from Prompt 9; the
full suite runs with **zero exclusions** for the first time this project.
`langchain-experimental` and `duckduckgo-search` were confirmed genuinely
unused (grepped: zero real imports, only a comment explaining why
`langchain_experimental.PythonREPL` was deliberately *not* used) and
dropped from `requirements.txt` instead of reinstalled.

### Phase 1 — Dead code

- **`get_memory()` / `MEMORY_KEY`** (`chat_memory.py`): a whole parallel
  LangChain-message list, written on every turn via `add_user_message`/
  `add_ai_message`, that nothing ever read — grepped to confirm zero
  external references. Vestigial from Week 4; the swarm's real
  conversation history has always been LangGraph's own `MemorySaver`
  checkpointer. Removed the function, the constant, and the now-unused
  `AIMessage`/`HumanMessage` imports.
- `MULTI_HOP_TEST.md` still described the Week 4 single-agent flow and the
  old `[PRE-ACTION]`/`[POST-ACTION]` trace format (replaced by
  `[ROUTING]`/`[ACTION]` in Prompt 10). Updated to the Supervisor/Worker
  hand-off flow and current trace format, plus the now-required
  `GROQ_API_KEY`.
- `flake8` itself reported zero unused imports/variables — the codebase
  was already otherwise clean of that class of debt.

### Phase 2 — Performance: one real gap fixed, one rewrite declined

- **Declined the requested async rewrite** of tool execution, with
  reasoning recorded in `graph.py`'s module docstring rather than silently
  skipped: the graph is synchronous *by design* (`st.write_stream` needs a
  plain sync generator; every tool either has inherently blocking work at
  its core, like `python_executor`'s `multiprocessing.Process.join()`, or
  already deliberately bridges async-to-sync on purpose, like
  `mcp_bridge.py`'s `anyio.run(...)`); LangGraph's `ToolNode` already
  parallelizes simultaneous tool calls within one turn via its own thread
  pool regardless of `def`/`async def`. Converting the tools to native
  async would relocate the blocking work, not remove it, at real risk to
  the token-streaming behavior already verified working.
- **Groq rate-limit retry** (tenacity via `.with_retry(...)`) and
  **genuine token-by-token streaming** (`stream_mode="messages"`, verified
  in Prompt 10's live test) were both already implemented — confirmed
  rather than reimplemented.
- **Prompt determinism**: live-tested `SUPERVISOR_SYSTEM_PROMPT` against a
  wider scenario set (fresh questions, "thanks that's all", partial
  multi-step progress, an already-answered question) on both
  `llama-3.1-8b-instant` and `llama-3.3-70b-versatile`. Added guidance
  fixed two real failure modes (premature `FINISH` before any worker had
  replied; wrong research-before-compute ordering on a fresh multi-step
  request). One harder case — recognizing "the most recent AI message
  already answers this" — was NOT fully fixed on either model; documented
  as a known, bounded limitation (`graph.py`'s recursion limit caps the
  cost) rather than claiming a perfect fix that live-testing didn't
  actually support.

### Phase 3 — UX: a real bug found by actually running the enhancement

Chat reset and the indexed-documents list were already implemented in
Week 4/5 (verified, not rebuilt). The genuinely new piece — differentiating
"Thinking" / "Using Web Search" / "Using Python REPL" visually — added
tool-specific emoji plus a new `[THINKING]` line hooked on
`on_chat_model_start` (confirmed via a mock run to fire exactly once per
real model call, unlike `on_chain_start`'s multiple nested wrapper events,
which would have produced duplicate lines).

**Running that enhancement immediately surfaced a real bug**: `print(line)`
raised `UnicodeEncodeError` on this Windows console's codepage (cp1252),
which can't encode most emoji. Worse than a lost terminal line — because
`_record` called `print()` *before* writing to `st.session_state`, the
exception (caught by LangChain's callback manager, so the turn itself
didn't crash) meant the sidebar trace silently lost every single line with
an emoji in it too. Fixed by reordering `_record` to update session state
first, and adding `_safe_print()` (falls back to codepage-safe character
replacement) so the terminal degrades gracefully instead of failing
outright. Added a portable regression test (`io.TextIOWrapper` over a
`cp1252`-encoded buffer) so this doesn't require a Windows machine to
catch in CI.

### Phase 4 — Resiliency: verified, not reinvented

- **MCP fallback**: simulated a failed MCP server startup (pointed
  `MCPClient` at a nonexistent script) — confirmed `calculate_vendor_risk_
  score_tool` already returns `"MCP tool call failed: ..."` as a normal
  tool result instead of raising, so a Data Analyst worker sees the
  failure and can tell the user, without crashing the app. No code change
  needed; added a regression test for it.
- **MCP subprocess cleanup on abrupt Streamlit termination**: already
  verified in Prompt 10 (Windows Job Object with
  `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) — re-confirmed still true, no
  regression.
- **Python REPL zombie reaping**: directly checked
  `multiprocessing.active_children()` after both the timeout-kill path and
  normal completion — empty in both cases, confirming `.join()` after
  `.terminate()` (and after normal completion) already reaps the worker
  process correctly. Added regression tests for both paths.
- **LangGraph state/tool-call-history integrity**: covered by Prompt 10's
  `trim_conversation`/`TrimHistoryMiddleware` work and its existing tests;
  no new gap found.

### Phase 5 — Documentation & dependencies

`requirements.txt` had four more real gaps beyond the dead entries already
removed in Phase 1: `langchain-community`, `groq`, and `anyio` are all
directly imported by this project's own code (not just used internally by
another dependency) but were absent — working only because something else
transitively pulled them in, which is exactly the kind of implicit
dependency that broke this session's environment once already. `httpx` is
imported directly in `tests/test_supervisor.py`. Added all four. Verified
with `pip install -r requirements.txt` (all "already satisfied", no
conflicts) rather than assuming the fix was correct.

**Lesson:** the single most consequential finding this session — a
Unicode crash that silently broke the very feature meant to make agent
behavior *more* visible — came from actually invoking the new code once,
not from reviewing it. Every phase where a requested change was verified
by running it (the environment drift, the prompt determinism live-tests,
the emoji encoding bug, the zombie-process check, the MCP-failure
simulation) surfaced something real; every phase where the request was
already satisfied was confirmed by grepping/testing, not assumed from the
task description's framing.
