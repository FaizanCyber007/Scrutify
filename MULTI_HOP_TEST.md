# Multi-Hop Reasoning Test

This walks through a single prompt designed to make the Supervisor hand the
question between both workers, chaining all three tools across that
hand-off. That's the expected outcome, not a guaranteed one — the
Supervisor and each worker decide their own next step at runtime, so no
component forces every tool to run (see "If a tool doesn't get called"
below):

1. `read_internal_documents` (Researcher) — pull a number out of an uploaded
   file
2. `web_search_tool` (Researcher) — look up a live number from the web
3. `python_executor` (Data Analyst) — combine the two numbers with a
   calculation

Watch the sidebar's **Agent trace (routing + tool actions, live)** panel
while it runs — on the expected path you'd see a `[ROUTING ...] Supervisor
delegated to Researcher` line, then `[ACTION ...] Researcher executing
<tool>` / `... finished <tool>` pairs for the two Researcher tools, then
another `[ROUTING ...] Supervisor delegated to Data_Analyst` once it hands
off, then an `[ACTION ...] Data_Analyst executing python_executor` pair,
then a final `[ROUTING ...] Supervisor decided: FINISH`. The same lines
print to the terminal you ran `python run.py` from.

## Prerequisites

1. A real Gemini API key in `.env` (`GEMINI_API_KEY=...`) — get one free at
   https://aistudio.google.com/app/apikey. Powers the Researcher/Data
   Analyst workers.
2. A real Groq API key in `.env` (`GROQ_API_KEY=...`) — get one free at
   https://console.groq.com/keys. Powers the Supervisor's routing decision.
3. The app running: `python run.py`.
4. The sidebar badge should read **Connected**, not **No API key**.

## Step 1 — Create a test document

Save this as `scrutify_memo.txt` anywhere on your machine:

```
Scrutify Internal Memo — Q3 2026 Financial Summary

Q3 2026 revenue: $482,000 USD
Q3 2026 operating costs: $310,500 USD
Prepared by: Finance Team
```

## Step 2 — Upload it

In the sidebar, under **Knowledge Base**, use the file uploader to select
`scrutify_memo.txt`. Wait for the spinner ("Embedding 'scrutify_memo.txt'...")
to finish — it should then appear under "document(s) indexed".

## Step 3 — Ask the multi-hop question

In the chat box, paste exactly this:

```
According to our internal Q3 2026 memo, what was our revenue? Then search
the web for today's USD to EUR exchange rate, and use Python to calculate
what that revenue would be in EUR. Show the numbers you used at each step.
```

## Step 4 — What to expect

- **Agent trace panel** should show the Supervisor routing to each worker in
  turn, with that worker's tool calls nested underneath, e.g.:
  ```
  [ROUTING 14:02:00] Supervisor delegated to Researcher
  [ACTION 14:02:01] Researcher executing read_internal_documents
  [ACTION 14:02:02] Researcher finished read_internal_documents
  [ACTION 14:02:03] Researcher executing web_search_tool
  [ACTION 14:02:05] Researcher finished web_search_tool
  [ROUTING 14:02:06] Supervisor delegated to Data_Analyst
  [ACTION 14:02:07] Data_Analyst executing python_executor
  [ACTION 14:02:07] Data_Analyst finished python_executor
  [ROUTING 14:02:08] Supervisor decided: FINISH
  ```
  (Exact order/timing can vary — the Supervisor decides the sequence — but
  all three tool names and both workers should appear.)
- **Final chat answer** should state the $482,000 figure (pulled from the
  memo), an approximate USD→EUR rate (pulled from the web), and a computed
  EUR amount (from `python_executor`), not just one of the three.

## If a tool doesn't get called

The Supervisor and each worker decide their own next step — nothing forces
all three tools to fire. If one is skipped, try being more explicit, e.g.
adding "use Python to do the multiplication, don't calculate it yourself."
If it still doesn't use a tool, check the terminal output for an
`[ACTION ...]` line to confirm whether the tool was ever invoked, or a
`[ROUTING ...]` line to confirm which worker the Supervisor actually chose.

## Troubleshooting

- **A "Missing API key(s)" warning stays up**: confirm `.env` (not
  `.env.example`) exists in the project root with both `GEMINI_API_KEY` and
  `GROQ_API_KEY` set, then restart the app — `.env` is only read on
  startup.
- **Chat errors with a model/quota message**: `src/agent/workers.py`'s
  `DEFAULT_WORKER_MODEL` is currently `gemini-2.5-flash`; override it by
  setting `GEMINI_MODEL=<model>` in `.env` if Google retires it or you hit
  a rate limit and want to try a different free-tier model — run
  `client.models.list()` (see `prompts.md`) to see what's currently live
  on your key. Similarly, `src/agent/supervisor.py`'s
  `DEFAULT_SUPERVISOR_MODEL` can be overridden with `GROQ_MODEL=<model>`.
- **The turn ends with "having trouble reaching the routing model"**: the
  Supervisor's Groq call failed even after retries (rate limit, or the
  documented `tool_use_failed` class of error — see `supervisor.py`'s
  module docstring). Wait a moment and retry.
- **Web search returns nothing / errors**: DuckDuckGo's search backend can
  rate-limit rapid repeated queries; wait a few seconds and retry.
