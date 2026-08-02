# Multi-Hop Reasoning Test

This walks through a single prompt that should make Scrutify's agent chain
all three tools together in one answer:

1. `read_internal_documents` — pull a number out of an uploaded file
2. `web_search_tool` — look up a live number from the web
3. `python_executor` — combine the two numbers with a calculation

Watch the sidebar's **Agent Trace (Pre/Post-Action)** panel while it runs —
you should see `[PRE-ACTION ...] Starting: <tool>` / `[POST-ACTION ...]
Finished: <tool>` lines appear for each of the three tools, in the order the
agent decided to call them. The same lines print to the terminal you ran
`streamlit run` from.

## Prerequisites

1. A real Gemini API key in `.env` (`GEMINI_API_KEY=...`) — get one free at
   https://aistudio.google.com/app/apikey.
2. The app running: `python run.py`.
3. The sidebar badge should read **CONNECTED**, not **NO API KEY**.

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

- **Agent Trace panel** should show three PRE/POST pairs, e.g.:
  ```
  [PRE-ACTION 14:02:01] Starting: read_internal_documents
  [POST-ACTION 14:02:02] Finished: read_internal_documents
  [PRE-ACTION 14:02:03] Starting: web_search_tool
  [POST-ACTION 14:02:05] Finished: web_search_tool
  [PRE-ACTION 14:02:06] Starting: python_executor
  [POST-ACTION 14:02:06] Finished: python_executor
  ```
  (Exact order can vary — the agent decides the sequence — but all three
  tool names should appear.)
- **Final chat answer** should state the $482,000 figure (pulled from the
  memo), an approximate USD→EUR rate (pulled from the web), and a computed
  EUR amount (from `python_executor`), not just one of the three.

## If a tool doesn't get called

The agent decides which tools to use — it isn't forced to call all three.
If one is skipped, try being more explicit, e.g. adding "use Python to do
the multiplication, don't calculate it yourself." If it still doesn't use a
tool, check the terminal output for a `[PRE-ACTION ...]` line to confirm
whether the tool was ever invoked or whether the model answered from
memory instead.

## Troubleshooting

- **`GEMINI_API_KEY not found` warning stays up**: confirm `.env` (not
  `.env.example`) exists in the project root and restart the app — `.env`
  is only read on startup.
- **Chat errors with a model/quota message**: `src/agent/graph.py`'s
  `DEFAULT_MODEL` is currently `gemini-2.5-flash`; override it by setting
  `GEMINI_MODEL=<model>` in `.env` if Google retires it or you hit a rate
  limit and want to try a different free-tier model — run
  `client.models.list()` (see `prompts.md`) to see what's currently live
  on your key.
- **Web search returns nothing / errors**: DuckDuckGo's search backend can
  rate-limit rapid repeated queries; wait a few seconds and retry.
