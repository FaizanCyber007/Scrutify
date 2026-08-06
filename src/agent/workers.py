"""Week 5 swarm — the Researcher and Data Analyst sub-agents.

Each worker below is a small, self-contained ReAct agent (built with
`langchain.agents.create_agent`) restricted to exactly the tools its job
needs: the Researcher can search but can't compute, the Data Analyst can
compute but can't search. `src/agent/graph.py` wires both into the
Supervisor -> Worker routing loop; this module only defines the workers
themselves so it can be tested and reasoned about independently of that
routing logic.

WHY `langchain.agents.create_agent`, NOT `langgraph.prebuilt.create_react_agent`:
  This module originally used `create_react_agent`, LangGraph's older
  prebuilt agent constructor. It still works, but LangGraph 1.x deprecates
  it in favor of `create_agent` (removal planned for V2.0) — confirmed via
  the actual `LangGraphDeprecatedSinceV10` warning it raises on import in
  this environment. Migrating now, while the swarm is still new, avoids
  carrying a deprecated dependency into the codebase from day one. The
  compiled graph's node names changed as part of that migration (the
  model-calling node is `"model"`, not `"agent"` — verified directly by
  inspecting `build_researcher_agent().nodes`, since guessing wrong here
  would silently break `graph.py`'s streaming filter); `graph.py`'s
  `stream_agent` was updated to match.

WHY GEMINI, NOT GROQ, FOR THE WORKERS:
  `src/agent/supervisor.py` uses `ChatGroq` for the routing decision (see
  that module for why). The workers below deliberately keep using
  `ChatGoogleGenerativeAI`, the model already proven reliable for
  multi-step tool calling in this codebase. `prompts.md`'s project history
  records that this app used to run entirely on Groq/Llama and was migrated
  off it after hitting `groq.BadRequestError: ... tool_use_failed` — Groq's
  API rejecting the model's own malformed native tool-call syntax — during
  exactly this kind of multi-hop, multi-tool ReAct loop. Reusing Groq here,
  for the highest tool-calling volume nodes in the whole swarm, would
  reintroduce the specific failure mode this codebase already paid to fix.
  Groq's fast structured-output path is a good fit for the Supervisor's
  narrow, single-shot classification; it is not used for open-ended
  multi-tool reasoning.
"""

import os

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_google_genai import ChatGoogleGenerativeAI

from src.memory.chat_memory import trim_conversation
from src.memory.vector_store import read_internal_documents
from src.tools.mcp_bridge import calculate_vendor_risk_score_tool
from src.tools.python_repl import python_executor
from src.tools.web_search import web_search_tool

# Same default/override pattern as `src/agent/supervisor.py`'s
# `DEFAULT_SUPERVISOR_MODEL` (`GEMINI_MODEL` here, `GROQ_MODEL` there).
DEFAULT_WORKER_MODEL = "gemini-2.5-flash"


def _build_worker_model() -> ChatGoogleGenerativeAI:
    model_name = os.getenv("GEMINI_MODEL", DEFAULT_WORKER_MODEL)
    return ChatGoogleGenerativeAI(model=model_name, temperature=0, max_retries=2)


class TrimHistoryMiddleware(AgentMiddleware):
    """Keep each worker's own model call within the context-window budget.

    The swarm shares one growing `messages` list across the Supervisor and
    both workers (see `graph.py`), so by the time a worker runs its Nth hop
    it may be looking at the other worker's tool calls too, not just its
    own. `trim_conversation` (fixed in the Week 4 PR pass to use
    `start_on="human"`) keeps that shared history from growing unbounded
    *and* guarantees the window handed to this worker's model never starts
    mid-tool-exchange with an orphaned `ToolMessage` — which matters more
    here than in a single-agent graph, since a worker can now inherit tool
    calls it did not itself make.

    Implemented via `wrap_model_call` rather than `before_model`:
    `before_model`'s return value is a *persisted* state update (it would
    permanently drop trimmed messages from the shared history other nodes
    still need), whereas `wrap_model_call` only replaces what this one
    model call sees (`request.override(messages=...)`) — the equivalent of
    the older `create_react_agent(pre_model_hook=...)` API's
    `llm_input_messages` escape hatch, which this class replaces.
    """

    def wrap_model_call(self, request: ModelRequest, handler) -> ModelResponse:
        trimmed = trim_conversation(request.messages)
        return handler(request.override(messages=trimmed))


RESEARCHER_PROMPT = (
    "You are the Researcher on a due-diligence team. Your job is to find "
    "information, not to compute or write code. You have two tools: "
    "`read_internal_documents` (search the user's uploaded files) and "
    "`web_search_tool` (search the live web). Chain multiple tool calls if "
    "one search doesn't fully answer the question. Report findings clearly "
    "and cite which tool/source they came from."
)

DATA_ANALYST_PROMPT = (
    "You are the Data Analyst on a due-diligence team. Your job is "
    "calculation and structured analysis, not open-ended research. You "
    "have two tools: `python_executor` (run Python for math, data "
    "manipulation, or any computation) and "
    "`calculate_vendor_risk_score_tool` (get a vendor's mock risk score via "
    "the internal compliance MCP server). Use figures already present in "
    "the conversation — e.g. numbers the Researcher already found — rather "
    "than re-deriving them. Show your work."
)


def build_researcher_agent(name: str = "Researcher"):
    """Compile the Researcher worker: web + internal-document search only."""
    return create_agent(
        model=_build_worker_model(),
        tools=[web_search_tool, read_internal_documents],
        system_prompt=RESEARCHER_PROMPT,
        middleware=[TrimHistoryMiddleware()],
        name=name,
    )


def build_data_analyst_agent(name: str = "Data_Analyst"):
    """Compile the Data Analyst worker: Python execution + MCP risk scoring only."""
    return create_agent(
        model=_build_worker_model(),
        tools=[python_executor, calculate_vendor_risk_score_tool],
        system_prompt=DATA_ANALYST_PROMPT,
        middleware=[TrimHistoryMiddleware()],
        name=name,
    )
