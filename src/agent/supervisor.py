"""The Supervisor Agent — decides which worker handles the next turn.

WHY `ChatGroq` HERE, WHEN THE WORKERS (`workers.py`) STAY ON GEMINI:
  This project's own history (`prompts.md`) already ran entirely on
  Groq/Llama-3.3, then migrated fully to Gemini after two hard problems:
  the free-tier quota running out, and Groq rejecting a subset of the
  model's own tool-call generations outright
  (`groq.BadRequestError: ... tool_use_failed`) during multi-hop,
  multi-tool ReAct loops. Both problems were verified live again while
  building this file (see below) before deciding to reuse Groq at all.

  The Supervisor's job is narrower than what caused that history: one
  structured-output classification per turn (`Route`), not an open-ended
  ReAct loop chaining several tool calls. That's a much better fit for
  Groq's actual strength — very low-latency inference for a small,
  single-shot decision — without the multi-hop tool-calling volume that
  caused `tool_use_failed` before. Live-tested three current (non-
  deprecated) models against this exact `Route` schema before picking one:

      model                       | 4/4 sample prompts routed correctly
      llama-3.1-8b-instant        | yes, no errors  <- chosen: smallest,
                                     fastest, and the only one with zero
                                     failures across the sample
      llama-3.3-70b-versatile     | yes, no errors  (the model this project
                                     previously migrated away from — still
                                     works today, but offers no advantage
                                     over the smaller model for this task)
      openai/gpt-oss-20b          | reproduced `tool_use_failed` on one of
                                     four prompts — the exact failure class
                                     from `prompts.md`'s history, on a
                                     different underlying model. Ruled out.

  `stop_after_attempt`/backoff below still matters even with the more
  reliable model: `tool_use_failed` is a property of constrained decoding
  via Groq's tool-calling path in general, not just one bad model, and a
  free-tier rate limit is a separate, likely event on its own.

PROMPT DETERMINISM PASS: what worked, and an honest limitation.
  Live-tested `SUPERVISOR_SYSTEM_PROMPT` against a wider scenario set than
  the original 4 sample prompts above — fresh questions, "thanks that's
  all", partial multi-step progress, and specifically whether the
  Supervisor recognizes an already-complete answer sitting in the
  conversation. The added sequencing/FINISH guidance measurably helped:
  it stopped a real premature-FINISH failure mode (routing FINISH before
  any worker had ever replied) and fixed research-before-compute ordering
  on a fresh multi-step request. It did NOT fully fix one harder case:
  correctly recognizing "the most recent AI message already answers this"
  in a single classification call — tested on both `llama-3.1-8b-instant`
  and `llama-3.3-70b-versatile`, and *both* occasionally re-delegate
  instead of finishing. Chasing that further risks overfitting the prompt
  to my exact test cases rather than a real improvement, so it's left as a
  known, bounded limitation instead of claiming a perfect fix that isn't
  real: `graph.py`'s `_MAX_SWARM_STEPS` recursion limit caps how much an
  occasional extra hop can cost, and each worker's own prompt ("use
  figures already present in the conversation") means a redundant
  delegation mostly re-confirms an answer rather than doing wasted work.
"""

import os
from typing import Literal

import groq
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel

# Chosen via the live comparison in this module's docstring; overridable
# via env var for the same reason `GEMINI_MODEL` is (a future Groq
# deprecation, or a preference for a different model, shouldn't need a
# code edit).
DEFAULT_SUPERVISOR_MODEL = "llama-3.1-8b-instant"

SUPERVISOR_SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are a Manager. Delegate research to the Researcher. Delegate "
        "math, risk scoring, and coding to the Data Analyst. Output FINISH "
        "when the user's request is completely fulfilled.\n\n"
        "If a request needs both research and calculation, delegate to the "
        "Researcher first, then the Data Analyst once the Researcher's "
        "findings appear in the conversation. Never output FINISH before "
        "any worker has replied — the user's own message alone is never a "
        "complete answer to their own question.\n\n"
        "Before delegating again, check whether the most recent AI message "
        "already answers the user's question. If it does, output FINISH "
        "immediately — do not delegate to a worker a second time just "
        "because the original request mentioned research or math; only "
        "delegate again if something is still genuinely missing."
    )
)

# Errors worth retrying: transient/infrastructure-level failures where a
# second attempt has a real chance of succeeding. `BadRequestError`
# (`tool_use_failed`) is deliberately NOT included — retrying a malformed
# generation with the exact same input tends to reproduce the same
# malformed output, so `route_next` below handles that class by degrading
# gracefully instead of burning retries on it.
_RETRYABLE_GROQ_ERRORS = (
    groq.RateLimitError,
    groq.APIConnectionError,
    groq.APITimeoutError,
    groq.InternalServerError,
)


class Route(BaseModel):
    """The Supervisor's routing decision — the only thing it's allowed to output."""

    next_worker: Literal["Researcher", "Data_Analyst", "FINISH"]


def _build_supervisor_model() -> ChatGroq:
    model_name = os.getenv("GROQ_MODEL", DEFAULT_SUPERVISOR_MODEL)
    return ChatGroq(model=model_name, temperature=0)


def build_supervisor_router():
    """Compile the Supervisor's model into a retrying, schema-enforced router.

    `with_structured_output(Route)` is what makes "must not output
    unstructured text" true: the model is bound to a tool schema derived
    from `Route`, and the call only returns once a response validates
    against it (or raises, which `route_next` below handles).
    `with_retry(...)` adds automatic backoff for the transient error
    classes in `_RETRYABLE_GROQ_ERRORS`, most importantly a free-tier rate
    limit — the "robust error handling if the Groq API rate-limits"
    requirement this module exists to satisfy.
    """
    router = _build_supervisor_model().with_structured_output(Route)
    return router.with_retry(
        retry_if_exception_type=_RETRYABLE_GROQ_ERRORS,
        stop_after_attempt=3,
        wait_exponential_jitter=True,
    )


class SupervisorRoutingError(Exception):
    """Raised when the Supervisor's Groq call fails even after retries.

    Wraps the underlying `groq.GroqError` so `graph.py`'s supervisor node
    can catch one specific, expected exception type and end the turn
    gracefully (see that module) instead of letting a raw SDK error
    propagate up to `app.py`'s generic `except Exception` handler.
    """


def route_next(router, messages: list[BaseMessage]) -> Route:
    """Ask the Supervisor which worker should act next.

    Raises `SupervisorRoutingError` if the underlying Groq call fails even
    after `build_supervisor_router()`'s retries — e.g. the free-tier quota
    is exhausted (retrying won't help) or a `tool_use_failed`-class
    malformed generation (see this module's docstring for why that isn't
    retried). Callers should catch this and decide how to end the turn;
    they should NOT retry it again themselves — retries already happened.
    """
    try:
        return router.invoke([SUPERVISOR_SYSTEM_PROMPT, *messages])
    except groq.GroqError as exc:
        raise SupervisorRoutingError(
            f"Supervisor routing failed ({type(exc).__name__}): {exc}"
        ) from exc
