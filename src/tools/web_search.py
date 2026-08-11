"""Web search skill — lets the agent look up live, real-world information."""

from langchain_core.tools import tool
from pydantic import BaseModel, Field

_search = None


def _get_search():
    """Build the DuckDuckGo search client on first use, not at import time.

    `DuckDuckGoSearchRun()` validates its `ddgs` dependency in its
    constructor and raises if it's missing or broken. Constructing it at
    module level would mean that failure happens the moment anything
    imports this module (e.g. `src/agent/graph.py`, transitively `app.py`),
    crashing the whole app on startup instead of surfacing as a normal tool
    error the `try/except` below already handles gracefully.
    """
    global _search
    if _search is None:
        from langchain_community.tools import DuckDuckGoSearchRun

        _search = DuckDuckGoSearchRun()
    return _search


class WebSearchInput(BaseModel):
    """Strict input schema for `web_search_tool`."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=400,
        description=(
            "A concise, specific search query (keywords, not a full restated "
            "question) describing what to look up on the public web."
        ),
    )


@tool(args_schema=WebSearchInput)
def web_search_tool(query: str) -> str:
    """Search the public web for current, real-world information.

    Use this when a question needs information that is recent,
    time-sensitive, or otherwise outside your training data — current
    events, prices, people, companies, or any fact you aren't confident
    about. Do NOT use this for questions about the user's own uploaded
    documents — use `read_internal_documents` for those instead.

    Returns:
        A short text summary of the top search results, or an error
        message if the search itself failed.
    """
    try:
        return _get_search().invoke(query)
    except Exception as exc:  # a flaky/missing search provider shouldn't kill
        # the agent loop — hand the error back so the LLM can retry or fall
        # back to another approach.
        return f"Web search failed: {exc!r}"
