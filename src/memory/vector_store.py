"""Local, disk-persisted vector memory (Chroma + local HuggingFace embeddings).

Uses HuggingFaceEmbeddings (sentence-transformers/all-MiniLM-L6-v2), which
runs entirely on-device — no network calls, no API quota, ever. This matters
because Google's free-tier `embed_content` quota is only 100 requests/day
(`generativelanguage.googleapis.com/embed_content_free_tier_requests`): a
single multi-page PDF chunks into hundreds of pieces, so ingesting even one
real document with GoogleGenerativeAIEmbeddings reliably burns the whole
day's quota and every upload after it fails with 429 RESOURCE_EXHAUSTED.
Local embeddings have no such ceiling.

An earlier version of this file used GoogleGenerativeAIEmbeddings instead,
to work around a Windows-specific issue: sentence-transformers -> transformers
uses blake2b/sha3 hashing internally, and on Python 3.14 those algorithms
live in a native extension (`hashing.pyd`) that Windows Application Control
policies can block from loading inside a non-main thread (LangChain runs
embedding calls in a ThreadPoolExecutor). That issue is now fixed at the
source — `run.py` pre-loads every hash algorithm's native extension in the
true OS main thread before Streamlit starts, so by the time a worker thread
calls blake2b/sha3, the DLL is already mapped into the process and no
AppControl check is triggered. Verified with a direct
ThreadPoolExecutor + HuggingFaceEmbeddings smoke test. Chat still uses Gemini
(`langchain_google_genai`) via `src/agent/graph.py`; only embeddings moved
back to local/free.

Also maintains a JSON-based file registry alongside the ChromaDB directory so:
  - the sidebar can show already-ingested documents after an app restart
  - duplicate embedding is prevented across sessions (not just session_state)
"""

import json
from pathlib import Path
from typing import TYPE_CHECKING

import streamlit as st
from langchain_core.documents import Document
from langchain_core.tools import tool

if TYPE_CHECKING:
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings

PERSIST_DIR = "./.chroma_db"
COLLECTION_NAME = "scrutify_documents"

# JSON registry file stored next to the ChromaDB directory so it survives
# across app restarts just like the embedded vectors themselves.
_REGISTRY_PATH = Path(PERSIST_DIR) / "ingested_registry.json"

_EMBEDDINGS_KEY = "scrutify_embeddings"
_VECTORSTORE_KEY = "scrutify_vectorstore"


# ---------------------------------------------------------------------------
# Persistent file registry
# ---------------------------------------------------------------------------


def load_ingested_registry() -> dict:
    """Load the persisted registry of ingested files from disk.

    Returns a dict with keys:
      - "files":  list[str]  — display names of ingested files (ordered)
      - "hashes": list[str]  — corresponding SHA-256 content hashes

    If the registry file does not exist yet (first run, or the chroma_db
    directory was just created) an empty registry is returned.
    """
    if _REGISTRY_PATH.exists():
        try:
            with open(_REGISTRY_PATH, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if "files" not in data:
                data["files"] = []
            if "hashes" not in data:
                data["hashes"] = []
            return data
        except (json.JSONDecodeError, OSError):
            pass
    return {"files": [], "hashes": []}


def save_ingested_registry(files: list[str], hashes: list[str]) -> None:
    """Persist the list of ingested file names and their content hashes to disk."""
    Path(PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    with open(_REGISTRY_PATH, "w", encoding="utf-8") as fh:
        json.dump({"files": files, "hashes": hashes}, fh, indent=2)


def register_ingested_file(name: str, content_hash: str) -> None:
    """Add a newly ingested file to the on-disk registry and session state."""
    registry = load_ingested_registry()
    if content_hash not in registry["hashes"]:
        registry["files"].append(name)
        registry["hashes"].append(content_hash)
        save_ingested_registry(registry["files"], registry["hashes"])

    from src.ui.sidebar import INGESTED_FILES_KEY, INGESTED_HASHES_KEY

    if INGESTED_FILES_KEY not in st.session_state:
        st.session_state[INGESTED_FILES_KEY] = []
    if INGESTED_HASHES_KEY not in st.session_state:
        st.session_state[INGESTED_HASHES_KEY] = set()

    if content_hash not in st.session_state[INGESTED_HASHES_KEY]:
        st.session_state[INGESTED_FILES_KEY].append(name)
        st.session_state[INGESTED_HASHES_KEY].add(content_hash)


def is_already_ingested(content_hash: str) -> bool:
    """Return True if a file with this content hash is already in the registry."""
    registry = load_ingested_registry()
    return content_hash in registry["hashes"]


# ---------------------------------------------------------------------------
# Embeddings & vector store
# ---------------------------------------------------------------------------


def get_embeddings() -> "HuggingFaceEmbeddings":
    """Return a local sentence-transformers embeddings model.

    Cached in `st.session_state` when running inside a Streamlit session,
    since constructing it loads the model weights (a few hundred ms to a
    couple seconds after the first, disk-cached download).
    """
    try:
        if _EMBEDDINGS_KEY in st.session_state:
            return st.session_state[_EMBEDDINGS_KEY]
    except Exception:
        pass

    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    try:
        st.session_state[_EMBEDDINGS_KEY] = embeddings
    except Exception:
        pass
    return embeddings


def get_vector_store() -> "Chroma":
    """Return this app's Chroma collection, persisted to disk at `PERSIST_DIR`."""
    try:
        if _VECTORSTORE_KEY in st.session_state:
            return st.session_state[_VECTORSTORE_KEY]
    except Exception:
        pass

    from langchain_chroma import Chroma

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=PERSIST_DIR,
    )
    try:
        st.session_state[_VECTORSTORE_KEY] = vectorstore
    except Exception:
        pass
    return vectorstore


def ingest_documents(chunks: list[Document]) -> int:
    """Embed and add already-chunked documents to the vector store.

    Returns the number of chunks ingested.
    """
    if not chunks:
        return 0
    get_vector_store().add_documents(chunks)
    return len(chunks)


@tool
def read_internal_documents(query: str) -> str:
    """Search the user's uploaded internal documents for relevant passages.

    Use this for questions about a file the user uploaded this session,
    such as a contract, report, or spreadsheet. Not for general knowledge
    or web-search questions.

    Returns:
        The most relevant excerpts found, tagged with their source filename.
    """
    results = get_vector_store().similarity_search(query, k=4)
    if not results:
        return (
            "No relevant results found. Either no documents have been "
            "uploaded yet, or none matched this query."
        )

    excerpts = [
        f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in results
    ]
    return "\n\n---\n\n".join(excerpts)
