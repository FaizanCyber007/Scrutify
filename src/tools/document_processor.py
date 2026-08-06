"""Loads uploaded .pdf/.txt/.csv files and splits them into retrieval-ready chunks."""

import hashlib
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.documents import Document

_TEXT_SUFFIXES = {".txt", ".csv"}

# Tried in order; `latin-1` never raises `UnicodeDecodeError` (every byte
# 0x00-0xFF maps to a valid Unicode code point 1:1), so it's a guaranteed-
# to-succeed last resort — the loop below always terminates.
_ENCODING_FALLBACKS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")


class DocumentLoadError(Exception):
    """Raised when a file fails to load, with the real cause in the message."""


def content_hash(uploaded_file) -> str:
    """Return a SHA-256 hex digest of an uploaded file's bytes.

    Used to dedupe re-uploads by content rather than filename: two files
    named "report.txt" with different contents are different uploads and
    should both be ingested, while re-selecting the exact same file (same
    bytes) shouldn't silently create a second copy of it in the vector
    store just because the filename comparison alone can't tell them apart.
    """
    return hashlib.sha256(uploaded_file.getvalue()).hexdigest()


def _decode_text(raw: bytes) -> str:
    """Decode raw bytes to text, trying encodings from most to least strict.

    Real-world `.txt`/`.csv` uploads are frequently NOT UTF-8 — files
    exported from Excel in particular are commonly Windows-1252 or
    Latin-1. This is deliberately *not* delegated to
    `langchain_community`'s built-in `autodetect_encoding` (backed by
    `chardet`): verified live that `chardet` 7.x's `detect_all()` output
    includes a `mime_type` key that langchain_community's `FileEncoding`
    (a fixed 3-field NamedTuple) rejects with a `TypeError`, since
    `langchain_community` is itself in maintenance-only mode and hasn't
    been updated for current `chardet` releases. A short, deterministic
    fallback chain with no extra dependency avoids that fragility entirely.
    """
    for encoding in _ENCODING_FALLBACKS:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise AssertionError("unreachable: latin-1 never raises UnicodeDecodeError")


class DocumentProcessor:
    """Turns an uploaded file into chunked LangChain `Document`s.

    Supports `.pdf` (via `PyPDFLoader`), `.txt` (via `TextLoader`), and
    `.csv` (via `CSVLoader`, one `Document` per row — pairs well with
    `python_executor` for follow-up numeric analysis on what gets retrieved).

    All heavy imports (`langchain_community.document_loaders`,
    `langchain_text_splitters`) are deferred to `__init__` rather than
    module level: both transitively import `transformers` (the splitter for
    its optional HuggingFace-tokenizer support, the loaders as part of
    `langchain_community`'s shared import chain), a huge package whose
    module tree Streamlit's file watcher scans on every app startup. Since
    `app.py` imports this module unconditionally at the top of the script,
    a module-level import here would pay that cost on every launch even for
    sessions that never upload a file — deferring it to `__init__` means it
    only happens once a `DocumentProcessor` is actually constructed, which
    `app.py` only does inside its "a file was just uploaded" branch.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            # Chunk boundaries fall wherever `chunk_size` characters run out,
            # which can slice straight through a sentence that defines a key
            # term or a clause that only makes sense with what came before
            # it. Overlapping the tail of each chunk with the head of the
            # next means a chunk near a cut still carries some of the
            # surrounding context, so similarity search over it doesn't
            # retrieve a fragment that reads as meaningless or ambiguous on
            # its own.
            chunk_overlap=chunk_overlap,
        )

    def process(self, uploaded_file) -> list["Document"]:
        """Load and chunk a Streamlit `UploadedFile`.

        Raises `ValueError` if the file extension isn't `.pdf`, `.txt`, or
        `.csv`; raises `DocumentLoadError` if the file matches a supported
        extension but can't actually be parsed (e.g. a malformed PDF).
        """
        from langchain_community.document_loaders import (
            CSVLoader,
            PyPDFLoader,
            TextLoader,
        )

        loaders = {".pdf": PyPDFLoader, ".txt": TextLoader, ".csv": CSVLoader}

        suffix = Path(uploaded_file.name).suffix.lower()
        loader_cls = loaders.get(suffix)
        if loader_cls is None:
            raise ValueError(
                f"Unsupported file type '{suffix}'. Only .pdf, .txt, and "
                ".csv are supported."
            )

        raw_bytes = uploaded_file.getvalue()
        if suffix in _TEXT_SUFFIXES:
            # Normalize to UTF-8 ourselves up front (see `_decode_text`),
            # so the loader always sees clean UTF-8 and never needs its own
            # encoding detection.
            raw_bytes = _decode_text(raw_bytes).encode("utf-8")

        # LangChain's loaders read from a filesystem path, but Streamlit
        # hands us an in-memory buffer, so spool it to a temp file first.
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        try:
            loader = (
                loader_cls(tmp_path, encoding="utf-8")
                if suffix in _TEXT_SUFFIXES
                else loader_cls(tmp_path)
            )
            try:
                documents = loader.load()
            except Exception as exc:
                cause = exc.__cause__ or exc
                raise DocumentLoadError(
                    f"Could not read '{uploaded_file.name}': {cause}"
                ) from exc
            for doc in documents:
                doc.metadata["source"] = uploaded_file.name
            return self.splitter.split_documents(documents)
        finally:
            os.unlink(tmp_path)
