"""Tests for src/tools/document_processor.py."""

import pytest

from src.tools.document_processor import DocumentProcessor, content_hash
from tests.conftest import FakeUploadedFile


def test_txt_processing_chunks_and_tags_source():
    text = ("This is a test sentence about Scrutify. " * 100).encode("utf-8")
    fake = FakeUploadedFile("sample.txt", text)

    processor = DocumentProcessor(chunk_size=200, chunk_overlap=50)
    chunks = processor.process(fake)

    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "sample.txt" for chunk in chunks)
    assert all(len(chunk.page_content) <= 200 for chunk in chunks)


def test_csv_processing_one_document_per_row():
    csv_bytes = (
        b"name,revenue,quarter\n"
        b"Acme Corp,482000,Q3\n"
        b"Globex Inc,910500,Q3\n"
        b"Initech,275300,Q3\n"
    )
    fake = FakeUploadedFile("financials.csv", csv_bytes)

    processor = DocumentProcessor()
    chunks = processor.process(fake)

    assert len(chunks) == 3
    assert "Acme Corp" in chunks[0].page_content
    assert all(chunk.metadata["source"] == "financials.csv" for chunk in chunks)


def test_csv_with_windows_1252_encoding_is_read_correctly():
    # Regression test: a live upload of a real-world, Excel-exported CSV
    # (Windows-1252, not UTF-8 — very common) failed with an opaque "Error
    # loading <temp path>" because the loader was hardcoded to UTF-8.
    # `DocumentProcessor` now decodes text files itself with a fallback
    # chain instead of relying on langchain_community's `autodetect_encoding`
    # (which was found to be broken against current `chardet` releases).
    text = "name,notes\r\nAcme Corp,Cost — £500\r\n"  # em-dash, pound sign
    cp1252_bytes = text.encode("cp1252")
    fake = FakeUploadedFile("superstore_final_dataset.csv", cp1252_bytes)

    processor = DocumentProcessor()
    chunks = processor.process(fake)

    content = chunks[0].page_content
    assert "—" in content  # em-dash survived, not corrupted
    assert "£" in content  # pound sign survived, not corrupted
    assert "�" not in content  # no U+FFFD replacement-character corruption


def test_unsupported_extension_raises_value_error():
    fake = FakeUploadedFile("image.png", b"not a real image")
    processor = DocumentProcessor()

    with pytest.raises(ValueError, match="Unsupported file type"):
        processor.process(fake)


def test_content_hash_matches_for_identical_bytes():
    a = FakeUploadedFile("report.txt", b"hello world")
    b = FakeUploadedFile("report.txt", b"hello world")

    assert content_hash(a) == content_hash(b)


def test_content_hash_differs_for_different_bytes_same_name():
    a = FakeUploadedFile("report.txt", b"version one")
    b = FakeUploadedFile("report.txt", b"version two")

    assert content_hash(a) != content_hash(b)
