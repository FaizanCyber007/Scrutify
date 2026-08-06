"""Shared pytest fixtures/helpers."""


class FakeUploadedFile:
    """Minimal stand-in for Streamlit's `UploadedFile` (name + getvalue())."""

    def __init__(self, name: str, content: bytes) -> None:
        self.name = name
        self._content = content

    def getvalue(self) -> bytes:
        return self._content
