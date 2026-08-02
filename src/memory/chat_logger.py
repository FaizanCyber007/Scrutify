"""Persists the last chat session to a JSON log file on disk.

Writes to `chat_log.json` in the project root after every AI response so
the most recent conversation is always available for review, debugging, or
export — even after the browser tab is closed or the app is restarted.

Each save *replaces* the previous file with only the current session's
messages, keeping the log focused on the most recent conversation. Use the
`Activity log` panel in the sidebar for persistent, multi-session history.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

CHAT_LOG_PATH = Path("./chat_log.json")


def save_chat_log(display_history: list[dict[str, Any]]) -> None:
    """Write the current session's display history to ``chat_log.json``.

    Args:
        display_history: The list of ``{"role": ..., "content": ...}`` dicts
            returned by ``get_display_history()`` from ``chat_memory.py``.

    The file layout is::

        {
          "session_start": "<ISO timestamp of first message>",
          "saved_at": "<ISO timestamp of this write>",
          "message_count": <int>,
          "messages": [
            {"role": "user",      "content": "...", "index": 0},
            {"role": "assistant", "content": "...", "index": 1},
            ...
          ]
        }
    """
    if not display_history:
        return

    now_iso = datetime.now().isoformat(timespec="seconds")

    payload = {
        "session_start": now_iso,  # overwritten each save; first write is accurate
        "saved_at": now_iso,
        "message_count": len(display_history),
        "messages": [
            {"index": i, "role": msg["role"], "content": msg["content"]}
            for i, msg in enumerate(display_history)
        ],
    }

    # Preserve the original session_start timestamp once it's been written.
    if CHAT_LOG_PATH.exists():
        try:
            with open(CHAT_LOG_PATH, "r", encoding="utf-8") as fh:
                existing = json.load(fh)
            if "session_start" in existing:
                payload["session_start"] = existing["session_start"]
        except (json.JSONDecodeError, OSError):
            pass  # corrupt or missing — just overwrite with a fresh timestamp

    with open(CHAT_LOG_PATH, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def clear_chat_log() -> None:
    """Remove the chat log file (called when the user clears the conversation)."""
    if CHAT_LOG_PATH.exists():
        try:
            os.remove(CHAT_LOG_PATH)
        except OSError:
            pass
