"""Tests for src/tools/python_repl.py's error resiliency and timeout."""

import multiprocessing
import time

import src.tools.python_repl as python_repl
from src.tools.python_repl import python_executor


def test_infinite_loop_is_killed_and_reports_timeout(monkeypatch):
    # Patch the timeout down so the test doesn't take 10+ real seconds.
    monkeypatch.setattr(python_repl, "_TIMEOUT_SECONDS", 2)

    start = time.monotonic()
    result = python_executor.invoke({"code": "while True:\n    pass"})
    elapsed = time.monotonic() - start

    assert "TimeoutError" in result
    assert "10s" in result  # message text is fixed regardless of the patched value
    # Generous upper bound: patched timeout (2s) + process spawn/teardown overhead.
    assert elapsed < 15


def test_killed_process_is_reaped_not_left_as_a_zombie(monkeypatch):
    monkeypatch.setattr(python_repl, "_TIMEOUT_SECONDS", 2)

    python_executor.invoke({"code": "while True:\n    pass"})

    # `.terminate()` alone can leave a process as a not-yet-reaped zombie
    # until something calls `.join()` on it; `multiprocessing.active_children()`
    # only reports processes still outstanding, so an empty list here
    # confirms the worker was actually reaped, not just signaled to die.
    assert multiprocessing.active_children() == []


def test_normally_completed_process_is_reaped_too():
    python_executor.invoke({"code": "print(1 + 1)"})

    assert multiprocessing.active_children() == []


def test_valid_code_returns_printed_output():
    result = python_executor.invoke({"code": "print(2 + 2)"})
    assert result.strip() == "4"


def test_syntax_error_is_returned_as_text_not_raised():
    result = python_executor.invoke({"code": "print(2 +"})
    assert "SyntaxError" in result


def test_runtime_exception_is_returned_as_text_not_raised():
    result = python_executor.invoke({"code": "1 / 0"})
    assert "ZeroDivisionError" in result


def test_no_output_gives_a_clear_message():
    result = python_executor.invoke({"code": "x = 1 + 1"})
    assert "no printed output" in result.lower()
