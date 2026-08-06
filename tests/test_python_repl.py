"""Tests for src/tools/python_repl.py's error resiliency."""

from src.tools.python_repl import python_executor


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
