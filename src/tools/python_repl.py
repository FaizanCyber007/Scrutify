"""Code-execution plugin: lets the agent run Python and self-correct on errors.

SECURITY NOTE: `python_executor` executes arbitrary code via `exec()` with no
real sandboxing — no filesystem/network isolation. This is an accepted
trade-off for a local, single-user Phase 2 prototype. Do not expose this tool
to untrusted end users without adding real isolation (e.g. a locked-down
container or subprocess with resource limits).

WHY NOT langchain_experimental.PythonREPL:
  PythonREPL uses multiprocessing with a worker process when a timeout is set.
  On Python 3.14, multiprocessing spawns a subprocess that tries to import the
  new `hashing` built-in extension module (hashing.pyd), which Windows
  Application Control policies commonly block — producing the error:
    "DLL load failed while importing hashing: An Application Control policy
    has blocked this file."
  Running exec() directly in-process avoids any subprocess spawn and therefore
  avoids the DLL block entirely, at the cost of a hard timeout (replaced by a
  signal-based approach on Unix; on Windows we accept no timeout rather than
  triggering the policy violation).
"""

import io
import traceback
from contextlib import redirect_stdout

from langchain_core.tools import tool


@tool
def python_executor(code: str) -> str:
    """Execute a snippet of Python code and return its printed output.

    Use this to perform calculations, data manipulation, or any task better
    solved by writing and running code than by reasoning about it in words
    (e.g. summing a column of numbers, parsing structured text, date
    arithmetic). The code must explicitly `print(...)` anything you want to
    see back — expression results are not auto-printed.

    If the code raises an exception (including a syntax error), the error
    is returned as text instead of the app crashing — read it and retry
    with corrected code.

    Args:
        code: A self-contained Python snippet to execute.

    Returns:
        Whatever the code printed to stdout, or an error description if
        execution failed.
    """
    stdout_capture = io.StringIO()
    # A shared namespace so multi-statement code works correctly (variables
    # defined in one statement are visible in the next, just like a real REPL).
    exec_globals: dict = {}

    try:
        with redirect_stdout(stdout_capture):
            exec(code, exec_globals)  # noqa: S102
    except Exception:
        # Return the full traceback as text so the LLM can read the error,
        # understand what went wrong, and retry with corrected code — the
        # same self-correction loop PythonREPL supported.
        error_text = traceback.format_exc()
        captured = stdout_capture.getvalue()
        if captured.strip():
            # Include any output that was printed before the exception.
            return f"{captured}\n--- Error ---\n{error_text}"
        return f"Execution error:\n{error_text}"

    output = stdout_capture.getvalue()
    return output if output.strip() else "Code executed with no printed output."
