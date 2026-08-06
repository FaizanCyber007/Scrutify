"""Code-execution plugin: lets the agent run Python and self-correct on errors.

Runs LLM-generated code in an isolated `multiprocessing` worker process with
a hard 10-second wall-clock budget, so a hallucinated infinite loop (e.g.
`while True: pass`) gets killed instead of hanging the agent turn — and, by
running out-of-process, a crash in the executed code can't take down the
Streamlit app itself. This still isn't a real security sandbox: no
filesystem/network isolation. Do not expose this tool to untrusted end users
without adding real isolation (e.g. a locked-down container).

WHY A PLAIN `multiprocessing.Process` AND NOT `langchain_experimental.PythonREPL`:
  `PythonREPL`'s own multiprocessing-based timeout path was tried first and
  hit a Windows-only failure: on Python 3.14, starting its worker raised
  "DLL load failed while importing hashing: An Application Control policy
  has blocked this file." `hashing.pyd` (Python 3.14's native blake2b/sha3
  extension) is blocked by Windows Application Control policies when loaded
  from a non-main thread — the same root cause `run.py`/`app.py` already
  work around for `ThreadPoolExecutor`-based embedding calls by warming up
  `hashing.pyd` from the true main thread before Streamlit starts (see
  `src/memory/vector_store.py`'s module docstring). A plain
  `multiprocessing.Process` target runs in the *child's own main thread*,
  which is a different situation and does not hit that check — confirmed
  with a direct smoke test spawning a worker process on this Windows +
  Python 3.14 stack.

  Getting this right on Windows also required guarding `run.py`'s
  `stcli.main()` call behind `if __name__ == "__main__":` — see the comment
  there for why an unguarded entry script is fatal once anything in the app
  calls `multiprocessing.Process(...).start()`.
"""

import io
import multiprocessing
import traceback
from contextlib import redirect_stdout

from langchain_core.tools import tool

_TIMEOUT_SECONDS = 10


def _execute_in_worker(code: str, result_queue: "multiprocessing.Queue") -> None:
    """Run in the child process: exec `code`, push the result back via queue."""
    stdout_capture = io.StringIO()
    # A shared namespace so multi-statement code works correctly (variables
    # defined in one statement are visible in the next, just like a real REPL).
    exec_globals: dict = {}

    try:
        with redirect_stdout(stdout_capture):
            exec(code, exec_globals)  # noqa: S102
    except Exception:
        # Return the full traceback as text so the LLM can read the error,
        # understand what went wrong, and retry with corrected code.
        error_text = traceback.format_exc()
        captured = stdout_capture.getvalue()
        if captured.strip():
            result_queue.put(f"{captured}\n--- Error ---\n{error_text}")
        else:
            result_queue.put(f"Execution error:\n{error_text}")
        return

    output = stdout_capture.getvalue()
    result_queue.put(
        output if output.strip() else "Code executed with no printed output."
    )


@tool
def python_executor(code: str) -> str:
    """Execute a snippet of Python code and return its printed output.

    Use this to perform calculations, data manipulation, or any task better
    solved by writing and running code than by reasoning about it in words
    (e.g. summing a column of numbers, parsing structured text, date
    arithmetic). The code must explicitly `print(...)` anything you want to
    see back — expression results are not auto-printed.

    Runs in an isolated worker process with a 10-second timeout. If the code
    raises an exception (including a syntax error), the error is returned as
    text instead of the app crashing — read it and retry with corrected
    code. If it runs longer than 10 seconds (e.g. an infinite loop), it is
    killed and a timeout message is returned instead.

    Args:
        code: A self-contained Python snippet to execute.

    Returns:
        Whatever the code printed to stdout, an error description if
        execution failed, or a timeout message if it ran too long.
    """
    result_queue: "multiprocessing.Queue" = multiprocessing.Queue()
    process = multiprocessing.Process(
        target=_execute_in_worker, args=(code, result_queue)
    )
    process.start()
    process.join(_TIMEOUT_SECONDS)

    if process.is_alive():
        process.terminate()
        process.join()
        return "TimeoutError: Execution exceeded 10s. Check for infinite loops."

    if not result_queue.empty():
        return result_queue.get()

    # Process exited without putting anything on the queue — e.g. it was
    # killed by the OS (segfault, OOM) rather than raising a catchable
    # Python exception.
    return (
        "Execution error: worker process exited unexpectedly "
        f"(exit code {process.exitcode}) with no output."
    )
