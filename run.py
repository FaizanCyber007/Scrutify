"""
run.py — Scrutify startup wrapper.

Run this instead of `python -m streamlit run app.py`:

    python run.py

WHY THIS EXISTS — Python 3.14 + Windows AppControl:
  Python 3.14 moved blake2b, sha3, and related hash algorithms from OpenSSL
  into a new native C extension module called `hashing.pyd`. This DLL is
  loaded lazily — only when one of those algorithms is first called.

  Windows Application Control (AppLocker / WDAC) policies on managed machines
  block DLL loading from non-main threads. LangChain's tool-calling pipeline
  runs inside a `concurrent.futures.ThreadPoolExecutor`, so when any package
  inside that pool uses blake2b or sha3 for the first time, it tries to load
  `hashing.pyd` from a worker thread — and AppControl blocks it.

  `python -m streamlit run app.py` starts Streamlit's event loop in the main
  thread, then runs `app.py` in a "script runner" sub-thread. Any warmup code
  inside `app.py` therefore ALSO runs in a non-main thread — useless.

  This wrapper runs in the true OS main thread, forces every relevant hash
  algorithm to load its native extension NOW, then hands control to Streamlit.
  Once a DLL is mapped into the process by the main thread, all worker threads
  can call into it freely — Windows does not re-check AppControl for an
  already-loaded DLL.
"""

import sys
import os

# ── Step 1: Pre-load ALL native hash extensions in the real main thread ───────
import hashlib

# Touch every algorithm in `algorithms_guaranteed` to force Python to load
# whichever native extension backs each one (could be _hashlib, _blake2,
# _sha3, or the new Python 3.14 `hashing` module).
for _algo in sorted(hashlib.algorithms_guaranteed):
    try:
        hashlib.new(_algo, b"scrutify_dll_warmup")
    except (ValueError, TypeError):
        pass

# Also try importing `hashing` directly — Python 3.14's new native module.
# If this is a 3.13 or earlier interpreter it simply won't exist; that's fine.
try:
    import hashing as _hashing  # noqa: F401 — side-effect: loads hashing.pyd

    del _hashing
except ImportError:
    pass

# ── Step 2: Pre-load cffi backend (cryptography → google-auth dependency) ─────
try:
    import _cffi_backend  # noqa: F401
except ImportError:
    pass

# ── Step 3: Pre-load SSL extensions ───────────────────────────────────────────
try:
    import _ssl  # noqa: F401
    import ssl  # noqa: F401
except ImportError:
    pass

# ── Step 4: Disable LangSmith tracing (reduces worker-thread hashing) ─────────
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")

print(
    "[run.py] DLL warmup complete — hashing.pyd and friends pre-loaded in main thread.",
    flush=True,
)

# ── Step 5: Launch Streamlit ───────────────────────────────────────────────────
# Guarded by `if __name__ == "__main__":` because `src/tools/python_repl.py`
# runs untrusted code in a `multiprocessing` worker process. On Windows,
# `multiprocessing`'s spawn start method re-imports this file (as
# `__mp_main__`, not `__main__`) in every child process to reconstruct
# module state. Without this guard, that re-import would re-run
# `stcli.main()` and try to boot a second Streamlit server inside the
# worker process — confirmed via a direct reproduction: an unguarded
# top-level `Process(...).start()` call in a script shaped like this one
# crashed with "RuntimeError: An attempt has been made to start a new
# process before the current process has finished its bootstrapping
# phase." Steps 1-4 above stay unguarded since they're idempotent
# (hash/DLL/SSL warmup, an env var default) and are cheap and harmless to
# redo in a worker process.
if __name__ == "__main__":
    # `--server.fileWatcherType=none` disables Streamlit's LocalSourcesWatcher
    # entirely (confirmed in streamlit/runtime/app_session.py: the watcher
    # object is only constructed when fileWatcherType != "none"). "poll" was
    # tried first but does NOT help — update_watched_modules() still runs on
    # every rerun regardless of poll vs watchdog, and it's that scan (calling
    # hasattr() on every module in sys.modules) which trips `transformers`'
    # lazy-import machinery and prints hundreds of harmless-but-noisy
    # "torchvision not installed" tracebacks. Trade-off: editing source files
    # no longer auto-reloads the running app — press "R" in the browser (or
    # restart run.py) to pick up code changes.
    sys.argv = [
        "streamlit",
        "run",
        "app.py",
        "--server.fileWatcherType=none",
    ]

    from streamlit.web import cli as stcli

    sys.exit(stcli.main())
