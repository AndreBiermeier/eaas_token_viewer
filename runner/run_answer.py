"""Execute one model answer and one test script in an isolated child process."""

from __future__ import annotations

import json
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any


def result(status: str, cause: str | None = None, detail: str = "") -> None:
    """Write one machine-readable runner result."""
    print(json.dumps({"status": status, "cause": cause, "detail": detail}))


def main() -> int:
    """Run code and tests supplied as JSON arguments."""
    if len(sys.argv) != 4:
        result("failed", "no_result", "expected code, tests, and entry point")
        return 1

    code_path = Path(sys.argv[1])
    test_path = Path(sys.argv[2])
    entry_point = sys.argv[3]

    try:
        code = code_path.read_text(encoding="utf-8")
        tests = test_path.read_text(encoding="utf-8")
    except OSError as error:
        result("failed", "test_load_error", str(error))
        return 1

    namespace: dict[str, Any] = {"__name__": "__main__"}
    try:
        compile(code, "answer.py", "exec")
    except SyntaxError as error:
        result("failed", "syntax_error", f"line {error.lineno}: {error.msg}")
        return 0

    try:
        exec(code, namespace, namespace)  # noqa: S102  # the exercise requires executing model code in this isolated child.
    except SystemExit:
        result("failed", "runtime_error", "SystemExit")
        return 0
    except RecursionError:
        result("failed", "recursion_error", "")
        return 0
    except ImportError as error:
        result("failed", "import_error", str(error))
        return 0
    except BaseException as error:
        result("failed", "runtime_error", str(error))
        return 0

    candidate = namespace.get(entry_point)
    if not callable(candidate):
        result("failed", "missing_entry_point", entry_point)
        return 0

    namespace["candidate"] = candidate
    try:
        compile(tests, "tests.py", "exec")
        exec(tests, namespace, namespace)  # noqa: S102  # test scripts are pinned dataset code.
        namespace["check"](candidate)
    except AssertionError as error:
        detail = str(error) or traceback.format_exc(limit=2)
        result("failed", "assertion_failed", detail)
        return 0
    except SystemExit:
        result("failed", "runtime_error", "SystemExit")
        return 0
    except RecursionError:
        result("failed", "recursion_error", "")
        return 0
    except ImportError as error:
        result("failed", "import_error", str(error))
        return 0
    except BaseException as error:
        result("failed", "runtime_error", f"{type(error).__name__}: {error}")
        return 0

    result("passed", "passed", "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
