"""Run one benchmark test suite in the child process."""

import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _execute(source: str, filename: str, namespace: dict[str, object]) -> None:
    """Compile and execute code in the namespace for this child task."""
    exec(compile(source, filename, "exec"), namespace)  # noqa: S102  # Runs only in the grade child.


def _failure(cause: str, detail: str) -> dict[str, str]:
    """Describe a failed test run for the parent process."""
    return {"status": "failed", "cause": cause, "detail": detail}


def _candidate_failure(error: BaseException) -> dict[str, str]:
    """Classify an error from loading or calling the saved answer."""
    match error:
        case SyntaxError():
            cause = "syntax_error"
        case AssertionError():
            cause = "assertion_failed"
        case RecursionError():
            cause = "recursion_error"
        case MemoryError():
            cause = "memory_error"
        case ModuleNotFoundError(name="numpy"):
            cause = "environment_error"
        case ImportError():
            cause = "import_error"
        case _:
            cause = "runtime_error"
    return _failure(cause, str(error))


def _check_answer(request: dict[str, str]) -> dict[str, str]:
    """Load the answer and benchmark independently and check the candidate."""
    # Execute the answer in its own namespace.
    answer: dict[str, object] = {"__name__": "humaneval_answer"}
    try:
        _execute(request["code"], "answer.py", answer)
    except (Exception, SystemExit) as error:
        return _candidate_failure(error)

    # Look up the callable named by the task's entry point.
    entry_point = request["entry_point"]
    candidate = answer.get(entry_point)
    if not callable(candidate):
        return _failure(
            "missing_entry_point", f"No callable {entry_point!r} in the answer."
        )

    # The benchmark prompt supplies helpers such as encode_cyclic.
    tests: dict[str, object] = {"__name__": "humaneval_tests"}
    try:
        # Put helpers and stubs into tests dict
        _execute(request["prompt"], "prompt.py", tests)
        # Replace the prompt's stub with function object
        tests[entry_point] = candidate
        # Load the benchmark's check function and its imports.
        _execute(request["test_code"], "tests.py", tests)
    except ModuleNotFoundError as error:
        if error.name == "numpy":
            return _failure("environment_error", str(error))
        return _failure("test_load_error", str(error))
    except (Exception, SystemExit) as error:
        return _failure("test_load_error", str(error))

    # Retrieve check function object from the benchmark
    check = tests.get("check")
    if not callable(check):
        return _failure("test_load_error", "The benchmark has no callable check.")
    try:
        # Execute the check with the candidate function object
        check(candidate)
    except (Exception, SystemExit) as error:
        return _candidate_failure(error)
    return {"status": "passed", "cause": "passed"}


def main() -> None:
    """Report version metadata or read a request and write its verdict."""
    if sys.argv[1:] == ["--environment"]:
        try:
            numpy_version: str | None = version("numpy")
        except PackageNotFoundError:
            numpy_version = None
        print(json.dumps({"python": platform.python_version(), "numpy": numpy_version}))
        return
    request_path, result_path = map(Path, sys.argv[1:])
    request = json.loads(request_path.read_text(encoding="utf-8"))
    verdict = _check_answer(request)
    result_path.write_text(json.dumps(verdict), encoding="utf-8")


if __name__ == "__main__":
    main()
