"""Child process: execute one answer and compare it with the reference outputs."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any


def _failure(cause: str, error: BaseException | str) -> dict[str, str]:
    """Build a failed result with a short, readable explanation.

    Returns ``status="failed"``, the failure ``cause``, and ``detail`` with the
    exception type/message or supplied explanation, truncated to 1000 characters.
    """
    detail = (
        f"{type(error).__name__}: {error}"
        if isinstance(error, BaseException)
        else error
    )
    return {"status": "failed", "cause": cause, "detail": detail[:1000]}


def _cause(error: BaseException) -> str:
    """Map an answer-code exception to the runner's cause vocabulary."""
    if isinstance(error, SyntaxError):
        return "syntax_error"
    if isinstance(error, ModuleNotFoundError):
        return "environment_error" if error.name == "numpy" else "import_error"
    if isinstance(error, RecursionError):
        return "recursion_error"
    if isinstance(error, MemoryError):
        return "memory_error"
    return "runtime_error"


def _same_output(
    actual: object, expected: object, atol: float, numpy: ModuleType
) -> bool:
    """Compare a candidate output with its reference output."""
    # Try exact equality first. Array equality is element-wise, so all elements
    # must match before the outputs can be accepted as an exact match.
    exact = actual == expected
    if isinstance(exact, numpy.ndarray):
        if bool(numpy.all(exact)):
            return True
    elif bool(exact):
        return True

    # Do not let the numeric fallback treat different return types as equivalent.
    if type(actual) is not type(expected):
        return False

    # allclose can broadcast sequences; reject different lengths before using it.
    if isinstance(expected, (list, tuple)) and len(actual) != len(expected):
        return False

    # Tolerance is only useful for float results: scalar, all-float sequence,
    # or a floating-point NumPy array.
    float_output = isinstance(expected, float) or (
        isinstance(expected, (list, tuple))
        and bool(expected)
        and all(isinstance(value, float) for value in expected)
    )
    if isinstance(expected, numpy.ndarray):
        float_output = expected.dtype in (numpy.float32, numpy.float64)

    # HumanEval+ supplies atol; when it is zero for float output, use 1e-6.
    if atol == 0 and float_output:
        atol = 1e-6

    # Final fallback: every numeric value must be within relative/absolute tolerance.
    return atol != 0 and bool(numpy.allclose(actual, expected, rtol=1e-7, atol=atol))


def evaluate(payload: dict[str, Any]) -> dict[str, str]:
    """Run both functions on every selected input and return one verdict.

    The result has ``status``, ``cause`` and ``detail`` fields. ``passed`` means
    every input matched; ``failed`` includes a cause and a short explanation.
    """
    try:
        import numpy
    except ModuleNotFoundError as error:
        return _failure("environment_error", error)

    entry_point = payload["entry_point"]
    inputs = payload["inputs"]

    # Execute the trusted reference and calculate expected outputs for all inputs.
    try:
        reference_globals: dict[str, Any] = {}
        exec(  # noqa: S102  # pinned HumanEval reference code, isolated in this child
            compile(payload["reference_code"], "<reference>", "exec"), reference_globals
        )
        reference = reference_globals[entry_point]
        # Save the results of the executed solution funtion (with the attributes from the input)
        expected = [reference(*copy.deepcopy(arguments)) for arguments in inputs]
    except BaseException as error:
        return _failure("test_load_error", error)

    # Load the submitted answer separately so it cannot replace the reference function.
    try:
        answer_globals: dict[str, Any] = {}
        exec(  # noqa: S102  # model code must run in this isolated child process
            compile(payload["code"], "<answer>", "exec"), answer_globals
        )
    except BaseException as error:
        return _failure(_cause(error), error)

    # The answer must define the task's requested function.
    candidate = answer_globals.get(entry_point)
    if not callable(candidate):
        return _failure(
            "missing_entry_point", f"No callable {entry_point!r} in answer."
        )

    # Call the answer for each input and stop at the first mismatch or exception.
    try:
        for index, (arguments, expected_output) in enumerate(
            zip(inputs, expected, strict=True)
        ):
            # actual is the answer's output; expected_output came from the reference.
            # run the written function of the llm (also with the input of the test) and save the
            # function answer in actual
            actual = candidate(*copy.deepcopy(arguments))
            # This is where the model answer and trusted reference outputs are compared.
            if not _same_output(actual, expected_output, payload["atol"], numpy):
                return _failure(
                    "assertion_failed",
                    f"Output mismatch for test input {index + 1}.",
                )
    except BaseException as error:
        return _failure(_cause(error), error)

    # All selected test inputs matched the reference outputs.
    return {
        "status": "passed",
        "cause": "passed",
        "detail": f"All {len(inputs)} inputs passed.",
    }


def main() -> None:
    """Read the parent's JSON request and print the verdict as one JSON line."""
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    # Hide output from reference/answer code so stdout contains only the verdict.
    with (
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        result = evaluate(request)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
