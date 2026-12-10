"""Exercise the runner in a real child process with small benchmark fixtures."""

import sys
from pathlib import Path

import pytest

from token_viewer.humaneval.runner import run_test
from token_viewer.humaneval.vocabulary import Cause


def test_runner_loads_prompt_helpers_in_a_key_free_temp_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The child sees the prompt helper and uses a fresh working directory."""
    monkeypatch.setenv("HUMANEVAL_TEST_KEY", "test credential")
    verdict = run_test(
        code=(
            "import os\n"
            "from pathlib import Path\n"
            "def solve():\n"
            "    credential = os.getenv('HUMANEVAL_TEST_KEY')\n"
            "    return credential, Path.cwd().name.startswith('humaneval-')\n"
        ),
        prompt=(
            "def expected():\n    return None, True\n"
            'def solve():\n    """Task stub."""\n'
        ),
        entry_point="solve",
        test_code=(
            "def check(candidate):\n"
            "    assert candidate() == expected()\n"
            "    assert solve() == expected()\n"
        ),
        python=Path(sys.executable),
    )

    assert verdict.status == "passed", verdict


@pytest.mark.parametrize(
    ("code", "cause"),
    [
        ("def solve():\n    return 0\n", "assertion_failed"),
        ("def solve(:\n", "syntax_error"),
        ("def other():\n    return 1\n", "missing_entry_point"),
        ("def solve():\n    return expected\n", "runtime_error"),
    ],
)
def test_runner_classifies_answer_failures(code: str, cause: Cause) -> None:
    """Report failures, including a candidate trying to use a test-only name."""
    verdict = run_test(
        code=code,
        prompt="",
        entry_point="solve",
        test_code=(
            "expected = 1\ndef check(candidate):\n    assert candidate() == expected\n"
        ),
        python=Path(sys.executable),
    )

    assert verdict.status == "failed"
    assert verdict.cause == cause


def test_runner_times_out_a_slow_answer() -> None:
    """Stop a sleeping child once its time budget is exhausted."""
    verdict = run_test(
        code="import time\ndef solve():\n    time.sleep(10)\n",
        prompt="",
        entry_point="solve",
        test_code="def check(candidate):\n    candidate()\n",
        timeout_seconds=0.2,
        python=Path(sys.executable),
    )

    assert verdict.status == "failed"
    assert verdict.cause == "timeout"
