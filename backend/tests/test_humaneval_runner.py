"""Tests for running one answer against one HumanEval oracle."""

import gzip
import json
from pathlib import Path

import pytest

from token_viewer.humaneval.extract import extract_code
from token_viewer.humaneval.runner import RunnerError, run_oracle

TASK = {
    "task_id": "HumanEval/0",
    "entry_point": "double",
    "prompt": "def double(value):\n",
    "canonical_solution": "    return value * 2\n",
    "base_input": [[1]],
    "plus_input": [[2]],
    "atol": 0,
}


def test_base_runs_original_inputs_and_plus_includes_them() -> None:
    answer = "def double(value):\n    return 2 if value == 1 else -1\n"

    base = run_oracle(TASK, answer, "base")
    plus = run_oracle(TASK, answer, "plus")

    assert base.status == "passed"
    assert plus.status == "failed"
    assert plus.cause == "assertion_failed"


def test_excludes_plus_cases_that_violate_humaneval_32_contract() -> None:
    task = {**TASK, "task_id": "HumanEval/32"}

    result = run_oracle(task, "def double(value): return value", "plus")

    assert result.status == "excluded"
    assert result.cause == "excluded"


def test_each_run_gets_a_clean_directory_and_no_backend_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HUMANEVAL_TEST_SECRET", "must-not-reach-child")
    creates_file = (
        "from pathlib import Path\n"
        "def double(value):\n"
        "    Path('leftover').write_text('x')\n"
        "    return value * 2\n"
    )
    checks_environment = (
        "import os\n"
        "from pathlib import Path\n"
        "def double(value):\n"
        "    return (os.getenv('HUMANEVAL_TEST_SECRET') is None "
        "and not Path('leftover').exists())\n"
    )
    task = {
        **TASK,
        "canonical_solution": "    return True\n",
        "base_input": [[1]],
    }

    first = run_oracle(TASK, creates_file, "base")
    second = run_oracle(task, checks_environment, "base")

    assert first.status == "passed"
    assert second.status == "passed"


def test_time_limit_returns_a_timeout_verdict() -> None:
    answer = "def double(value):\n    while True:\n        pass\n"
    result = run_oracle(TASK, answer, "base", timeout_seconds=2)

    assert result.status == "failed"
    assert result.cause == "timeout"


def test_rejects_non_positive_time_limits() -> None:
    with pytest.raises(RunnerError):
        run_oracle(TASK, "def double(value): return value", "base", timeout_seconds=0)


def test_downloaded_task_and_echo_answer_pass_both_oracles() -> None:
    backend = Path(__file__).resolve().parents[1]
    dataset_path = backend / "downloads" / "HumanEvalPlus.jsonl.gz"
    if not dataset_path.is_file():
        pytest.skip("Run `uv run humaneval download` in backend to get HumanEval+.")

    task = None
    with gzip.open(dataset_path, "rt", encoding="utf-8") as dataset:
        for line in dataset:
            if line.strip():
                record = json.loads(line)
                if record["task_id"] == "HumanEval/0":
                    task = record
                    break
    assert task is not None, "HumanEval/0 was not found in the downloaded dataset."

    answer_path = backend.parent / "samples" / "humaneval_0_answer_echo.json"
    answer = json.loads(answer_path.read_text(encoding="utf-8"))
    assert answer["task_id"] == task["task_id"]
    code = extract_code(answer["final"]["content"])
    assert code is not None

    base = run_oracle(task, code, "base")
    plus = run_oracle(task, code, "plus")

    assert base.status == "passed", base.detail
    assert plus.status == "passed", plus.detail
