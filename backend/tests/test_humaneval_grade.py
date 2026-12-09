"""Tests for grading saved Echo answers from the command line."""

import gzip
import hashlib
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from token_viewer.humaneval import grade
from token_viewer.humaneval.cli import main
from token_viewer.humaneval.runner import RunnerResult
from token_viewer.humaneval.vocabulary import Oracle


def test_grade_command_reads_saved_answer_and_runs_both_oracles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    task = {
        "task_id": "HumanEval/0",
        "entry_point": "add",
        "prompt": "def add(a, b):\n",
        "canonical_solution": "    return a + b\n",
        "base_input": [[1, 2]],
        "plus_input": [[3, 4]],
        "atol": 0,
    }
    dataset_bytes = gzip.compress((json.dumps(task) + "\n").encode("utf-8"), mtime=0)
    dataset = tmp_path / "downloads" / "HumanEvalPlus.jsonl.gz"
    dataset.parent.mkdir()
    dataset.write_bytes(dataset_bytes)
    dataset_hash = hashlib.sha256(dataset_bytes).hexdigest()
    (tmp_path / "sources.toml").write_text(
        "[humanevalplus]\n[[humanevalplus.files]]\n"
        'file = "HumanEvalPlus.jsonl.gz"\n'
        f'bytes = {len(dataset_bytes)}\nsha256 = "{dataset_hash}"\n',
        encoding="utf-8",
    )

    run_directory = tmp_path / "runs" / "echo-test"
    answers = run_directory / "answers"
    answers.mkdir(parents=True)
    (run_directory / "run.json").write_text(
        json.dumps(
            {
                "source": "generated",
                "generation_identity": {
                    "fields": {
                        "experiment": "echo",
                        "dataset": {"sha256": dataset_hash},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (answers / "HumanEval_0.json").write_text(
        json.dumps(
            {
                "task_id": "HumanEval/0",
                "final": {
                    "status": "ok",
                    "content": "```python\ndef add(a, b):\n    return a + b\n```",
                },
            }
        ),
        encoding="utf-8",
    )

    calls: list[tuple[str, Oracle]] = []

    def fake_run_oracle(
        task_data: Mapping[str, Any], code: str, oracle: Oracle
    ) -> RunnerResult:
        calls.append((task_data["task_id"], oracle))
        assert code == "def add(a, b):\n    return a + b\n"
        return RunnerResult("passed", "passed", 0.01, "All inputs passed.")

    monkeypatch.setattr(grade, "run_oracle", fake_run_oracle)
    monkeypatch.setattr(sys, "argv", ["humaneval", "grade", "echo"])

    main()

    assert calls == [("HumanEval/0", "base"), ("HumanEval/0", "plus")]
    output = capsys.readouterr().out
    assert "HumanEval/0" in output
    assert "base: 1/1 passed" in output
    assert "plus: 1/1 passed" in output
