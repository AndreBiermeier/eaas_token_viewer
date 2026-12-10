"""Tests for the HumanEval+ command-line interface."""

import gzip
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from token_viewer.humaneval import cli
from token_viewer.humaneval.echo import echo_completion
from token_viewer.humaneval.runner import Verdict
from token_viewer.humaneval.verdicts import RunnerEnvironment, VerdictStore


def test_json_save_uses_run_folder_permissions_and_cleans_up_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the original file if replacing it with a sibling file fails."""
    destination = tmp_path / "echo" / "answers.json"
    original = {"HumanEval/0": "original"}
    cli.save_answers(original, destination)

    def blocked_replace(source: Path, target: str | Path) -> Path:
        """Check the staged file's location and simulate a file in use."""
        assert target == destination
        assert source.parent == destination.parent
        assert cli.load_answers(source) == {"HumanEval/0": "updated"}
        raise PermissionError("file in use")

    monkeypatch.setattr(Path, "replace", blocked_replace)
    with pytest.raises(PermissionError, match="file in use"):
        cli.save_answers({"HumanEval/0": "updated"}, destination)

    assert cli.load_answers(destination) == original
    assert list(destination.parent.iterdir()) == [destination]


def test_generate_echo_resumes_after_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    registry = tmp_path / "registry.toml"
    registry.write_text('[echo]\nroute = "echo"\n', encoding="utf-8")
    dataset = tmp_path / "tasks.jsonl.gz"
    task_ids = ["HumanEval/0", "HumanEval/1"]
    prompt = "def solve():\n"
    with gzip.open(dataset, "wt", encoding="utf-8") as file:
        for number, task_id in enumerate(task_ids):
            task = {
                "task_id": task_id,
                "prompt": prompt,
                "canonical_solution": f"    return {number}\n",
            }
            file.write(json.dumps(task) + "\n")

    answers_path = tmp_path / "runs" / "echo" / "answers.json"
    monkeypatch.setattr(cli, "PATH_TO_REGISTRY", registry)
    monkeypatch.setattr(cli, "PATH_TO_TASKS", dataset)
    monkeypatch.setattr(cli, "PATH_TO_ANSWERS", answers_path)
    monkeypatch.setattr(sys, "argv", ["humaneval", "generate", "echo", *task_ids])
    real_save = cli.save_answers

    def save_then_interrupt(answers: dict[str, Any], path: str | Path) -> None:
        real_save(answers, path)
        raise KeyboardInterrupt("simulated interruption after saving")

    with (
        patch.object(cli, "save_answers", side_effect=save_then_interrupt),
        pytest.raises(KeyboardInterrupt, match="simulated interruption after saving"),
    ):
        cli.main()

    before_restart = cli.load_answers(answers_path)
    assert list(before_restart) == [task_ids[0]]

    with patch.object(cli, "echo_completion", wraps=echo_completion) as generate:
        cli.main()

    generate.assert_called_once_with(prompt, "    return 1\n")
    after_restart = cli.load_answers(answers_path)
    assert set(after_restart) == set(task_ids)
    assert after_restart[task_ids[0]] == before_restart[task_ids[0]]
    assert capsys.readouterr().out == "1 saved, 1 reused.\n"


def test_grade_matches_only_the_selected_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Grade the selected task once per configuration and keep its answer intact."""
    dataset = tmp_path / "tasks.jsonl.gz"
    with gzip.open(dataset, "wt", encoding="utf-8") as file:
        for task_id, entry_point in [
            ("HumanEval/0", "first"),
            ("HumanEval/1", "second"),
        ]:
            file.write(
                json.dumps(
                    {
                        "task_id": task_id,
                        "entry_point": entry_point,
                        "prompt": f'def {entry_point}():\n    """Return a number."""\n',
                        "test": "def check(candidate):\n    assert candidate() == 1\n",
                    }
                )
                + "\n"
            )

    runs = tmp_path / "runs"
    answers_path = runs / "echo" / "answers.json"
    cli.save_answers(
        {
            "HumanEval/0": echo_completion("def first():\n", "    return 0\n"),
            "HumanEval/1": echo_completion("def second():\n", "    return 1\n"),
        },
        answers_path,
    )
    before = answers_path.read_bytes()
    monkeypatch.setattr(cli, "RUNS_DIRECTORY", runs)
    monkeypatch.setattr(cli, "PATH_TO_TASKS", dataset)
    monkeypatch.setattr(cli, "PATH_TO_PLUS_TASKS", tmp_path / "missing-plus.jsonl.gz")
    monkeypatch.setattr(
        cli,
        "read_runner_environment",
        lambda: RunnerEnvironment(runner_sha256="runner", python="3.13", numpy="2.5"),
    )
    monkeypatch.setattr(
        sys, "argv", ["humaneval", "grade", "echo", "HumanEval/1", "--oracle", "base"]
    )

    with patch.object(
        cli, "grade_answer", return_value=Verdict(status="passed", cause="passed")
    ) as grade:
        cli.main()

    grade.assert_called_once()
    task, suite = grade.call_args.args
    assert task.task_id == "HumanEval/1"
    assert task.entry_point == "second"
    assert suite.oracle == "base"
    assert capsys.readouterr().out.splitlines() == [
        "Grading 'echo' (1 selected, extractor 2).",
        "HumanEval/1 base passed",
        "base: 1 passed, 0 failed, 0 excluded, 0 ungraded.",
        "1 new verdicts, 0 reused.",
    ]
    store = VerdictStore(answers_path.parent)
    original_key = store.read().active["base"]
    path = answers_path.with_name("verdicts.json")
    original_mtime = path.stat().st_mtime_ns
    with patch.object(cli, "grade_answer") as grade:
        cli.main()
    grade.assert_not_called()
    assert capsys.readouterr().out.endswith("0 new verdicts, 1 reused.\n")
    assert path.stat().st_mtime_ns == original_mtime

    original_argv = sys.argv
    monkeypatch.setattr(sys, "argv", [*original_argv, "--timeout", "60"])
    with patch.object(
        cli, "grade_answer", return_value=Verdict(status="passed", cause="passed")
    ) as grade:
        cli.main()
    grade.assert_called_once_with(task, suite, timeout_seconds=60.0)
    ledger = store.read()
    assert ledger.active["base"] != original_key
    assert len(ledger.versions) == 2
    assert list(ledger.versions[original_key].results) == ["HumanEval/1"]

    monkeypatch.setattr(sys, "argv", original_argv)
    with patch.object(cli, "grade_answer") as grade:
        cli.main()
    grade.assert_not_called()
    assert store.read().active["base"] == original_key
    assert answers_path.read_bytes() == before

    answers = cli.load_answers(answers_path)
    answers["HumanEval/1"] = echo_completion("def second():\n", "    return 2\n")
    cli.save_answers(answers, answers_path)
    with patch.object(
        cli,
        "grade_answer",
        return_value=Verdict(status="failed", cause="assertion_failed"),
    ) as grade:
        cli.main()
    grade.assert_called_once()
    assert store.read().versions[original_key].results["HumanEval/1"].status == "failed"
