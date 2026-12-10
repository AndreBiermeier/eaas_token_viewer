"""Tests for interruption-safe HumanEval answer storage."""

from pathlib import Path

import pytest

from token_viewer.humaneval.store import HumanEvalStore


def test_answer_is_reused_and_preserves_existing_answers(tmp_path: Path) -> None:
    """Saving another task leaves earlier answers usable."""
    store = HumanEvalStore(tmp_path / "runs", "echo-v1")
    store.ensure_run("echo", "dataset-sha256")

    first = {"task_id": "HumanEval/0", "status": "ok", "content": "answer 0"}
    second = {"task_id": "HumanEval/1", "status": "ok", "content": "answer 1"}

    store.save_answer(first)
    store.save_answer(second)

    assert store.has_answer("HumanEval/0")
    assert store.has_answer("HumanEval/1")
    assert store.load_answers()["HumanEval/0"] == first


def test_run_rejects_a_different_experiment_or_dataset(tmp_path: Path) -> None:
    """One run ID cannot silently combine answers from incompatible runs."""
    store = HumanEvalStore(tmp_path / "runs", "same-id")
    store.ensure_run("echo", "dataset-sha256")

    with pytest.raises(ValueError, match="another experiment"):
        store.ensure_run("nemotron", "dataset-sha256")
    with pytest.raises(ValueError, match="another dataset"):
        store.ensure_run("echo", "other-dataset")


def test_partial_json_line_does_not_hide_completed_answers(tmp_path: Path) -> None:
    """An interrupted append leaves existing complete answers readable."""
    store = HumanEvalStore(tmp_path / "runs", "echo-v1")
    store.ensure_run("echo", "dataset-sha256")
    store.save_answer({"task_id": "HumanEval/0", "status": "ok"})

    with store.answers_file.open("a", encoding="utf-8") as stream:
        stream.write('{"task_id":"HumanEval/1"')

    assert store.load_answers().keys() == {"HumanEval/0"}
