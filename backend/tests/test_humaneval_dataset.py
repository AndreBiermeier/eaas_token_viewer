"""Tests for loading pinned HumanEval+ task records."""

import gzip
import json
from pathlib import Path

import pytest

from token_viewer.humaneval.dataset import DatasetError, read_tasks


def test_reads_one_valid_task(tmp_path: Path) -> None:
    """A gzip JSONL file becomes a typed HumanEvalTask."""
    path = tmp_path / "tasks.jsonl.gz"
    record = {
        "task_id": "HumanEval/0",
        "prompt": "def add(a, b):\n",
        "entry_point": "add",
        "canonical_solution": "    return a + b\n",
        "test": "assert add(1, 2) == 3\n",
    }
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")

    [task] = list(read_tasks(path))

    assert task.task_id == "HumanEval/0"
    assert task.prompt == record["prompt"]
    assert task.entry_point == "add"
    assert task.canonical_solution == record["canonical_solution"]
    assert task.fields["test"] == record["test"]


def test_rejects_a_task_missing_required_fields(tmp_path: Path) -> None:
    """A malformed dataset record fails with its line number."""
    path = tmp_path / "tasks.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps({"task_id": "HumanEval/0"}) + "\n")

    with pytest.raises(DatasetError, match="line 1"):
        list(read_tasks(path))
