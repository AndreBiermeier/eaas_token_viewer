"""Build the comparison view-model from the stored runs."""

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from token_viewer.humaneval.generate import DATASET_FILE
from token_viewer.humaneval.store_controller import StoreComparisonController

TASKS = [
    {"task_id": "HumanEval/0", "prompt": "def zero():\n"},
    {"task_id": "HumanEval/1", "prompt": "def one():\n"},
]


def prepare_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_runs: bool = True
) -> None:
    monkeypatch.chdir(tmp_path)
    dataset_bytes = gzip.compress(
        "".join(json.dumps(task) + "\n" for task in TASKS).encode(), mtime=0
    )
    dataset_path = tmp_path / "downloads" / DATASET_FILE
    dataset_path.parent.mkdir()
    dataset_path.write_bytes(dataset_bytes)
    dataset_hash = hashlib.sha256(dataset_bytes).hexdigest()
    (tmp_path / "sources.toml").write_text(
        '[humanevalplus]\nrelease = "test release"\n'
        "[[humanevalplus.files]]\n"
        f'file = "{DATASET_FILE}"\nbytes = {len(dataset_bytes)}\n'
        f'sha256 = "{dataset_hash}"',
        encoding="utf-8",
    )
    if not with_runs:
        return

    runs = [
        ("echo-run", "generated", "a", "echo", None),
        ("imported-run", "imported", "b", "shared", {"model": "gpt-4"}),
    ]
    for run_id, source, short, name, declared in runs:
        run_directory = tmp_path / "runs" / run_id
        answer_directory = run_directory / "answers"
        answer_directory.mkdir(parents=True)
        identity = {
            "hash": short * 64,
            "short": short * 12,
            "fields": {"experiment": name},
        }
        manifest = {
            "format": "eaas-humaneval-run",
            "version": 1,
            "run_id": run_id,
            "source": source,
            "created": "2026-12-01T10:00:00+01:00",
            "updated": "2026-12-01T10:00:00+01:00",
            "generation_identity": identity,
            "dataset": {"file": DATASET_FILE, "sha256": dataset_hash},
            "tasks": {"total": len(TASKS), "answered": len(TASKS)},
            "provenance": {
                "declared": declared,
                "measured": {
                    "reported": (
                        [
                            {
                                "provider": "not reported",
                                "model": "reference",
                                "answers": 2,
                            }
                        ]
                        if source == "generated"
                        else []
                    ),
                    "mixed": False,
                },
            },
        }
        (run_directory / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
        for task in TASKS:
            task_id = task["task_id"]
            answer: dict[str, Any] = {
                "task_id": task_id,
                "prompt_sha256": (
                    hashlib.sha256(task["prompt"].encode()).hexdigest()
                    if source == "generated"
                    else None
                ),
                "request": (
                    {
                        "model": "reference",
                        "messages": [{"role": "user", "content": task["prompt"]}],
                    }
                    if source == "generated"
                    else None
                ),
                "attempts": [],
                "final": {
                    "status": "ok",
                    "content": f"# {source} {task_id}\n",
                    "reasoning": None,
                    "reasoning_field": None,
                    "finish_reason": None,
                    "usage": None,
                    "reported_model": "reference" if source == "generated" else None,
                    "reported_provider": None,
                },
            }
            filename = task_id.replace("/", "_") + ".json"
            (answer_directory / filename).write_text(
                json.dumps(answer), encoding="utf-8"
            )


def test_controller_shows_generated_and_imported_runs_side_by_side(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_store(tmp_path, monkeypatch)

    view = StoreComparisonController().view_model()

    assert view.left.experiment == "a" * 12
    assert view.left.run == "echo-run"
    assert view.right.experiment == "b" * 12
    assert view.right.run == "imported-run"
    assert view.comparable
    assert len(view.tasks) == 2
    assert view.tasks[0].shared
    assert view.tasks[0].same_prompt is None
    assert view.task is not None
    assert view.task.left.output is not None
    assert view.task.left.output.content == "# generated HumanEval/0\n"
    assert view.task.right.input is not None
    assert "did not record" in view.task.right.input.note
    assert view.left.scores == []


def test_controller_refreshes_and_selects_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_store(tmp_path, monkeypatch)
    controller = StoreComparisonController()

    view = controller.select_experiment("right", "a" * 12)

    assert view.right.run == "echo-run"

    view = controller.select_task("HumanEval/1")

    assert view.task is not None
    assert view.task.task_id == "HumanEval/1"
    assert view.task.position == 2


def test_controller_works_before_runs_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_store(tmp_path, monkeypatch, with_runs=False)

    view = StoreComparisonController().view_model()

    assert view.experiments == []
    assert view.left.run is None
    assert view.right.run is None
    assert "No runs" in (view.notice or "")
