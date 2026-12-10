"""Verify that the bundled custom tasks use their own run and base suite."""

import gzip
import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import pytest

from token_viewer.humaneval import cli
from token_viewer.humaneval.store import (
    ECHO_RUN,
    RunStore,
    load_json_object,
    load_tasks,
)
from token_viewer.humaneval.store_controller import StoreComparisonController
from token_viewer.humaneval.verdicts import RunnerEnvironment, Verdict, VerdictStore

CUSTOM_TASKS = Path(__file__).resolve().parents[1] / "tasks/custom.jsonl"


def test_four_color_reference_moves_the_original_elements() -> None:
    """Check that equal-colored elements keep their individual identities."""
    task = load_tasks(CUSTOM_TASKS)["Custom/DutchFlagFour"]
    namespace: dict[str, object] = {}
    exec(task["prompt"] + task["canonical_solution"], namespace)  # noqa: S102
    sort_colors = namespace[task["entry_point"]]
    assert callable(sort_colors)

    class Color(int):
        """An integer rank with a distinct object for each occurrence."""

    original = [Color(rank) for rank in (1, 2, 0, 3, 0, 2, 3)]
    colors = original.copy()
    assert sort_colors(colors) is None
    assert colors == [0, 0, 1, 2, 2, 3, 3]
    assert Counter(map(id, colors)) == Counter(map(id, original))


def test_custom_echo_uses_base_only_and_keeps_its_own_task_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the CLI, verify its dataset metadata, and show both scores in the view."""
    custom = CUSTOM_TASKS
    custom_tasks = load_tasks(custom)
    assert len(custom_tasks) == 5
    dataset = tmp_path / "HumanEvalPlus.jsonl.gz"
    with gzip.open(dataset, "wt", encoding="utf-8") as file:
        file.write(
            json.dumps(
                {
                    "task_id": "HumanEval/0",
                    "prompt": "def solve():\n",
                    "canonical_solution": "    return 0\n",
                }
            )
            + "\n"
        )
    registry = tmp_path / "registry.toml"
    registry.write_text('[echo]\nroute = "echo"\n', encoding="utf-8")
    runs = tmp_path / "runs"
    monkeypatch.setattr(cli, "PATH_TO_REGISTRY", registry)
    monkeypatch.setattr(cli, "PATH_TO_TASKS", dataset)
    monkeypatch.setattr(cli, "PATH_TO_CUSTOM_TASKS", custom)
    monkeypatch.setattr(cli, "PATH_TO_PLUS_TASKS", tmp_path / "no-plus-data.jsonl.gz")
    monkeypatch.setattr(cli, "RUNS_DIRECTORY", runs)
    monkeypatch.setattr(cli, "PATH_TO_ANSWERS", runs / ECHO_RUN / "answers.json")
    monkeypatch.setattr(sys, "argv", ["humaneval", "generate", "echo"])
    cli.main()
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--dataset", "custom"])
    cli.main()

    (custom_run,) = set(runs.iterdir()) - {runs / ECHO_RUN}
    metadata = load_json_object(custom_run / "run.json")
    assert metadata["dataset"] == {
        "file": "custom.jsonl",
        "sha256": sha256(custom.read_bytes()).hexdigest(),
    }

    environment = RunnerEnvironment(runner_sha256="runner", python="3.13", numpy=None)
    monkeypatch.setattr(cli, "read_runner_environment", lambda: environment)
    monkeypatch.setattr(sys, "argv", ["humaneval", "grade", custom_run.name])
    with patch(
        "token_viewer.humaneval.grade.run_test",
        return_value=Verdict(status="passed", cause="passed"),
    ) as worker:
        cli.main()
    assert worker.call_count == 5
    assert {call.kwargs["entry_point"] for call in worker.call_args_list} == {
        task["entry_point"] for task in custom_tasks.values()
    }

    store = RunStore(runs, dataset, custom)
    run = store.read_run(custom_run.name)
    grades = VerdictStore(custom_run).read().for_run(run)
    assert all(v.status == "passed" for v in grades["base"].results.values())
    assert all(v.status == "excluded" for v in grades["plus"].results.values())

    controller = StoreComparisonController(store)
    default = controller.view_model()
    assert next(item for item in default.experiments if item.key == ECHO_RUN).total == 1
    controller.select_experiment("left", run.experiment_key)
    view = controller.select_experiment("right", run.experiment_key)
    assert [row.task_id for row in view.tasks] == list(custom_tasks)
    assert (
        view.task is not None
        and view.task.prompt == custom_tasks[view.task.task_id]["prompt"]
    )
    assert [(s.oracle, s.passed, s.denominator) for s in view.left.scores] == [
        ("base", 5, 5),
        ("plus", 0, 0),
    ]
