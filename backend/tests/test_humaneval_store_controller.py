"""The comparison displays existing CLI runs and refreshes as they change."""

import gzip
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from token_viewer.humaneval import cli
from token_viewer.humaneval.controller import CommandError
from token_viewer.humaneval.echo import echo_completion
from token_viewer.humaneval.store import ECHO_RUN, SHARED_RUN, RunStore, save_answers
from token_viewer.humaneval.store_controller import StoreComparisonController


def test_comparison_displays_echo_and_evalplus_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    task_id = "HumanEval/0"
    next_task = "HumanEval/1"
    prompt = "def solve():\n"
    saved_code = "def solve():\n    return 'imported'\n"
    dataset = tmp_path / "tasks.jsonl.gz"
    with gzip.open(dataset, "wt", encoding="utf-8") as file:
        for key in (task_id, next_task):
            file.write(json.dumps({"task_id": key, "prompt": prompt}) + "\n")

    save_answers(
        {task_id: echo_completion(prompt, "    return 'reference'\n")},
        runs / ECHO_RUN / "answers.json",
    )
    archive_path = tmp_path / f"{SHARED_RUN}.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr(
            f"{SHARED_RUN}/args.txt", "Namespace(model='gpt-4', temperature=0.0)"
        )
        archive.writestr(f"{SHARED_RUN}/HumanEval_0/0.py", saved_code)
    monkeypatch.setattr(cli, "RUNS_DIRECTORY", runs)
    cli.import_evalplus_run(archive_path)

    controller = StoreComparisonController(RunStore(runs, dataset))
    view = controller.view_model()
    assert view.comparable
    assert view.left.run == ECHO_RUN
    assert view.right.run == SHARED_RUN
    assert view.left.runs[0].state == "partial"
    assert view.right.provenance is not None
    assert view.right.provenance.model_id == "gpt-4"
    assert view.right.provenance.reported == []
    assert view.tasks[0].shared
    assert view.tasks[0].same_prompt is None
    assert view.task is not None
    assert view.task.prompt == prompt
    assert view.task.left.output is not None
    assert view.task.left.output.content is not None
    assert "return 'reference'" in view.task.left.output.content
    assert view.task.right.output is not None
    assert view.task.right.output.content == saved_code
    assert view.task.right.input is not None
    assert view.task.right.input.messages == []
    assert "unrecorded" in view.task.right.input.note
    assert [verdict.status for verdict in view.task.right.verdicts] == [
        "not_graded",
        "not_graded",
    ]

    selected = controller.select_task(next_task).task
    assert selected is not None
    assert selected.left.output is None
    assert selected.right.output is None
    assert controller.select_experiment("right", ECHO_RUN).right.run == ECHO_RUN
    with pytest.raises(CommandError, match=SHARED_RUN):
        controller.select_run("right", SHARED_RUN)
    assert controller.view_model().right.run == ECHO_RUN


def test_comparison_rereads_the_store_after_writes(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    controller = StoreComparisonController(RunStore(runs, tmp_path / "tasks.jsonl.gz"))
    initial = controller.view_model()
    assert initial.experiments == []
    assert initial.task is None

    answers_path = runs / ECHO_RUN / "answers.json"
    answers = {"HumanEval/10": echo_completion("def solve():\n", "    return 10\n")}
    save_answers(answers, answers_path)
    partial = controller.view_model()
    assert partial.left.run == ECHO_RUN
    assert partial.left.runs[0].state == "partial"
    assert partial.right.run is None
    assert partial.task is not None
    assert partial.task.prompt is None

    answers["HumanEval/2"] = echo_completion("def solve():\n", "    return 2\n")
    save_answers(answers, answers_path)
    refreshed = controller.view_model()
    assert refreshed.left.runs[0].answered == 2
    assert [row.task_id for row in refreshed.tasks] == ["HumanEval/2", "HumanEval/10"]
