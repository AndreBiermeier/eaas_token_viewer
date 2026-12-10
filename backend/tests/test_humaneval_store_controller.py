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
from token_viewer.humaneval.verdicts import (
    GradingSettings,
    RunnerEnvironment,
    SavedVerdict,
    Verdict,
    VerdictIdentity,
    VerdictStore,
)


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


def test_comparison_scores_only_current_shared_verdicts(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    store = RunStore(runs, tmp_path / "tasks.jsonl.gz")
    controller = StoreComparisonController(store)
    path_left = runs / ECHO_RUN / "answers.json"
    path_right = runs / SHARED_RUN / "answers.json"
    code = "def solve():\n    return 1\n"
    shared, stale, excluded, pending, left_only = (
        "HumanEval/0",
        "HumanEval/1",
        "HumanEval/32",
        "HumanEval/33",
        "HumanEval/34",
    )
    left_answers = {
        task_id: echo_completion("def solve():\n", "    return 1\n")
        for task_id in (shared, stale, excluded, pending, left_only)
    }
    save_answers(left_answers, path_left)
    save_answers(
        {
            task_id: {"final": {"status": "ok", "content": code}, "attempts": []}
            for task_id in (shared, stale, excluded, pending)
        },
        path_right,
    )
    settings = GradingSettings(
        tests_sha256="suite",
        extractor_version="2",
        runner=RunnerEnvironment(runner_sha256="runner", python="3.13", numpy="2.5"),
        timeout_seconds=30,
    )
    passed = Verdict(status="passed", cause="passed")
    failed = Verdict(status="failed", cause="assertion_failed", seconds=0.1)
    skipped = Verdict(status="excluded", cause="excluded", detail="Invalid input")
    setup = Verdict(status="failed", cause="environment_error")
    left_verdicts = VerdictStore(path_left.parent)
    right_verdicts = VerdictStore(path_right.parent)
    selected = (shared, stale, excluded, pending)
    left_run = store.read_run(ECHO_RUN)
    right_run = store.read_run(SHARED_RUN)
    left_identity = VerdictIdentity(run_key=ECHO_RUN, oracle="plus", settings=settings)
    right_identity = VerdictIdentity(
        run_key=SHARED_RUN, oracle="plus", settings=settings
    )
    left_verdicts.update(
        left_identity,
        {
            task_id: SavedVerdict.from_answer(
                left_run.answers[task_id],
                code,
                skipped if task_id == excluded else passed,
            )
            for task_id in (*selected, left_only)
        },
    )
    right_verdicts.update(
        right_identity,
        {
            task_id: SavedVerdict.from_answer(right_run.answers[task_id], code, result)
            for task_id, result in zip(
                selected, (failed, passed, skipped, setup), strict=True
            )
        },
    )
    left_answers[stale] = echo_completion("def solve():\n", "    return 2\n")
    save_answers(left_answers, path_left)

    view = controller.select_task(shared)
    assert view.task is not None
    assert view.task.right.output is not None
    assert view.task.right.output.code == code
    assert view.task.right.verdicts[1].owner == "model"
    assert view.task.right.verdicts[1].limit_seconds == 30
    assert view.tasks[1].left[1].status == "not_graded"
    assert view.left.scores[0].pass_at_1 == 1
    assert view.right.scores[0].pass_at_1 == 0
    assert view.left.scores[0].denominator == view.right.scores[0].denominator == 1
    assert view.right.scores[0].excluded == [excluded]
    assert view.right.scores[0].verdict_identity == right_identity.hash

    right_identity.settings = settings.model_copy(update={"timeout_seconds": 60.0})
    right_verdicts.update(
        right_identity,
        {shared: SavedVerdict.from_answer(right_run.answers[shared], code, failed)},
    )
    refreshed = controller.view_model()
    assert refreshed.left.scores == refreshed.right.scores == []
    assert refreshed.notice is not None and "same plus settings" in refreshed.notice
