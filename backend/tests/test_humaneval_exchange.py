"""Verify exchange, status, and comparison behavior with a saved generated run."""

import gzip
import json
import sys
from pathlib import Path

import pytest

from token_viewer.humaneval import cli
from token_viewer.humaneval.exchange import ExchangeIdentity, export_run, import_run
from token_viewer.humaneval.store import (
    SHARED_RUN,
    RunStore,
    load_answers,
    load_json_object,
    save_json_object,
)
from token_viewer.humaneval.store_controller import StoreComparisonController
from token_viewer.humaneval.verdicts import (
    GradingSettings,
    RunnerEnvironment,
    SavedVerdict,
    Verdict,
    VerdictIdentity,
    VerdictStore,
)
from token_viewer.humaneval.vocabulary import Oracle

RUN_ID = "nemotron-example"
TASK = "HumanEval/0"
CODE = "def solve():\n    return 1\n"
PROMPT_HASH = "0" * 64


@pytest.fixture
def saved_runs(tmp_path: Path) -> RunStore:
    """Make one generated answer with two grading versions and a baseline run."""
    dataset = tmp_path / "downloads" / "tasks.jsonl.gz"
    dataset.parent.mkdir()
    with gzip.open(dataset, "wt", encoding="utf-8") as file:
        for task_id in (TASK, "HumanEval/1"):
            file.write(
                json.dumps({"task_id": task_id, "prompt": "def solve():\n"}) + "\n"
            )
    store = RunStore(tmp_path / "runs", dataset)
    request = {
        "model": "nvidia/nemotron-3.5-lightning:free",
        "messages": [{"role": "user", "content": "Complete the function."}],
        "reasoning": {"enabled": False},
        "temperature": 0.0,
        "max_tokens": 2048,
    }
    identity = ExchangeIdentity.from_fields(
        {"route": "openrouter", "request_settings": request}
    )
    run_directory = store.path / RUN_ID
    save_json_object(
        {
            "source": "generated",
            "route": "openrouter",
            "experiment": "nemotron-openrouter-greedy",
            "declared": {"repo": "nvidia/example", "revision": "course-revision"},
            "generation_identity": identity.model_dump(),
        },
        run_directory / "run.json",
    )
    final = {"status": "ok", "content": CODE}
    save_json_object(
        {
            TASK: {
                "task_id": TASK,
                "prompt_sha256": PROMPT_HASH,
                "request": request,
                "attempts": [{"n": 1, "status": "answered"}],
                "final": {
                    **final,
                    "reported_model": request["model"],
                    "reported_provider": "Nvidia",
                },
            }
        },
        run_directory / "answers.json",
    )
    save_json_object(
        {
            task_id: {
                "task_id": task_id,
                "request": None,
                "attempts": [],
                "final": final,
            }
            for task_id in (TASK, "HumanEval/1")
        },
        store.path / SHARED_RUN / "answers.json",
    )
    settings = GradingSettings(
        tests_sha256="tests",
        extractor_version="2",
        runner=RunnerEnvironment(runner_sha256="runner", python="3.13", numpy="2.5"),
        timeout_seconds=30,
    )
    for key in (RUN_ID, SHARED_RUN):
        run = store.read_run(key)
        verdicts = VerdictStore(store.path / key)
        passed = SavedVerdict.from_answer(
            run.answers[TASK], CODE, Verdict(status="passed", cause="passed")
        )
        failed = SavedVerdict.from_answer(
            run.answers[TASK], CODE, Verdict(status="failed", cause="assertion_failed")
        )
        if key == RUN_ID:
            verdicts.update(
                VerdictIdentity(
                    run_key=key,
                    oracle="base",
                    settings=settings.model_copy(update={"timeout_seconds": 1.0}),
                ),
                {TASK: failed},
            )
        oracles: tuple[Oracle, ...] = ("base", "plus")
        for oracle in oracles:
            verdicts.update(
                VerdictIdentity(run_key=key, oracle=oracle, settings=settings),
                {TASK: failed if key == SHARED_RUN and oracle == "plus" else passed},
            )
    return store


def test_exchange_cli_preserves_saved_scores_and_provenance(
    saved_runs: RunStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Use the CLI to move saved runs to a fresh store without grading again."""
    monkeypatch.setattr(cli, "PATH_TO_TASKS", saved_runs.dataset)
    incoming = RunStore(tmp_path / "teammate" / "runs", saved_runs.dataset)
    for key in (RUN_ID, SHARED_RUN):
        bundle = tmp_path / "exports" / key
        monkeypatch.setattr(cli, "RUNS_DIRECTORY", saved_runs.path)
        monkeypatch.setattr(
            sys, "argv", ["humaneval", "export", key, "--output", str(bundle)]
        )
        cli.main()
        assert load_json_object(bundle / "run.json")["format"] == "eaas-humaneval-run"
        assert (bundle / "answers.jsonl").is_file()
        monkeypatch.setattr(cli, "RUNS_DIRECTORY", incoming.path)
        monkeypatch.setattr(sys, "argv", ["humaneval", "import", str(bundle)])
        cli.main()
        cli.main()
        assert (
            VerdictStore(incoming.path / key).read()
            == VerdictStore(saved_runs.path / key).read()
        )
    assert f"{RUN_ID} is already imported." in capsys.readouterr().out

    view = StoreComparisonController(incoming).view_model()
    assert view.left.run == RUN_ID and view.right.run == SHARED_RUN
    assert view.left.provenance is not None
    assert view.left.provenance.declared_revision == "course-revision"
    assert view.left.provenance.reported[0].provider == "Nvidia"
    assert (
        view.left.provenance.not_sent is not None
        and "seed" in view.left.provenance.not_sent
    )
    assert view.task is not None and view.task.left.input is not None
    assert view.task.left.input.messages[0].content == "Complete the function."
    assert [(s.passed, s.denominator) for s in view.left.scores] == [(1, 1), (1, 1)]
    assert [(s.passed, s.denominator) for s in view.right.scores] == [(1, 1), (0, 1)]

    monkeypatch.setattr(sys, "argv", ["humaneval", "status", RUN_ID])
    cli.main()
    status = capsys.readouterr().out
    assert "partial (1/2 answered, 0 errors)" in status
    assert "base: complete (1/1 graded, 0 excluded)" in status
    monkeypatch.setattr(sys, "argv", ["humaneval", "status", "unsaved"])
    cli.main()
    assert "unsaved: missing" in capsys.readouterr().out


def test_experiment_counts_runs_and_distinct_answer_sets(saved_runs: RunStore) -> None:
    """The picker groups repeated identities and counts identical answers only once."""
    other = "nemotron-repeat"
    original_directory = saved_runs.path / RUN_ID
    other_directory = saved_runs.path / other
    save_json_object(
        load_json_object(original_directory / "run.json"), other_directory / "run.json"
    )
    answers = load_answers(original_directory / "answers.json")
    save_json_object(answers, other_directory / "answers.json")
    controller = StoreComparisonController(saved_runs)
    view = controller.view_model()
    assert view.left.provenance is not None
    assert view.left.provenance.runs == 2
    assert view.left.provenance.distinct_answer_sets == 1
    assert set(option.key for option in view.left.runs) == {RUN_ID, other}
    assert controller.select_run("left", other).left.run == other

    answers[TASK]["final"]["content"] = "def solve():\n    return 2\n"
    save_json_object(answers, other_directory / "answers.json")
    refreshed = controller.view_model()
    assert refreshed.left.provenance is not None
    assert refreshed.left.provenance.distinct_answer_sets == 2


def test_export_rejects_credentials_without_publishing_a_folder(
    saved_runs: RunStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A provider key in a recorded attempt must stay out of any export."""
    key = "test-provider-credential"
    monkeypatch.setenv("OPENROUTER_API_KEY", key)
    answer_file = saved_runs.path / RUN_ID / "answers.json"
    answers = load_answers(answer_file)
    answers[TASK]["attempts"][0]["error"] = f"Provider echoed {key}"
    save_json_object(answers, answer_file)
    output = tmp_path / "exports" / RUN_ID
    with pytest.raises(ValueError, match="possible credential") as error:
        export_run(saved_runs, RUN_ID, output)
    assert key not in str(error.value)
    assert not output.exists()
    assert not list(output.parent.iterdir())


def test_import_rejects_changed_answers_and_conflicting_run_ids(
    saved_runs: RunStore, tmp_path: Path
) -> None:
    """An incomplete or altered import must leave the receiving store intact."""
    bundle = tmp_path / "export"
    export_run(saved_runs, RUN_ID, bundle)
    with pytest.raises(FileExistsError, match="different saved run"):
        import_run(bundle, saved_runs)
    incoming = RunStore(tmp_path / "teammate" / "runs", saved_runs.dataset)
    answer_file = bundle / "answers.jsonl"
    record = json.loads(answer_file.read_text(encoding="utf-8"))
    record["final"]["content"] = "def solve():\n    return 2\n"
    answer_file.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="verdict does not match"):
        import_run(bundle, incoming)
    assert not incoming.path.exists()
