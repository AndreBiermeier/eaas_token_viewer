"""Command-line entry point for the HumanEval+ exercise."""

import argparse
import re
import tomllib
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import BadZipFile, ZipFile

from token_viewer.humaneval.echo import ECHO_MODEL, echo_completion
from token_viewer.humaneval.exchange import export_run, import_run
from token_viewer.humaneval.extract import EXTRACTOR_VERSION
from token_viewer.humaneval.generation import (
    GenerationSummary,
    OpenRouterExperiment,
    generate_openrouter,
)
from token_viewer.humaneval.grade import (
    GradeSuites,
    TaskRecords,
    grade_answer,
    grading_identity,
    prepare_grade_inputs,
)
from token_viewer.humaneval.runner import (
    DEFAULT_TIMEOUT_SECONDS,
    read_runner_environment,
)
from token_viewer.humaneval.store import (
    ECHO_RUN,
    PATH_TO_CUSTOM_TASKS,
    SHARED_RUN,
    RunStore,
    StoredRun,
    load_json_object,
    write_lock,
)
from token_viewer.humaneval.store import (
    PATH_TO_TASKS as PATH_TO_TASKS,
)
from token_viewer.humaneval.store import (
    RUNS_DIRECTORY as RUNS_DIRECTORY,
)
from token_viewer.humaneval.store import (
    load_answers as load_answers,
)
from token_viewer.humaneval.store import (
    load_tasks as load_tasks,
)
from token_viewer.humaneval.store import (
    save_answers as save_answers,
)
from token_viewer.humaneval.verdicts import SavedVerdict, VerdictStore, hash_json
from token_viewer.humaneval.vocabulary import Oracle, VerdictStatus

PATH_TO_ANSWERS = RUNS_DIRECTORY / ECHO_RUN / "answers.json"
PATH_TO_REGISTRY = Path("registry.toml")
PATH_TO_PLUS_TASKS = Path("downloads/HumanEvalPlus-OriginFmt.jsonl.gz")


def load_evalplus_archive(path: Path) -> tuple[str, str, dict[str, Any]]:
    """Read an EvalPlus run's name, settings text, and saved answers."""
    answers: dict[str, Any] = {}
    with ZipFile(path) as archive:
        settings_members = [
            name
            for name in archive.namelist()
            if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/args\.txt", name)
        ]
        if len(settings_members) != 1:
            raise ValueError("Expected one top-level run folder containing args.txt")
        settings_member = settings_members[0]
        run_id = settings_member.split("/")[0]
        settings = archive.read(settings_member).decode("utf-8")
        for member in archive.infolist():
            match = re.fullmatch(
                rf"{re.escape(run_id)}/HumanEval_(0|[1-9][0-9]*)/0\.py",
                member.filename,
            )
            if match is None:
                continue
            task_id = f"HumanEval/{match[1]}"
            if task_id in answers:
                raise ValueError(f"Duplicate program for {task_id}")
            answers[task_id] = {
                "task_id": task_id,
                "prompt_sha256": None,
                "request": None,
                "attempts": [],
                "final": {
                    "status": "ok",
                    "content": archive.read(member).decode("utf-8"),
                    "reasoning": None,
                    "reasoning_field": None,
                    "finish_reason": None,
                    "usage": None,
                    "reported_model": None,
                    "reported_provider": None,
                },
            }
    if not answers:
        raise ValueError("No HumanEval programs found in the archive")
    return run_id, settings, answers


def import_evalplus_run(path: Path) -> None:
    """Save an EvalPlus run and record where its answers came from."""
    run_id, settings, answers = load_evalplus_archive(path)
    if run_id.rstrip(".").casefold() == ECHO_RUN:
        raise ValueError("The run name 'echo' is reserved for generated answers")

    run_directory = RUNS_DIRECTORY / run_id
    answers_path = run_directory / "answers.json"
    metadata_path = run_directory / "run.json"
    metadata = {
        "run_id": run_id,
        "source": "imported",
        "provenance": {
            "archive": path.name,
            "generation_settings": settings,
            "requests_recorded": False,
        },
    }
    if run_directory.exists():
        if (
            load_answers(answers_path) != answers
            or load_json_object(metadata_path) != metadata
        ):
            raise FileExistsError(f"A different run already exists at {run_directory}")
        print(f"{len(answers)} answers already imported in {run_id}.")
        return

    RUNS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=RUNS_DIRECTORY) as directory:
        staged_run = Path(directory) / "run"
        save_answers(metadata, staged_run / metadata_path.name)
        save_answers(answers, staged_run / answers_path.name)
        staged_run.rename(run_directory)
    print(f"Imported {len(answers)} answers into {run_id}.")


class _GenerateError(ValueError):
    """The generation request names an unsupported experiment or task."""


def _generate_answers(
    experiment_key: str,
    requested_task_ids: list[str],
    *,
    repeat: str | None = None,
    max_tokens: int | None = None,
    dataset_name: str = "humaneval",
) -> tuple[int, int] | GenerationSummary:
    """Generate missing answers for the selected experiment and tasks.

    Raises:
        _GenerateError: If the experiment, its route, or a requested task is unknown.
    """
    if max_tokens is not None and max_tokens <= 0:
        raise _GenerateError("--max-tokens must be a positive integer.")
    with PATH_TO_REGISTRY.open("rb") as registry_file:
        registry = tomllib.load(registry_file)
    experiment = registry.get(experiment_key)
    if not isinstance(experiment, dict):
        raise _GenerateError(f"unknown registry entry {experiment_key!r}")

    dataset = PATH_TO_CUSTOM_TASKS if dataset_name == "custom" else PATH_TO_TASKS
    tasks = load_tasks(dataset)
    task_ids = list(dict.fromkeys(requested_task_ids)) or list(tasks)
    missing_ids = [task_id for task_id in task_ids if task_id not in tasks]
    if missing_ids:
        raise _GenerateError(f"unknown task IDs: {', '.join(missing_ids)}")

    match experiment.get("route"):
        case "echo":
            if repeat is not None or max_tokens is not None:
                raise _GenerateError(
                    "--repeat and --max-tokens apply to OpenRouter experiments."
                )
            if dataset_name == "custom":
                return _generate_custom_echo(tasks, task_ids, dataset)
            return _generate_echo(tasks, task_ids, PATH_TO_ANSWERS)
        case "openrouter":
            settings = OpenRouterExperiment.model_validate(experiment)
            if max_tokens is not None:
                settings.sampling["max_tokens"] = max_tokens
            return generate_openrouter(
                experiment_key,
                settings,
                {task_id: tasks[task_id]["prompt"] for task_id in task_ids},
                dataset,
                RUNS_DIRECTORY,
                PATH_TO_REGISTRY.with_name(".env"),
                repeat=repeat,
            )
        case _:
            raise _GenerateError(f"unsupported generation route for {experiment_key!r}")


def _generate_echo(
    tasks: TaskRecords, task_ids: list[str], answers_path: Path
) -> tuple[int, int]:
    """Save tasks missing from the existing echo run."""
    answers = load_answers(answers_path)
    saved = 0
    for task_id in task_ids:
        if task_id in answers:
            continue
        task = tasks[task_id]
        answers[task_id] = echo_completion(task["prompt"], task["canonical_solution"])
        save_answers(answers, answers_path)
        saved += 1
    return saved, len(task_ids) - saved


def _generate_custom_echo(
    tasks: TaskRecords, task_ids: list[str], dataset: Path
) -> GenerationSummary:
    """Save reference answers under an identity for the custom dataset."""
    dataset_hash = sha256(dataset.read_bytes()).hexdigest()
    fields = {"route": "echo", "model": ECHO_MODEL, "dataset_sha256": dataset_hash}
    digest = hash_json(fields)
    identity = {"hash": digest, "short": digest[:12], "fields": fields}
    run_id = f"echo-custom--{digest[:12]}"
    directory = RUNS_DIRECTORY / run_id
    directory.mkdir(parents=True, exist_ok=True)
    with write_lock(directory / "generate.lock"):
        metadata_path = directory / "run.json"
        metadata = load_json_object(metadata_path)
        if metadata and metadata.get("generation_identity") != identity:
            raise _GenerateError(
                f"A different generation identity already exists in {directory}."
            )
        if not metadata:
            save_answers(
                {
                    "run_id": run_id,
                    "experiment": "echo-custom",
                    "source": "generated",
                    "route": "echo",
                    "model": ECHO_MODEL,
                    "dataset": {"file": dataset.name, "sha256": dataset_hash},
                    "generation_identity": identity,
                    "created": datetime.now(UTC).isoformat(),
                },
                metadata_path,
            )
        saved, reused = _generate_echo(tasks, task_ids, directory / "answers.json")
    return GenerationSummary(run_id, saved, reused, 0, None, None, [])


def _run_store() -> RunStore:
    """Use the same bundled datasets as the comparison controller."""
    return RunStore(RUNS_DIRECTORY, PATH_TO_TASKS, PATH_TO_CUSTOM_TASKS)


def _print_generation(summary: tuple[int, int] | GenerationSummary) -> None:
    """Report the run to grade, request counts, and any reason to pause."""
    if isinstance(summary, tuple):
        saved, reused = summary
        print(f"{saved} saved, {reused} reused.")
        return
    print(
        f"Run {summary.run_id}: {summary.saved} saved, "
        f"{summary.reused} reused, {summary.failed} failed."
    )
    if summary.stopped_after:
        print(f"Stopped after {summary.stopped_after}")
    if summary.retry_at:
        print(f"Retry this run after {summary.retry_at}.")
    if summary.reasoning_tasks:
        print(
            f"Thinking off was requested, but reasoning was reported for: "
            f"{', '.join(summary.reasoning_tasks)}."
        )


def _grade_run(
    run_key: str, task_ids: list[str], *, oracle: Oracle | None, timeout_seconds: float
) -> None:
    """Grade or reuse each selected answer and suite, saving every new verdict."""
    if not isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("the timeout must be a positive finite number of seconds")

    runs = _run_store()
    run = runs.read_run(run_key)
    dataset = runs.dataset_for(run)
    custom = dataset == PATH_TO_CUSTOM_TASKS
    if custom and run.dataset_sha256 != sha256(dataset.read_bytes()).hexdigest():
        raise ValueError(
            "The saved run uses a different revision of the custom dataset."
        )
    tasks = load_tasks(dataset)
    suites: GradeSuites = {}
    if oracle != "plus":
        suites["base"] = tasks
    if oracle != "base":
        suites["plus"] = None if custom else load_tasks(PATH_TO_PLUS_TASKS)

    inputs = prepare_grade_inputs(run, tasks, task_ids, suites=suites)
    runner = read_runner_environment()
    identities = {
        name: grading_identity(run.key, name, tasks, suite, runner, timeout_seconds)
        for name, suite in suites.items()
    }
    store = VerdictStore(RUNS_DIRECTORY / run.key)
    ledger = store.read()
    counts = {name: Counter[VerdictStatus]() for name in suites}
    reused = graded = 0
    print(
        f"Grading {run.key!r} ({len(inputs)} selected, extractor {EXTRACTOR_VERSION}).",
        flush=True,
    )
    for item in inputs:
        for test in item.tests:
            identity = identities[test.oracle]
            verdict = ledger.cached(identity, item.task_id, item.answer)
            if verdict is None:
                result = grade_answer(item, test, timeout_seconds=timeout_seconds)
                verdict = SavedVerdict.from_answer(item.answer, item.code, result)
                store.update(identity, {item.task_id: verdict})
                graded += 1
            else:
                if ledger.active.get(test.oracle) != identity.hash:
                    store.update(identity, {})
                reused += 1
            ledger.active[test.oracle] = identity.hash
            counts[test.oracle][verdict.status] += 1
            line = f"{item.task_id} {test.oracle} {verdict.status}"
            if verdict.cause and verdict.cause != verdict.status:
                line += f" ({verdict.cause})"
            if verdict.detail:
                line += f" - {verdict.detail}"
            print(line, flush=True)

    for name, count in counts.items():
        print(
            f"{name}: {count['passed']} passed, {count['failed']} failed, "
            f"{count['excluded']} excluded, {count['not_graded']} ungraded."
        )
    print(f"{graded} new verdicts, {reused} reused.")


def _show_status(key: str | None) -> None:
    """Report answer and verdict coverage from the registry and saved runs."""
    snapshot = _run_store().read()
    if key is not None:
        runs = [
            run
            for run in snapshot.runs.values()
            if key in (run.key, run.experiment, run.experiment_key)
        ]
        if not runs:
            print(f"{key}: missing (no saved run)")
    else:
        runs = list(snapshot.runs.values())
        with PATH_TO_REGISTRY.open("rb") as file:
            expected = {*tomllib.load(file), SHARED_RUN}
        present = {run.experiment or run.key for run in runs}
        for missing in sorted(expected - present):
            print(f"{missing}: missing (no saved run)")
    for run in runs:
        _show_run_status(run, snapshot.total_for(run))
    for notice in snapshot.notices:
        print(notice)


def _show_run_status(run: StoredRun, total: int) -> None:
    """Print generation progress and grading progress for each saved suite."""
    answer_status = (
        "complete"
        if total and run.answered == total
        else "partial"
        if run.answers
        else "missing"
    )
    errors = sum(answer.status == "error" for answer in run.answers.values())
    print(
        f"{run.key}: {answer_status} ({run.answered}/{total} answered, {errors} errors)"
    )
    grades = VerdictStore(RUNS_DIRECTORY / run.key).read().for_run(run)
    oracles: tuple[Oracle, ...] = ("base", "plus")
    for oracle in oracles:
        batch = grades.get(oracle)
        if batch is None:
            print(f"  {oracle}: missing")
            continue
        assessed = [
            verdict
            for task_id, verdict in batch.results.items()
            if run.answers[task_id].has_answer
        ]
        graded = sum(verdict.graded for verdict in assessed)
        excluded = sum(verdict.status == "excluded" for verdict in assessed)
        expected = run.answered - excluded
        status = (
            "complete"
            if graded == expected and run.answered
            else "partial"
            if assessed
            else "missing"
        )
        print(f"  {oracle}: {status} ({graded}/{expected} graded, {excluded} excluded)")


def main() -> None:
    """Parse command-line arguments and dispatch the requested operation."""
    parser = argparse.ArgumentParser(description="Manage HumanEval+ runs.")
    commands = parser.add_subparsers(dest="command", required=True)
    generate_parser = commands.add_parser("generate", help="Generate answers.")
    generate_parser.add_argument("experiment", help="Entry in registry.toml")
    generate_parser.add_argument(
        "task_ids", nargs="*", metavar="TASK_ID", help="Task IDs (default: all tasks)"
    )
    generate_parser.add_argument(
        "--repeat", metavar="LABEL", help="Start or resume a separate OpenRouter run."
    )
    generate_parser.add_argument(
        "--dataset",
        choices=("humaneval", "custom"),
        default="humaneval",
        help="Choose the downloaded HumanEval+ or the bundled custom tasks.",
    )
    generate_parser.add_argument(
        "--max-tokens",
        type=int,
        metavar="N",
        help="Override the registry's output token limit for OpenRouter.",
    )
    import_parser = commands.add_parser(
        "import", help="Import an archive or exchange folder."
    )
    import_parser.add_argument(
        "archive", type=Path, help="Path to a run folder or EvalPlus ZIP file"
    )
    export_parser = commands.add_parser(
        "export", help="Export a saved run to a folder."
    )
    export_parser.add_argument("run", metavar="RUN_ID", help="Saved run folder name")
    export_parser.add_argument(
        "--output", type=Path, help="Destination folder (default: ../exports/RUN_ID)"
    )
    status_parser = commands.add_parser(
        "status", help="Show answer and verdict coverage."
    )
    status_parser.add_argument(
        "run", nargs="?", help="Run ID or experiment key (default: all)"
    )
    grade_parser = commands.add_parser("grade", help="Grade saved answers.")
    grade_parser.add_argument("run", metavar="RUN_ID", help="Saved run folder name")
    grade_parser.add_argument(
        "task_ids", nargs="*", metavar="TASK_ID", help="Task IDs (default: all saved)"
    )
    grade_parser.add_argument(
        "--oracle", choices=("base", "plus"), help="Test suite (default: both)"
    )
    grade_parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        metavar="SECONDS",
        help=f"Time limit per answer and suite (default: {DEFAULT_TIMEOUT_SECONDS:g})",
    )
    args = parser.parse_args()

    match args.command:
        case "generate":
            try:
                _print_generation(
                    _generate_answers(
                        args.experiment,
                        args.task_ids,
                        repeat=args.repeat,
                        max_tokens=args.max_tokens,
                        dataset_name=args.dataset,
                    )
                )
            except (OSError, EOFError, ValueError) as error:
                generate_parser.error(str(error))
        case "import":
            try:
                if args.archive.is_dir():
                    run_id, imported = import_run(args.archive, _run_store())
                    print(
                        f"Imported {run_id}."
                        if imported
                        else f"{run_id} is already imported."
                    )
                else:
                    import_evalplus_run(args.archive)
            except (BadZipFile, OSError, ValueError, TypeError, KeyError) as error:
                import_parser.error(str(error))
        case "export":
            destination = args.output or Path("../exports") / args.run
            try:
                export_run(_run_store(), args.run, destination)
            except (OSError, EOFError, ValueError, TypeError, KeyError) as error:
                export_parser.error(str(error))
            print(f"Exported {args.run} to {destination}.")
        case "status":
            try:
                _show_status(args.run)
            except (OSError, ValueError) as error:
                status_parser.error(str(error))
        case "grade":
            try:
                _grade_run(
                    args.run,
                    args.task_ids,
                    oracle=args.oracle,
                    timeout_seconds=args.timeout,
                )
            except (
                OSError,
                EOFError,
                ValueError,
                KeyError,
                TypeError,
                IndexError,
            ) as error:
                grade_parser.error(str(error))
        case _:
            parser.error(f"unsupported command {args.command!r}")


if __name__ == "__main__":
    main()
