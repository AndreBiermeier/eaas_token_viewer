"""Command-line entry point for the HumanEval+ exercise."""

import argparse
import gzip
import json
import re
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import BadZipFile, ZipFile

from token_viewer.humaneval.echo import echo_completion

PATH_TO_TASKS = Path("downloads/HumanEvalPlus.jsonl.gz")
RUNS_DIRECTORY = Path("../answers")
PATH_TO_ANSWERS = RUNS_DIRECTORY / "echo" / "answers.json"
PATH_TO_REGISTRY = Path("registry.toml")


def load_answers(path: str | Path) -> dict[str, Any]:
    """Load answers by task ID, or return an empty dict if the file is absent."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}

    answers = json.loads(text)
    if not isinstance(answers, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return answers


def save_answers(answers: dict[str, Any], path: str | Path) -> None:
    """Write a complete answers dictionary to a JSON file."""
    text = json.dumps(answers, ensure_ascii=False, indent=2) + "\n"
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=destination.parent) as directory:
        temporary_path = Path(directory) / destination.name
        temporary_path.write_text(text, encoding="utf-8")
        temporary_path.replace(destination)


def load_tasks(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load tasks from the gzip-compressed JSON Lines dataset."""
    tasks = {}
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            task = json.loads(line)
            tasks[task["task_id"]] = task
    return tasks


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
    if run_id.rstrip(".").casefold() == "echo":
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
            or load_answers(metadata_path) != metadata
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


def main() -> None:
    """Parse command-line arguments and dispatch the requested operation."""
    parser = argparse.ArgumentParser(description="Manage HumanEval+ runs.")
    commands = parser.add_subparsers(dest="command", required=True)
    generate_parser = commands.add_parser("generate", help="Generate answers.")
    generate_parser.add_argument("experiment", help="Entry in registry.toml")
    generate_parser.add_argument(
        "task_ids", nargs="*", metavar="TASK_ID", help="Task IDs (default: all tasks)"
    )
    import_parser = commands.add_parser("import", help="Import an EvalPlus archive.")
    import_parser.add_argument(
        "archive", type=Path, help="Path to the EvalPlus ZIP file"
    )
    args = parser.parse_args()

    if args.command == "import":
        try:
            import_evalplus_run(args.archive)
        except (BadZipFile, OSError, ValueError) as error:
            import_parser.error(str(error))
        return

    with PATH_TO_REGISTRY.open("rb") as registry_file:
        registry = tomllib.load(registry_file)
    experiment = registry.get(args.experiment)
    if experiment is None:
        generate_parser.error(f"unknown registry entry {args.experiment!r}")
    if experiment.get("route") != "echo":
        generate_parser.error(f"unsupported generation route for {args.experiment!r}")

    tasks = load_tasks(PATH_TO_TASKS)
    task_ids: list[str] = list(dict.fromkeys(args.task_ids)) or list(tasks)
    missing_ids = [task_id for task_id in task_ids if task_id not in tasks]
    if missing_ids:
        generate_parser.error(f"unknown task IDs: {', '.join(missing_ids)}")

    answers = load_answers(PATH_TO_ANSWERS)
    saved = 0
    for task_id in task_ids:
        if task_id in answers:
            continue
        task = tasks[task_id]
        answers[task_id] = echo_completion(task["prompt"], task["canonical_solution"])
        save_answers(answers, PATH_TO_ANSWERS)
        saved += 1
    print(f"{saved} saved, {len(task_ids) - saved} reused.")


if __name__ == "__main__":
    main()
