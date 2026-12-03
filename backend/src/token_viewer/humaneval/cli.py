"""Command-line entry point for the HumanEval+ exercise."""

import argparse
import gzip
import json
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from token_viewer.humaneval.echo import echo_completion

PATH_TO_TASKS = Path("downloads/HumanEvalPlus.jsonl.gz")
PATH_TO_ANSWERS = Path("../answers/answers.json")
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


def main() -> None:
    """Parse command-line arguments and generate the selected answers."""
    parser = argparse.ArgumentParser(description="Manage HumanEval+ runs.")
    commands = parser.add_subparsers(required=True)
    generate_parser = commands.add_parser("generate", help="Generate answers.")
    generate_parser.add_argument("experiment", help="Entry in registry.toml")
    generate_parser.add_argument(
        "task_ids", nargs="*", metavar="TASK_ID", help="Task IDs (default: all tasks)"
    )
    args = parser.parse_args()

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
