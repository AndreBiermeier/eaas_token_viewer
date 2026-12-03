"""Command-line entry point for the HumanEval+ exercise."""

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from token_viewer.humaneval.echo import echo_completion

PATH_TO_TASKS = Path("downloads/HumanEvalPlus.jsonl.gz")
PATH_TO_ANSWERS = Path("../answers/answers.json")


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
    """Load tasks from a zipped file."""
    tasks = {}
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            task = json.loads(line)
            tasks[task["task_id"]] = task
    return tasks

def main() -> None:
    """Print the echo response for the bundled sample task."""
    tasks = load_tasks(PATH_TO_TASKS)
    answers = load_answers(PATH_TO_ANSWERS)

    for id, task in tasks.items():
        if not answers.get(id):
            answers[id] = echo_completion(task["prompt"], task["canonical_solution"])
            save_answers(answers, PATH_TO_ANSWERS) # only safe, if answer is new


if __name__ == "__main__":
    main()
