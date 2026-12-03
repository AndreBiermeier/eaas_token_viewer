"""Command-line entry point for the HumanEval+ exercise."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from token_viewer.humaneval.echo import echo_completion

PATH_TO_TASK = Path("../samples/humaneval_0_task.json")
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

def load_tasks

def main() -> None:
    """Print the echo response for the bundled sample task."""
    task_text = PATH_TO_TASK.read_text(encoding="utf-8")
    task = json.loads(task_text)

    answers = load_answers(PATH_TO_ANSWERS)

    if not answers.get(task["task_id"]):
        answers[task["task_id"]] = echo_completion(task["prompt"], task["canonical_solution"])

    save_answers(answers, PATH_TO_ANSWERS)


if __name__ == "__main__":
    main()
