"""Command-line entry point for the HumanEval+ exercise."""

import json
from pathlib import Path

from token_viewer.humaneval.echo import echo_completion

PATH_TO_TASK = Path("../samples/humaneval_0_task.json")


def main() -> None:
    """Print the echo response for the bundled sample task."""
    task_text = PATH_TO_TASK.read_text(encoding="utf-8")
    task = json.loads(task_text)
    answer = echo_completion(task["prompt"], task["canonical_solution"])
    print(task["task_id"])
    print(answer["choices"][0]["message"]["content"])


if __name__ == "__main__":
    main()
