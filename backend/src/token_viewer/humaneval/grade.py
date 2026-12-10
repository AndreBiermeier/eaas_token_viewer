"""Match stored answers to benchmark tasks for grading."""

from dataclasses import dataclass
from typing import Any

from token_viewer.humaneval.store import StoredAnswer, StoredRun


@dataclass(frozen=True)
class GradeInput:
    """A stored answer and the benchmark function it needs to implement."""

    task_id: str
    entry_point: str
    answer: StoredAnswer


def prepare_grade_inputs(
    run: StoredRun, tasks: dict[str, dict[str, Any]], requested_task_ids: list[str]
) -> list[GradeInput]:
    """Join selected saved answers to tasks, defaulting to all answers in the run.

    Raises:
        ValueError: If a selected task, answer, or entry point is missing.
    """
    task_ids = list(dict.fromkeys(requested_task_ids)) or list(run.answers)
    inputs: list[GradeInput] = []
    for task_id in task_ids:
        task = tasks.get(task_id)
        if task is None:
            raise ValueError(f"unknown benchmark task {task_id!r}")
        answer = run.answers.get(task_id)
        if answer is None:
            raise ValueError(f"run {run.key!r} has no saved answer for {task_id!r}")
        entry_point = task.get("entry_point")
        if not isinstance(entry_point, str) or not entry_point:
            raise ValueError(f"task {task_id!r} has no entry point")
        inputs.append(
            GradeInput(task_id=task_id, entry_point=entry_point, answer=answer)
        )
    return inputs
