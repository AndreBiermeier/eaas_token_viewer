"""Prepare answer code and benchmark tests for grading."""

from dataclasses import dataclass
from typing import Any, TypeAlias

from token_viewer.humaneval.extract import extract_code
from token_viewer.humaneval.runner import Verdict, run_test
from token_viewer.humaneval.store import StoredAnswer, StoredRun
from token_viewer.humaneval.vocabulary import Oracle

TaskRecords: TypeAlias = dict[str, dict[str, Any]]


@dataclass(frozen=True)
class OracleInput:
    """One selected suite's test code or its reason for excluding the task."""

    oracle: Oracle
    test_code: str | None
    exclusion: str | None = None


@dataclass(frozen=True)
class GradeInput:
    """An answer, its extracted code, and the selected suites for its task."""

    task_id: str
    entry_point: str
    prompt: str
    answer: StoredAnswer
    code: str | None
    tests: list[OracleInput]


def prepare_grade_inputs(
    run: StoredRun,
    tasks: TaskRecords,
    requested_task_ids: list[str],
    *,
    suites: dict[Oracle, TaskRecords],
) -> list[GradeInput]:
    """Match saved answers to tasks and prepare code and tests for each answer.

    Raises:
        ValueError: If required task, answer, or test data is missing.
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
        prompt = task.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError(f"task {task_id!r} has no benchmark prompt")
        code = (
            extract_code(answer.content, entry_point=entry_point)
            if answer.has_answer
            else None
        )
        inputs.append(
            GradeInput(
                task_id=task_id,
                entry_point=entry_point,
                prompt=prompt,
                answer=answer,
                code=code,
                tests=_select_tests(task_id, suites),
            )
        )
    return inputs


def grade_answer(item: GradeInput, test: OracleInput) -> Verdict:
    """Record an exclusion or grade one prepared answer and test suite."""
    if test.exclusion is not None:
        return Verdict(status="excluded", cause="excluded", detail=test.exclusion)
    if not item.answer.has_answer:
        return Verdict(
            status="not_graded", detail=f"Saved answer has status {item.answer.status}."
        )
    if item.code is None:
        return Verdict(
            status="failed",
            cause="cut_off" if item.answer.status == "length" else "no_code",
        )
    if test.test_code is None:
        raise ValueError(f"task {item.task_id!r} has no {test.oracle} test code")
    return run_test(
        code=item.code,
        prompt=item.prompt,
        entry_point=item.entry_point,
        test_code=test.test_code,
    )


def _select_tests(task_id: str, suites: dict[Oracle, TaskRecords]) -> list[OracleInput]:
    """Select executable tests and record the exercise's plus exclusion."""
    tests: list[OracleInput] = []
    for oracle, suite in suites.items():
        if oracle == "plus" and task_id == "HumanEval/32":
            tests.append(
                OracleInput(
                    oracle=oracle,
                    test_code=None,
                    exclusion="Some plus inputs have a zero leading coefficient.",
                )
            )
            continue
        test_code = suite.get(task_id, {}).get("test")
        if not isinstance(test_code, str) or not test_code.strip():
            raise ValueError(f"task {task_id!r} has no {oracle} test code")
        tests.append(OracleInput(oracle=oracle, test_code=test_code))
    return tests
