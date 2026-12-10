"""Prepare answer code and benchmark tests for grading."""

import ast
from dataclasses import dataclass
from typing import Any, TypeAlias

from token_viewer.humaneval.extract import EXTRACTOR_VERSION, extract_code
from token_viewer.humaneval.runner import DEFAULT_TIMEOUT_SECONDS, run_test
from token_viewer.humaneval.store import StoredAnswer, StoredRun
from token_viewer.humaneval.verdicts import (
    GradingSettings,
    RunnerEnvironment,
    Verdict,
    VerdictIdentity,
    hash_json,
)
from token_viewer.humaneval.vocabulary import Oracle

TaskRecords: TypeAlias = dict[str, dict[str, Any]]
GradeSuites: TypeAlias = dict[Oracle, TaskRecords | None]
_PLUS_EXCLUSIONS = {"HumanEval/32": "Some plus inputs have a zero leading coefficient."}
_BASE_ONLY = "The custom dataset provides base tests only."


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
    suites: GradeSuites,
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
        if answer.status == "length" and code is not None:
            try:
                ast.parse(code)
            except SyntaxError:
                code = None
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


def grading_identity(
    run_key: str,
    oracle: Oracle,
    tasks: TaskRecords,
    suite: TaskRecords | None,
    runner: RunnerEnvironment,
    timeout_seconds: float,
) -> VerdictIdentity:
    """Identify the full suite so partial grades can extend the same batch."""
    exclusions: dict[str, str] = {}
    if oracle == "plus":
        exclusions = (
            dict.fromkeys(tasks, _BASE_ONLY) if suite is None else _PLUS_EXCLUSIONS
        )
    suite_tests = suite or {}
    tests = {
        task_id: (
            task.get("entry_point"),
            task.get("prompt"),
            suite_tests.get(task_id, {}).get("test"),
        )
        for task_id, task in tasks.items()
        if task_id not in exclusions
    }
    return VerdictIdentity(
        run_key=run_key,
        oracle=oracle,
        settings=GradingSettings(
            tests_sha256=hash_json({"tests": tests, "exclusions": exclusions}),
            extractor_version=EXTRACTOR_VERSION,
            runner=runner,
            timeout_seconds=timeout_seconds,
        ),
    )


def grade_answer(
    item: GradeInput,
    test: OracleInput,
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> Verdict:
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
        timeout_seconds=timeout_seconds,
    )


def _select_tests(task_id: str, suites: GradeSuites) -> list[OracleInput]:
    """Select executable tests and record the exercise's plus exclusion."""
    tests: list[OracleInput] = []
    for oracle, suite in suites.items():
        if oracle == "plus" and (
            exclusion := _BASE_ONLY if suite is None else _PLUS_EXCLUSIONS.get(task_id)
        ):
            tests.append(
                OracleInput(
                    oracle=oracle,
                    test_code=None,
                    exclusion=exclusion,
                )
            )
            continue
        test_code = (suite or {}).get(task_id, {}).get("test")
        if not isinstance(test_code, str) or not test_code.strip():
            raise ValueError(f"task {task_id!r} has no {oracle} test code")
        tests.append(OracleInput(oracle=oracle, test_code=test_code))
    return tests
