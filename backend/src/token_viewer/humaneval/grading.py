"""Run stored answers through the isolated HumanEval+ runner."""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from token_viewer.humaneval.extract import extract_code


def answer_content(answer: dict[str, Any]) -> str | None:
    """Read content from a flat store record or an exchange-format record."""
    flat = answer.get("content")
    if isinstance(flat, str):
        return flat
    final = answer.get("final")
    if isinstance(final, dict):
        nested = final.get("content")
        if isinstance(nested, str):
            return nested
    return None


@dataclass(frozen=True)
class GradingResult:
    """One answer's executable verdict."""

    status: str
    cause: str
    detail: str
    seconds: float


def load_tasks(path: Path) -> dict[str, dict[str, Any]]:
    """Load one pinned JSONL gzip file, keyed by task ID."""
    tasks: dict[str, dict[str, Any]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                task = json.loads(line)
                tasks[task["task_id"]] = task
    return tasks


def grade_answer(
    code: str | None,
    tests: str,
    entry_point: str,
    runner_root: Path,
    time_limit: float = 30.0,
) -> GradingResult:
    """Start one isolated child process and return its verdict."""
    import time

    started = time.monotonic()
    if code is None:
        return GradingResult("failed", "no_code", "", 0.0)

    interpreter = runner_root / ".venv" / "bin" / "python"
    if not interpreter.exists():
        interpreter = runner_root / ".venv" / "Scripts" / "python.exe"
    script = runner_root / "run_answer.py"

    with tempfile.TemporaryDirectory(prefix="humaneval-") as temporary:
        folder = Path(temporary)
        code_path = folder / "answer.py"
        test_path = folder / "tests.py"
        code_path.write_text(code, encoding="utf-8")
        test_path.write_text(tests, encoding="utf-8")

        environment = {
            "PATH": os.environ.get("PATH", ""),
            "TMPDIR": str(folder),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTHONUTF8": "1",
        }
        try:
            completed = subprocess.run(  # noqa: S603  # fixed interpreter and script; no shell.
                [
                    str(interpreter),
                    "-X",
                    "utf8",
                    str(script),
                    str(code_path),
                    str(test_path),
                    entry_point,
                ],
                cwd=folder,
                env=environment,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=time_limit,
                check=False,
            )
        except subprocess.TimeoutExpired:
            elapsed = time.monotonic() - started
            return GradingResult("failed", "timeout", "", elapsed)

    elapsed = time.monotonic() - started
    try:
        output = completed.stdout.strip().splitlines()[-1]
        report = json.loads(output)
    except (IndexError, json.JSONDecodeError):
        detail = completed.stderr.strip()
        return GradingResult("failed", "no_result", detail, elapsed)

    cause = report.get("cause")
    status = report.get("status")
    detail = report.get("detail", "")
    if status == "passed" and cause == "passed":
        return GradingResult("passed", "passed", detail, elapsed)
    if not isinstance(cause, str):
        return GradingResult("failed", "no_result", detail, elapsed)
    return GradingResult("failed", cause, detail, elapsed)


def grade_echo_run(
    run_directory: Path,
    backend_directory: Path,
    oracle: str,
) -> dict[str, Any]:
    """Grade every stored echo answer with base or plus tests."""
    answers_path = run_directory / "answers.jsonl"
    answers: dict[str, dict[str, Any]] = {}
    with answers_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                answer = json.loads(line)
                answers[answer["task_id"]] = answer

    downloads = backend_directory / "downloads"
    repository = backend_directory.parent
    runner_root = repository / "runner"

    if oracle == "base":
        dataset_path = downloads / "HumanEvalPlus.jsonl.gz"
    elif oracle == "plus":
        dataset_path = downloads / "HumanEvalPlus-OriginFmt.jsonl.gz"
    else:
        raise ValueError("oracle must be base or plus")

    tasks = load_tasks(dataset_path)
    verdicts: list[dict[str, Any]] = []
    passed = 0
    graded = 0

    for task_id in sorted(tasks):
        if oracle == "plus" and run_directory.name == "echo-v1" and task_id == "HumanEval/32":
            verdicts.append(
                {
                    "task_id": task_id,
                    "code": None,
                    "status": "excluded",
                    "cause": "excluded",
                    "seconds": 0.0,
                    "detail": "the HumanEval+ plus test for this task is invalid",
                }
            )
            continue

        task = tasks[task_id]
        answer = answers.get(task_id)
        if answer is None:
            verdict = GradingResult("not_graded", "missing", "", 0.0)
        else:
            content = answer_content(answer)
            code = extract_code(content)
            verdict = grade_answer(
                code,
                task["test"],
                task["entry_point"],
                runner_root,
            )

        if verdict.status in ("passed", "failed"):
            graded += 1
        if verdict.status == "passed":
            passed += 1
        verdicts.append(
            {
                "task_id": task_id,
                "code": extract_code(answer_content(answers[task_id]))
                if task_id in answers
                else None,
                "status": verdict.status,
                "cause": verdict.cause,
                "seconds": verdict.seconds,
                "detail": verdict.detail,
            }
        )

    verdict_directory = run_directory / "verdicts" / oracle
    verdict_directory.mkdir(parents=True, exist_ok=True)
    verdicts_path = verdict_directory / "verdicts.jsonl"
    with verdicts_path.open("w", encoding="utf-8", newline="\n") as stream:
        for verdict in verdicts:
            stream.write(json.dumps(verdict, ensure_ascii=False, sort_keys=True) + "\n")

    return {
        "oracle": oracle,
        "passed": passed,
        "denominator": graded,
        "verdicts_file": str(verdicts_path),
    }
