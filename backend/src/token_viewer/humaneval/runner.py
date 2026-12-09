"""Run one HumanEval answer against one oracle in the isolated runner environment."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, cast

from token_viewer.humaneval.vocabulary import OWNER, Cause, Oracle

DEFAULT_TIMEOUT_SECONDS = 30.0
RUNNER_VERSION: Final[str] = "runner-1"
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
RUNNER_ROOT = REPOSITORY_ROOT / "runner"
CHILD_SCRIPT = RUNNER_ROOT / "run_task.py"


class RunnerError(RuntimeError):
    """The runner could not be started or its input was invalid."""


@dataclass(frozen=True)
class RunnerResult:
    """The outcome of running one answer against one oracle."""

    status: Literal["passed", "failed", "excluded"]
    cause: Cause
    seconds: float
    detail: str


def run_oracle(
    task: Mapping[str, Any],
    code: str,
    oracle: Oracle,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> RunnerResult:
    """Run code against this task's base or plus inputs in a fresh child process.

    The selected oracle's inputs and the trusted reference solution are passed
    to the runner script as JSON. Model code runs only in the runner project's
    interpreter, with a temporary working directory and a small environment
    that does not inherit API keys from the backend.
    """
    if timeout_seconds <= 0:
        raise RunnerError("timeout_seconds must be greater than zero")
    if oracle not in ("base", "plus"):
        raise RunnerError(f"unknown oracle: {oracle}")
    if oracle == "plus" and task.get("task_id") == "HumanEval/32":
        return RunnerResult(
            status="excluded",
            cause="excluded",
            seconds=0.0,
            detail=(
                "Some plus inputs violate the task's "
                "nonzero-leading-coefficient contract."
            ),
        )
    # Each item is one test case; its inner list contains positional arguments.
    inputs = list(task["base_input"])
    if oracle == "plus":
        # Plus includes the base cases and adds the extra HumanEval+ cases.
        inputs.extend(task["plus_input"])

    interpreter = (
        RUNNER_ROOT
        / ".venv"
        / (
            Path("Scripts") / "python.exe"
            if os.name == "nt"
            else Path("bin") / "python"
        )
    )
    if not interpreter.is_file() or not CHILD_SCRIPT.is_file():
        raise RunnerError("Run `uv sync` in runner/ before grading.")

    # The JSON request the child needs to calculate expected and actual outputs.
    payload = {
        "entry_point": task["entry_point"],  # Function name both programs must define.
        "reference_code": task["prompt"] + task["canonical_solution"],
        # Starter code plus the trusted solution, used to calculate expected outputs.
        "code": code,  # Candidate code extracted from the model's answer.
        "inputs": inputs,  # Cases; each inner list is passed as positional arguments.
        "atol": task.get("atol", 0),  # Dataset tolerance for comparing numeric outputs.
    }
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="humaneval-") as directory:
        workdir = Path(directory)
        input_path = workdir / "task.json"
        input_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        try:
            process = subprocess.run(  # noqa: S603  # fixed interpreter and script; no shell
                [str(interpreter), "-I", str(CHILD_SCRIPT), str(input_path)],
                cwd=workdir,
                env=_child_environment(workdir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return RunnerResult(
                status="failed",
                cause="timeout",
                seconds=round(time.perf_counter() - started, 3),
                detail=f"Runner exceeded the {timeout_seconds:g}s time limit.",
            )

    # Measure the full run, including setup and execution of the child process.
    elapsed = round(time.perf_counter() - started, 3)
    try:
        # A successful child prints its verdict as JSON; a crash has no result.
        result = json.loads(process.stdout) if process.returncode == 0 else {}
        status, cause, detail = result["status"], result["cause"], result["detail"]
        # Accept only known verdicts before returning data from the child.
        if status not in ("passed", "failed") or cause not in OWNER:
            raise ValueError("invalid child result")
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        # Invalid or missing child output is a pipeline failure, not a test result.
        return RunnerResult(
            "failed", "no_result", elapsed, "Runner child returned no result."
        )
    # Convert the child's JSON fields into the typed result returned to the caller.
    return RunnerResult(
        status=cast(Literal["passed", "failed"], status),
        cause=cast(Cause, cause),
        seconds=elapsed,
        detail=detail,
    )


def _child_environment(workdir: Path) -> dict[str, str]:
    """Keep backend credentials out while preserving OS temp/system settings."""
    environment = {
        "PATH": os.defpath,
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "TEMP": str(workdir),
        "TMP": str(workdir),
        "TMPDIR": str(workdir),
        "HOME": str(workdir),
    }
    environment.update(
        {
            name: os.environ[name]
            for name in ("SYSTEMROOT", "WINDIR")
            if name in os.environ
        }
    )
    return environment
