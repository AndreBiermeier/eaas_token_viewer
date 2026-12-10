"""Launch one isolated runner process for each answer and test suite."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from pydantic import BaseModel

from token_viewer.humaneval.vocabulary import Cause, VerdictStatus

DEFAULT_TIMEOUT_SECONDS = 30.0
_RUNNER_DIRECTORY = Path(__file__).resolve().parents[4] / "runner"
_RUNNER_PYTHON = (
    _RUNNER_DIRECTORY
    / ".venv"
    / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
)
_WORKER = _RUNNER_DIRECTORY / "run_task.py"


class Verdict(BaseModel):
    """The result of one answer evaluated against one suite."""

    status: VerdictStatus
    cause: Cause | None = None
    detail: str = ""
    seconds: float | None = None


def _child_environment(directory: Path) -> dict[str, str]:
    """Supply only temporary paths and the Windows system directory."""
    environment = {name: str(directory) for name in ("TEMP", "TMP", "TMPDIR")}
    if system_root := os.environ.get("SYSTEMROOT"):
        environment["SYSTEMROOT"] = system_root
    return environment


def run_test(
    *,
    code: str,
    prompt: str,
    entry_point: str,
    test_code: str,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    python: Path = _RUNNER_PYTHON,
) -> Verdict:
    """Run a benchmark test in a child with a fresh directory and a time limit.

    Raises:
        FileNotFoundError: If the runner interpreter has not been installed.
    """
    interpreter = python.absolute()
    if not interpreter.is_file():
        raise FileNotFoundError("Runner Python is missing. Run `uv sync` in `runner/`.")

    with TemporaryDirectory(prefix="humaneval-") as temporary:
        directory = Path(temporary)
        request = directory / "request.json"
        result = directory / "result.json"
        request.write_text(
            json.dumps(
                {
                    "code": code,
                    "prompt": prompt,
                    "entry_point": entry_point,
                    "test_code": test_code,
                }
            ),
            encoding="utf-8",
        )
        started = perf_counter()
        try:
            process = subprocess.run(  # noqa: S603  # A fixed Python worker with file arguments.
                [str(interpreter), "-I", "-B", str(_WORKER), str(request), str(result)],
                cwd=directory,
                env=_child_environment(directory),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return Verdict(
                status="failed",
                cause="timeout",
                detail=f"Exceeded the {timeout_seconds:g}-second limit.",
                seconds=perf_counter() - started,
            )
        except OSError as error:
            return Verdict(
                status="failed", cause="environment_error", detail=str(error)
            )

        elapsed = perf_counter() - started
        if process.returncode != 0:
            return Verdict(
                status="failed",
                cause="no_result",
                detail=f"Runner exited with code {process.returncode}.",
                seconds=elapsed,
            )
        try:
            verdict = Verdict.model_validate_json(result.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return Verdict(
                status="failed",
                cause="no_result",
                detail="Runner returned no readable verdict.",
                seconds=elapsed,
            )
        verdict.seconds = elapsed
        return verdict
