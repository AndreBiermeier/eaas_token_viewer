"""Launch one isolated runner process for each answer and test suite."""

import json
import os
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from token_viewer.humaneval.verdicts import RunnerEnvironment, hash_json
from token_viewer.humaneval.verdicts import Verdict as Verdict

DEFAULT_TIMEOUT_SECONDS = 30.0
_RUNNER_DIRECTORY = Path(__file__).resolve().parents[4] / "runner"
_RUNNER_PYTHON = (
    _RUNNER_DIRECTORY
    / ".venv"
    / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
)
_WORKER = _RUNNER_DIRECTORY / "run_task.py"


def _interpreter_path(python: Path) -> Path:
    """Find the runner interpreter without resolving its virtualenv symlink."""
    interpreter = python.absolute()
    if not interpreter.is_file():
        raise FileNotFoundError("Runner Python is missing. Run `uv sync` in `runner/`.")
    return interpreter


def _child_environment(directory: Path) -> dict[str, str]:
    """Supply only temporary paths and the Windows system directory."""
    environment = {name: str(directory) for name in ("TEMP", "TMP", "TMPDIR")}
    if system_root := os.environ.get("SYSTEMROOT"):
        environment["SYSTEMROOT"] = system_root
    return environment


def read_runner_environment() -> RunnerEnvironment:
    """Read the identity of the worker and its actual Python and NumPy versions."""
    interpreter = _interpreter_path(_RUNNER_PYTHON)
    with TemporaryDirectory(prefix="humaneval-") as temporary:
        directory = Path(temporary)
        try:
            process = subprocess.run(  # noqa: S603  # A fixed worker probes version metadata.
                [str(interpreter), "-I", "-B", str(_WORKER), "--environment"],
                cwd=directory,
                env=_child_environment(directory),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=10,
                check=True,
            )
        except subprocess.SubprocessError as error:
            raise OSError(
                "Could not read the runner's Python and NumPy versions."
            ) from error
    fields = json.loads(process.stdout)
    fields["runner_sha256"] = hash_json(
        [sha256(path.read_bytes()).hexdigest() for path in (Path(__file__), _WORKER)]
    )
    return RunnerEnvironment.model_validate(fields)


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
    interpreter = _interpreter_path(python)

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
