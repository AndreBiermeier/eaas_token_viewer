"""Grade saved Echo answers against the pinned HumanEval+ dataset."""

from __future__ import annotations

import gzip
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from token_viewer.humaneval.download import verify_file
from token_viewer.humaneval.extract import extract_code
from token_viewer.humaneval.generate import DATASET_FILE
from token_viewer.humaneval.runner import RunnerResult, run_oracle
from token_viewer.humaneval.vocabulary import Cause, Oracle, VerdictStatus

ORACLES: tuple[Oracle, ...] = ("base", "plus")
"""Evaluate every answer against both test suites, in this display order."""


class GradeError(RuntimeError):
    """The dataset, saved run, or answer data cannot be graded."""


@dataclass(frozen=True)
class GradeRow:
    """One task's verdict, with timing and explanation, for one oracle."""

    task_id: str
    oracle: Oracle
    status: VerdictStatus
    cause: Cause | None
    seconds: float
    detail: str


def grade_echo(run_id: str | None = None) -> list[GradeRow]:
    """Grade saved answers with Base and Plus and return rows without saving them.

    The dataset and matching Echo run are verified first. Each task's stored
    answer is checked and converted from message text to code. Each oracle then
    gets a runner result or an explicit row explaining why it was not run.
    The returned rows are formatted by the CLI.
    """
    # Match the generated run to the exact pinned dataset before grading.
    tasks, dataset_hash = _load_tasks()
    run_directory = _find_echo_run(run_id, dataset_hash)
    # Keep rows in dataset order, with one row per task and oracle.
    rows: list[GradeRow] = []

    for task in tasks:
        task_id = task["task_id"]
        # Store filenames replace the task ID's slash with an underscore.
        answer_path = run_directory / "answers" / f"{task_id.replace('/', '_')}.json"
        if not answer_path.is_file():
            # Show missing answers explicitly for both oracles.
            rows.extend(_not_graded(task_id, "Saved answer is missing."))
            continue

        answer = _read_json(answer_path)
        # Ensure this file is a complete answer record for the current task.
        if answer.get("task_id") != task_id or not isinstance(
            answer.get("final"), dict
        ):
            raise GradeError(f"Invalid saved answer for {task_id}: {answer_path}")
        final = answer["final"]
        answer_status = final.get("status")
        if answer_status in ("error", "missing"):
            # Failed or absent requests have no answer to execute or score.
            rows.extend(_not_graded(task_id, f"Answer status is {answer_status}."))
            continue
        if answer_status not in ("ok", "length", "empty"):
            raise GradeError(f"Unknown answer status for {task_id}: {answer_status}")

        # Keep the stored message intact; extract only its executable code here.
        content = final.get("content")
        if content is not None and not isinstance(content, str):
            raise GradeError(f"Invalid answer content for {task_id}")
        code = extract_code(content)

        # Produce a result for each oracle, even when extraction found no code.
        for oracle in ORACLES:
            if code is None:
                if oracle == "plus" and task_id == "HumanEval/32":
                    # Let the runner report this task's Plus exclusion first.
                    result = run_oracle(task, "", oracle)
                    rows.append(_from_runner(task_id, oracle, result))
                else:
                    # No code means execution never happened; distinguish a
                    # cut-off answer from a complete answer with no extractable code.
                    rows.append(
                        GradeRow(
                            task_id,
                            oracle,
                            "failed",
                            "cut_off" if answer_status == "length" else "no_code",
                            0.0,
                            "No executable code was extracted from the answer.",
                        )
                    )
            else:
                # The runner compares candidate outputs with the reference.
                rows.append(
                    _from_runner(task_id, oracle, run_oracle(task, code, oracle))
                )

    # Return transient results for printing; this command does not persist verdicts.
    return rows


def _load_tasks() -> tuple[list[dict[str, Any]], str]:
    """Load the pinned compressed dataset and return its tasks and SHA-256.

    The pin supplies the expected file size and hash, so grading cannot silently
    use a missing, altered, or mismatched dataset.
    """
    # Read the repository's trusted source manifest.
    with Path("sources.toml").open("rb") as file:
        sources = tomllib.load(file)
    # Select the dataset file used by the generator.
    source = next(
        (
            item
            for item in sources["humanevalplus"]["files"]
            if item["file"] == DATASET_FILE
        ),
        None,
    )
    if source is None:
        raise GradeError(f"{DATASET_FILE} is not pinned in sources.toml")

    dataset_path = Path("downloads") / DATASET_FILE
    if not dataset_path.is_file():
        raise GradeError("HumanEval+ data is missing; run `humaneval download` first")
    # Check bytes and SHA-256 before trusting or parsing the download.
    verify_file(dataset_path, int(source["bytes"]), str(source["sha256"]))

    try:
        # Each non-empty line in the gzip file is one task JSON object.
        with gzip.open(dataset_path, "rt", encoding="utf-8") as file:
            tasks = [json.loads(line) for line in file if line.strip()]
    except (OSError, EOFError, json.JSONDecodeError) as error:
        raise GradeError(f"Could not read {dataset_path}: {error}") from error

    # Reject non-object tasks, missing IDs, and duplicate IDs rather than
    # grading ambiguous input.
    if any(not isinstance(task, dict) for task in tasks):
        raise GradeError("Dataset contains a task that is not a JSON object")
    task_ids = [task.get("task_id") for task in tasks]
    if any(not isinstance(task_id, str) for task_id in task_ids):
        raise GradeError("Dataset contains a task without a string task_id")
    if len(task_ids) != len(set(task_ids)):
        raise GradeError("Dataset contains duplicate task ids")
    return tasks, str(source["sha256"])


def _find_echo_run(run_id: str | None, dataset_hash: str) -> Path:
    """Find the Echo run for this dataset, optionally selecting it by folder name.

    A run must be generated by the Echo experiment and its recorded dataset
    hash must match the verified download.
    """
    runs_directory = Path("runs")
    if run_id is not None:
        # Accept a folder name only, not a path that could escape runs/.
        if Path(run_id).name != run_id:
            raise GradeError("run id must be a folder name")
        manifests = [runs_directory / run_id / "run.json"]
    else:
        # Without a run ID, inspect the usual generated Echo run folders.
        manifests = sorted(runs_directory.glob("echo-*/run.json"))

    matches: list[Path] = []
    for manifest_path in manifests:
        if not manifest_path.is_file():
            continue
        # Read the generation identity recorded alongside each run.
        manifest = _read_json(manifest_path)
        identity = manifest.get("generation_identity", {})
        fields = identity.get("fields", {}) if isinstance(identity, dict) else {}
        dataset = fields.get("dataset") if isinstance(fields, dict) else None
        # Ignore imported runs, other experiments, and runs for another dataset.
        if (
            manifest.get("source") == "generated"
            and isinstance(fields, dict)
            and fields.get("experiment") == "echo"
            and isinstance(dataset, dict)
            and dataset.get("sha256") == dataset_hash
        ):
            matches.append(manifest_path.parent)

    if not matches:
        raise GradeError(
            "No saved Echo run for this dataset; run `humaneval generate echo` first"
        )
    if len(matches) > 1:
        raise GradeError("Multiple Echo runs found; use `humaneval grade <run-id>`")
    # The checks above guarantee exactly one matching run.
    return matches[0]


def _read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file as an object, reporting its path on invalid input."""
    try:
        # Preserve the path in errors so the broken run or answer is easy to find.
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise GradeError(f"Could not read {path}: {error}") from error
    if not isinstance(value, dict):
        raise GradeError(f"Expected a JSON object in {path}")
    return value


def _not_graded(task_id: str, detail: str) -> list[GradeRow]:
    """Create one not-graded row per oracle when no answer can be evaluated."""
    # Keep the task visible in the table without counting it as a pass or failure.
    return [
        GradeRow(task_id, oracle, "not_graded", None, 0.0, detail) for oracle in ORACLES
    ]


def _from_runner(task_id: str, oracle: Oracle, result: RunnerResult) -> GradeRow:
    """Add task/oracle identity to a runner result for CLI presentation."""
    # RunnerResult carries the outcome; this row also records which task and
    # oracle produced it.
    return GradeRow(
        task_id,
        oracle,
        result.status,
        result.cause,
        result.seconds,
        result.detail,
    )
