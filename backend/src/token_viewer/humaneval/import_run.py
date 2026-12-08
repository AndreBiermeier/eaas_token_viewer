"""Import EvalPlus's shared run into the local HumanEval store."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import tomllib
import zipfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

from token_viewer.humaneval.download import verify_file
from token_viewer.humaneval.store import write_json_atomic

TASK_COUNT = 164
DATASET_FILE = "HumanEvalPlus.jsonl.gz"
ANSWER_STATUSES = {"ok", "length", "empty", "error", "missing"}


class ImportRunError(RuntimeError):
    """The shared run archive does not match the expected format."""


@dataclass(frozen=True)
class ImportResult:
    """The imported run and number of task answers written."""

    run_id: str
    imported: int


# Main command: verify the pinned archive, convert its answers, and write a run.
def import_shared_run() -> ImportResult:
    """Import the pinned GPT-4 archive without extracting its files.

    Validate the archive and its 164 task files first. Then write one exchange-
    format answer per task and a manifest describing the imported run.
    """
    # The source file pins the archive name and the checksum used to verify it.
    with Path("sources.toml").open("rb") as file:
        sources = tomllib.load(file)

    shared = sources["shared_run"]
    archive_path = Path("downloads") / str(shared["file"])
    if not archive_path.is_file():
        raise ImportRunError("shared run is missing; run `humaneval download` first")
    verify_file(archive_path, int(shared["bytes"]), str(shared["sha256"]))

    # Attach the dataset identity to the run, even though the archive has no prompts.
    dataset_group = sources["humanevalplus"]
    dataset = next(
        (item for item in dataset_group["files"] if item["file"] == DATASET_FILE),
        None,
    )
    if dataset is None:
        raise ImportRunError(f"{DATASET_FILE} is not pinned in sources.toml")

    root = str(shared["name"])
    try:
        # Read members directly from the ZIP; no paths are extracted to disk.
        with zipfile.ZipFile(archive_path) as archive:
            names = archive.namelist()
            args_path = f"{root}/args.txt"
            if names.count(args_path) != 1:
                raise ImportRunError(f"archive must contain one {args_path}")
            # args.txt contains a printed Namespace, not the original request.
            declared = _read_declared_args(archive.read(args_path).decode("utf-8"))

            # Map EvalPlus's HumanEval_<n>/0.py files to dataset task ids.
            task_files: dict[int, str] = {}
            for name in names:
                parts = PurePosixPath(name).parts
                if len(parts) != 3 or parts[0] != root or parts[2] != "0.py":
                    continue
                match = re.fullmatch(r"HumanEval_(\d+)", parts[1])
                if match is None:
                    continue
                number = int(match.group(1))
                if number in task_files:
                    raise ImportRunError(f"duplicate task file for HumanEval/{number}")
                task_files[number] = name

            if set(task_files) != set(range(TASK_COUNT)):
                raise ImportRunError("archive must contain answers for all 164 tasks")

            # Imported records intentionally leave request and response metadata blank.
            answers: dict[str, dict[str, Any]] = {}
            for number, name in sorted(task_files.items()):
                content = archive.read(name).decode("utf-8")
                task_id = f"HumanEval/{number}"
                answers[task_id] = {
                    "task_id": task_id,
                    "prompt_sha256": None,
                    "request": None,
                    "attempts": [],
                    "final": {
                        "status": "ok" if content.strip() else "empty",
                        "content": content,
                        "reasoning": None,
                        "reasoning_field": None,
                        "finish_reason": None,
                        "usage": None,
                        "reported_model": None,
                        "reported_provider": None,
                    },
                }
    except zipfile.BadZipFile as error:
        raise ImportRunError(f"invalid shared run archive: {archive_path}") from error
    except UnicodeDecodeError as error:
        raise ImportRunError("archive contains text that is not valid UTF-8") from error

    identity_fields: dict[str, Any] = {
        "source": "imported",
        "archive": {"file": shared["file"], "sha256": shared["sha256"]},
        "dataset": {"file": dataset["file"], "sha256": dataset["sha256"]},
    }
    # Canonical JSON makes the run id stable for the same archive and dataset.
    canonical = json.dumps(
        identity_fields,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    identity_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    identity = {
        "hash": identity_hash,
        "short": identity_hash[:12],
        "fields": identity_fields,
    }
    run_id = f"{root}-{identity['short']}"
    run_directory = Path("runs") / run_id
    run_file = run_directory / "run.json"
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    created = now
    # Keep the original creation time when this same imported run is repeated.
    if run_file.exists():
        existing = json.loads(run_file.read_text(encoding="utf-8"))
        if (
            not isinstance(existing, dict)
            or existing.get("generation_identity") != identity
        ):
            raise ImportRunError(f"run id has a different identity: {run_file}")
        if isinstance(existing.get("created"), str):
            created = existing["created"]

    # Save task files before the manifest so a rerun can complete an interrupted import.
    for answer in answers.values():
        task_id = answer["task_id"]
        write_json_atomic(
            run_directory / "answers" / f"{task_id.replace('/', '_')}.json",
            answer,
        )

    statuses: Counter[str] = Counter(
        answer["final"]["status"] for answer in answers.values()
    )
    status_counts = {status: statuses[status] for status in sorted(ANSWER_STATUSES)}
    with Path("pyproject.toml").open("rb") as file:
        project = tomllib.load(file)["project"]
    # The archive declares its settings, but provides no measured request metadata.
    manifest = {
        "format": "eaas-humaneval-run",
        "version": 1,
        "run_id": run_id,
        "source": "imported",
        "created": created,
        "updated": now,
        "generation_identity": identity,
        "dataset": {
            "name": "HumanEval+",
            "release": dataset_group["release"],
            "file": dataset["file"],
            "sha256": dataset["sha256"],
        },
        "tasks": {
            "total": TASK_COUNT,
            "answered": sum(
                status_counts[status] for status in ("ok", "length", "empty")
            ),
            "status": status_counts,
        },
        "provenance": {
            "declared": declared,
            "measured": {"reported": [], "mixed": False},
        },
        "tool": {"name": project["name"], "version": project["version"]},
    }
    write_json_atomic(run_file, manifest)
    return ImportResult(run_id, len(answers))


# Helper: parse the printed Namespace using only safe Python literals.
def _read_declared_args(text: str) -> dict[str, Any]:
    """Read literal Namespace settings without evaluating args.txt as code."""
    try:
        expression = ast.parse(text.strip(), mode="eval").body
    except SyntaxError as error:
        raise ImportRunError("args.txt is not a valid Namespace") from error
    if (
        not isinstance(expression, ast.Call)
        or not isinstance(expression.func, ast.Name)
        or expression.func.id != "Namespace"
    ):
        raise ImportRunError("args.txt is not a valid Namespace")

    values: dict[str, Any] = {}
    for keyword in expression.keywords:
        if keyword.arg is None:
            raise ImportRunError("args.txt contains unsupported arguments")
        try:
            values[keyword.arg] = ast.literal_eval(keyword.value)
        except (TypeError, ValueError) as error:
            raise ImportRunError("args.txt contains a non-literal value") from error
    # The archive's root is a machine-local path, not useful run provenance.
    values.pop("root", None)
    return values
