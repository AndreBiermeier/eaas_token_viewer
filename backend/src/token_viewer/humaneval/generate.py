"""Generate HumanEval answers and resume them from the local run store."""

from __future__ import annotations

import gzip
import hashlib
import json
import time
import tomllib
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from token_viewer.humaneval.download import verify_file
from token_viewer.humaneval.echo import echo_completion
from token_viewer.humaneval.store import write_json_atomic

DATASET_FILE = "HumanEvalPlus.jsonl.gz"
ANSWER_STATUSES = {"ok", "length", "empty", "error", "missing"}
REUSABLE_STATUSES = {"ok", "length", "empty"}


class GenerateError(RuntimeError):
    """The requested generation cannot be carried out."""


@dataclass(frozen=True)
class GenerationResult:
    """The run and answer counts from one generate command."""

    run_id: str
    generated: int
    reused: int


# Main command: verify inputs, resume the run, and generate missing answers.
def generate_answers(
    experiment_key: str, task_ids: list[str] | None = None
) -> GenerationResult:
    """Generate echo answers and resume the deterministic run for the selected tasks.

    Validate the registry and pinned dataset before creating or updating the run.
    Existing reusable task records are kept, while each new answer is saved
    before the manifest is refreshed so an interrupted run can be continued.
    """
    # Provider routes are added later; echo keeps this stage offline and keyless.
    registry = _load_toml(Path("registry.toml"))
    experiment = registry.get(experiment_key)
    if not isinstance(experiment, dict):
        raise GenerateError(f"unknown experiment: {experiment_key}")
    if experiment.get("route") != "echo":
        raise GenerateError("only the echo route is implemented for now")
    if experiment.get("prompt_template") != "humaneval-chat-v1":
        raise GenerateError("echo requires the humaneval-chat-v1 prompt template")

    sources = _load_toml(Path("sources.toml"))
    dataset_group = sources["humanevalplus"]
    dataset_source = next(
        (item for item in dataset_group["files"] if item["file"] == DATASET_FILE),
        None,
    )
    if dataset_source is None:
        raise GenerateError(f"{DATASET_FILE} is not pinned in sources.toml")

    dataset_path = Path("downloads") / DATASET_FILE
    if not dataset_path.is_file():
        raise GenerateError(
            "HumanEval+ data is missing; run `humaneval download` first"
        )
    # Check the pinned bytes before decompressing or parsing the dataset.
    verify_file(
        dataset_path,
        int(dataset_source["bytes"]),
        str(dataset_source["sha256"]),
    )
    with gzip.open(dataset_path, "rt", encoding="utf-8") as file:
        tasks: list[dict[str, Any]] = [
            json.loads(line) for line in file if line.strip()
        ]

    ids: list[str] = []
    for task in tasks:
        task_id = task.get("task_id")
        if not isinstance(task_id, str):
            raise GenerateError("dataset contains a task without a string task_id")
        ids.append(task_id)
    if len(ids) != len(set(ids)):
        raise GenerateError("dataset contains duplicate task ids")
    if task_ids is None:
        selected = tasks
    else:
        # Reject invalid selections before writing anything to the run store.
        if not task_ids:
            raise GenerateError("provide at least one task id")
        unknown = set(task_ids) - set(ids)
        if unknown:
            raise GenerateError(f"unknown task id(s): {', '.join(sorted(unknown))}")
        requested = set(task_ids)
        selected = [task for task in tasks if task["task_id"] in requested]

    # Price does not change generated content, so changing it should not create a
    # separate run. Other registry settings and the pinned dataset do affect it.
    identity_fields: dict[str, Any] = {
        "experiment": experiment_key,
        "registry": {key: value for key, value in experiment.items() if key != "price"},
        "dataset": {"file": DATASET_FILE, "sha256": dataset_source["sha256"]},
    }
    canonical_identity = json.dumps(
        identity_fields,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    identity_hash = hashlib.sha256(canonical_identity.encode("utf-8")).hexdigest()
    identity = {
        "hash": identity_hash,
        "short": identity_hash[:12],
        "fields": identity_fields,
    }
    run_id = f"{experiment_key}-{identity['short']}"
    run_directory = Path("runs") / run_id
    run_file = run_directory / "run.json"

    # Answer files are the source of truth; rebuild counts even if a previous
    # command stopped before it could update run.json.
    existing_manifest = _read_manifest(run_file, identity)
    created = (
        existing_manifest["created"] if existing_manifest is not None else _timestamp()
    )
    records = _read_answers(run_directory, ids)
    project = _load_toml(Path("pyproject.toml"))["project"]
    manifest = _run_manifest(
        run_id,
        identity,
        dataset_group,
        dataset_source,
        experiment,
        project,
        ids,
        records,
        created,
        existing_manifest["updated"] if existing_manifest is not None else created,
    )
    if manifest != existing_manifest:
        manifest["updated"] = _timestamp()
        write_json_atomic(run_file, manifest)

    # Persist the answer first: if the process stops before updating run.json,
    # the next invocation can still find and reuse this completed task.
    generated = 0
    reused = 0
    for task in selected:
        task_id = task["task_id"]
        existing = records.get(task_id)
        if existing is not None and existing["final"]["status"] in REUSABLE_STATUSES:
            reused += 1
            continue

        answer = _echo_answer(task, experiment)
        write_json_atomic(_answer_path(run_directory, task_id), answer)
        records[task_id] = answer
        generated += 1
        manifest = _run_manifest(
            run_id,
            identity,
            dataset_group,
            dataset_source,
            experiment,
            project,
            ids,
            records,
            created,
            _timestamp(),
        )
        write_json_atomic(run_file, manifest)

    return GenerationResult(run_id, generated, reused)


# Answer builder: creates one exchange-format record without a network call.
def _echo_answer(task: dict[str, Any], experiment: dict[str, Any]) -> dict[str, Any]:
    """Build one exchange-format answer record using the offline echo provider.

    Record the request, provider response, timing, and normalized final fields
    together so later import, grading, and display code can use one shape.
    """
    prompt = task["prompt"]
    user_message = (
        "Complete the following Python function. Reply with the complete "
        "function in one Python code block.\n\n```python\n" + prompt + "```"
    )
    request = {
        "model": experiment["model"],
        "messages": [{"role": "user", "content": user_message}],
    }
    sent_at = _timestamp()
    started = time.perf_counter()
    response = echo_completion(prompt, task["canonical_solution"])
    seconds = round(time.perf_counter() - started, 3)
    choice = response["choices"][0]
    final = choice["message"]
    return {
        "task_id": task["task_id"],
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "request": request,
        "attempts": [
            {
                "n": 1,
                "sent_at": sent_at,
                "http_status": None,
                "status": "answered",
                "retry_after": None,
                "seconds": seconds,
                "error": None,
                "response": response,
            }
        ],
        "final": {
            "status": "ok",
            "content": final["content"],
            "reasoning": None,
            "reasoning_field": None,
            "finish_reason": choice["finish_reason"],
            "usage": response["usage"],
            "reported_model": response["model"],
            "reported_provider": None,
        },
    }


# Store helpers: locate and validate saved records, then summarize the run.
def _answer_path(run_directory: Path, task_id: str) -> Path:
    """Map a dataset task id to its stable per-task JSON file.

    For example, ``HumanEval/0`` is stored as ``answers/HumanEval_0.json``.
    """
    return run_directory / "answers" / f"{task_id.replace('/', '_')}.json"


def _read_manifest(path: Path, identity: dict[str, Any]) -> dict[str, Any] | None:
    """Load existing run metadata and check it belongs to the expected run.

    Return ``None`` when the run has not been created yet. A matching run id
    alone is insufficient, so verify its generation identity and timestamps
    before allowing the existing folder to be resumed.
    """
    if not path.exists():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise GenerateError(f"invalid run metadata: {path}")
    if manifest.get("generation_identity") != identity:
        raise GenerateError(f"run id has a different generation identity: {path}")
    if not isinstance(manifest.get("created"), str) or not isinstance(
        manifest.get("updated"), str
    ):
        raise GenerateError(f"run metadata has no valid timestamps: {path}")
    return manifest


def _read_answers(
    run_directory: Path, task_ids: list[str]
) -> dict[str, dict[str, Any]]:
    """Load and validate saved records for the current dataset's task ids.

    Missing files are left out of the result; malformed records and statuses
    raise an error instead of being silently treated as unfinished answers.
    """
    records: dict[str, dict[str, Any]] = {}
    for task_id in task_ids:
        path = _answer_path(run_directory, task_id)
        if not path.exists():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get("task_id") != task_id:
            raise GenerateError(f"invalid answer record: {path}")
        final = record.get("final")
        if not isinstance(final, dict) or final.get("status") not in ANSWER_STATUSES:
            raise GenerateError(f"invalid final answer status: {path}")
        records[task_id] = record
    return records


def _run_manifest(
    run_id: str,
    identity: dict[str, Any],
    dataset_group: dict[str, Any],
    dataset_source: dict[str, Any],
    experiment: dict[str, Any],
    project: dict[str, Any],
    task_ids: list[str],
    records: dict[str, dict[str, Any]],
    created: str,
    updated: str,
) -> dict[str, Any]:
    """Build run metadata and task/provider counts from the stored records.

    Count every dataset task, including unanswered tasks, so a partial run is
    visible as partial. Provider/model summaries use values reported by answers,
    while declared provenance comes from the experiment registry.
    """
    statuses: Counter[str] = Counter()
    reports: Counter[tuple[str, str]] = Counter()
    for task_id in task_ids:
        record = records.get(task_id)
        # A missing answer is counted so partial runs remain visible on the page.
        status = "missing" if record is None else record["final"]["status"]
        statuses[status] += 1
        if record is not None:
            final = record["final"]
            reports[
                (
                    final.get("reported_provider") or "not reported",
                    final.get("reported_model") or "not reported",
                )
            ] += 1

    status_counts = {status: statuses[status] for status in sorted(ANSWER_STATUSES)}
    return {
        "format": "eaas-humaneval-run",
        "version": 1,
        "run_id": run_id,
        "source": "generated",
        "created": created,
        "updated": updated,
        "generation_identity": identity,
        "dataset": {
            "name": "HumanEval+",
            "release": dataset_group["release"],
            "file": dataset_source["file"],
            "sha256": dataset_source["sha256"],
        },
        "tasks": {
            "total": len(task_ids),
            "answered": sum(status_counts[status] for status in REUSABLE_STATUSES),
            "status": status_counts,
        },
        "provenance": {
            "declared": experiment.get("declared"),
            "measured": {
                "reported": [
                    {"provider": provider, "model": model, "answers": count}
                    for (provider, model), count in sorted(reports.items())
                ],
                "mixed": len(reports) > 1,
            },
        },
        "tool": {"name": project["name"], "version": project["version"]},
    }


# Shared utilities used by the main operation and its helpers.
def _load_toml(path: Path) -> dict[str, Any]:
    """Read a TOML configuration file and return its parsed table."""
    # tomllib expects a binary stream, which also handles the file encoding.
    with path.open("rb") as file:
        return tomllib.load(file)


def _timestamp() -> str:
    """Return a seconds-precision local timestamp that includes its UTC offset."""
    return datetime.now().astimezone().isoformat(timespec="seconds")
