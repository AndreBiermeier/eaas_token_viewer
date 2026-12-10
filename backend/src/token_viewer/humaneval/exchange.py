"""Translate the local store to and from the course's portable run format."""

import json
import os
import re
import shutil
import tomllib
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from math import isfinite
from pathlib import Path
from typing import Any, Literal, TypeVar
from uuid import uuid4

from dotenv import dotenv_values
from pydantic import AwareDatetime, BaseModel, Field, ValidationError

from token_viewer.humaneval.generation import humaneval_messages
from token_viewer.humaneval.store import (
    ECHO_RUN,
    EXCHANGE_FORMAT,
    RunStore,
    StoredAnswer,
    StoredRun,
    load_answers,
    load_json_object,
    load_tasks,
    save_json_object,
    task_order,
)
from token_viewer.humaneval.verdicts import (
    GradingSettings,
    SavedVerdict,
    Verdict,
    VerdictBatch,
    VerdictFile,
    VerdictIdentity,
    VerdictStore,
    answer_sha256,
    hash_json,
)
from token_viewer.humaneval.vocabulary import AnswerStatus, Oracle, RunSource

_Model = TypeVar("_Model", bound=BaseModel)
_KEY_NAMES = ("OPENROUTER_API_KEY", "NVIDIA_API_KEY")
_PRIVATE_TEXT = re.compile(
    r"(?i)\b(?:sk-or-v1-|nvapi-)[a-z0-9_-]{12,}"
    r"|\bauthorization\s*[:=]\s*(?:bearer|basic)\s+\S+"
    r"|(?:[a-z]:[\\/](?:users|dev)[\\/]|/(?:home|Users)/)[\w.-]+"
)


class ExchangeIdentity(BaseModel):
    """Canonical JSON fields and their full and short SHA-256 digests."""

    hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    short: str = Field(pattern=r"^[a-f0-9]{12}$")
    fields: dict[str, Any]

    @classmethod
    def from_fields(cls, fields: dict[str, Any]) -> "ExchangeIdentity":
        """Create an identity from the fields that determine it."""
        digest = hash_json(fields)
        return cls(hash=digest, short=digest[:12], fields=fields)

    def verify(self) -> None:
        """Reject a digest that does not match the recorded fields."""
        digest = hash_json(self.fields)
        if self.hash != digest or self.short != digest[:12]:
            raise ValueError("An exchange identity does not match its stored fields.")


class DatasetReference(BaseModel):
    """The benchmark file and release associated with the run."""

    name: str
    release: str
    file: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class TaskCounts(BaseModel):
    """Answer coverage for all benchmark tasks, including missing tasks."""

    total: int = Field(ge=0)
    answered: int = Field(ge=0)
    status: dict[AnswerStatus, int]


class RunManifest(BaseModel):
    """The description at the root of a version 1 exchange folder."""

    format: Literal["eaas-humaneval-run"] = EXCHANGE_FORMAT
    version: Literal[1] = 1
    run_id: str
    source: RunSource
    created: AwareDatetime
    updated: AwareDatetime
    generation_identity: ExchangeIdentity
    dataset: DatasetReference
    tasks: TaskCounts
    provenance: dict[str, Any]
    tool: dict[str, str]
    experiment: str | None = None


class AnswerRecord(BaseModel):
    """One line in the portable file of answers and recorded attempts."""

    task_id: str
    prompt_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    request: dict[str, Any] | None = None
    attempts: list[dict[str, Any]]
    final: dict[str, Any]


class VerdictManifest(ExchangeIdentity):
    """The portable identity of a verdict batch and its active marker."""

    format: Literal["eaas-humaneval-verdicts"] = "eaas-humaneval-verdicts"
    version: Literal[1] = 1
    active: bool | None = None


class VerdictRecord(Verdict):
    """One line in the portable file of verdicts."""

    task_id: str
    code: str | None
    code_sha256: str | None
    answer_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


def export_run(store: RunStore, run_id: str, destination: Path) -> None:
    """Publish a checked exchange folder from a consistent view of this run."""
    run, raw_metadata, raw_answers = store.read_run_data(run_id)
    directory = store.path / run.key
    dataset_path = store.dataset_for(run)
    tasks = load_tasks(dataset_path) if dataset_path.is_file() else {}
    records = _export_answers(run, raw_answers, tasks)
    dataset = _dataset_reference(dataset_path, raw_metadata)
    manifest = _run_manifest(run, directory, raw_metadata, dataset, len(tasks))
    ledger = VerdictStore(directory).read()
    secrets = _private_values(store)

    with _publish_folder(destination) as staged:
        _write_json(staged / "run.json", manifest, secrets)
        _write_jsonl(staged / "answers.jsonl", iter(records), secrets)
        _export_verdicts(
            staged, run, manifest.generation_identity.hash, ledger, secrets
        )


def import_run(source: Path, store: RunStore) -> tuple[str, bool]:
    """Validate a portable folder before publishing it in the local store."""
    secrets = _private_values(store)
    raw_manifest = _read_document(source / "run.json", EXCHANGE_FORMAT, secrets)
    manifest = _validate(RunManifest, raw_manifest, "run.json")
    _safe_run_id(manifest.run_id)
    manifest.generation_identity.verify()
    if manifest.updated < manifest.created:
        raise ValueError("The exchange run's update time precedes its creation.")
    records = _read_answers(source / "answers.jsonl", secrets)
    statuses = [
        _validate(StoredAnswer, record.final, "the final answer").status
        for record in records.values()
    ]
    actual = _task_counts(manifest.tasks.total, statuses)
    if manifest.tasks.answered != actual.answered or Counter(
        manifest.tasks.status
    ) != Counter(actual.status):
        raise ValueError("The manifest task counts do not match the answer file.")
    ledger = _read_verdicts(source / "verdicts", manifest, records, secrets)
    answers = {
        task_id: record.model_dump(mode="json") for task_id, record in records.items()
    }
    metadata = manifest.model_dump(mode="json")
    destination = store.path / manifest.run_id
    if destination.exists():
        if (
            load_json_object(destination / "run.json") == metadata
            and load_answers(destination / "answers.json") == answers
            and VerdictStore(destination).read() == ledger
        ):
            return manifest.run_id, False
        raise FileExistsError(f"A different saved run already exists at {destination}.")
    with _publish_folder(destination) as staged:
        save_json_object(metadata, staged / "run.json")
        save_json_object(answers, staged / "answers.json")
        save_json_object(ledger.model_dump(mode="json"), staged / "verdicts.json")
    return manifest.run_id, True


def _export_answers(
    run: StoredRun, raw: dict[str, Any], tasks: dict[str, dict[str, Any]]
) -> list[AnswerRecord]:
    """Convert saved records to JSON Lines and reconstruct legacy echo inputs."""
    records: list[AnswerRecord] = []
    ordered = [*tasks, *sorted(run.answers.keys() - tasks.keys(), key=task_order)]
    for task_id in ordered:
        if task_id not in run.answers:
            continue
        item = raw[task_id]
        if "final" in item:
            records.append(AnswerRecord.model_validate(item))
            continue
        answer = run.answers[task_id]
        prompt = tasks.get(task_id, {}).get("prompt")
        records.append(
            AnswerRecord(
                task_id=task_id,
                prompt_sha256=sha256(prompt.encode("utf-8")).hexdigest()
                if isinstance(prompt, str)
                else None,
                request={"model": run.model_id, "messages": humaneval_messages(prompt)}
                if isinstance(prompt, str)
                else None,
                attempts=[],
                final=answer.model_dump(
                    exclude={"attempts", "request", "prompt_sha256"}
                ),
            )
        )
    return records


def _dataset_reference(path: Path, metadata: dict[str, Any]) -> DatasetReference:
    """Keep the saved dataset identity and resolve its release against sources.toml."""
    recorded = metadata.get("dataset", {})
    if {"name", "release", "file", "sha256"} <= recorded.keys():
        return DatasetReference.model_validate(recorded)
    digest = recorded.get("sha256") or sha256(path.read_bytes()).hexdigest()
    filename = recorded.get("file", path.name)
    if path.suffix == ".jsonl":
        return DatasetReference(
            name="Custom tasks", release="local", file=filename, sha256=digest
        )
    release = "unrecorded"
    sources = path.parent.parent / "sources.toml"
    if sources.is_file():
        with sources.open("rb") as file:
            dataset = tomllib.load(file).get("humanevalplus", {})
        if any(item.get("sha256") == digest for item in dataset.get("files", [])):
            release = dataset["release"]
    return DatasetReference(
        name="HumanEval+", release=release, file=filename, sha256=digest
    )


def _run_manifest(
    run: StoredRun,
    directory: Path,
    metadata: dict[str, Any],
    dataset: DatasetReference,
    task_count: int,
) -> RunManifest:
    """Build the portable run description, retaining saved identities and times."""
    identity_data = metadata.get("generation_identity")
    if identity_data is not None:
        identity = ExchangeIdentity.model_validate(identity_data)
        identity.verify()
    else:
        route = "echo" if run.key == ECHO_RUN else "EvalPlus import"
        identity = ExchangeIdentity.from_fields(
            {
                "route": route,
                "model": run.model_id,
                "sampling": run.sampling,
                "dataset_sha256": dataset.sha256,
                "archive": metadata.get("provenance", {}).get("archive"),
            }
        )
    saved_at = datetime.fromtimestamp((directory / "answers.json").stat().st_mtime, UTC)
    created = metadata.get("created") or saved_at
    updated = metadata.get("updated") or saved_at
    total = max(task_count, metadata.get("tasks", {}).get("total", 0), len(run.answers))
    reported = Counter(
        (answer.reported_provider, answer.reported_model)
        for answer in run.answers.values()
        if answer.has_answer and (answer.reported_provider or answer.reported_model)
    )
    try:
        tool_version = version("token-viewer")
    except PackageNotFoundError:
        tool_version = "unrecorded"
    declared = run.declared
    if run.source == "imported" and metadata.get("format") != EXCHANGE_FORMAT:
        declared = declared or metadata.get("provenance", {})
    return RunManifest(
        run_id=run.key,
        source=metadata["source"]
        if metadata.get("format") == EXCHANGE_FORMAT
        else run.source,
        created=created,
        updated=updated,
        generation_identity=identity,
        dataset=dataset,
        tasks=_task_counts(total, [answer.status for answer in run.answers.values()]),
        provenance={
            "declared": declared,
            "measured": {
                "reported": [
                    {"provider": provider, "model": model, "answers": count}
                    for (provider, model), count in reported.items()
                ],
                "mixed": len(reported) > 1,
            },
        },
        tool={"name": "token-viewer", "version": tool_version},
        experiment=run.experiment,
    )


def _task_counts(total: int, statuses: list[AnswerStatus]) -> TaskCounts:
    """Count observed and missing tasks for the exchange manifest."""
    if total < len(statuses):
        raise ValueError("The answer file has more tasks than the run declares.")
    counts = Counter(statuses)
    counts["missing"] += total - len(statuses)
    answered = counts["ok"] + counts["length"] + counts["empty"]
    return TaskCounts(total=total, answered=answered, status=dict(counts))


def _export_verdicts(
    folder: Path,
    run: StoredRun,
    generation_hash: str,
    ledger: VerdictFile,
    secrets: set[str],
) -> None:
    """Write all grade versions and omit verdicts for answers that have changed."""
    fingerprints = {key: answer_sha256(answer) for key, answer in run.answers.items()}
    for key, batch in ledger.versions.items():
        identity = batch.identity
        if identity.hash != key or identity.run_key != run.key:
            raise ValueError("The saved verdict identity does not belong to this run.")
        portable = ExchangeIdentity.from_fields(
            {
                "generation_identity": generation_hash,
                "oracle": identity.oracle,
                **identity.settings.model_dump(mode="json"),
            }
        )
        manifest = VerdictManifest(
            **portable.model_dump(), active=ledger.active.get(identity.oracle) == key
        )
        target = folder / "verdicts" / portable.short
        target.mkdir(parents=True)
        _write_json(target / "verdict.json", manifest, secrets)
        _write_jsonl(
            target / "verdicts.jsonl",
            (
                VerdictRecord(task_id=task_id, **verdict.model_dump())
                for task_id, verdict in sorted(
                    batch.results.items(), key=lambda item: task_order(item[0])
                )
                if fingerprints.get(task_id) == verdict.answer_sha256
            ),
            secrets,
        )


def _read_answers(path: Path, secrets: set[str]) -> dict[str, AnswerRecord]:
    """Validate each answer record and reject duplicate task IDs."""
    answers: dict[str, AnswerRecord] = {}
    for record in _read_jsonl(path, AnswerRecord, secrets):
        if not record.task_id or record.task_id in answers:
            raise ValueError("answers.jsonl contains a missing or duplicate task ID.")
        answers[record.task_id] = record
    return answers


def _read_verdicts(
    root: Path,
    run: RunManifest,
    answers: dict[str, AnswerRecord],
    secrets: set[str],
) -> VerdictFile:
    """Validate portable verdicts and restore the local version and active indexes."""
    ledger = VerdictFile()
    if not root.exists():
        return ledger
    explicitly_active: dict[Oracle, str] = {}
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        raw = _read_document(
            folder / "verdict.json", "eaas-humaneval-verdicts", secrets
        )
        manifest = _validate(VerdictManifest, raw, "verdict.json")
        manifest.verify()
        if (
            folder.name != manifest.short
            or manifest.fields.get("generation_identity")
            != run.generation_identity.hash
        ):
            raise ValueError(
                "A verdict folder or generation identity does not match its manifest."
            )
        settings = _validate(GradingSettings, manifest.fields, "grading settings")
        if not isfinite(settings.timeout_seconds) or settings.timeout_seconds <= 0:
            raise ValueError(
                "The saved grading time limit must be positive and finite."
            )
        identity = _validate(
            VerdictIdentity,
            {
                "run_key": run.run_id,
                "oracle": manifest.fields.get("oracle"),
                "settings": settings,
            },
            "the verdict identity",
        )
        if identity.hash in ledger.versions:
            raise ValueError(
                "The exchange folder contains a duplicate verdict identity."
            )
        ledger.versions[identity.hash] = VerdictBatch(
            identity=identity,
            results=_read_verdict_records(folder / "verdicts.jsonl", answers, secrets),
        )
        if manifest.active is True:
            if identity.oracle in explicitly_active:
                raise ValueError(
                    "The exchange folder marks multiple versions of one oracle active."
                )
            explicitly_active[identity.oracle] = identity.hash
        elif manifest.active is None:
            ledger.active.setdefault(identity.oracle, identity.hash)
    ledger.active.update(explicitly_active)
    return ledger


def _read_verdict_records(
    path: Path, answers: dict[str, AnswerRecord], secrets: set[str]
) -> dict[str, SavedVerdict]:
    """Rebuild verdict fingerprints from the corresponding imported answers."""
    results: dict[str, SavedVerdict] = {}
    for record in _read_jsonl(path, VerdictRecord, secrets):
        if record.task_id not in answers or record.task_id in results:
            raise ValueError("A verdict names a missing or duplicate answer.")
        answer = _validate(
            StoredAnswer, answers[record.task_id].final, "the graded answer"
        )
        verdict = _validate(Verdict, record.model_dump(), "the verdict")
        restored = SavedVerdict.from_answer(answer, record.code, verdict)
        if restored.code_sha256 != record.code_sha256:
            raise ValueError("A verdict's code does not match its SHA-256.")
        if (
            record.answer_sha256 is not None
            and restored.answer_sha256 != record.answer_sha256
        ):
            raise ValueError("A verdict does not match its answer's SHA-256.")
        results[record.task_id] = restored
    return results


def _safe_run_id(run_id: str) -> None:
    """Allow one portable folder name as the imported run ID."""
    if (
        not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", run_id)
        or run_id.endswith(".")
        or re.match(r"(?i)^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)", run_id)
    ):
        raise ValueError("The exchange run ID is not a valid folder name.")


def _validate(model: type[_Model], data: object, label: str) -> _Model:
    """Report invalid exchange records without printing their contents."""
    try:
        return model.model_validate(data)
    except ValidationError as error:
        raise ValueError(f"Invalid record in {label}.") from error


def _read_document(path: Path, format_name: str, secrets: set[str]) -> dict[str, Any]:
    """Read an explicit version 1 manifest before interpreting its fields."""
    data = load_json_object(path)
    _check_shareable(data, secrets, path.name)
    if (
        data.get("format") != format_name
        or type(data.get("version")) is not int
        or data["version"] != 1
    ):
        raise ValueError(f"{path.name} must declare {format_name} version 1.")
    return data


def _read_jsonl(path: Path, model: type[_Model], secrets: set[str]) -> Iterator[_Model]:
    """Read and validate line-delimited JSON with line numbers in errors."""
    with path.open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if line.strip():
                try:
                    value = json.loads(line)
                except ValueError as error:
                    raise ValueError(
                        f"Invalid JSON in {path.name}, line {line_number}."
                    ) from error
                label = f"{path.name}, line {line_number}"
                _check_shareable(value, secrets, label)
                yield _validate(model, value, label)


def _write_json(path: Path, model: BaseModel, secrets: set[str]) -> None:
    """Write a manifest after scanning its values for private material."""
    data = model.model_dump(mode="json")
    _check_shareable(data, secrets, path.name)
    save_json_object(data, path)


def _write_jsonl(path: Path, rows: Iterator[BaseModel], secrets: set[str]) -> None:
    """Write one scanned record per line."""
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            data = row.model_dump(mode="json")
            _check_shareable(data, secrets, path.name)
            file.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")


def _private_values(store: RunStore) -> set[str]:
    """Collect configured credentials and local paths without logging them."""
    project = store.dataset.resolve().parent.parent
    values = dotenv_values(project / ".env")
    private = {
        key.strip()
        for name in _KEY_NAMES
        if (key := os.environ.get(name) or values.get(name)) and key.strip()
    }
    for path in (project, Path.home()):
        if path != path.parent:
            private.update((str(path), path.as_posix()))
    return private


def _check_shareable(data: object, secrets: set[str], label: str) -> None:
    """Reject credentials and machine-local paths without printing their values."""
    if isinstance(data, str):
        if _PRIVATE_TEXT.search(data) or any(secret in data for secret in secrets):
            raise ValueError(f"{label} contains a possible credential or local path.")
    elif isinstance(data, dict):
        for name, value in data.items():
            if isinstance(name, str) and name.casefold() == "authorization":
                raise ValueError(f"{label} contains an authorization header.")
            _check_shareable(name, secrets, label)
            _check_shareable(value, secrets, label)
    elif isinstance(data, list):
        for item in data:
            _check_shareable(item, secrets, label)


@contextmanager
def _publish_folder(destination: Path) -> Iterator[Path]:
    """Stage a complete sibling folder with inherited permissions before renaming it."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output directory already exists: {destination}.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = destination.parent / f".exchange-{uuid4().hex}"
    staged.mkdir()
    try:
        yield staged
        staged.rename(destination)
    finally:
        if staged.exists():
            shutil.rmtree(staged)
