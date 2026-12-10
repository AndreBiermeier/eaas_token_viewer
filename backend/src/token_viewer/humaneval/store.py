"""Read and write saved comparison runs with one answer file per run."""

import gzip
import json
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Final

from pydantic import BaseModel

from token_viewer.humaneval.echo import ECHO_MODEL
from token_viewer.humaneval.vocabulary import (
    SAMPLING_FIELDS,
    AnswerStatus,
    RunSource,
    Thinking,
)

RUNS_DIRECTORY = Path("runs")
PATH_TO_TASKS = Path("downloads/HumanEvalPlus.jsonl.gz")
PATH_TO_CUSTOM_TASKS = Path("tasks/custom.jsonl")
ECHO_RUN = "echo"
SHARED_RUN = "gpt-4_temp_0.0"
EXCHANGE_FORMAT: Final = "eaas-humaneval-run"
_HUMANEVAL_TASK_COUNT = 164


def load_json_object(path: str | Path) -> dict[str, Any]:
    """Read a JSON object, or return an empty dict if the file is absent."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}

    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def load_answers(path: str | Path) -> dict[str, Any]:
    """Load the saved answers keyed by task ID."""
    return load_json_object(path)


def save_json_object(data: dict[str, Any], path: str | Path) -> None:
    """Write a complete JSON object and replace the old file atomically."""
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Create the file beside its destination so it inherits the run folder's ACL.
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(text)
        temporary_path.replace(destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def save_answers(answers: dict[str, Any], path: str | Path) -> None:
    """Write a complete answers dictionary to a JSON file."""
    save_json_object(answers, path)


@contextmanager
def write_lock(path: Path) -> Iterator[None]:
    """Give one process exclusive access to update a store record."""
    with path.open("a+b") as lock:
        lock.seek(0)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        # Closing the OS handle also releases the lock after an interruption.
        yield


def load_tasks(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load tasks from plain or gzip-compressed JSON Lines."""
    path = Path(path)
    tasks = {}
    with (
        gzip.open(path, "rt", encoding="utf-8")
        if path.suffix == ".gz"
        else path.open(encoding="utf-8")
    ) as file:
        for line in file:
            task = json.loads(line)
            task_id = task["task_id"]
            if not isinstance(task_id, str):
                raise ValueError("Expected a string task ID")
            tasks[task_id] = task
    return tasks


class _TokenUsage(BaseModel):
    """Recorded token counts in either saved answer format."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class StoredAnswer(BaseModel):
    """The fields common to the stored echo and EvalPlus answer formats."""

    status: AnswerStatus
    content: str | None
    finish_reason: str | None = None
    reasoning: str | None = None
    reasoning_field: str | None = None
    usage: _TokenUsage | None = None
    reported_model: str | None = None
    reported_provider: str | None = None
    attempts: int = 0
    request: dict[str, Any] | None = None
    prompt_sha256: str | None = None

    @property
    def has_answer(self) -> bool:
        """Return whether the request produced a final answer."""
        return self.status in ("ok", "length", "empty")


@dataclass(frozen=True)
class StoredRun:
    """One local answer set and the metadata supplied with it."""

    key: str
    source: RunSource
    model_id: str
    answers: dict[str, StoredAnswer]
    route: str | None = None
    experiment: str | None = None
    thinking: Thinking = "unavailable"
    generation_identity: str | None = None
    declared: dict[str, Any] = field(default_factory=dict)
    sampling: dict[str, Any] = field(default_factory=dict)
    routing: dict[str, Any] | None = None
    dataset_file: str | None = None
    dataset_sha256: str | None = None

    @property
    def experiment_key(self) -> str:
        """Group recorded identities and keep legacy runs selectable by their key."""
        return self.generation_identity[:12] if self.generation_identity else self.key

    @property
    def answered(self) -> int:
        """Count the tasks with final answers."""
        return sum(answer.has_answer for answer in self.answers.values())


@dataclass(frozen=True)
class StoreSnapshot:
    """The runs and task prompts read for one controller command."""

    runs: dict[str, StoredRun]
    prompts: dict[str, str]
    task_ids: list[str]
    total: int
    notices: list[str]
    custom_file: str | None = None
    custom_task_ids: list[str] = field(default_factory=list)

    def tasks_for(self, run: StoredRun) -> list[str]:
        """Return the task IDs of the selected run's dataset."""
        if self.custom_file is not None and run.dataset_file == self.custom_file:
            return self.custom_task_ids
        return self.task_ids

    def total_for(self, run: StoredRun) -> int:
        """Read the selected run's dataset size."""
        if self.custom_file is not None and run.dataset_file == self.custom_file:
            return len(self.custom_task_ids)
        return self.total

    @property
    def experiments(self) -> dict[str, list[StoredRun]]:
        """Collect the available runs under their experiment keys."""
        groups: dict[str, list[StoredRun]] = {}
        for run in self.runs.values():
            groups.setdefault(run.experiment_key, []).append(run)
        return groups


class RunStore:
    """Discover saved runs and read their recorded results."""

    def __init__(
        self, path: Path, dataset: Path, custom_dataset: Path | None = None
    ) -> None:
        """Keep the input paths for subsequent reads."""
        self.path = path
        self.dataset = dataset
        self.custom_dataset = custom_dataset

    def dataset_for(self, run: StoredRun) -> Path:
        """Find the bundled dataset named by the run, defaulting to HumanEval+."""
        if (
            self.custom_dataset is not None
            and run.dataset_file == self.custom_dataset.name
        ):
            return self.custom_dataset
        return self.dataset

    def read_run(self, key: str) -> StoredRun:
        """Load one run by its saved folder name."""
        run, _, _ = self.read_run_data(key)
        return run

    def read_run_data(
        self, key: str
    ) -> tuple[StoredRun, dict[str, Any], dict[str, Any]]:
        """Return one normalized run and the exact records it was built from."""
        for answer_path in self.path.glob("*/answers.json"):
            if answer_path.parent.name == key:
                metadata = load_json_object(answer_path.with_name("run.json"))
                records = load_answers(answer_path)
                return _stored_run(key, metadata, records), metadata, records
        raise FileNotFoundError(f"no saved run {key!r} in {self.path}")

    def read(self) -> StoreSnapshot:
        """Read current files, retaining usable runs if another is unreadable."""
        runs: dict[str, StoredRun] = {}
        notices: list[str] = []
        for answer_path in sorted(self.path.glob("*/answers.json")):
            try:
                run = _load_run(answer_path)
            except (OSError, ValueError, TypeError, KeyError, IndexError):
                notices.append(
                    f"Could not read the saved run {answer_path.parent.name!r}."
                )
            else:
                runs[run.key] = run

        default_runs = [
            run for run in runs.values() if self.dataset_for(run) == self.dataset
        ]
        custom_runs = [
            run for run in runs.values() if self.dataset_for(run) == self.custom_dataset
        ]
        try:
            tasks = load_tasks(self.dataset)
        except (OSError, EOFError, ValueError, TypeError, KeyError):
            tasks = {}
            if default_runs:
                notices.append(
                    "Benchmark prompts are unavailable. Check the dataset download."
                )
        custom_tasks = {}
        if self.custom_dataset is not None and custom_runs:
            try:
                custom_tasks = load_tasks(self.custom_dataset)
            except (OSError, EOFError, ValueError, TypeError, KeyError):
                notices.append(
                    "Custom prompts are unavailable. Check tasks/custom.jsonl."
                )
        prompts = {
            task_id: prompt
            for task_id, task in (tasks | custom_tasks).items()
            if isinstance(prompt := task.get("prompt"), str)
        }
        task_ids = _dataset_task_ids(tasks, default_runs)
        total = len(task_ids)
        if default_runs and not tasks:
            total = max(total, _HUMANEVAL_TASK_COUNT)
        return StoreSnapshot(
            runs,
            prompts,
            task_ids,
            total,
            notices,
            self.custom_dataset.name if self.custom_dataset else None,
            _dataset_task_ids(custom_tasks, custom_runs),
        )


def _dataset_task_ids(tasks: dict[str, Any], runs: list[StoredRun]) -> list[str]:
    """Keep benchmark order and retain saved tasks if the dataset is unavailable."""
    stored = {task_id for run in runs for task_id in run.answers}
    return [*tasks, *sorted(stored - tasks.keys(), key=task_order)]


def task_order(task_id: str) -> tuple[str, int, str]:
    """Return a sort key that orders task numbers numerically."""
    prefix, _, index = task_id.rpartition("/")
    return prefix, int(index) if index.isdecimal() else 0, index


def _load_run(answer_path: Path) -> StoredRun:
    """Read a run's saved answers and metadata into a common format."""
    return _stored_run(
        answer_path.parent.name,
        load_json_object(answer_path.with_name("run.json")),
        load_answers(answer_path),
    )


def _stored_run(
    key: str, metadata: dict[str, Any], records: dict[str, Any]
) -> StoredRun:
    """Normalize native and exchanged formats without discarding provenance."""
    if metadata.get("format") == EXCHANGE_FORMAT:
        return _recorded_run(key, metadata, records, "imported")
    if key == ECHO_RUN:
        metadata = {"source": "generated"}
    source = metadata.get("source", "imported")

    match source:
        case "generated" if key == ECHO_RUN:
            return StoredRun(
                key=key,
                source="generated",
                model_id=ECHO_MODEL,
                answers={
                    task_id: _echo_answer(record) for task_id, record in records.items()
                },
            )
        case "generated" if metadata.get("route") in ("openrouter", "echo"):
            return _recorded_run(key, metadata, records, "generated")
        case "imported":
            provenance = metadata.get("provenance", {})
            if not isinstance(provenance, dict):
                raise ValueError("Expected an object for run provenance")
            settings = provenance.get("generation_settings", "")
            model = re.search(r"\bmodel=['\"]([^'\"]+)['\"]", settings)
            temperature = re.search(
                r"\btemperature=(-?\d+(?:\.\d+)?)(?=[,)])", settings
            )
            return StoredRun(
                key=key,
                source="imported",
                model_id=model[1] if model else "unrecorded",
                sampling={"temperature": float(temperature[1])} if temperature else {},
                answers=_load_answer_records(records),
            )
        case _:
            raise ValueError(f"Unsupported run source {source!r} in {key!r}")


def _recorded_run(
    key: str, metadata: dict[str, Any], records: dict[str, Any], source: RunSource
) -> StoredRun:
    """Derive provenance from local metadata or the portable run description."""
    identity = _object(metadata.get("generation_identity"))
    fields = _object(identity.get("fields"))
    saved_route = metadata.get("route") or fields.get("route")
    route = saved_route if isinstance(saved_route, str) else ""
    answers = _load_answer_records(records, allow_echo=route == "echo")
    first_request = next(
        (answer.request for answer in answers.values() if answer.request), {}
    )
    request = _object(fields.get("request_settings")) or first_request
    route_label = {"openrouter": "OpenRouter", "nvidia_build": "NVIDIA Build"}.get(
        route, route or None
    )
    reasoning = _object(request.get("reasoning"))
    template = _object(request.get("chat_template_kwargs"))
    enabled = reasoning.get("enabled", template.get("enable_thinking"))
    saved_thinking = metadata.get("thinking", fields.get("thinking"))
    if saved_thinking not in ("on", "off", "unavailable"):
        saved_thinking = (
            "on" if enabled is True else "off" if enabled is False else "unavailable"
        )
    thinking: Thinking = (
        "on"
        if saved_thinking == "on"
        else "off"
        if saved_thinking == "off"
        else "unavailable"
    )
    sampling = _object(metadata.get("sampling") or fields.get("sampling") or request)
    provenance = _object(metadata.get("provenance"))
    dataset = _object(metadata.get("dataset"))
    return StoredRun(
        key=key,
        source=source,
        model_id=metadata.get("model")
        or request.get("model")
        or fields.get("model")
        or "unrecorded",
        route=route_label,
        experiment=metadata.get("experiment") or fields.get("experiment"),
        thinking=thinking,
        generation_identity=identity.get("hash"),
        declared=_object(metadata.get("declared") or provenance.get("declared")),
        sampling={name: sampling[name] for name in SAMPLING_FIELDS if name in sampling},
        routing=_object(request.get("provider")) or None,
        dataset_file=dataset.get("file"),
        dataset_sha256=dataset.get("sha256"),
        answers=answers,
    )


def _object(value: object) -> dict[str, Any]:
    """Use only object-shaped fields from saved metadata."""
    return value if isinstance(value, dict) else {}


def _load_answer_records(
    records: dict[str, Any], *, allow_echo: bool = False
) -> dict[str, StoredAnswer]:
    """Read the recorded final answer and attempt count for each task."""
    return {
        task_id: _echo_answer(record)
        if allow_echo and "final" not in record
        else StoredAnswer.model_validate(
            {
                **record["final"],
                "attempts": len(record["attempts"]),
                "request": record.get("request"),
                "prompt_sha256": record.get("prompt_sha256"),
            }
        )
        for task_id, record in records.items()
    }


def _echo_answer(record: dict[str, Any]) -> StoredAnswer:
    """Convert a saved echo chat completion into a stored answer."""
    choice = record["choices"][0]
    content = choice["message"]["content"]
    finish_reason = choice["finish_reason"]
    status: AnswerStatus = "ok" if content else "empty"
    if finish_reason == "length":
        status = "length"
    return StoredAnswer(
        status=status,
        content=content,
        finish_reason=finish_reason,
        usage=record.get("usage"),
        reported_model=record.get("model"),
    )
