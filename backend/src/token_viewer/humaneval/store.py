"""Read and write saved comparison runs with one answer file per run."""

import gzip
import json
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from pydantic import BaseModel

from token_viewer.humaneval.echo import ECHO_MODEL
from token_viewer.humaneval.vocabulary import AnswerStatus, RunSource, Thinking

RUNS_DIRECTORY = Path("runs")
PATH_TO_TASKS = Path("downloads/HumanEvalPlus.jsonl.gz")
ECHO_RUN = "echo"
SHARED_RUN = "gpt-4_temp_0.0"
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
    """Load tasks from the gzip-compressed JSON Lines dataset."""
    tasks = {}
    with gzip.open(path, "rt", encoding="utf-8") as file:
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
    temperature: str | None = None
    route: str | None = None
    thinking: Thinking = "unavailable"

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


class RunStore:
    """Discover saved runs and read their recorded results."""

    def __init__(self, path: Path, dataset: Path) -> None:
        """Keep the input paths for subsequent reads."""
        self.path = path
        self._dataset = dataset

    def read_run(self, key: str) -> StoredRun:
        """Load one run by its saved folder name."""
        for answer_path in self.path.glob("*/answers.json"):
            if answer_path.parent.name == key:
                return _load_run(answer_path)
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

        try:
            tasks = load_tasks(self._dataset)
        except (OSError, EOFError, ValueError, TypeError, KeyError):
            tasks = {}
            if runs:
                notices.append(
                    "Benchmark prompts are unavailable. Check the dataset download."
                )
        prompts = {
            task_id: prompt
            for task_id, task in tasks.items()
            if isinstance(prompt := task.get("prompt"), str)
        }
        stored_ids = {task_id for run in runs.values() for task_id in run.answers}
        task_ids = [*tasks, *sorted(stored_ids - tasks.keys(), key=_task_order)]
        total = len(task_ids)
        if runs and not tasks:
            total = max(total, _HUMANEVAL_TASK_COUNT)
        return StoreSnapshot(runs, prompts, task_ids, total, notices)


def _task_order(task_id: str) -> tuple[str, int, str]:
    """Return a sort key that orders task numbers numerically."""
    prefix, _, index = task_id.rpartition("/")
    return prefix, int(index) if index.isdecimal() else 0, index


def _load_run(answer_path: Path) -> StoredRun:
    """Read a run's saved answers and metadata into a common format."""
    key = answer_path.parent.name
    records = load_answers(answer_path)
    if key == ECHO_RUN:
        metadata: dict[str, Any] = {"source": "generated"}
    else:
        metadata = load_json_object(answer_path.with_name("run.json"))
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
        case "generated" if metadata.get("route") == "openrouter":
            model_id = metadata.get("model")
            sampling = metadata.get("sampling", {})
            if not isinstance(model_id, str) or not isinstance(sampling, dict):
                raise ValueError("Invalid OpenRouter model or sampling metadata.")
            temperature_value = sampling.get("temperature")
            return StoredRun(
                key=key,
                source="generated",
                model_id=model_id,
                temperature=None
                if temperature_value is None
                else str(temperature_value),
                route="OpenRouter",
                thinking="off",
                answers=_load_answer_records(records),
            )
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
                temperature=temperature[1] if temperature else None,
                answers=_load_answer_records(records),
            )
        case _:
            raise ValueError(f"Unsupported run source {source!r} in {key!r}")


def _load_answer_records(records: dict[str, Any]) -> dict[str, StoredAnswer]:
    """Read the recorded final answer and attempt count for each task."""
    return {
        task_id: StoredAnswer.model_validate(
            {**record["final"], "attempts": len(record["attempts"])}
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
