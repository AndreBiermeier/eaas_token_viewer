"""Store grading results and preserve earlier grading configurations."""

import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from token_viewer.humaneval.store import (
    StoredAnswer,
    StoredRun,
    load_json_object,
    save_json_object,
)
from token_viewer.humaneval.vocabulary import Cause, Oracle, VerdictStatus

_RETRYABLE_CAUSES: frozenset[Cause] = frozenset(
    {"environment_error", "no_result", "test_load_error"}
)


def hash_json(value: object) -> str:
    """Hash the canonical JSON representation of a grading input."""
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def answer_sha256(answer: StoredAnswer) -> str:
    """Identify the saved answer content and status that were graded."""
    return hash_json({"content": answer.content, "status": answer.status})


class Verdict(BaseModel):
    """The result of one answer evaluated against one suite."""

    status: VerdictStatus
    cause: Cause | None = None
    detail: str = ""
    seconds: float | None = None


class RunnerEnvironment(BaseModel):
    """The runner implementation and the versions in its interpreter."""

    runner_sha256: str
    python: str
    numpy: str | None


class GradingSettings(BaseModel):
    """The grading inputs that two runs must share for comparable scores."""

    tests_sha256: str
    extractor_version: str
    runner: RunnerEnvironment
    timeout_seconds: float


class VerdictIdentity(BaseModel):
    """A run and one version of its grading suite."""

    run_key: str
    oracle: Oracle
    settings: GradingSettings

    @property
    def hash(self) -> str:
        """Return the stable key for this version of the verdicts."""
        return hash_json(self.model_dump())


class SavedVerdict(Verdict):
    """A verdict together with the answer fingerprint and evaluated code."""

    answer_sha256: str
    code: str | None
    code_sha256: str | None

    @property
    def reusable(self) -> bool:
        """Return whether the verdict can be reused without retrying setup."""
        return self.cause not in _RETRYABLE_CAUSES

    @property
    def graded(self) -> bool:
        """Return whether this outcome belongs in a pass@1 denominator."""
        return self.status in ("passed", "failed") and self.reusable

    @classmethod
    def from_answer(
        cls, answer: StoredAnswer, code: str | None, verdict: Verdict
    ) -> "SavedVerdict":
        """Capture the inputs needed to identify and display the verdict."""
        return cls(
            answer_sha256=answer_sha256(answer),
            code=code,
            code_sha256=None
            if code is None
            else sha256(code.encode("utf-8")).hexdigest(),
            **verdict.model_dump(),
        )


class VerdictBatch(BaseModel):
    """Verdicts for one grading identity, keyed by benchmark task ID."""

    identity: VerdictIdentity
    results: dict[str, SavedVerdict] = Field(default_factory=dict)


class VerdictFile(BaseModel):
    """All saved grading versions and the active version of each suite."""

    version: Literal[1] = 1
    active: dict[Oracle, str] = Field(default_factory=dict)
    versions: dict[str, VerdictBatch] = Field(default_factory=dict)

    def cached(
        self, identity: VerdictIdentity, task_id: str, answer: StoredAnswer
    ) -> SavedVerdict | None:
        """Find a reusable verdict for the same answer and suite version."""
        batch = self.versions.get(identity.hash)
        verdict = batch.results.get(task_id) if batch is not None else None
        if (
            verdict
            and verdict.reusable
            and verdict.answer_sha256 == answer_sha256(answer)
        ):
            return verdict
        return None

    def for_run(self, run: StoredRun) -> dict[Oracle, VerdictBatch]:
        """Return active batches with verdicts belonging to the current answers."""
        active: dict[Oracle, VerdictBatch] = {}
        fingerprints = {
            task_id: answer_sha256(answer) for task_id, answer in run.answers.items()
        }
        for oracle, key in self.active.items():
            batch = self.versions.get(key)
            if (
                batch is None
                or batch.identity.run_key != run.key
                or batch.identity.oracle != oracle
                or batch.identity.hash != key
            ):
                continue
            results = {
                task_id: verdict
                for task_id, verdict in batch.results.items()
                if fingerprints.get(task_id) == verdict.answer_sha256
            }
            active[oracle] = VerdictBatch(identity=batch.identity, results=results)
        return active


class VerdictStore:
    """Read and atomically update a run's verdicts.json."""

    def __init__(self, run_directory: Path) -> None:
        """Use the verdict file beside the run's saved answers."""
        self._file = run_directory / "verdicts.json"

    def read(self) -> VerdictFile:
        """Load persisted verdicts, including earlier grading versions."""
        return VerdictFile.model_validate(load_json_object(self._file))

    def update(
        self, identity: VerdictIdentity, results: dict[str, SavedVerdict]
    ) -> None:
        """Merge new verdicts and publish their identity for the comparison page."""
        with _write_lock(self._file.with_suffix(".lock")):
            ledger = self.read()
            key = identity.hash
            if not results and ledger.active.get(identity.oracle) == key:
                return
            batch = ledger.versions.setdefault(key, VerdictBatch(identity=identity))
            batch.results.update(results)
            ledger.active[identity.oracle] = key
            save_json_object(ledger.model_dump(mode="json"), self._file)


@contextmanager
def _write_lock(path: Path) -> Iterator[None]:
    """Serialize short read-modify-write updates across grading processes."""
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
