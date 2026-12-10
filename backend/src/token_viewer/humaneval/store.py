"""Persistent storage for HumanEval+ answer records.

A run is stored in one folder below the configured runs directory. The
answers file is an JSON Lines file, rebuilt atomically whenever an answer is
saved. This makes interruption-safe reuse possible: a crash can leave the
previous complete answers file intact.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now() -> str:
    """Return the current UTC timestamp in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    """Write a JSON object completely before replacing the destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    text = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    temporary.write_text(text + "\n", encoding="utf-8")
    temporary.replace(path)


class HumanEvalStore:
    """Read and update answer records for one named run."""

    def __init__(self, runs_directory: Path, run_id: str) -> None:
        """Open or create a run folder below a runs directory."""
        self.runs_directory = runs_directory
        self.run_id = run_id
        self.run_directory = runs_directory / run_id
        self.run_file = self.run_directory / "run.json"
        self.answers_file = self.run_directory / "answers.jsonl"

    def ensure_run(self, experiment: str, dataset_sha256: str) -> dict[str, Any]:
        """Create the run metadata once and return it.

        A call with the same run ID but different experiment or dataset is
        refused, because answers for two experiments must never be mixed.
        """
        now = _now()
        if self.run_file.exists():
            existing = json.loads(self.run_file.read_text(encoding="utf-8"))
            if existing["experiment"] != experiment:
                raise ValueError("the run ID is already used by another experiment")
            if existing["dataset_sha256"] != dataset_sha256:
                raise ValueError("the run ID is already used by another dataset")
            return existing

        metadata = {
            "format": "eaas-humaneval-run",
            "version": 1,
            "run_id": self.run_id,
            "experiment": experiment,
            "dataset_sha256": dataset_sha256,
            "created": now,
            "updated": now,
        }
        _atomic_json(self.run_file, metadata)
        self.answers_file.write_text("", encoding="utf-8")
        return metadata

    def load_answers(self) -> dict[str, dict[str, Any]]:
        """Return answer records keyed by task ID.

        A partial final line is ignored. Rewriting the file on the next save
        removes that partial line without losing earlier complete answers.
        """
        answers: dict[str, dict[str, Any]] = {}
        if not self.answers_file.exists():
            return answers

        with self.answers_file.open("r", encoding="utf-8") as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                task_id = record.get("task_id")
                if isinstance(task_id, str):
                    answers[task_id] = record
        return answers

    def has_answer(self, task_id: str) -> bool:
        """Return whether a final answer record already exists for a task."""
        return task_id in self.load_answers()

    def save_answer(self, record: dict[str, Any]) -> None:
        """Save or replace one answer record using an atomic file rewrite."""
        task_id = record.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("an answer record must have a non-empty task_id")

        answers = self.load_answers()
        answers[task_id] = record

        self.run_directory.mkdir(parents=True, exist_ok=True)
        temporary = self.answers_file.with_name(
            f".{self.answers_file.name}.{os.getpid()}.tmp"
        )
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            for key in sorted(answers):
                stream.write(
                    json.dumps(
                        answers[key],
                        sort_keys=True,
                        ensure_ascii=False,
                        allow_nan=False,
                        separators=(",", ":"),
                    )
                )
                stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.answers_file)

        if self.run_file.exists():
            metadata = json.loads(self.run_file.read_text(encoding="utf-8"))
            metadata["updated"] = _now()
            _atomic_json(self.run_file, metadata)
