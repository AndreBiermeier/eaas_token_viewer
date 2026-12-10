"""Download and read the pinned HumanEval+ dataset."""

from __future__ import annotations

import gzip
import hashlib
import json
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.request import urlopen


@dataclass(frozen=True)
class HumanEvalTask:
    """The fields needed by generation and grading."""

    task_id: str
    prompt: str
    entry_point: str
    canonical_solution: str
    fields: dict[str, Any]


class DatasetError(RuntimeError):
    """The pinned dataset could not be downloaded or validated."""


def source_for(origin_format: bool = True) -> dict[str, Any]:
    """Read the pinned HumanEval+ file entry from sources.toml."""
    sources_path = Path(__file__).parents[3] / "sources.toml"
    with sources_path.open("rb") as stream:
        sources = tomllib.load(stream)

    wanted = "HumanEvalPlus-OriginFmt.jsonl.gz" if origin_format else "HumanEvalPlus.jsonl.gz"
    for entry in sources["humanevalplus"]["files"]:
        if entry["file"] == wanted:
            return entry
    raise DatasetError(f"missing pinned source entry: {wanted}")


def sha256(path: Path) -> str:
    """Calculate a file's SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_dataset(download_directory: Path | None = None) -> tuple[Path, dict[str, Any]]:
    """Download the pinned origin-format file and verify it exactly."""
    source = source_for(origin_format=True)
    destination_directory = download_directory or Path(__file__).parents[3] / "downloads"
    destination_directory.mkdir(parents=True, exist_ok=True)
    destination = destination_directory / source["file"]

    if destination.exists():
        if destination.stat().st_size != source["bytes"]:
            raise DatasetError(
                f"dataset size mismatch: got {destination.stat().st_size}, "
                f"expected {source['bytes']}"
            )
        if sha256(destination) != source["sha256"]:
            raise DatasetError("dataset SHA-256 mismatch")
        return destination, source

    temporary = destination.with_name(destination.name + ".part")
    try:
        with urlopen(source["url"], timeout=60) as response:  # noqa: S310  # URL is pinned in sources.toml.
            with temporary.open("wb") as stream:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    if not block:
                        break
                    stream.write(block)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    if destination.stat().st_size != source["bytes"]:
        raise DatasetError(
            f"dataset size mismatch: got {destination.stat().st_size}, "
            f"expected {source['bytes']}"
        )
    if sha256(destination) != source["sha256"]:
        raise DatasetError("dataset SHA-256 mismatch")
    return destination, source


def read_tasks(path: Path) -> Iterator[HumanEvalTask]:
    """Read and validate HumanEval+ tasks from a gzip JSONL file."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                fields = json.loads(line)
            except json.JSONDecodeError as error:
                raise DatasetError(f"invalid JSON on line {line_number}: {error}") from error

            if not isinstance(fields, dict):
                raise DatasetError(f"task on line {line_number} is not an object")

            required = ("task_id", "prompt", "entry_point", "canonical_solution")
            missing = [name for name in required if name not in fields]
            if missing:
                raise DatasetError(
                    f"task on line {line_number} is missing: {', '.join(missing)}"
                )

            yield HumanEvalTask(
                task_id=fields["task_id"],
                prompt=fields["prompt"],
                entry_point=fields["entry_point"],
                canonical_solution=fields["canonical_solution"],
                fields=fields,
            )
