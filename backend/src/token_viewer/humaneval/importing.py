"""Import the pinned GPT-4 answer archive from EvalPlus."""

from __future__ import annotations

import hashlib
import json
import tomllib
import zipfile
from pathlib import Path
from typing import Any


class SharedRunImportError(RuntimeError):
    """A shared run archive could not be downloaded or imported safely."""


def _sha256(path: Path) -> str:
    """Return a file's SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def shared_run_source(backend_directory: Path) -> dict[str, Any]:
    """Read the pinned GPT-4 shared run entry from sources.toml."""
    with (backend_directory / "sources.toml").open("rb") as stream:
        return tomllib.load(stream)["shared_run"]


def download_shared_run(backend_directory: Path) -> tuple[Path, dict[str, Any]]:
    """Download and verify the pinned GPT-4 answer archive."""
    from urllib.request import urlopen

    source = shared_run_source(backend_directory)
    directory = backend_directory / "downloads"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / source["file"]

    if path.exists():
        if path.stat().st_size != source["bytes"]:
            raise SharedRunImportError("shared-run archive size mismatch")
        if _sha256(path) != source["sha256"]:
            raise SharedRunImportError("shared-run archive SHA-256 mismatch")
        return path, source

    temporary = path.with_name(path.name + ".part")
    try:
        with urlopen(source["url"], timeout=60) as response:
            with temporary.open("wb") as stream:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    if block:
                        stream.write(block)
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    if path.stat().st_size != source["bytes"]:
        raise SharedRunImportError("shared-run archive size mismatch")
    if _sha256(path) != source["sha256"]:
        raise SharedRunImportError("shared-run archive SHA-256 mismatch")
    return path, source


def import_shared_gpt4(backend_directory: Path) -> tuple[int, Path]:
    """Import all 164 bare GPT-4 programs into the local run store."""
    archive_path, source = download_shared_run(backend_directory)
    run_directory = backend_directory / "runs" / "gpt-4-temp-0"
    run_directory.mkdir(parents=True, exist_ok=True)

    answers: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.namelist():
            if not member.endswith("/0.py"):
                continue
            parts = Path(member).parts
            if len(parts) != 3:
                continue
            folder = parts[1]
            if not folder.startswith("HumanEval_"):
                continue
            number = folder.removeprefix("HumanEval_")
            task_id = f"HumanEval/{number}"
            content = archive.read(member).decode("utf-8")
            answers[task_id] = {
                "task_id": task_id,
                "status": "ok",
                "content": content,
                "finish_reason": None,
                "body": None,
                "attempts": [],
            }

    if len(answers) != 164:
        raise SharedRunImportError(f"expected 164 GPT-4 answers, found {len(answers)}")

    answers_path = run_directory / "answers.jsonl"
    temporary = answers_path.with_name(".answers.jsonl.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for task_id in sorted(answers):
            stream.write(json.dumps(answers[task_id], ensure_ascii=False, sort_keys=True))
            stream.write("\n")
    temporary.replace(answers_path)

    metadata = {
        "format": "eaas-humaneval-run",
        "version": 1,
        "run_id": "gpt-4-temp-0",
        "source": "imported",
        "experiment": "gpt-4-temp-0",
        "archive": source["file"],
        "archive_sha256": source["sha256"],
        "tasks": {"total": 164, "answered": len(answers)},
    }
    temporary_json = run_directory / ".run.json.tmp"
    temporary_json.write_text(
        json.dumps(metadata, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_json.replace(run_directory / "run.json")

    return len(answers), run_directory
