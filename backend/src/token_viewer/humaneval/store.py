"""Atomic JSON writes for the HumanEval run store."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path


def write_json_atomic(path: Path, value: object) -> None:
    """Write JSON by replacing the destination with a complete same-folder file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        # A sibling file keeps replacement on the same volume.
        # The old JSON stays intact until that replacement succeeds.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary = Path(file.name)
            json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")

        # Windows may briefly block replacement if another process has the target open.
        for attempt in range(5):
            try:
                temporary.replace(path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.1)
    finally:
        # Discard an unfinished temporary file; only the replaced .json is a record.
        if temporary is not None:
            temporary.unlink(missing_ok=True)
