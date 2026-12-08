"""The store keeps JSON complete if a process stops or Windows holds a file."""

import json
from pathlib import Path

import pytest

from token_viewer.humaneval.store import write_json_atomic


def test_write_json_atomic_retries_a_locked_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path: Path = tmp_path / "run.json"
    path.write_text('{"state": "old"}', encoding="utf-8")
    original_replace = Path.replace
    attempts = 0

    def replace_once_later(source: Path, target: Path | str) -> Path:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            assert json.loads(path.read_text(encoding="utf-8")) == {"state": "old"}
            raise PermissionError("held open")
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", replace_once_later)
    monkeypatch.setattr("token_viewer.humaneval.store.time.sleep", lambda _: None)
    write_json_atomic(path, {"state": "new"})

    assert attempts == 2
    assert json.loads(path.read_text(encoding="utf-8")) == {"state": "new"}
    assert list(tmp_path.glob("*.tmp")) == []


def test_write_json_atomic_keeps_the_old_file_if_it_stays_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path: Path = tmp_path / "run.json"
    path.write_text('{"state": "old"}', encoding="utf-8")
    attempts = 0

    def always_locked(source: Path, target: Path | str) -> Path:
        nonlocal attempts
        attempts += 1
        raise PermissionError("held open")

    monkeypatch.setattr(Path, "replace", always_locked)
    monkeypatch.setattr("token_viewer.humaneval.store.time.sleep", lambda _: None)
    with pytest.raises(PermissionError, match="held open"):
        write_json_atomic(path, {"state": "new"})

    assert attempts == 5
    assert json.loads(path.read_text(encoding="utf-8")) == {"state": "old"}
    assert list(tmp_path.glob("*.tmp")) == []
