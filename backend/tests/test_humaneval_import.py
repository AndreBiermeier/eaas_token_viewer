"""Import the pinned shared HumanEval run into the local store."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pytest

from token_viewer.humaneval.cli import main
from token_viewer.humaneval.download import DownloadError
from token_viewer.humaneval.import_run import ImportRunError, import_shared_run

RUN_NAME = "gpt-4_temp_0.0"


def prepare_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task_count: int = 164
) -> None:
    monkeypatch.chdir(tmp_path)
    archive_path = tmp_path / "downloads" / f"{RUN_NAME}.zip"
    archive_path.parent.mkdir()
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(
            f"{RUN_NAME}/args.txt", "Namespace(model='gpt-4', root='/tmp')"
        )
        for number in range(task_count):
            archive.writestr(
                f"{RUN_NAME}/HumanEval_{number}/0.py",
                f"def task_{number}():\n    return {number}\n",
            )
    archive_bytes = archive_path.read_bytes()
    (tmp_path / "sources.toml").write_text(
        '[humanevalplus]\nrelease = "test release"\n'
        '[[humanevalplus.files]]\nfile = "HumanEvalPlus.jsonl.gz"\n'
        'sha256 = "dataset-hash"\n'
        f'[shared_run]\nname = "{RUN_NAME}"\nfile = "{RUN_NAME}.zip"\n'
        f"bytes = {len(archive_bytes)}\n"
        f'sha256 = "{hashlib.sha256(archive_bytes).hexdigest()}"',
        encoding="utf-8",
    )
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "token-viewer"\nversion = "0.1.0"',
        encoding="utf-8",
    )


def test_import_command_stores_answer_records_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    prepare_project(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["humaneval", "import"])

    main()

    run_directory = next((tmp_path / "runs").iterdir())
    answer = json.loads(
        (run_directory / "answers" / "HumanEval_0.json").read_text(encoding="utf-8")
    )
    manifest = json.loads((run_directory / "run.json").read_text(encoding="utf-8"))
    assert answer["task_id"] == "HumanEval/0"
    assert answer["prompt_sha256"] is None
    assert answer["request"] is None
    assert answer["attempts"] == []
    assert answer["final"]["content"] == "def task_0():\n    return 0\n"
    assert answer["final"]["reported_model"] is None
    assert manifest["source"] == "imported"
    assert manifest["tasks"]["total"] == 164
    assert manifest["tasks"]["answered"] == 164
    assert manifest["provenance"]["declared"]["model"] == "gpt-4"
    assert "root" not in manifest["provenance"]["declared"]
    assert "imported 164 answers" in capsys.readouterr().out


def test_import_checks_the_pinned_archive_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_project(tmp_path, monkeypatch)
    (tmp_path / "downloads" / f"{RUN_NAME}.zip").write_bytes(b"changed")

    with pytest.raises(DownloadError, match="size mismatch"):
        import_shared_run()


def test_import_rejects_an_incomplete_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_project(tmp_path, monkeypatch, task_count=163)

    with pytest.raises(ImportRunError, match="all 164 tasks"):
        import_shared_run()

    assert not (tmp_path / "runs").exists()
