"""Generate echo answers into the resumable HumanEval run store."""

import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

from token_viewer.humaneval.cli import main
from token_viewer.humaneval.download import DownloadError
from token_viewer.humaneval.generate import GenerateError, generate_answers

TASKS: list[dict[str, str]] = [
    {
        "task_id": "HumanEval/0",
        "prompt": "def add(a: int, b: int) -> int:\n",
        "canonical_solution": "    return a + b\n",
    },
    {
        "task_id": "HumanEval/1",
        "prompt": "def inc(value: int) -> int:\n",
        "canonical_solution": "    return value + 1\n",
    },
]


def prepare_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "registry.toml").write_text(
        '[echo]\nroute = "echo"\nmodel = "reference"\n'
        'thinking = "unavailable"\nprompt_template = "humaneval-chat-v1"',
        encoding="utf-8",
    )
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "token-viewer"\nversion = "0.1.0"',
        encoding="utf-8",
    )
    compressed = gzip.compress(
        "".join(json.dumps(task) + "\n" for task in TASKS).encode("utf-8"),
        mtime=0,
    )
    dataset_path = tmp_path / "downloads" / "HumanEvalPlus.jsonl.gz"
    dataset_path.parent.mkdir()
    dataset_path.write_bytes(compressed)
    checksum = hashlib.sha256(compressed).hexdigest()
    (tmp_path / "sources.toml").write_text(
        '[humanevalplus]\nrelease = "test release"\n'
        '[[humanevalplus.files]]\nname = "HumanEvalPlus.jsonl.gz"\n'
        'file = "HumanEvalPlus.jsonl.gz"\nurl = "https://example.test/data.gz"\n'
        f'bytes = {len(compressed)}\nsha256 = "{checksum}"',
        encoding="utf-8",
    )


def test_generate_command_writes_one_verified_answer_per_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    prepare_project(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["humaneval", "generate", "echo", "HumanEval/0"])

    main()

    run_directory = next((tmp_path / "runs").iterdir())
    answer_path = run_directory / "answers" / "HumanEval_0.json"
    answer = json.loads(answer_path.read_text(encoding="utf-8"))
    manifest = json.loads((run_directory / "run.json").read_text(encoding="utf-8"))
    assert answer["task_id"] == "HumanEval/0"
    assert answer["final"]["status"] == "ok"
    assert answer["request"]["model"] == "reference"
    assert answer["final"]["content"].startswith("```python\n")
    assert manifest["source"] == "generated"
    assert manifest["tasks"]["answered"] == 1
    assert manifest["tasks"]["status"]["missing"] == 1
    assert "generated 1, reused 0" in capsys.readouterr().out


def test_generate_reuses_existing_answers_and_resumes_missing_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_project(tmp_path, monkeypatch)
    first = generate_answers("echo", ["HumanEval/0"])
    run_directory = tmp_path / "runs" / first.run_id
    answer_path = run_directory / "answers" / "HumanEval_0.json"
    original_answer = answer_path.read_bytes()

    resumed = generate_answers("echo")

    assert resumed.run_id == first.run_id
    assert resumed.generated == 1
    assert resumed.reused == 1
    assert answer_path.read_bytes() == original_answer
    manifest = json.loads((run_directory / "run.json").read_text(encoding="utf-8"))
    assert manifest["tasks"]["answered"] == 2
    assert manifest["tasks"]["status"]["missing"] == 0


def test_generate_checks_the_dataset_hash_before_reading_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_project(tmp_path, monkeypatch)
    (tmp_path / "downloads" / "HumanEvalPlus.jsonl.gz").write_bytes(b"corrupt")

    with pytest.raises(DownloadError, match="size mismatch"):
        generate_answers("echo")


def test_generate_refuses_a_model_route_until_it_is_implemented(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_project(tmp_path, monkeypatch)
    registry = tmp_path / "registry.toml"
    registry.write_text(
        registry.read_text(encoding="utf-8")
        + '\n\n[nemotron]\nroute = "nvidia_build"\n',
        encoding="utf-8",
    )

    with pytest.raises(GenerateError, match="only the echo route"):
        generate_answers("nemotron")
