"""Tests for importing the pinned GPT-4 shared run."""

from pathlib import Path

from token_viewer.humaneval.importing import (
    import_shared_gpt4,
    shared_run_source,
)


def test_pinned_gpt4_source_is_complete() -> None:
    """The source entry has the archive identity expected by the task."""
    backend = Path(__file__).parents[1]
    source = shared_run_source(backend)

    assert source["name"] == "gpt-4_temp_0.0"
    assert source["bytes"] == 109561
    assert source["sha256"].startswith("7281a89b")


def test_real_archive_imports_all_tasks() -> None:
    """The verified archive produces 164 task answer records."""
    backend = Path(__file__).parents[1]
    count, run_directory = import_shared_gpt4(backend)

    answers = run_directory / "answers.jsonl"
    assert count == 164
    assert len(answers.read_text(encoding="utf-8").splitlines()) == 164
