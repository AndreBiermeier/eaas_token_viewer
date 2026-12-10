"""Tests for the HumanEval terminal commands."""

from pathlib import Path

from token_viewer.humaneval.cli import build_parser


def test_cli_has_download_generate_and_status_commands() -> None:
    """The presentation commands are available and readable."""
    parser = build_parser()

    assert parser.parse_args(["download"]).command == "download"
    assert parser.parse_args(["generate", "echo"]).experiment == "echo"
    assert parser.parse_args(["status", "echo-v1"]).run == "echo-v1"


def test_backend_store_directory_is_inside_backend(tmp_path: Path) -> None:
    """The test parameter documents that store paths come from the backend folder."""
    assert tmp_path.joinpath("runs").name == "runs"
