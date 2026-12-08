"""Terminal commands for the HumanEval comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

from token_viewer.humaneval.download import download_sources


def main() -> None:
    """Run one HumanEval terminal command."""
    parser = argparse.ArgumentParser(description="HumanEval comparison commands")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("download", help="download and verify pinned data")
    args = parser.parse_args()

    if args.command == "download":
        download_sources(
            sources=Path("sources.toml"),
            destination=Path("downloads"),
        )
        print("HumanEval+ files and shared run are downloaded and verified.")
