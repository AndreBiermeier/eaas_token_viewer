"""Terminal commands for the HumanEval comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

from token_viewer.humaneval.download import DownloadError, download_sources
from token_viewer.humaneval.generate import GenerateError, generate_answers
from token_viewer.humaneval.import_run import ImportRunError, import_shared_run


def main() -> None:
    """Run one HumanEval terminal command."""
    parser = argparse.ArgumentParser(description="HumanEval comparison commands")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("download", help="download and verify pinned data")
    subparsers.add_parser("import", help="import the pinned shared run")
    generate_parser = subparsers.add_parser(
        "generate", help="generate and store task answers"
    )
    generate_parser.add_argument("experiment", help="registry entry, such as echo")
    generate_parser.add_argument(
        "task_ids",
        nargs="*",
        help="task ids to generate; omit to generate the full dataset",
    )
    args = parser.parse_args()

    if args.command == "download":
        download_sources(
            sources=Path("sources.toml"),
            destination=Path("downloads"),
        )
        print("HumanEval+ files and shared run are downloaded and verified.")
    elif args.command == "import":
        try:
            import_result = import_shared_run()
        except (DownloadError, ImportRunError) as error:
            parser.error(str(error))
        print(f"Run {import_result.run_id}: imported {import_result.imported} answers.")
    elif args.command == "generate":
        try:
            result = generate_answers(args.experiment, args.task_ids or None)
        except GenerateError as error:
            parser.error(str(error))
        print(
            f"Run {result.run_id}: generated {result.generated}, "
            f"reused {result.reused}."
        )
