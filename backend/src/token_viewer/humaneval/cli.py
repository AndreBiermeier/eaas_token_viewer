"""Terminal commands for the HumanEval comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

from token_viewer.humaneval.download import DownloadError, download_sources
from token_viewer.humaneval.generate import GenerateError, generate_answers
from token_viewer.humaneval.grade import GradeError, GradeRow, grade_echo
from token_viewer.humaneval.import_run import ImportRunError, import_shared_run
from token_viewer.humaneval.runner import RunnerError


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
    grade_parser = subparsers.add_parser("grade", help="grade a saved Echo run")
    grade_parser.add_argument(
        "run",
        nargs="?",
        default="echo",
        help="Echo, or a specific run id when several Echo runs exist",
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
    elif args.command == "grade":
        try:
            rows = grade_echo(None if args.run == "echo" else args.run)
        except (DownloadError, GradeError, RunnerError) as error:
            parser.error(str(error))
        _print_grade(rows)


def _print_grade(rows: list[GradeRow]) -> None:
    """Print per-task verdicts and passed/failed counts for both oracles."""
    print(f"{'TASK_ID':<15} {'ORACLE':<6} {'STATUS':<11} {'CAUSE':<22} DETAIL")
    for row in rows:
        detail = row.detail.replace("\n", " ")
        if len(detail) > 80:
            detail = detail[:77] + "..."
        print(
            f"{row.task_id:<15} {row.oracle:<6} {row.status:<11} "
            f"{(row.cause or '-'):<22} {detail}"
        )

    for oracle in ("base", "plus"):
        oracle_rows = [row for row in rows if row.oracle == oracle]
        passed = sum(row.status == "passed" for row in oracle_rows)
        failed = sum(row.status == "failed" for row in oracle_rows)
        excluded = sum(row.status == "excluded" for row in oracle_rows)
        not_graded = sum(row.status == "not_graded" for row in oracle_rows)
        print(
            f"{oracle}: {passed}/{passed + failed} passed; {failed} failed, "
            f"{excluded} excluded, {not_graded} not graded"
        )
