"""Terminal commands for the HumanEval+ comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from token_viewer.humaneval.dataset import (
    DatasetError,
    download_dataset,
    read_tasks,
)
from token_viewer.humaneval.echo import echo_completion
from token_viewer.humaneval.store import HumanEvalStore
from token_viewer.humaneval.importing import (
    SharedRunImportError,
    import_shared_gpt4,
)
from token_viewer.humaneval.provider import (
    generation_fields,
    load_registry,
    read_api_key,
    request_task,
)


BACKEND_DIRECTORY = Path(__file__).parents[3]
RUNS_DIRECTORY = BACKEND_DIRECTORY / "runs"


def _download() -> int:
    """Download and verify the pinned origin-format HumanEval+ dataset."""
    try:
        path, source = download_dataset()
    except (DatasetError, OSError) as error:
        print(f"download failed: {error}", file=sys.stderr)
        return 1
    print(f"downloaded and verified: {path}")
    print(f"SHA-256: {source['sha256']}")
    return 0


def _generate_echo() -> int:
    """Generate all missing echo answers and reuse completed answers."""
    try:
        path, source = download_dataset()
    except (DatasetError, OSError) as error:
        print(f"generation failed: {error}", file=sys.stderr)
        return 1

    store = HumanEvalStore(RUNS_DIRECTORY, "echo-v1")
    store.ensure_run("echo", source["sha256"])

    generated = 0
    reused = 0
    try:
        for task in read_tasks(path):
            if store.has_answer(task.task_id):
                reused += 1
                continue

            body = echo_completion(task.prompt, task.canonical_solution)
            choice = body["choices"][0]
            record: dict[str, Any] = {
                "task_id": task.task_id,
                "status": "ok",
                "content": choice["message"]["content"],
                "finish_reason": choice["finish_reason"],
                "body": body,
                "attempts": 1,
            }
            store.save_answer(record)
            generated += 1
    except (DatasetError, OSError) as error:
        print(f"generation stopped: {error}", file=sys.stderr)
        return 1

    answers = store.load_answers()
    print(f"generated: {generated}")
    print(f"reused: {reused}")
    print(f"total stored: {len(answers)}")
    return 0


def _import_gpt4() -> int:
    """Download and import the pinned shared GPT-4 answer archive."""
    try:
        count, run_directory = import_shared_gpt4(BACKEND_DIRECTORY)
    except (SharedRunImportError, OSError, KeyError, ValueError) as error:
        print(f"import failed: {error}", file=sys.stderr)
        return 1

    print(f"imported: {count}")
    print(f"run: {run_directory}")
    return 0


def _grade_run(run_id: str, oracle: str) -> int:
    """Grade a stored run with base or plus tests."""
    try:
        from token_viewer.humaneval.grading import grade_echo_run

        result = grade_echo_run(
            RUNS_DIRECTORY / run_id,
            BACKEND_DIRECTORY,
            oracle,
        )
    except (DatasetError, FileNotFoundError, KeyError, ValueError, OSError) as error:
        print(f"grading failed: {error}", file=sys.stderr)
        return 1

    print(f"{oracle}: {result['passed']}/{result['denominator']}")
    print(f"verdicts: {result['verdicts_file']}")
    return 0


def _status(run_id: str) -> int:
    """Report a run's answer count."""
    store = HumanEvalStore(RUNS_DIRECTORY, run_id)
    if not store.run_file.exists():
        print(f"{run_id}: missing")
        return 0

    try:
        answers = store.load_answers()
    except OSError as error:
        print(f"status failed: {error}", file=sys.stderr)
        return 1
    print(f"{run_id}: {len(answers)} answer(s) stored")
    return 0


def _generate_nemotron(limit: int | None) -> int:
    """Generate missing Nemotron answers and reuse completed task answers."""
    try:
        path, source = download_dataset()
        experiment = load_registry(BACKEND_DIRECTORY / "registry.toml")
        api_key = read_api_key(BACKEND_DIRECTORY)
    except (DatasetError, OSError, RuntimeError, KeyError) as error:
        print(f"generation failed: {error}", file=sys.stderr)
        return 1

    fields = generation_fields(experiment, source["sha256"])
    identity_bytes = json.dumps(
        fields,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    identity_hash = hashlib.sha256(identity_bytes).hexdigest()
    run_id = f"nemotron-nvidia-build-greedy-{identity_hash[:12]}"
    store = HumanEvalStore(RUNS_DIRECTORY, run_id)
    store.ensure_run("nemotron-nvidia-build-greedy", source["sha256"])

    generated = 0
    reused = 0
    failed = 0
    stopped_for_rate_limit = False
    try:
        for index, task in enumerate(read_tasks(path)):
            if limit is not None and index >= limit:
                break
            if store.has_answer(task.task_id):
                reused += 1
                continue

            record = request_task(task, experiment, api_key)
            store.save_answer(record)
            if record["final"]["status"] == "error":
                failed += 1
                attempts = record["attempts"]
                error_text = attempts[0].get("error", "") if attempts else ""
                if "429" in str(error_text):
                    stopped_for_rate_limit = True
                    break
                continue
            generated += 1
    except (DatasetError, OSError) as error:
        print(f"generation stopped: {error}", file=sys.stderr)
        return 1

    answers = store.load_answers()
    print(f"generated: {generated}")
    print(f"reused: {reused}")
    print(f"failed attempts: {failed}")
    print(f"total stored: {len(answers)}")
    print(f"generation identity: {identity_hash}")
    print(f"run: {run_id}")
    if stopped_for_rate_limit:
        print("stopped after HTTP 429; wait and run the command again")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the humaneval command-line parser."""
    parser = argparse.ArgumentParser(prog="humaneval")
    subcommands = parser.add_subparsers(dest="command", required=True)

    subcommands.add_parser("download", help="download and verify HumanEval+")
    subcommands.add_parser("import-gpt4", help="import EvalPlus's shared GPT-4 run")

    generate = subcommands.add_parser("generate", help="generate a run")
    generate_subcommands = generate.add_subparsers(dest="experiment", required=True)
    generate_subcommands.add_parser("echo", help="generate the offline echo run")
    nemotron = generate_subcommands.add_parser("nemotron", help="generate with NVIDIA Build")
    nemotron.add_argument("--limit", type=int, default=None, help="stop after this many tasks")

    grade = subcommands.add_parser("grade", help="grade a run")
    grade.add_argument("oracle", choices=["base", "plus"], help="which set of tests to use")
    grade.add_argument("run", nargs="?", default="echo-v1", help="the run to grade")

    status = subcommands.add_parser("status", help="show a stored run")
    status.add_argument("run", nargs="?", default="echo-v1")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run a HumanEval+ terminal command."""
    args = build_parser().parse_args(argv)
    if args.command == "download":
        return _download()
    if args.command == "import-gpt4":
        return _import_gpt4()
    if args.command == "generate" and args.experiment == "echo":
        return _generate_echo()
    if args.command == "generate" and args.experiment == "nemotron":
        return _generate_nemotron(args.limit)
    if args.command == "grade":
        return _grade_run(args.run, args.oracle)
    if args.command == "status":
        return _status(args.run)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
