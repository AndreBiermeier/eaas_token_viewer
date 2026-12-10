"""Generate and resume a saved OpenRouter experiment."""

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from token_viewer.humaneval import openrouter
from token_viewer.humaneval.store import (
    load_answers,
    load_json_object,
    save_answers,
    save_json_object,
    write_lock,
)
from token_viewer.humaneval.verdicts import hash_json
from token_viewer.humaneval.vocabulary import SAMPLING_FIELDS

_COMPLETED = ("ok", "length", "empty")


class OpenRouterExperiment(BaseModel):
    """The settings for the thinking-off OpenRouter experiment."""

    model: str
    thinking: Literal["off"]
    prompt_template: Literal["humaneval-chat-v1"]
    sampling: dict[str, int | float]
    routing: dict[str, Any] | None = None
    declared: dict[str, str] = Field(default_factory=dict)


@dataclass(frozen=True)
class GenerationSummary:
    """The run to grade and what happened during this invocation."""

    run_id: str
    saved: int
    reused: int
    failed: int
    stopped_after: str | None
    retry_at: str | None
    reasoning_tasks: list[str]


def generate_openrouter(
    experiment_key: str,
    settings: OpenRouterExperiment,
    prompts: dict[str, str],
    dataset: Path,
    runs_directory: Path,
    env_file: Path,
    *,
    repeat: str | None = None,
) -> GenerationSummary:
    """Save answers by generation identity and retry failed tasks on later calls."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", experiment_key):
        raise ValueError(
            "Use lowercase letters, digits, '-' and '_' in the experiment name."
        )
    if unknown := settings.sampling.keys() - SAMPLING_FIELDS:
        raise ValueError(f"Unknown sampling fields: {', '.join(sorted(unknown))}.")
    if repeat is not None and not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", repeat):
        raise ValueError(
            "Use lowercase letters, digits, '-' and '_' in the repeat label."
        )

    request_settings: dict[str, Any] = {
        "model": settings.model,
        "reasoning": {"enabled": False},
        **settings.sampling,
    }
    if settings.routing is not None:
        request_settings["provider"] = settings.routing
    dataset_sha256 = sha256(dataset.read_bytes()).hexdigest()
    fields = {
        "route": "openrouter",
        "endpoint": openrouter.COMPLETIONS_URL,
        "dataset_sha256": dataset_sha256,
        "prompt_template": settings.prompt_template,
        "declared": settings.declared,
        "request_settings": request_settings,
    }
    digest = hash_json(fields)
    identity = {"hash": digest, "short": digest[:12], "fields": fields}
    run_id = f"{experiment_key}--{digest[:12]}"
    if repeat is not None:
        run_id = f"{run_id}--{repeat}"
    directory = runs_directory / run_id
    metadata_file = directory / "run.json"
    answers_file = directory / "answers.json"
    directory.mkdir(parents=True, exist_ok=True)

    with write_lock(directory / "generate.lock"):
        answers = load_answers(answers_file)
        metadata = load_json_object(metadata_file)
        if (metadata or answers) and metadata.get("generation_identity") != identity:
            raise ValueError(
                f"A different generation identity already exists in {directory}."
            )
        pending = [
            task_id
            for task_id in prompts
            if answers.get(task_id, {}).get("final", {}).get("status") not in _COMPLETED
        ]
        retry_at = _pending_retry(answers) if pending else None
        saved = failed = 0
        stopped_after = None
        if pending and retry_at is None:
            api_key = openrouter.read_api_key(env_file)
            if not metadata:
                save_json_object(
                    {
                        "run_id": run_id,
                        "experiment": experiment_key,
                        "source": "generated",
                        "route": "openrouter",
                        "model": settings.model,
                        "thinking": settings.thinking,
                        "sampling": settings.sampling,
                        "declared": settings.declared,
                        "dataset": {"file": dataset.name, "sha256": dataset_sha256},
                        "created": datetime.now(UTC).isoformat(),
                        "generation_identity": identity,
                    },
                    metadata_file,
                )
            for task_id in pending:
                prompt = prompts[task_id]
                request = {**request_settings, "messages": humaneval_messages(prompt)}
                attempts = answers.get(task_id, {}).get("attempts", [])
                completion = openrouter.complete(request, api_key, len(attempts) + 1)
                answers[task_id] = {
                    "task_id": task_id,
                    "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(),
                    "request": request,
                    "attempts": [*attempts, completion.attempt],
                    "final": completion.final,
                }
                save_answers(answers, answers_file)
                if completion.attempt["status"] == "answered":
                    saved += 1
                else:
                    failed += 1
                if completion.stop:
                    stopped_after = f"{task_id}. {completion.attempt['error']}"
                    retry_at = completion.attempt.get("retry_at")
                    break

    return GenerationSummary(
        run_id=run_id,
        saved=saved,
        reused=len(prompts) - len(pending),
        failed=failed,
        stopped_after=stopped_after,
        retry_at=retry_at,
        reasoning_tasks=[
            task_id
            for task_id in prompts
            if _has_reasoning(answers.get(task_id, {}).get("final", {}))
        ],
    )


def humaneval_messages(prompt: str) -> list[dict[str, str]]:
    """Build the exact user message for the humaneval-chat-v1 template."""
    instruction = (
        "Complete the following Python function. "
        "Reply with the complete function in one Python code block."
    )
    return [{"role": "user", "content": f"{instruction}\n\n```python\n{prompt}```"}]


def _pending_retry(answers: dict[str, Any]) -> str | None:
    """Find a saved retry deadline that still applies to this run."""
    now = datetime.now(UTC)
    latest = now
    for answer in answers.values():
        attempts = answer.get("attempts", [])
        if attempts and (deadline := attempts[-1].get("retry_at")):
            latest = max(latest, datetime.fromisoformat(deadline))
    return latest.isoformat() if latest > now else None


def _has_reasoning(final: dict[str, Any]) -> bool:
    """Check for returned reasoning text or a nonzero reported reasoning count."""
    usage = final.get("usage")
    details = (
        usage.get("completion_tokens_details") if isinstance(usage, dict) else None
    )
    tokens = details.get("reasoning_tokens") if isinstance(details, dict) else None
    return bool(final.get("reasoning")) or (isinstance(tokens, int) and tokens > 0)
