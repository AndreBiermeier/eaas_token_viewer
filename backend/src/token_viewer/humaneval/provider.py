"""Generate HumanEval+ answers from the NVIDIA Build chat route."""

from __future__ import annotations

import hashlib
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import dotenv_values


PROMPT_TEMPLATE = "humaneval-chat-v1"
NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"


def _now() -> str:
    """Return a UTC timestamp in ISO 8601 form."""
    return datetime.now(timezone.utc).isoformat()


def load_registry(registry_path: Path) -> dict[str, Any]:
    """Read one named Nemotron experiment from the registry."""
    with registry_path.open("rb") as stream:
        registry = tomllib.load(stream)
    return registry["nemotron-nvidia-build-greedy"]


def build_request(task: Any, experiment: dict[str, Any]) -> dict[str, Any]:
    """Build the provider request for one task."""
    prompt = (
        "Complete the following Python function. Reply with the complete function "
        "in one Python code block.\n\n```python\n"
        f"{task.prompt}```"
    )
    sampling = experiment["sampling"]
    return {
        "model": experiment["model"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": sampling["temperature"],
        "top_p": sampling["top_p"],
        "seed": sampling["seed"],
        "max_tokens": sampling["max_tokens"],
        "chat_template_kwargs": {"enable_thinking": False},
    }


def generation_fields(experiment: dict[str, Any], dataset_sha256: str) -> dict[str, Any]:
    """Return the identity fields that decide reuse of generated answers."""
    return {
        "route": experiment["route"],
        "model": experiment["model"],
        "thinking": experiment["thinking"],
        "prompt_template": PROMPT_TEMPLATE,
        "sampling": experiment["sampling"],
        "dataset_sha256": dataset_sha256,
    }


def _failed_attempt(n: int, sent_at: str, elapsed: float, http_status: int | None,
                    error: str, response: Any, retry_after: str | None) -> dict[str, Any]:
    """Build a failed-attempt record without any request header or key."""
    return {
        "n": n,
        "sent_at": sent_at,
        "http_status": http_status,
        "status": "failed",
        "retry_after": retry_after,
        "seconds": elapsed,
        "error": error,
        "response": response,
    }


def request_task(task: Any, experiment: dict[str, Any], api_key: str,
                 timeout: float = 60.0) -> dict[str, Any]:
    """Make one no-retry provider request and return an answer record."""
    request = build_request(task, experiment)
    prompt_sha = hashlib.sha256(task.prompt.encode("utf-8")).hexdigest()
    sent_at = _now()
    started = time.monotonic()
    try:
        response = requests.post(  # noqa: S113  # timeout is supplied below.
            NVIDIA_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json=request,
            timeout=timeout,
        )
    except requests.RequestException as error:
        elapsed = time.monotonic() - started
        attempt = _failed_attempt(1, sent_at, elapsed, None, str(error), None, None)
        return {
            "task_id": task.task_id,
            "prompt_sha256": None,
            "request": request,
            "attempts": [attempt],
            "final": {"status": "error", "content": None, "reasoning": None,
                      "reasoning_field": None, "finish_reason": None, "usage": None,
                      "reported_model": None, "reported_provider": None},
        }

    elapsed = time.monotonic() - started
    retry_after = response.headers.get("Retry-After")
    try:
        body: Any = response.json()
    except requests.exceptions.JSONDecodeError:
        body = {"text": response.text[:1000]}

    if response.status_code == 429:
        error = "HTTP 429; retry only after another call"
    elif 500 <= response.status_code:
        error = f"HTTP {response.status_code}"
    elif response.status_code == 202:
        error = "HTTP 202; NVIDIA request is pending"
    elif response.status_code >= 400:
        error = f"HTTP {response.status_code}"
    elif isinstance(body, dict) and (body.get("error") is not None or
                                      isinstance(body.get("choices", [None])[0], dict)
                                      and body["choices"][0].get("error") is not None):
        error = "provider returned an error"
    else:
        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or not choices:
            error = "provider response has no choices"
        else:
            choice = choices[0]
            message = choice.get("message") if isinstance(choice, dict) else None
            content = message.get("content") if isinstance(message, dict) else None
            finish_reason = choice.get("finish_reason") if isinstance(choice, dict) else None
            if finish_reason == "length":
                status = "length"
            elif content is None or content == "":
                status = "empty"
            elif finish_reason == "stop" or finish_reason is None:
                status = "ok"
            else:
                status = "ok"
            reasoning = message.get("reasoning_content") if isinstance(message, dict) else None
            usage = body.get("usage") if isinstance(body, dict) else None
            return {
                "task_id": task.task_id,
                "prompt_sha256": prompt_sha,
                "request": request,
                "attempts": [{
                    "n": 1,
                    "sent_at": sent_at,
                    "http_status": response.status_code,
                    "status": "answered",
                    "retry_after": retry_after,
                    "seconds": elapsed,
                    "error": None,
                    "response": body,
                }],
                "final": {
                    "status": status,
                    "content": content,
                    "reasoning": reasoning,
                    "reasoning_field": "message.reasoning_content" if reasoning is not None else None,
                    "finish_reason": finish_reason,
                    "usage": usage,
                    "reported_model": body.get("model") if isinstance(body, dict) else None,
                    "reported_provider": None,
                },
            }

    attempt = _failed_attempt(
        1,
        sent_at,
        elapsed,
        response.status_code,
        error,
        body,
        retry_after,
    )
    return {
        "task_id": task.task_id,
        "prompt_sha256": prompt_sha,
        "request": request,
        "attempts": [attempt],
        "final": {"status": "error", "content": None, "reasoning": None,
                  "reasoning_field": None, "finish_reason": None, "usage": None,
                  "reported_model": None, "reported_provider": None},
    }


def read_api_key(backend_directory: Path) -> str:
    """Read NVIDIA_API_KEY from backend/.env without exposing it."""
    values = dotenv_values(backend_directory / ".env")
    key = values.get("NVIDIA_API_KEY")
    if not isinstance(key, str) or not key.strip():
        raise RuntimeError("missing NVIDIA_API_KEY in backend/.env")
    return key.strip()
