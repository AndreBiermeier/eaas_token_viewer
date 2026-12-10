"""Send one OpenRouter request and turn its response into a saved attempt."""

import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import requests
from dotenv import dotenv_values

COMPLETIONS_URL = "https://openrouter.ai/api/v1/chat/completions"
_STOP_CODES = {400, 401, 402, 403, 404, 429}


@dataclass(frozen=True)
class Completion:
    """The records to save and whether to stop sending requests for this call."""

    attempt: dict[str, Any]
    final: dict[str, Any]
    stop: bool


def read_api_key(path: Path) -> str:
    """Load the credential from the environment or the backend's local .env."""
    key = os.environ.get("OPENROUTER_API_KEY") or dotenv_values(path).get(
        "OPENROUTER_API_KEY"
    )
    if not key or not key.strip():
        raise ValueError("Set OPENROUTER_API_KEY in backend/.env or the environment.")
    return key.strip()


def complete(body: dict[str, Any], api_key: str, attempt_number: int) -> Completion:
    """Make one request and keep its outcome, including HTTP and timeout failures."""
    sent_at = datetime.now(UTC)
    started = perf_counter()
    status = effective_status = None
    response_body = retry_after = retry_at = None
    final: dict[str, Any] = {"status": "error", "content": None}
    error: str | None
    try:
        response = requests.post(
            COMPLETIONS_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json=body,
            timeout=60,
            allow_redirects=False,
        )
    except requests.Timeout:
        error = "OpenRouter request timed out."
    except requests.RequestException:
        error = "OpenRouter connection failed."
    else:
        status = response.status_code
        retry_after = response.headers.get("Retry-After")
        if retry_after is not None:
            retry_after = retry_after.replace(api_key, "[redacted]")
        response_body = _response_json(response, api_key)
        final, error, effective_status = _parse_completion(status, response_body)
        if error is not None:
            retry_at = _retry_deadline(
                retry_after,
                response.headers.get("X-RateLimit-Reset")
                if effective_status == 429
                else None,
            )

    return Completion(
        attempt={
            "n": attempt_number,
            "sent_at": sent_at.isoformat(),
            "http_status": status,
            "status": "answered" if error is None else "failed",
            "retry_after": retry_after,
            "retry_at": retry_at.isoformat() if retry_at is not None else None,
            "seconds": perf_counter() - started,
            "error": error,
            "response": response_body,
        },
        final=final,
        stop=effective_status in _STOP_CODES or retry_at is not None,
    )


def _response_json(response: requests.Response, api_key: str) -> dict[str, Any] | None:
    """Keep JSON responses with any echoed credentials redacted."""
    try:
        body = response.json()
    except ValueError:
        return None
    clean = _redact(body, api_key)
    return clean if isinstance(clean, dict) else None


def _redact(value: object, api_key: str) -> object:
    """Remove the key and authorization fields even inside provider error details."""
    match value:
        case str():
            return value.replace(api_key, "[redacted]")
        case list():
            return [_redact(item, api_key) for item in value]
        case dict():
            return {
                key.replace(api_key, "[redacted]"): _redact(item, api_key)
                for key, item in value.items()
                if key.casefold() != "authorization"
            }
        case _:
            return value


def _parse_completion(
    status: int, body: dict[str, Any] | None
) -> tuple[dict[str, Any], str | None, int]:
    """Normalize completed answers and classify provider errors, including HTTP 200."""
    failed = {"status": "error", "content": None}
    if status != 200:
        return failed, f"OpenRouter returned HTTP {status}.", status
    if body is None:
        return failed, "OpenRouter returned invalid JSON.", status
    choices = body.get("choices")
    choice = (
        choices[0]
        if isinstance(choices, list) and choices and isinstance(choices[0], dict)
        else {}
    )
    provider_error = body.get("error")
    if provider_error is None:
        provider_error = choice.get("error")
    if provider_error is not None:
        code = (
            str(provider_error.get("code")) if isinstance(provider_error, dict) else ""
        )
        if len(code) == 3 and code.isdecimal():
            return failed, f"OpenRouter returned an error (code {code}).", int(code)
        return failed, "OpenRouter returned an error in the response.", status
    message = choice.get("message")
    if not isinstance(message, dict):
        return failed, "OpenRouter returned no assistant message.", status
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        return failed, "OpenRouter returned non-text content.", status
    finish_reason = choice.get("finish_reason")
    reasoning = message.get("reasoning")
    if not isinstance(reasoning, str):
        reasoning = None
    reasoning_field = "message.reasoning" if reasoning else None
    details = message.get("reasoning_details")
    if not reasoning and isinstance(details, list):
        reasoning = "\n".join(
            item["text"]
            for item in details
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )
        if reasoning:
            reasoning_field = "message.reasoning_details"
    answer_status = (
        "length" if finish_reason == "length" else "ok" if content else "empty"
    )
    return (
        {
            "status": answer_status,
            "content": content,
            "reasoning": reasoning or None,
            "reasoning_field": reasoning_field,
            "finish_reason": finish_reason,
            "usage": body.get("usage"),
            "reported_model": body.get("model"),
            "reported_provider": body.get("provider"),
        },
        None,
        status,
    )


def _retry_deadline(retry_after: str | None, reset: str | None) -> datetime | None:
    """Read Retry-After seconds or date, falling back to the rate-limit reset time."""
    try:
        if retry_after is not None:
            if retry_after.isdecimal():
                return datetime.now(UTC) + timedelta(seconds=int(retry_after))
            parsed = parsedate_to_datetime(retry_after)
            return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed
        if reset is not None:
            return datetime.fromtimestamp(int(reset) / 1000, tz=UTC)
    except (ValueError, OSError, OverflowError):
        return None
    return None
