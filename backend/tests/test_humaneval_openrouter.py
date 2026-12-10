"""Verify OpenRouter generation using local responses and the real CLI store."""

import gzip
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import requests

from token_viewer.humaneval import cli, openrouter
from token_viewer.humaneval.store import RunStore
from token_viewer.humaneval.store_controller import StoreComparisonController

EXPERIMENT = "nemotron-openrouter-greedy"
FAKE_KEY = "test-openrouter-credential"
PROMPT = 'def solve():\n    """Return one."""\n'
SOLUTION = "```python\ndef solve():\n    return 1\n```"


@pytest.fixture
def local_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, Path]:
    """Provide an isolated registry, dataset and store for the CLI."""
    registry = tmp_path / "registry.toml"
    registry.write_text(
        f'[{EXPERIMENT}]\nroute = "openrouter"\n'
        'model = "nvidia/nemotron-3.5-lightning:free"\n'
        'thinking = "off"\nprompt_template = "humaneval-chat-v1"\n'
        f"[{EXPERIMENT}.sampling]\ntemperature = 0.0\nmax_tokens = 2048\n",
        encoding="utf-8",
    )
    dataset = tmp_path / "tasks.jsonl.gz"
    with gzip.open(dataset, "wt", encoding="utf-8") as file:
        for task in range(4):
            file.write(
                json.dumps({"task_id": f"HumanEval/{task}", "prompt": PROMPT}) + "\n"
            )
    runs = tmp_path / "runs"
    monkeypatch.setattr(cli, "PATH_TO_REGISTRY", registry)
    monkeypatch.setattr(cli, "PATH_TO_TASKS", dataset)
    monkeypatch.setattr(cli, "RUNS_DIRECTORY", runs)
    monkeypatch.setattr(sys, "argv", ["humaneval", "generate", EXPERIMENT])
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    return runs, dataset, registry


def _response(
    status: int, body: dict[str, Any], *, retry_after: str | None = None
) -> requests.Response:
    """Build a Requests response with a JSON body and optional retry header."""
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(body).encode("utf-8")
    if retry_after is not None:
        response.headers["Retry-After"] = retry_after
    return response


def _answer(content: str | None, finish_reason: str = "stop") -> requests.Response:
    """Build a successful chat completion, including empty and cut-off answers."""
    return _response(
        200,
        {
            "model": "nvidia/nemotron-3.5-lightning",
            "provider": "NVIDIA",
            "choices": [
                {"message": {"content": content}, "finish_reason": finish_reason}
            ],
            "usage": {"completion_tokens_details": {"reasoning_tokens": 0}},
        },
    )


def test_generation_retries_only_failed_tasks_and_keeps_cutoff_answers(
    local_run: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A later call retries the failure and leaves completed requests untouched."""
    runs, dataset, registry = local_run
    with patch.object(
        requests,
        "post",
        side_effect=[
            _response(503, {"error": {"message": "Unavailable"}}),
            _answer("def solve():", "length"),
            _answer(None),
            _answer(SOLUTION),
        ],
    ) as post:
        cli.main()
    assert post.call_count == 4
    first = post.call_args_list[0]
    assert first.args == (openrouter.COMPLETIONS_URL,)
    assert first.kwargs["headers"] == {"Authorization": f"Bearer {FAKE_KEY}"}
    request = first.kwargs["json"]
    assert request["model"].endswith(":free")
    assert request["reasoning"] == {"enabled": False}
    assert request["temperature"] == 0.0
    assert request["max_tokens"] == 2048
    assert request["messages"] == [
        {
            "role": "user",
            "content": (
                "Complete the following Python function. Reply with the complete "
                f"function in one Python code block.\n\n```python\n{PROMPT}```"
            ),
        }
    ]
    assert post.call_args.kwargs["allow_redirects"] is False
    assert "3 saved, 0 reused, 1 failed." in capsys.readouterr().out
    (run_directory,) = runs.iterdir()

    with patch.object(requests, "post", return_value=_answer(SOLUTION)) as post:
        cli.main()
    post.assert_called_once()
    assert "1 saved, 3 reused, 0 failed." in capsys.readouterr().out
    answers_file = run_directory / "answers.json"
    before = answers_file.read_bytes()
    answers = json.loads(before)
    assert [a["n"] for a in answers["HumanEval/0"]["attempts"]] == [1, 2]
    assert len(answers["HumanEval/1"]["attempts"]) == 1
    assert answers["HumanEval/1"]["final"]["status"] == "length"
    assert answers["HumanEval/2"]["final"]["status"] == "empty"
    run = RunStore(runs, dataset).read_run(run_directory.name)
    assert run.source == "generated"
    assert run.answers["HumanEval/3"].reported_model == "nvidia/nemotron-3.5-lightning"
    assert run.answers["HumanEval/3"].reported_provider == "NVIDIA"
    assert run.answered == 4

    monkeypatch.delenv("OPENROUTER_API_KEY")
    with patch.object(requests, "post") as post:
        cli.main()
    post.assert_not_called()
    assert "0 saved, 4 reused, 0 failed." in capsys.readouterr().out
    assert answers_file.read_bytes() == before

    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    registry_before = registry.read_bytes()
    monkeypatch.setattr(sys, "argv", [*sys.argv, "HumanEval/0", "--max-tokens", "16"])
    with patch.object(requests, "post", return_value=_answer(SOLUTION)) as post:
        cli.main()
    post.assert_called_once()
    assert post.call_args.kwargs["json"]["max_tokens"] == 16
    (limited,) = set(runs.iterdir()) - {run_directory}
    limited_run = RunStore(runs, dataset).read_run(limited.name)
    assert limited_run.sampling["max_tokens"] == 16
    assert limited_run.generation_identity != run.generation_identity
    assert registry.read_bytes() == registry_before
    assert answers_file.read_bytes() == before


def test_named_repeat_reuses_the_experiment_but_has_its_own_answers(
    local_run: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Request the same task twice deliberately and resume the second run by label."""
    runs, dataset, _ = local_run
    arguments = [*sys.argv, "HumanEval/0"]
    monkeypatch.setattr(sys, "argv", arguments)
    with patch.object(requests, "post", return_value=_answer(SOLUTION)) as post:
        cli.main()
    post.assert_called_once()
    original_request = post.call_args.kwargs["json"]
    (original,) = runs.iterdir()
    saved_answer = (original / "answers.json").read_bytes()

    monkeypatch.setattr(sys, "argv", [*arguments, "--repeat", "repeat-1"])
    with patch.object(requests, "post", return_value=_answer(SOLUTION)) as post:
        cli.main()
        post.assert_called_once()
        assert post.call_args.kwargs["json"] == original_request
        cli.main()
        post.assert_called_once()

    repeated = runs / f"{original.name}--repeat-1"
    assert (repeated / "answers.json").is_file()
    assert (original / "answers.json").read_bytes() == saved_answer
    store = RunStore(runs, dataset)
    assert (
        store.read_run(original.name).generation_identity
        == store.read_run(repeated.name).generation_identity
    )
    view = StoreComparisonController(store).select_run("left", repeated.name)
    assert view.left.provenance is not None
    assert view.left.provenance.runs == 2
    assert view.left.provenance.distinct_answer_sets == 1


def test_rate_limit_stops_and_persists_retry_without_saving_credentials(
    local_run: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """A rate limit saves the attempt and keeps later calls from retrying early."""
    runs, _, _ = local_run
    error = {"error": {"code": 429, "message": FAKE_KEY, "Authorization": FAKE_KEY}}
    with patch.object(
        requests,
        "post",
        side_effect=[_answer(SOLUTION), _response(429, error, retry_after="3600")],
    ) as post:
        cli.main()
    assert post.call_count == 2
    assert "Retry this run after " in capsys.readouterr().out

    (answers_file,) = runs.glob("*/answers.json")
    text = answers_file.read_text(encoding="utf-8")
    assert FAKE_KEY not in text and "Authorization" not in text
    answers = json.loads(text)
    assert set(answers) == {"HumanEval/0", "HumanEval/1"}
    attempt = answers["HumanEval/1"]["attempts"][0]
    assert attempt["status"] == "failed"
    assert attempt["retry_after"] == "3600"
    assert answers["HumanEval/1"]["final"]["status"] == "error"

    with patch.object(requests, "post") as post:
        cli.main()
    post.assert_not_called()
    assert "Retry this run after " in capsys.readouterr().out

    attempt["retry_at"] = "2000-01-01T00:00:00+00:00"
    cli.save_answers(answers, answers_file)
    with patch.object(requests, "post", return_value=_answer(SOLUTION)) as post:
        cli.main()
    assert post.call_count == 3
    resumed = cli.load_answers(answers_file)
    assert len(resumed["HumanEval/0"]["attempts"]) == 1
    assert len(resumed["HumanEval/1"]["attempts"]) == 2


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (202, {}),
        (200, {"error": {"code": 502}}),
        (200, {"choices": [{"error": {"code": 500}}]}),
        (200, {"choices": []}),
    ],
)
def test_response_errors_remain_retryable(status: int, body: dict[str, Any]) -> None:
    """An incomplete or erroneous response stays eligible for a later attempt."""
    with patch.object(requests, "post", return_value=_response(status, body)):
        result = openrouter.complete({}, FAKE_KEY, 1)
    assert result.final["status"] == "error"
    assert result.attempt["http_status"] == status
    assert result.attempt["status"] == "failed"


def test_timeout_records_a_safe_error() -> None:
    """Save a timeout without writing raw transport exceptions to the run."""
    with patch.object(requests, "post", side_effect=requests.Timeout(FAKE_KEY)):
        result = openrouter.complete({}, FAKE_KEY, 1)
    assert result.final["status"] == "error"
    assert result.attempt["http_status"] is None
    assert result.attempt["error"] == "OpenRouter request timed out."


def test_generation_reports_returned_reasoning(
    local_run: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Keep and report unexpected reasoning even when thinking was sent as off."""
    runs, dataset, _ = local_run
    monkeypatch.setattr(sys, "argv", [*sys.argv, "HumanEval/0"])
    response = _response(
        200,
        {
            "choices": [
                {
                    "message": {
                        "content": SOLUTION,
                        "reasoning_details": [
                            {"type": "reasoning.text", "text": "Thought"}
                        ],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"completion_tokens_details": {"reasoning_tokens": 1}},
        },
    )
    with patch.object(requests, "post", return_value=response):
        cli.main()
    assert "reasoning was reported for: HumanEval/0" in capsys.readouterr().out
    (run_directory,) = runs.iterdir()
    run = RunStore(runs, dataset).read_run(run_directory.name)
    assert run.thinking == "off"
    assert run.answers["HumanEval/0"].reasoning == "Thought"
