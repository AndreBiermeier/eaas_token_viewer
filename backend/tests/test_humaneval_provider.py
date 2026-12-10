"""Tests for the NVIDIA Nemotron provider adapter."""

from pathlib import Path

from token_viewer.humaneval.provider import build_request, generation_fields, load_registry


def test_nemotron_request_switches_thinking_off() -> None:
    """The registered route sends its thinking-off switch and sampling fields."""
    registry = Path(__file__).parents[1] / "registry.toml"
    experiment = load_registry(registry)

    class Task:
        task_id = "HumanEval/0"
        prompt = "def add(a, b):\n"

    request = build_request(Task(), experiment)

    assert request["chat_template_kwargs"] == {"enable_thinking": False}
    assert request["temperature"] == 0.0
    assert request["max_tokens"] == 2048


def test_generation_identity_changes_when_sampling_changes() -> None:
    """Sampling fields participate in answer reuse identity."""
    experiment = {
        "route": "nvidia_build",
        "model": "nvidia/nemotron",
        "thinking": "off",
        "sampling": {"temperature": 0.0, "max_tokens": 2048},
    }
    first = generation_fields(experiment, "abc")
    changed = dict(experiment)
    changed["sampling"] = {"temperature": 0.7, "max_tokens": 2048}

    assert first != generation_fields(changed, "abc")
