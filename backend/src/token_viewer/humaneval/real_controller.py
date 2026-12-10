"""Read the HumanEval store and build the comparison page's view-model."""

from __future__ import annotations

import gzip
import json
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from token_viewer.humaneval.controller import ComparisonController, CommandError
from token_viewer.humaneval.extract import EXTRACTOR_VERSION, extract_code
from token_viewer.humaneval.view_models import (
    ComparisonViewModel,
    ExperimentOption,
    InputView,
    MessageView,
    OutputView,
    Provenance,
    ReportedCount,
    RunOption,
    Score,
    SentField,
    SideView,
    StoreView,
    TaskDetail,
    TaskRow,
    TaskSide,
    VerdictCell,
    VerdictView,
)
from token_viewer.humaneval.vocabulary import OWNER, Side


BACKEND_DIRECTORY = Path(__file__).parents[3]
RUNS_DIRECTORY = BACKEND_DIRECTORY / "runs"
DOWNLOADS_DIRECTORY = BACKEND_DIRECTORY / "downloads"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _answer_content(answer: dict[str, Any]) -> str | None:
    if isinstance(answer.get("content"), str):
        return answer["content"]
    final = answer.get("final")
    if isinstance(final, dict) and isinstance(final.get("content"), str):
        return final["content"]
    return None


def _answer_status(answer: dict[str, Any]) -> str:
    if isinstance(answer.get("status"), str):
        return answer["status"]
    final = answer.get("final")
    if isinstance(final, dict) and isinstance(final.get("status"), str):
        return final["status"]
    return "missing"


class StoreComparisonController(ComparisonController):
    """Serve stored echo, GPT-4 and Nemotron runs to the comparison page."""

    def __init__(self) -> None:
        self.left_key: str | None = None
        self.right_key: str | None = None
        self.left_run: str | None = None
        self.right_run: str | None = None
        self.selected_task: str | None = None

    def _run_dirs(self) -> list[Path]:
        if not RUNS_DIRECTORY.exists():
            return []
        return sorted((path for path in RUNS_DIRECTORY.iterdir() if path.is_dir()), key=lambda p: p.name)

    def _run_metadata(self, run_dir: Path) -> dict[str, Any]:
        path = run_dir / "run.json"
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def _answers(self, run_dir: Path) -> dict[str, dict[str, Any]]:
        path = run_dir / "answers.jsonl"
        answers: dict[str, dict[str, Any]] = {}
        if not path.exists():
            return answers
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            task_id = record.get("task_id")
            if isinstance(task_id, str):
                answers[task_id] = record
        return answers

    def _verdicts(self, run_dir: Path, oracle: str) -> dict[str, dict[str, Any]]:
        path = run_dir / "verdicts" / oracle / "verdicts.jsonl"
        verdicts: dict[str, dict[str, Any]] = {}
        if not path.exists():
            return verdicts
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            task_id = record.get("task_id")
            if isinstance(task_id, str):
                verdicts[task_id] = record
        return verdicts

    def _experiments(self) -> list[ExperimentOption]:
        grouped: dict[str, list[Path]] = {}
        for run_dir in self._run_dirs():
            metadata = self._run_metadata(run_dir)
            key = str(metadata.get("experiment", run_dir.name))
            grouped.setdefault(key, []).append(run_dir)

        options: list[ExperimentOption] = []
        for key, dirs in sorted(grouped.items(), reverse=True):
            answered = max(len(self._answers(path)) for path in dirs)
            options.append(ExperimentOption(
                key=key,
                name=key,
                runs=len(dirs),
                answered=answered,
                total=164,
            ))
        return options

    def _group_runs(self, experiment: str) -> list[RunOption]:
        options: list[RunOption] = []
        for run_dir in self._run_dirs():
            metadata = self._run_metadata(run_dir)
            if metadata.get("experiment") != experiment:
                continue
            answers = self._answers(run_dir)
            tasks = int(metadata.get("tasks", {}).get("total", 164)) if isinstance(metadata.get("tasks"), dict) else 164
            answered = len(answers)
            state = "complete" if answered >= tasks else "partial" if answered else "empty"
            options.append(RunOption(
                key=run_dir.name,
                label=run_dir.name,
                state=state,
                answered=answered,
                total=tasks,
                source=metadata.get("source", "generated"),
            ))
        return options

    def _provenance(self, experiment: str, run_id: str) -> Provenance:
        run_dir = RUNS_DIRECTORY / run_id
        metadata = self._run_metadata(run_dir)
        answers = self._answers(run_dir)
        registry: dict[str, Any] = {}
        with (BACKEND_DIRECTORY / "registry.toml").open("rb") as stream:
            registry = tomllib.load(stream)
        entry = registry.get(experiment, {})

        reported: dict[tuple[str, str], int] = {}
        for answer in answers.values():
            final = answer.get("final")
            if isinstance(final, dict):
                provider = str(final.get("reported_provider") or "not reported")
                model = str(final.get("reported_model") or "not reported")
            else:
                provider = "not reported"
                model = str(answer.get("body", {}).get("model", "not reported") if isinstance(answer.get("body"), dict) else "not reported")
            reported[(provider, model)] = reported.get((provider, model), 0) + 1

        sampling = [
            SentField(name=name, value=json.dumps(value, ensure_ascii=False))
            for name, value in entry.get("sampling", {}).items()
        ]
        declared = entry.get("declared", {})
        return Provenance(
            declared_repo=declared.get("repo"),
            declared_revision=declared.get("revision"),
            route=str(entry.get("route", metadata.get("source", "imported"))),
            model_id=str(entry.get("model", experiment)),
            routing=json.dumps(entry["routing"], ensure_ascii=False) if "routing" in entry else None,
            reported=[ReportedCount(provider=p, model=m, answers=c) for (p, m), c in reported.items()],
            mixed=len(reported) > 1,
            thinking=entry.get("thinking", "unavailable"),
            sampling=sampling,
            not_sent=None,
            runs=len(self._group_runs(experiment)),
            distinct_answer_sets=len(self._group_runs(experiment)),
            generation_identity=str(metadata.get("generation_identity", {}).get("hash", run_id)),
            prompt_set=None,
            check=None,
        )

    def _side(self, side: Side, run_id: str | None) -> SideView:
        experiment = self.left_key if side == "left" else self.right_key
        if experiment is None:
            return SideView(side=side, experiment=None, run=None, runs=[], provenance=None, scores=[], truncated=0, notices=[])
        run_options = self._group_runs(experiment)
        if run_id is None and run_options:
            run_id = run_options[0].key
        if run_id is None:
            return SideView(side=side, experiment=experiment, run=None, runs=run_options, provenance=None, scores=[], truncated=0, notices=["No run is stored."])

        run_dir = RUNS_DIRECTORY / run_id
        answers = self._answers(run_dir)
        truncated = sum(1 for answer in answers.values() if _answer_status(answer) == "length")
        return SideView(
            side=side,
            experiment=experiment,
            run=run_id,
            runs=run_options,
            provenance=self._provenance(experiment, run_id),
            scores=[],
            truncated=truncated,
            notices=[] if len(answers) == 164 else [f"Partial run: {len(answers)} of 164 tasks answered."],
        )

    def view_model(self) -> ComparisonViewModel:
        experiments = self._experiments()
        if self.left_key is None and experiments:
            for preferred in ("nemotron-nvidia-build-greedy", "echo", "gpt-4-temp-0"):
                if any(option.key == preferred for option in experiments):
                    self.left_key = preferred
                    break
        if self.right_key is None and experiments:
            for preferred in ("gpt-4-temp-0", "nemotron-nvidia-build-greedy", "echo"):
                if any(option.key == preferred for option in experiments):
                    if preferred != self.left_key:
                        self.right_key = preferred
                        break

        left = self._side("left", self.left_run)
        right = self._side("right", self.right_run)

        task_ids = [f"HumanEval/{index}" for index in range(164)]
        task_rows: list[TaskRow] = []
        left_answers = self._answers(RUNS_DIRECTORY / left.run) if left.run else {}
        right_answers = self._answers(RUNS_DIRECTORY / right.run) if right.run else {}
        left_base = self._verdicts(RUNS_DIRECTORY / left.run, "base") if left.run else {}
        right_base = self._verdicts(RUNS_DIRECTORY / right.run, "base") if right.run else {}
        left_plus = self._verdicts(RUNS_DIRECTORY / left.run, "plus") if left.run else {}
        right_plus = self._verdicts(RUNS_DIRECTORY / right.run, "plus") if right.run else {}

        for task_id in task_ids:
            left_cells = []
            right_cells = []
            for oracle, verdicts in (("base", left_base), ("plus", left_plus)):
                verdict = verdicts.get(task_id)
                left_cells.append(VerdictCell(oracle=oracle, status=verdict.get("status", "not_graded") if verdict else "not_graded", cause=verdict.get("cause") if verdict and verdict.get("status") != "not_graded" and verdict.get("cause") != "missing" else None))
            for oracle, verdicts in (("base", right_base), ("plus", right_plus)):
                verdict = verdicts.get(task_id)
                right_cells.append(VerdictCell(oracle=oracle, status=verdict.get("status", "not_graded") if verdict else "not_graded", cause=verdict.get("cause") if verdict and verdict.get("status") != "not_graded" and verdict.get("cause") != "missing" else None))
            task_rows.append(TaskRow(task_id=task_id, left=left_cells, right=right_cells, shared=task_id in left_answers and task_id in right_answers, same_prompt=None))

        for side_view, own_answers, own_base, own_plus in (
            (left, left_answers, left_base, left_plus),
            (right, right_answers, right_base, right_plus),
        ):
            other_answers = right_answers if side_view is left else left_answers
            scores = []
            for oracle, own_verdicts, other_verdicts in (
                ("base", own_base, right_base if side_view is left else left_base),
                ("plus", own_plus, right_plus if side_view is left else left_plus),
            ):
                shared = set(own_answers).intersection(other_answers)
                passed = 0
                denominator = 0
                excluded: list[str] = []
                for task_id in sorted(shared):
                    own = own_verdicts.get(task_id)
                    other = other_verdicts.get(task_id)
                    if not own or not other:
                        continue
                    if own.get("status") == "excluded" or other.get("status") == "excluded":
                        excluded.append(task_id)
                    elif own.get("status") in ("passed", "failed") and other.get("status") in ("passed", "failed"):
                        denominator += 1
                        if own.get("status") == "passed":
                            passed += 1
                scores.append(Score(
                    oracle=oracle,
                    passed=passed,
                    denominator=denominator,
                    pass_at_1=(passed / denominator if denominator else None),
                    excluded=excluded,
                    verdict_identity=side_view.run,
                ))
            side_view.scores = scores

        return ComparisonViewModel(title="HumanEval+ comparison", notice=None, store=StoreView(path=str(RUNS_DIRECTORY), read_at=_now()), experiments=experiments, left=left, right=right, comparable=bool(left.run and right.run), comparison_note=None, tasks=task_rows, task=None)

    def select_experiment(self, side: Side, key: str) -> ComparisonViewModel:
        if not any(option.key == key for option in self._experiments()):
            raise CommandError(f"unknown experiment: {key}")
        if side == "left":
            self.left_key, self.left_run = key, None
        else:
            self.right_key, self.right_run = key, None
        return self.view_model()

    def select_run(self, side: Side, key: str) -> ComparisonViewModel:
        if side == "left":
            self.left_run = key
        else:
            self.right_run = key
        return self.view_model()

    def select_task(self, task_id: str) -> ComparisonViewModel:
        self.selected_task = task_id
        model = self.view_model()
        left = model.left
        right = model.right
        prompt = None
        try:
            with gzip.open(DOWNLOADS_DIRECTORY / "HumanEvalPlus.jsonl.gz", "rt", encoding="utf-8") as stream:
                for line in stream:
                    record = json.loads(line)
                    if record.get("task_id") == task_id:
                        prompt = record.get("prompt")
                        break
        except (OSError, json.JSONDecodeError):
            pass

        def side_detail(side_view: SideView) -> TaskSide:
            if side_view.run is None:
                return TaskSide(input=None, output=None, verdicts=[])
            answer = self._answers(RUNS_DIRECTORY / side_view.run).get(task_id)
            if answer is None:
                return TaskSide(input=None, output=None, verdicts=[])
            request = answer.get("request")
            input_view = None
            if isinstance(request, dict):
                messages = [MessageView(role=m["role"], content=m["content"]) for m in request.get("messages", []) if isinstance(m, dict)]
                sent = [SentField(name=k, value=json.dumps(v, ensure_ascii=False)) for k, v in request.items() if k not in ("messages", "model")]
                input_view = InputView(messages=messages, sent=sent, prompt_tokens=None, note="Exact provider request as sent; no response headers or key included.")
            final = answer.get("final") if isinstance(answer.get("final"), dict) else {}
            status = _answer_status(answer)
            content = _answer_content(answer)
            usage = final.get("usage") if isinstance(final, dict) else None
            completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
            output = OutputView(status=status, content=content, reasoning=final.get("reasoning"), reasoning_field=final.get("reasoning_field"), code=extract_code(content), finish_reason=final.get("finish_reason") if isinstance(final, dict) else answer.get("finish_reason"), completion_tokens=completion_tokens, attempts=len(answer.get("attempts", [])))
            verdicts = []
            for oracle in ("base", "plus"):
                verdict = self._verdicts(RUNS_DIRECTORY / side_view.run, oracle).get(task_id)
                if verdict:
                    cause = verdict.get("cause") if verdict.get("cause") in OWNER else None
                    verdicts.append(VerdictView(oracle=oracle, status=verdict.get("status", "not_graded"), cause=cause, owner=OWNER.get(cause) if cause in OWNER else None, seconds=verdict.get("seconds"), limit_seconds=30.0, runner=EXTRACTOR_VERSION, detail=verdict.get("detail", "")))
            return TaskSide(input=input_view, output=output, verdicts=verdicts)

        position = int(task_id.split("/")[-1]) + 1
        model.task = TaskDetail(task_id=task_id, prompt=prompt, position=position, count=164, left=side_detail(left), right=side_detail(right))
        return model

    def check(self, side: Side) -> ComparisonViewModel:
        raise CommandError("Check is not implemented; it is a menu item and can be added later.")
