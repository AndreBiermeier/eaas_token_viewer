"""Comparison controller backed by the local HumanEval run store."""

from __future__ import annotations

import gzip
import json
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from token_viewer.humaneval.controller import CommandError, ComparisonController
from token_viewer.humaneval.download import verify_file
from token_viewer.humaneval.generate import DATASET_FILE
from token_viewer.humaneval.view_models import (
    ComparisonViewModel,
    ExperimentOption,
    InputView,
    MessageView,
    OutputView,
    Provenance,
    ReportedCount,
    RunOption,
    SentField,
    SideView,
    StoreView,
    TaskDetail,
    TaskRow,
    TaskSide,
    VerdictCell,
    VerdictView,
)
from token_viewer.humaneval.vocabulary import (
    AnswerStatus,
    Oracle,
    RunSource,
    RunState,
    Side,
    Thinking,
)

SIDES: tuple[Side, Side] = ("left", "right")
ORACLES: tuple[Oracle, Oracle] = ("base", "plus")
ANSWERED_STATUSES = {"ok", "length", "empty"}
SAMPLING_FIELDS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "seed",
    "max_tokens",
)


class _StoreError(Exception):
    """The stored data cannot be used for a comparison."""


@dataclass(frozen=True)
class _StoredRun:
    manifest: dict[str, Any]
    answers: dict[str, dict[str, Any]]


# Model: reads persisted data and remembers only the page's current choices.
class _StoreComparison:
    """Model for the stored runs, dataset tasks and current page selections."""

    def __init__(self) -> None:
        """Model helper: initialize empty data and default left/right selections."""
        self.store_path = Path("runs")
        self.experiment: dict[Side, str | None] = {"left": None, "right": None}
        self.run: dict[Side, str | None] = {"left": None, "right": None}
        self.task: str | None = None
        self.experiments: dict[str, list[_StoredRun]] = {}
        self.tasks: dict[str, dict[str, Any]] = {}

    def refresh(self) -> None:
        """Model method: reload the dataset and runs, preserving valid selections.

        First refresh the tasks and run groups from disk. Then keep each side's
        current experiment/run if it still exists; otherwise choose a default
        experiment and its first run. Finally keep the selected task if present,
        or select the dataset's first task.
        """
        self.tasks = self._read_tasks()
        self.experiments = self._read_runs()
        for side in SIDES:
            if self.experiment[side] not in self.experiments:
                self.experiment[side] = self._default_experiment(side)
            runs = self.experiments.get(self.experiment[side] or "", [])
            run_ids = [str(run.manifest["run_id"]) for run in runs]
            if self.run[side] not in run_ids:
                self.run[side] = run_ids[0] if run_ids else None
        if self.task not in self.tasks:
            self.task = next(iter(self.tasks), None)

    def choose_experiment(self, side: Side, key: str) -> None:
        """Model method: select an existing experiment and its first stored run.

        Reject unknown keys before changing state. On success, update the side's
        experiment and select the first run in that experiment, if it has one.
        """
        if key not in self.experiments:
            raise _StoreError(f"There is no experiment {key!r}.")
        self.experiment[side] = key
        runs = self.experiments[key]
        self.run[side] = str(runs[0].manifest["run_id"]) if runs else None

    def choose_run(self, side: Side, key: str) -> None:
        """Model method: select a run only if it belongs to this side's experiment.

        Search the current experiment's runs first; reject an unrelated or
        unknown run without changing the selected run.
        """
        if not any(
            run.manifest["run_id"] == key
            for run in self.experiments.get(self.experiment[side] or "", [])
        ):
            raise _StoreError(f"The selected experiment has no run {key!r}.")
        self.run[side] = key

    def choose_task(self, task_id: str) -> None:
        """Model method: select a known dataset task, refusing unknown task ids."""
        if task_id not in self.tasks:
            raise _StoreError(f"There is no task {task_id!r}.")
        self.task = task_id

    def selected_run(self, side: Side) -> _StoredRun | None:
        """Model helper: find the run selected by this side's experiment and id."""
        key = self.experiment[side]
        run_id = self.run[side]
        return next(
            (
                run
                for run in self.experiments.get(key or "", [])
                if run.manifest["run_id"] == run_id
            ),
            None,
        )

    def _default_experiment(self, side: Side) -> str | None:
        """Model helper: prefer Echo left and imported data right.

        If the preferred kind is unavailable, choose an experiment not already
        shown on the opposite side; if there is none, reuse that side's choice.
        """
        for key, runs in self.experiments.items():
            if side == "left" and any(
                run.manifest["generation_identity"]["fields"].get("experiment")
                == "echo"
                for run in runs
            ):
                return key
            if side == "right" and any(
                run.manifest["source"] == "imported" for run in runs
            ):
                return key
        other = self.experiment["right" if side == "left" else "left"]
        return next((key for key in self.experiments if key != other), other)

    def _read_tasks(self) -> dict[str, dict[str, Any]]:
        """Model helper: load tasks only from the verified, pinned dataset.

        Read the expected file size and hash from sources.toml. A missing
        download gives an empty task list; a present file must pass verification
        before it is decompressed. Validate task ids and prompts and reject
        duplicate ids so later selections are unambiguous.
        """
        with Path("sources.toml").open("rb") as file:
            sources = tomllib.load(file)
        source = next(
            (
                item
                for item in sources["humanevalplus"]["files"]
                if item["file"] == DATASET_FILE
            ),
            None,
        )
        if source is None:
            raise _StoreError(f"{DATASET_FILE} is not pinned in sources.toml")
        dataset_path = Path("downloads") / DATASET_FILE
        if not dataset_path.is_file():
            return {}
        # Never parse a dataset unless it matches the pinned size and checksum.
        verify_file(dataset_path, int(source["bytes"]), str(source["sha256"]))
        with gzip.open(dataset_path, "rt", encoding="utf-8") as file:
            tasks = [json.loads(line) for line in file if line.strip()]
        result: dict[str, dict[str, Any]] = {}
        for task in tasks:
            task_id, prompt = task.get("task_id"), task.get("prompt")
            if not isinstance(task_id, str) or not isinstance(prompt, str):
                raise _StoreError("dataset contains an invalid task")
            if task_id in result:
                raise _StoreError(f"dataset contains duplicate task id {task_id!r}")
            result[task_id] = task
        return result

    def _read_runs(self) -> dict[str, list[_StoredRun]]:
        """Model helper: load valid run manifests and answer records from disk.

        Each run folder contributes its manifest and per-task JSON files.
        Runs are grouped by the short generation identity, then ordered by
        creation time so the controller can offer stable experiment/run choices.
        """
        experiments: dict[str, list[_StoredRun]] = {}
        if not self.store_path.is_dir():
            return experiments
        for path in sorted(self.store_path.glob("*/run.json")):
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise _StoreError(f"invalid run metadata: {path}")
            identity = manifest.get("generation_identity")
            if (
                manifest.get("format") != "eaas-humaneval-run"
                or not isinstance(identity, dict)
                or not isinstance(identity.get("short"), str)
            ):
                raise _StoreError(f"invalid run metadata: {path}")
            answers: dict[str, dict[str, Any]] = {}
            for answer_path in sorted((path.parent / "answers").glob("*.json")):
                answer = json.loads(answer_path.read_text(encoding="utf-8"))
                if (
                    not isinstance(answer, dict)
                    or not isinstance(answer.get("task_id"), str)
                    or not isinstance(answer.get("final"), dict)
                ):
                    raise _StoreError(f"invalid answer record: {answer_path}")
                answers[answer["task_id"]] = answer
            run = _StoredRun(manifest, answers)
            experiments.setdefault(identity["short"], []).append(run)
        # Keep run selection order predictable across refreshes.
        for runs in experiments.values():
            runs.sort(
                key=lambda run: (
                    run.manifest.get("created", ""),
                    run.manifest["run_id"],
                )
            )
        return experiments


# The controller translates model data into the view-model returned by the API.
class StoreComparisonController(ComparisonController):
    """Controller: implement page commands using the local HumanEval store model."""

    def __init__(self) -> None:
        """Controller initializer: create the model that holds store and selections."""
        self._model = _StoreComparison()

    def view_model(self) -> ComparisonViewModel:
        """Controller interface method: refresh data and return the page view-model.

        Refreshing on every request makes runs written by terminal commands
        visible without restarting the back end.
        """
        self._model.refresh()
        return self._build_view_model()

    def select_experiment(self, side: Side, key: str) -> ComparisonViewModel:
        """Controller interface method: choose an experiment and return the page.

        The shared command helper refreshes disk data, applies the model change,
        and translates a rejected choice into the API's CommandError.
        """
        return self._carry_out(lambda: self._model.choose_experiment(side, key))

    def select_run(self, side: Side, key: str) -> ComparisonViewModel:
        """Controller interface method: choose a run and return the updated page."""
        return self._carry_out(lambda: self._model.choose_run(side, key))

    def select_task(self, task_id: str) -> ComparisonViewModel:
        """Controller interface method: choose a task and return both sides' details."""
        return self._carry_out(lambda: self._model.choose_task(task_id))

    def check(self, side: Side) -> ComparisonViewModel:
        """Controller interface method: refuse Check until that optional feature exists.

        The base controller requires this command, but this milestone does not
        implement it, so report the refusal rather than pretending it succeeded.
        """
        raise CommandError("Check is not implemented yet.")

    def _carry_out(self, operation: Callable[[], None]) -> ComparisonViewModel:
        """Controller helper: refresh, apply one model command and build the page.

        Model refusals become user-facing CommandErrors; other exceptions are
        allowed to surface as bugs instead of being hidden.
        """
        self._model.refresh()
        try:
            operation()
        except _StoreError as error:
            raise CommandError(str(error)) from error
        return self._build_view_model()

    def _build_view_model(self) -> ComparisonViewModel:
        """Controller helper: map current model state into the complete API model.

        Build both side summaries, notices and task rows from the loaded data.
        The runs are comparable only when both exist and reference the same
        dataset hash; the selected task gets its detailed side-by-side view.
        """
        left, right = (self._side(side) for side in SIDES)
        task_ids = list(self._model.tasks)
        if not self._model.tasks:
            notice = "HumanEval+ data is missing; run `humaneval download` first."
        elif not self._model.experiments:
            notice = "No runs are stored yet; generate or import a run first."
        else:
            notice = None
        left_run = self._model.selected_run("left")
        right_run = self._model.selected_run("right")
        comparable = (
            left_run is not None
            and right_run is not None
            and left_run.manifest["dataset"].get("sha256")
            == right_run.manifest["dataset"].get("sha256")
        )
        comparison_note = None
        if left_run is not None and right_run is not None and not comparable:
            comparison_note = "The selected runs use different datasets."
        return ComparisonViewModel(
            title="HumanEval+ comparison",
            notice=notice,
            store=StoreView(
                path=str(self._model.store_path.resolve()),
                read_at=datetime.now().astimezone().isoformat(timespec="seconds"),
            ),
            experiments=[
                ExperimentOption(
                    key=key,
                    name=self._experiment_name(runs[0]),
                    runs=len(runs),
                    answered=max((self._answered(run) for run in runs), default=0),
                    total=self._total(runs[0]),
                )
                for key, runs in self._model.experiments.items()
            ],
            left=left,
            right=right,
            comparable=comparable,
            comparison_note=comparison_note,
            tasks=[self._row(task_id) for task_id in task_ids],
            task=(
                None
                if self._model.task is None
                else self._detail(self._model.task, task_ids)
            ),
        )

    def _side(self, side: Side) -> SideView:
        """Controller helper: build one side's run, provenance and status notices.

        Without a selected run, return an empty side model. Otherwise compute
        answer counts and truncations, attach provenance, and mark scores as
        empty because grading belongs to the next milestone.
        """
        key = self._model.experiment[side]
        run = self._model.selected_run(side)
        runs = self._model.experiments.get(key or "", [])
        if run is None:
            return SideView(
                side=side,
                experiment=key,
                run=None,
                runs=[self._run_option(item) for item in runs],
                provenance=None,
                scores=[],
                truncated=0,
                notices=["No run is available for this side."],
            )
        answered = self._answered(run)
        total = self._total(run)
        notices = ["This run has not been graded yet."]
        if answered < total:
            notices.append(f"{total - answered} tasks have no final answer.")
        return SideView(
            side=side,
            experiment=key,
            run=run.manifest["run_id"],
            runs=[self._run_option(item) for item in runs],
            provenance=self._provenance(run, runs),
            scores=[],
            truncated=sum(
                answer["final"]["status"] == "length" for answer in run.answers.values()
            ),
            notices=notices,
        )

    def _provenance(self, run: _StoredRun, runs: list[_StoredRun]) -> Provenance:
        """Controller helper: map stored declarations and measured data to provenance.

        Prefer settings in the generation identity's registry fields; imported
        runs instead use values declared by their archive. Reported provider/model
        counts come only from measured answers, not from assumptions.
        """
        manifest = run.manifest
        fields = manifest["generation_identity"]["fields"]
        registry = fields.get("registry", {})
        declared = manifest.get("provenance", {}).get("declared") or {}
        report_data = (
            manifest.get("provenance", {}).get("measured", {}).get("reported", [])
        )
        reported = [
            ReportedCount(
                provider=item["provider"],
                model=item["model"],
                answers=item["answers"],
            )
            for item in report_data
        ]
        sampling = registry.get("sampling", {})
        if not sampling:
            sampling = {
                name: declared[name]
                for name in (*SAMPLING_FIELDS, "greedy", "n_samples", "bs")
                if name in declared
            }
        registry_declared = registry.get("declared") or {}
        return Provenance(
            declared_repo=registry_declared.get("repo"),
            declared_revision=registry_declared.get("revision"),
            route=registry.get("route", "imported"),
            model_id=registry.get("model") or declared.get("model") or "unknown",
            routing=(
                json.dumps(registry["routing"], sort_keys=True)
                if "routing" in registry
                else None
            ),
            reported=reported,
            mixed=len(reported) > 1,
            thinking=cast(Thinking, registry.get("thinking", "unavailable")),
            sampling=[
                SentField(
                    name=name,
                    value=json.dumps(value, ensure_ascii=False, sort_keys=True),
                )
                for name, value in sampling.items()
            ],
            not_sent=None,
            runs=len(runs),
            distinct_answer_sets=self._distinct_answer_sets(runs),
            generation_identity=manifest["generation_identity"]["hash"],
            prompt_set=None,
            check=None,
        )

    def _row(self, task_id: str) -> TaskRow:
        """Controller helper: summarize one task's presence and prompt parity.

        Mark a task shared only when both selected runs have a final answer.
        Prompt equality is reported only when both records contain prompt hashes.
        Verdict cells remain not graded at this milestone.
        """
        left = self._answer("left", task_id)
        right = self._answer("right", task_id)
        left_hash = None if left is None else left.get("prompt_sha256")
        right_hash = None if right is None else right.get("prompt_sha256")
        return TaskRow(
            task_id=task_id,
            left=self._cells(),
            right=self._cells(),
            shared=all(
                answer is not None and answer["final"]["status"] in ANSWERED_STATUSES
                for answer in (left, right)
            ),
            same_prompt=(
                left_hash == right_hash
                if isinstance(left_hash, str) and isinstance(right_hash, str)
                else None
            ),
        )

    def _detail(self, task_id: str, task_ids: list[str]) -> TaskDetail:
        """Controller helper: combine the dataset prompt with both run-side details."""
        return TaskDetail(
            task_id=task_id,
            prompt=self._model.tasks[task_id]["prompt"],
            position=task_ids.index(task_id) + 1,
            count=len(task_ids),
            left=self._task_side("left", task_id),
            right=self._task_side("right", task_id),
        )

    def _task_side(self, side: Side, task_id: str) -> TaskSide:
        """Controller helper: map one stored answer to the page's input/output shape.

        Always create ungraded verdict placeholders. If there is no answer, return
        empty input/output; otherwise map recorded request, usage and final output.
        Imported records have no request, so their input note says that explicitly.
        """
        answer = self._answer(side, task_id)
        verdicts = [
            VerdictView(
                oracle=oracle,
                status="not_graded",
                cause=None,
                owner=None,
                seconds=None,
                limit_seconds=None,
                runner=None,
                detail="",
            )
            for oracle in ORACLES
        ]
        if answer is None:
            return TaskSide(input=None, output=None, verdicts=verdicts)

        final = answer["final"]
        request = answer.get("request")
        messages: list[MessageView] = []
        sent: list[SentField] = []
        note = "The imported archive did not record the request."
        if isinstance(request, dict):
            # Keep messages separate from the other request fields shown as settings.
            messages = [
                MessageView(role=message["role"], content=message["content"])
                for message in request.get("messages", [])
                if isinstance(message, dict)
                and isinstance(message.get("role"), str)
                and isinstance(message.get("content"), str)
            ]
            sent = [
                SentField(
                    name=name,
                    value=json.dumps(value, ensure_ascii=False, sort_keys=True),
                )
                for name, value in request.items()
                if name != "messages"
            ]
            note = "The recorded request."
        usage = final.get("usage")
        return TaskSide(
            input=InputView(
                messages=messages,
                sent=sent,
                prompt_tokens=(
                    usage.get("prompt_tokens") if isinstance(usage, dict) else None
                ),
                note=note,
            ),
            output=OutputView(
                status=cast(AnswerStatus, final["status"]),
                content=final.get("content"),
                reasoning=final.get("reasoning"),
                reasoning_field=final.get("reasoning_field"),
                code=None,
                finish_reason=final.get("finish_reason"),
                completion_tokens=(
                    usage.get("completion_tokens") if isinstance(usage, dict) else None
                ),
                attempts=len(answer.get("attempts", [])),
            ),
            verdicts=verdicts,
        )

    def _answer(self, side: Side, task_id: str) -> dict[str, Any] | None:
        """Controller helper: get this task's answer from the side's selected run."""
        run = self._model.selected_run(side)
        return None if run is None else run.answers.get(task_id)

    @staticmethod
    def _cells() -> list[VerdictCell]:
        """Controller helper: create the two ungraded task-list verdict cells."""
        return [
            VerdictCell(oracle=oracle, status="not_graded", cause=None)
            for oracle in ORACLES
        ]

    @staticmethod
    def _answered(run: _StoredRun) -> int:
        """Controller helper: count records with a final answer, including empty text.

        A status of ``ok``, ``length`` or ``empty`` means the run has a final
        response; ``error`` and missing records do not count as answered.
        """
        return sum(
            answer["final"]["status"] in ANSWERED_STATUSES
            for answer in run.answers.values()
        )

    def _total(self, run: _StoredRun) -> int:
        """Controller helper: prefer the verified dataset size, then the manifest.

        When the dataset is unavailable, fall back to the total recorded by the
        run so its selector can still show a meaningful count.
        """
        return len(self._model.tasks) or run.manifest["tasks"]["total"]

    @staticmethod
    def _run_option(run: _StoredRun) -> RunOption:
        """Controller helper: turn a stored run into a selectable run and its state."""
        answered = StoreComparisonController._answered(run)
        total = int(run.manifest["tasks"]["total"])
        state: RunState = (
            "complete" if answered == total else "partial" if answered else "empty"
        )
        return RunOption(
            key=run.manifest["run_id"],
            label=run.manifest["created"],
            state=state,
            answered=answered,
            total=total,
            source=cast(RunSource, run.manifest["source"]),
        )

    @staticmethod
    def _experiment_name(run: _StoredRun) -> str:
        """Controller helper: choose a readable name for the experiment.

        Prefer the registry's experiment key, then an imported model name, and
        finally the run id if neither source provides a name.
        """
        fields = run.manifest["generation_identity"]["fields"]
        return str(
            fields.get("experiment")
            or run.manifest.get("provenance", {}).get("declared", {}).get("model")
            or run.manifest["run_id"]
        )

    @staticmethod
    def _distinct_answer_sets(runs: list[_StoredRun]) -> int:
        """Controller helper: count unique task/status/content sets across runs."""
        answer_sets = {
            tuple(
                (
                    task_id,
                    answer["final"]["status"],
                    answer["final"].get("content"),
                )
                for task_id, answer in sorted(run.answers.items())
            )
            for run in runs
        }
        return len(answer_sets)
