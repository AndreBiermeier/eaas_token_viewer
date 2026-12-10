"""Build the comparison page's view model from locally saved runs."""

from collections import Counter
from datetime import UTC, datetime

from token_viewer.humaneval.controller import CommandError, ComparisonController
from token_viewer.humaneval.store import (
    ECHO_RUN,
    SHARED_RUN,
    RunStore,
    StoredRun,
    StoreSnapshot,
)
from token_viewer.humaneval.verdicts import SavedVerdict, VerdictBatch, VerdictStore
from token_viewer.humaneval.view_models import (
    ComparisonViewModel,
    ExperimentOption,
    InputView,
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
from token_viewer.humaneval.vocabulary import OWNER, Oracle, RunState, Side

_ORACLES: tuple[Oracle, ...] = ("base", "plus")


class StoreComparisonController(ComparisonController):
    """Keep the page's selections and read fresh runs on each command."""

    def __init__(self, store: RunStore) -> None:
        """Start with the default comparison and defer the first disk read."""
        self._store = store
        self._selection: dict[Side, str] = {}
        self._task_id: str | None = None

    def view_model(self) -> ComparisonViewModel:
        """Show the current store and selections."""
        return self._view(self._store.read())

    def select_experiment(self, side: Side, key: str) -> ComparisonViewModel:
        """Select an experiment and its saved run on one side."""
        snapshot = self._store.read()
        if key not in snapshot.runs:
            raise CommandError(f"There is no saved experiment {key!r}.")
        self._selection[side] = key
        return self._view(snapshot)

    def select_run(self, side: Side, key: str) -> ComparisonViewModel:
        """Select the saved run of the experiment on this side."""
        snapshot = self._store.read()
        run = self._selected_runs(snapshot)[side]
        if run is None or run.key != key:
            raise CommandError(f"The selected experiment has no run {key!r}.")
        self._selection[side] = key
        return self._view(snapshot)

    def select_task(self, task_id: str) -> ComparisonViewModel:
        """Select a benchmark task for both sides."""
        snapshot = self._store.read()
        if task_id not in snapshot.task_ids:
            raise CommandError(f"There is no task {task_id!r} in the comparison.")
        self._task_id = task_id
        return self._view(snapshot)

    def check(self, side: Side) -> ComparisonViewModel:
        """Refuse the optional remote checkpoint check."""
        raise CommandError("The Check menu item is unavailable for saved runs.")

    def _selected_runs(self, snapshot: StoreSnapshot) -> dict[Side, StoredRun | None]:
        """Resolve each side's selection, filling empty sides with available runs."""
        left = snapshot.runs.get(self._selection.get("left", ECHO_RUN))
        right = snapshot.runs.get(self._selection.get("right", SHARED_RUN))
        selected_keys = {run.key for run in (left, right) if run is not None}
        available = iter(
            run for run in snapshot.runs.values() if run.key not in selected_keys
        )
        return {
            "left": left or next(available, None),
            "right": right or next(available, None),
        }

    def _view(self, snapshot: StoreSnapshot) -> ComparisonViewModel:
        """Build the page's view model from one snapshot and the current selections."""
        selected = self._selected_runs(snapshot)
        left, right = selected["left"], selected["right"]
        notices = snapshot.notices.copy()
        left_verdicts = self._read_verdicts(left, notices)
        right_verdicts = self._read_verdicts(right, notices)
        left_scores, right_scores = _shared_scores(
            left_verdicts, right_verdicts, notices
        )
        tasks = [
            TaskRow(
                task_id=task_id,
                left=_verdict_cells(left_verdicts, task_id),
                right=_verdict_cells(right_verdicts, task_id),
                shared=_has_answer(left, task_id) and _has_answer(right, task_id),
                same_prompt=None,
            )
            for task_id in snapshot.task_ids
        ]
        comparable = any(task.shared for task in tasks)
        comparison_note = (
            "Answers are paired by task ID. Original prompt equality is unknown."
            if comparable
            else "Choose two runs with answers to the same tasks."
        )
        if not snapshot.runs:
            notices.append(
                "Generate echo answers or import the EvalPlus archive to get started."
            )

        task_id = self._task_id
        if task_id not in snapshot.task_ids:
            task_id = next(iter(snapshot.task_ids), None)
        return ComparisonViewModel(
            title="HumanEval+ comparison",
            notice=" ".join(notices) or None,
            store=StoreView(
                path=str(self._store.path), read_at=datetime.now(UTC).isoformat()
            ),
            experiments=[
                ExperimentOption(
                    key=run.key,
                    name=_experiment_name(run),
                    runs=1,
                    answered=run.answered,
                    total=snapshot.total,
                )
                for run in snapshot.runs.values()
            ],
            left=_side_view("left", left, snapshot.total, left_scores),
            right=_side_view("right", right, snapshot.total, right_scores),
            comparable=comparable,
            comparison_note=comparison_note,
            tasks=tasks,
            task=None
            if task_id is None
            else TaskDetail(
                task_id=task_id,
                prompt=snapshot.prompts.get(task_id),
                position=snapshot.task_ids.index(task_id) + 1,
                count=len(snapshot.task_ids),
                left=_task_side(left, task_id, left_verdicts),
                right=_task_side(right, task_id, right_verdicts),
            ),
        )

    def _read_verdicts(
        self, run: StoredRun | None, notices: list[str]
    ) -> dict[Oracle, VerdictBatch]:
        """Read a run's current verdicts while keeping its answers usable on error."""
        if run is None:
            return {}
        try:
            return VerdictStore(self._store.path / run.key).read().for_run(run)
        except (OSError, ValueError):
            notices.append(f"Could not read the saved verdicts for {run.key!r}.")
            return {}


def _experiment_name(run: StoredRun) -> str:
    """Label an experiment using its source and recorded model name."""
    if run.route is not None:
        return f"{run.model_id} ({run.route})"
    if run.source == "generated":
        return "Echo (reference solution)"
    return f"{run.model_id} (EvalPlus)" if run.model_id != "unrecorded" else run.key


def _side_view(
    side: Side, run: StoredRun | None, total: int, scores: list[Score]
) -> SideView:
    """Build a side's run summary, including its answer count and provenance."""
    if run is None:
        return SideView(
            side=side,
            experiment=None,
            run=None,
            runs=[],
            provenance=None,
            scores=[],
            truncated=0,
            notices=[],
        )

    answered = run.answered
    state: RunState = "empty"
    if answered:
        state = "complete" if answered == total else "partial"
    option = RunOption(
        key=run.key,
        label=run.key,
        state=state,
        answered=answered,
        total=total,
        source=run.source,
    )
    return SideView(
        side=side,
        experiment=run.key,
        run=run.key,
        runs=[option],
        provenance=_provenance(run),
        scores=scores,
        truncated=sum(answer.status == "length" for answer in run.answers.values()),
        notices=["Original requests are unrecorded in the EvalPlus archive."]
        if run.source == "imported"
        else [],
    )


def _provenance(run: StoredRun) -> Provenance:
    """Combine the run metadata with provider and model counts from its answers."""
    counts = Counter(
        (
            answer.reported_provider or "unrecorded",
            answer.reported_model or "unrecorded",
        )
        for answer in run.answers.values()
        if answer.reported_provider or answer.reported_model
    )
    return Provenance(
        declared_repo=None,
        declared_revision=None,
        route=run.route or ("echo" if run.source == "generated" else "EvalPlus import"),
        model_id=run.model_id,
        routing=None,
        reported=[
            ReportedCount(provider=provider, model=model, answers=count)
            for (provider, model), count in sorted(counts.items())
        ],
        mixed=len(counts) > 1,
        thinking=run.thinking,
        sampling=[]
        if run.temperature is None
        else [SentField(name="temperature", value=run.temperature)],
        not_sent=None,
        runs=1,
        distinct_answer_sets=1,
        generation_identity="unrecorded",
        prompt_set=None,
        check=None,
    )


def _has_answer(run: StoredRun | None, task_id: str) -> bool:
    """Check whether the run has a final answer for the task."""
    answer = run.answers.get(task_id) if run is not None else None
    return answer is not None and answer.has_answer


def _shared_scores(
    left: dict[Oracle, VerdictBatch],
    right: dict[Oracle, VerdictBatch],
    notices: list[str],
) -> tuple[list[Score], list[Score]]:
    """Score each oracle on the same graded tasks and settings on both sides."""
    left_scores: list[Score] = []
    right_scores: list[Score] = []
    for oracle in _ORACLES:
        left_batch, right_batch = left.get(oracle), right.get(oracle)
        if left_batch is None or right_batch is None:
            continue
        if left_batch.identity.settings != right_batch.identity.settings:
            notices.append(
                f"Grade both runs with the same {oracle} settings to compare scores."
            )
            continue

        shared = left_batch.results.keys() & right_batch.results.keys()
        graded = [
            task_id
            for task_id in shared
            if left_batch.results[task_id].graded
            and right_batch.results[task_id].graded
        ]
        excluded = sorted(
            task_id
            for task_id in shared
            if (
                left_batch.results[task_id].status == "excluded"
                or right_batch.results[task_id].status == "excluded"
            )
        )
        for batch, scores in ((left_batch, left_scores), (right_batch, right_scores)):
            passed = sum(
                batch.results[task_id].status == "passed" for task_id in graded
            )
            scores.append(
                Score(
                    oracle=oracle,
                    passed=passed,
                    denominator=len(graded),
                    pass_at_1=passed / len(graded) if graded else None,
                    excluded=excluded,
                    verdict_identity=batch.identity.hash,
                )
            )
    return left_scores, right_scores


def _task_verdicts(
    batches: dict[Oracle, VerdictBatch], task_id: str
) -> dict[Oracle, SavedVerdict]:
    """Find the task's verdict in each active grading batch."""
    return {
        oracle: batch.results[task_id]
        for oracle, batch in batches.items()
        if task_id in batch.results
    }


def _verdict_cells(
    batches: dict[Oracle, VerdictBatch], task_id: str
) -> list[VerdictCell]:
    """Show one task-list cell per oracle, including suites awaiting grading."""
    saved = _task_verdicts(batches, task_id)
    return [
        VerdictCell(
            oracle=oracle, status=saved[oracle].status, cause=saved[oracle].cause
        )
        if oracle in saved
        else VerdictCell(oracle=oracle, status="not_graded", cause=None)
        for oracle in _ORACLES
    ]


def _task_side(
    run: StoredRun | None, task_id: str, batches: dict[Oracle, VerdictBatch]
) -> TaskSide:
    """Build the selected task's answer, extracted code, and saved verdicts."""
    saved = _task_verdicts(batches, task_id)
    verdicts = [
        _verdict_view(batches[oracle], saved[oracle])
        if oracle in saved
        else VerdictView(
            oracle=oracle,
            status="not_graded",
            cause=None,
            owner=None,
            seconds=None,
            limit_seconds=None,
            runner=None,
            detail="",
        )
        for oracle in _ORACLES
    ]
    if run is None or (answer := run.answers.get(task_id)) is None:
        return TaskSide(input=None, output=None, verdicts=verdicts)

    if run.route is not None:
        input_note = (
            f"Generated via {run.route}. The request is recorded in the run store."
        )
    elif run.source == "generated":
        input_note = "Echo used the benchmark prompt and reference solution locally."
    else:
        input_note = "Original request unrecorded in the EvalPlus archive."
    return TaskSide(
        input=InputView(
            messages=[],
            sent=[],
            prompt_tokens=None if answer.usage is None else answer.usage.prompt_tokens,
            note=input_note,
        ),
        output=OutputView(
            status=answer.status,
            content=answer.content,
            reasoning=answer.reasoning,
            reasoning_field=answer.reasoning_field,
            code=next(
                (saved[oracle].code for oracle in _ORACLES if oracle in saved), None
            ),
            finish_reason=answer.finish_reason,
            completion_tokens=None
            if answer.usage is None
            else answer.usage.completion_tokens,
            attempts=answer.attempts,
        ),
        verdicts=verdicts,
    )


def _verdict_view(batch: VerdictBatch, verdict: SavedVerdict) -> VerdictView:
    """Present the verdict with the settings that produced it."""
    settings = batch.identity.settings
    environment = settings.runner
    return VerdictView(
        oracle=batch.identity.oracle,
        status=verdict.status,
        cause=verdict.cause,
        owner=None if verdict.cause is None else OWNER[verdict.cause],
        seconds=verdict.seconds,
        limit_seconds=settings.timeout_seconds,
        runner=(
            f"{environment.runner_sha256[:12]} · Python {environment.python} · "
            f"NumPy {environment.numpy or 'unavailable'}"
        ),
        detail=verdict.detail,
    )
