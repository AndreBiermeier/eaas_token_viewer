"""Grading preparation selects the right tests and records exclusions."""

from unittest.mock import patch

from token_viewer.humaneval.grade import OracleInput, grade_answer, prepare_grade_inputs
from token_viewer.humaneval.store import StoredAnswer, StoredRun
from token_viewer.humaneval.verdicts import Verdict


def test_grade_inputs_keep_the_selected_suites_and_the_plus_exclusion() -> None:
    """Keep both suites for a regular task and exclude plus for HumanEval/32."""
    code = "def solve():\n    return 1\n"
    answer = StoredAnswer(status="ok", content=code)
    run = StoredRun(
        key="sample",
        source="imported",
        model_id="sample",
        answers={"HumanEval/0": answer, "HumanEval/32": answer},
    )
    base_test = "def check(candidate):\n    assert candidate() == 1\n"
    plus_test = "def check(candidate):\n    assert type(candidate()) is int\n"
    tasks = {
        task_id: {"entry_point": "solve", "prompt": "", "test": base_test}
        for task_id in run.answers
    }
    plus = {task_id: {"test": plus_test} for task_id in run.answers}

    regular, polynomial = prepare_grade_inputs(
        run, tasks, [], suites={"base": tasks, "plus": plus}
    )

    assert regular.code == code
    assert regular.tests == [
        OracleInput("base", base_test),
        OracleInput("plus", plus_test),
    ]
    assert polynomial.tests[0] == OracleInput("base", base_test)
    excluded = polynomial.tests[1]
    assert excluded.oracle == "plus"
    assert excluded.test_code is None
    assert excluded.exclusion is not None
    assert "zero leading coefficient" in excluded.exclusion


def test_grade_checks_complete_code_and_flags_code_cut_in_half() -> None:
    """Keep runnable code from length-limited answers and classify a partial program."""
    run = StoredRun(
        key="sample",
        source="generated",
        model_id="sample",
        answers={
            "HumanEval/0": StoredAnswer(status="length", content="def solve():"),
            "HumanEval/1": StoredAnswer(
                status="length", content="```python\ndef solve():\n    return 1\n```"
            ),
        },
    )
    tasks = {
        task_id: {
            "entry_point": "solve",
            "prompt": "",
            "test": "def check(candidate):\n    assert candidate() == 1\n",
        }
        for task_id in run.answers
    }

    incomplete, complete = prepare_grade_inputs(run, tasks, [], suites={"base": tasks})
    with patch(
        "token_viewer.humaneval.grade.run_test", return_value=Verdict(status="passed")
    ) as worker:
        assert grade_answer(incomplete, incomplete.tests[0]).cause == "cut_off"
        worker.assert_not_called()
        assert grade_answer(complete, complete.tests[0]).status == "passed"
        worker.assert_called_once()
        assert "return 1" in worker.call_args.kwargs["code"]
