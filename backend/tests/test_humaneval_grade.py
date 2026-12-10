"""Grading preparation selects the right tests and records exclusions."""

from token_viewer.humaneval.grade import OracleInput, prepare_grade_inputs
from token_viewer.humaneval.store import StoredAnswer, StoredRun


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
