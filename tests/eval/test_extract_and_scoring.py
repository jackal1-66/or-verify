import dataclasses
from typing import Any

import pytest

from or_verify.eval.extract import Result, extract_code, parse_result
from or_verify.eval.sandbox import Execution
from or_verify.eval.scoring import (
    Outcome,
    execution_outcome,
    objective_matches,
    pre_execution_outcome,
)

BASE = Execution(
    stdout="", stderr="", exit_code=0, timed_out=False, killed=False, seconds=0.1,
    runner_status="ok", solver_modules=("pyomo",),
)  # fmt: skip


def _execution(stdout: str = "", **overrides: Any) -> Execution:
    return dataclasses.replace(BASE, stdout=stdout, **overrides)


def test_extract_last_python_block() -> None:
    text = "Idea:\n```python\nx = 1\n```\nFull program:\n```python\nprint(2)\n```\n"
    assert extract_code(text) == "print(2)\n"


def test_extract_plain_fence_and_missing_block() -> None:
    assert extract_code("```\nprint(1)\n```") == "print(1)\n"
    assert extract_code("no code here") is None
    assert extract_code("```python\nprint(1)\n") is None  # never closed


@pytest.mark.parametrize(
    ("stdout", "expected"),
    [
        ('log\nRESULT {"status": "optimal", "objective": 36}\n', Result("optimal", 36.0)),
        ('RESULT {"status": "infeasible", "objective": null}', Result("infeasible", None)),
        (
            'RESULT {"status": "optimal", "objective": 1}\nRESULT {"status": "optimal", '
            '"objective": 2}',
            Result("optimal", 2.0),
        ),
        ('RESULT {"status": "optimal", "objective": "36"}', None),
        ('RESULT {"status": "optimal", "objective": true}', None),
        ('RESULT {"status": "optimal", "objective": NaN}', None),
        ('RESULT {"status": "feasible", "objective": 3}', None),
        ("RESULT 36", None),
        ("36\n", None),
    ],
)
def test_parse_result(stdout: str, expected: Result | None) -> None:
    assert parse_result(stdout) == expected


def test_tolerance_is_relative_for_large_and_absolute_near_zero() -> None:
    assert objective_matches(1_000_000.0, 1_000_050.0)  # 5e-5 relative
    assert not objective_matches(1_000_000.0, 1_000_200.0)
    assert objective_matches(0.00005, 0.0)
    assert not objective_matches(18.6943, 18.95657143)


def test_pre_execution_outcomes() -> None:
    assert pre_execution_outcome("```python\nprint(1\n```", "stop") == Outcome.SYNTAX_ERROR
    assert pre_execution_outcome("sorry", "stop") == Outcome.NO_CODE
    assert pre_execution_outcome("```python\nx = [", "length") == Outcome.TRUNCATED
    assert pre_execution_outcome("```python\nprint(1)\n```", "stop") is None


def test_execution_outcomes_in_priority_order() -> None:
    ok = 'RESULT {"status": "optimal", "objective": 36.0}'
    assert execution_outcome(_execution(ok), 36.0) == Outcome.CORRECT
    assert execution_outcome(_execution(ok), 40.0) == Outcome.WRONG_OBJECTIVE
    assert execution_outcome(_execution(ok, timed_out=True), 36.0) == Outcome.TIMEOUT
    assert execution_outcome(_execution(ok, killed=True), 36.0) == Outcome.KILLED
    crashed = _execution(ok, runner_status="exception", exit_code=1)
    assert execution_outcome(crashed, 36.0) == Outcome.RUNTIME_ERROR
    assert execution_outcome(_execution("36"), 36.0) == Outcome.NO_RESULT


def test_infeasible_references() -> None:
    infeasible = 'RESULT {"status": "infeasible", "objective": null}'
    unbounded = 'RESULT {"status": "unbounded", "objective": null}'
    optimal = 'RESULT {"status": "optimal", "objective": 1.0}'
    assert execution_outcome(_execution(infeasible), None) == Outcome.CORRECT
    assert execution_outcome(_execution(unbounded), None) == Outcome.CORRECT
    assert execution_outcome(_execution(optimal), None) == Outcome.WRONG_OBJECTIVE
    assert execution_outcome(_execution(infeasible), 5.0) == Outcome.INFEASIBLE
    assert execution_outcome(_execution(unbounded), 5.0) == Outcome.UNBOUNDED
