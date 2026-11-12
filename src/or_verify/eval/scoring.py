"""Classify each sample into exactly one outcome, checked in a fixed order.

Order (the first that applies wins):

1. ``truncated``      the model hit its token limit before closing the code block
2. ``no_code``        no fenced code block in the answer
3. ``syntax_error``   the code does not parse (checked with ``ast.parse``, which never
                      executes anything, so it is safe to do in the harness process)
4. ``timeout``        killed at the wall-clock limit
5. ``killed``         killed by a signal before the limit (in practice: memory)
6. ``runtime_error``  uncaught exception or non-zero exit, even if a RESULT was printed
                      first: a program must run cleanly to count
7. ``no_result``      ran cleanly but printed no valid ``RESULT`` line
8. ``infeasible`` / ``unbounded``  the program says so but the reference has an optimum
9. ``wrong_objective``  an optimum that does not match the reference (or a claimed
                      optimum where the reference says infeasible)
10. ``correct``

References marked infeasible ("No Best Solution" in NL4OPT) accept either
"infeasible" or "unbounded": the source does not say which one it means.

Objective match: ``|pred - ref| / (|ref| + 1) < tol`` -- relative for large values,
absolute for values near zero. It is the formula used by OptiMind's evaluation, so
results at tol=1e-6 are comparable with theirs. Our primary tolerance is 1e-4: it is the
default relative MIP gap of HiGHS and Gurobi (so a correct model solved to default
"optimality" can differ from an exactly solved reference by that much), and several
references are given to only 4-5 significant digits.
"""

import ast
from enum import StrEnum

from or_verify.eval.extract import Result, extract_code, parse_result
from or_verify.eval.sandbox import Execution

PRIMARY_TOLERANCE = 1e-4


class Outcome(StrEnum):
    TRUNCATED = "truncated"
    NO_CODE = "no_code"
    SYNTAX_ERROR = "syntax_error"
    TIMEOUT = "timeout"
    KILLED = "killed"
    RUNTIME_ERROR = "runtime_error"
    NO_RESULT = "no_result"
    INFEASIBLE = "infeasible"
    UNBOUNDED = "unbounded"
    WRONG_OBJECTIVE = "wrong_objective"
    CORRECT = "correct"


def objective_matches(pred: float, ref: float, tol: float = PRIMARY_TOLERANCE) -> bool:
    return abs(pred - ref) / (abs(ref) + 1) < tol


def pre_execution_outcome(completion: str, finish_reason: str | None) -> Outcome | None:
    """Outcomes decided without running anything; None means the code should be run."""
    code = extract_code(completion)
    if code is None:
        return Outcome.TRUNCATED if finish_reason == "length" else Outcome.NO_CODE
    try:
        ast.parse(code)
    except (SyntaxError, ValueError):  # ValueError: source contains null bytes
        return Outcome.SYNTAX_ERROR
    return None


def execution_outcome(
    execution: Execution, reference: float | None, tol: float = PRIMARY_TOLERANCE
) -> Outcome:
    if execution.timed_out:
        return Outcome.TIMEOUT
    if execution.killed:
        return Outcome.KILLED
    if execution.runner_status != "ok" or execution.exit_code != 0:
        return Outcome.RUNTIME_ERROR
    result = parse_result(execution.stdout)
    if result is None:
        return Outcome.NO_RESULT
    return result_outcome(result, reference, tol)


def result_outcome(result: Result, reference: float | None, tol: float) -> Outcome:
    if reference is None:
        if result.status in ("infeasible", "unbounded"):
            return Outcome.CORRECT
        return Outcome.WRONG_OBJECTIVE
    if result.status == "infeasible":
        return Outcome.INFEASIBLE
    if result.status == "unbounded":
        return Outcome.UNBOUNDED
    assert result.objective is not None
    return (
        Outcome.CORRECT
        if objective_matches(result.objective, reference, tol)
        else (Outcome.WRONG_OBJECTIVE)
    )
