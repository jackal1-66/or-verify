from typing import Any

from or_verify.eval.datasets import Problem
from or_verify.train.data import build_examples, select


def _record(
    pid: str, completion: str, outcome: str = "correct", solver: bool = True
) -> dict[str, Any]:
    return {
        "problem_id": pid,
        "completion": completion,
        "outcome": outcome,
        "solver_modules": ["pyomo"] if solver else [],
    }


def test_select_applies_all_rules() -> None:
    records = [
        _record("p/0", "```python\nA\n```"),
        _record("p/0", "```python\nA   \n```"),  # duplicate after whitespace normalisation
        _record("p/0", "```python\nB\n```", outcome="wrong_objective"),
        _record("p/0", "```python\nC\n```", solver=False),  # printed the answer, no solver
        _record("p/1", "```python\nD\n```"),
    ] + [_record("p/2", f"```python\nE{i}\n```") for i in range(10)]
    chosen = select(records, max_per_problem=4)
    by_problem: dict[str, int] = {}
    for r in chosen:
        by_problem[r["problem_id"]] = by_problem.get(r["problem_id"], 0) + 1
    assert by_problem == {"p/0": 1, "p/1": 1, "p/2": 4}
    assert all(r["solver_modules"] for r in chosen)


def test_select_is_deterministic_for_a_seed() -> None:
    records = [_record("p/0", f"code {i}") for i in range(10)]
    assert select(records, 3, seed=1) == select(records, 3, seed=1)


def test_examples_reuse_the_evaluation_prompt() -> None:
    problem = Problem(id="p/0", question="Maximise profit ...", answer=1.0)
    (example,) = build_examples([_record("p/0", "```python\nprint(1)\n```")], [problem])
    roles = [m["role"] for m in example.messages]
    assert roles == ["system", "user", "assistant"]
    assert example.messages[1]["content"] == "Maximise profit ..."
