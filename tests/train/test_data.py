from typing import Any

from or_verify.eval import multi_instance
from or_verify.eval.datasets import Problem
from or_verify.eval.multi_instance import build_problems
from or_verify.train.data import build_examples, build_multi_examples, select, subsample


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


def test_select_accepts_the_requested_outcomes() -> None:
    records = [
        _record("m/0", "robust one", outcome="robust"),
        _record("m/0", "coincidental one", outcome="coincidental"),
        _record("m/1", "wrong one", outcome="wrong"),
    ]
    robust = select(records, accept=["robust"])
    base_correct = select(records, accept=["robust", "coincidental"])
    assert [r["completion"] for r in robust] == ["robust one"]
    assert sorted(r["completion"] for r in base_correct) == ["coincidental one", "robust one"]
    assert select(records) == []  # the benchmark default accepts only "correct"


def test_subsample_is_seeded_ordered_and_bounded() -> None:
    records = [_record(f"p/{i}", str(i)) for i in range(10)]
    a, b = subsample(records, 4, seed=0), subsample(records, 4, seed=0)
    assert a == b and len(a) == 4
    assert [r["problem_id"] for r in a] == sorted(
        (r["problem_id"] for r in a), key=lambda x: int(x[2:])
    )
    assert subsample(records, 50) == records


def test_multi_examples_use_the_multi_instance_prompt_and_data() -> None:
    problem = build_problems(["production"], per_family=1, k=1, seed=0)[0]
    record = _record(problem.id, "```python\ndef solve(data): ...\n```", outcome="robust")
    (example,) = build_multi_examples([record], [problem])
    system, user, assistant = example.messages
    assert system["content"] == multi_instance.SYSTEMS[multi_instance.PROMPT_VERSION]
    assert problem.text in user["content"] and "Data structure:" in user["content"]
    assert assistant["content"] == record["completion"]
    (v2,) = build_multi_examples([record], [problem], "v2")
    assert v2.messages[0]["content"] == multi_instance.SYSTEMS["v2"]
