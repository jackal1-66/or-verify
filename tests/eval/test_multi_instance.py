import pytest

from or_verify.eval.backend import Completion
from or_verify.eval.multi_instance import (
    build_problems,
    instance_correct,
    parse_instances,
    score_sample,
    summarize,
)
from or_verify.eval.sandbox import Limits, ProcessSandbox
from or_verify.families import PILLS, PRODUCTION

SANDBOX = ProcessSandbox(Limits(wall_seconds=60))

PRODUCTION_LP = """```python
import pyomo.environ as pyo
def solve(data):
    m = pyo.ConcreteModel()
    m.x = pyo.Var(data["products"], domain=pyo.NonNegativeReals)
    m.c = pyo.ConstraintList()
    P = data["products"]
    for r in data["resources"]:
        m.c.add(sum(data["usage"][r][p] * m.x[p] for p in P) <= data["capacity"][r])
    profit = sum(data["profit"][p] * m.x[p] for p in P)
    m.o = pyo.Objective(expr=profit, sense=pyo.maximize)
    pyo.SolverFactory("appsi_highs").solve(m)
    return {"status": "optimal", "objective": pyo.value(m.o)}
```"""

PILLS_CONTINUOUS = """```python
import pyomo.environ as pyo
def solve(data):
    m = pyo.ConcreteModel()
    m.x = pyo.Var(data["items"], domain=pyo.NonNegativeReals)  # forgot: pills are whole
    m.c = pyo.ConstraintList()
    I = data["items"]
    for n in data["nutrients"]:
        m.c.add(sum(data["content"][n][i] * m.x[i] for i in I) >= data["requirement"][n])
    m.o = pyo.Objective(expr=sum(data["cost"][i] * m.x[i] for i in data["items"]))
    pyo.SolverFactory("appsi_highs").solve(m)
    return {"status": "optimal", "objective": pyo.value(m.o)}
```"""


def _problem(family_name: str, seed: int = 0):  # type: ignore[no-untyped-def]
    return build_problems([family_name], per_family=1, k=4, seed=seed)[0]


def test_correct_formulation_is_robust() -> None:
    record = score_sample(_problem("production"), Completion(PRODUCTION_LP, "stop"), SANDBOX)
    assert record["outcome"] == "robust"
    assert record["instance_correct"] == [True] * 5


def test_hard_coded_answer_is_caught_as_coincidental() -> None:
    problem = _problem("production")
    answer = problem.optima[0]
    hard_coded = (
        "```python\ndef solve(data):\n"
        f'    return {{"status": "optimal", "objective": {answer}}}\n```'
    )
    record = score_sample(problem, Completion(hard_coded, "stop"), SANDBOX)
    assert record["outcome"] == "coincidental"
    assert record["solver_modules"] == []


def test_continuous_model_of_an_integer_trap_is_coincidental() -> None:
    # Find a problem where a perturbation breaks LP integrality (most of them do).
    outcomes = {
        score_sample(_problem("pills", seed), Completion(PILLS_CONTINUOUS, "stop"), SANDBOX)[
            "outcome"
        ]
        for seed in range(3)
    }
    assert "coincidental" in outcomes
    assert "wrong" not in outcomes  # the base instance is a trap: it always passes


def test_missing_solve_crashes() -> None:
    record = score_sample(
        _problem("production"), Completion("```python\nx = 1\n```", "stop"), SANDBOX
    )
    assert record["outcome"] == "crash"
    assert record["instance_results"][0] is not None  # the driver reported a NameError
    assert "NameError" in record["instance_results"][0]["error"]


def test_parse_instances_takes_last_line_per_index_and_ignores_garbage() -> None:
    stdout = "\n".join([
        'ORV_INSTANCE {"i": 0, "status": "optimal", "objective": 1.0}',
        "noise",
        'ORV_INSTANCE {"i": 0, "status": "optimal", "objective": 2.0}',
        'ORV_INSTANCE {"i": 7, "status": "optimal", "objective": 3.0}',
        "ORV_INSTANCE not json",
    ])  # fmt: skip
    results = parse_instances(stdout, 2)
    assert results[0] is not None and results[0]["objective"] == 2.0
    assert results[1] is None


def test_problems_are_reproducible_and_optima_trusted() -> None:
    a = build_problems(["pills", "production"], per_family=2, k=2, seed=3)
    b = build_problems(["pills", "production"], per_family=2, k=2, seed=3)
    assert [p.instances for p in a] == [p.instances for p in b]
    for p in a:
        family = PILLS if p.family == "pills" else PRODUCTION
        assert p.optima == pytest.approx([family.optimum(d) for d in p.instances])


def test_summary_coincidence_rate() -> None:
    def rec(pid: str, outcome: str) -> dict[str, str]:
        return {"problem_id": pid, "family": "f", "outcome": outcome}

    records = [
        rec("f/0", "robust"),
        rec("f/0", "coincidental"),
        rec("f/1", "coincidental"),
        rec("f/1", "wrong"),
    ]
    s = summarize(records)["f"]
    assert s["coincidence_rate"] == pytest.approx(2 / 3)
    assert s["base_pass@1"]["mean"] == pytest.approx(0.75)
    assert s["robust_pass@1"]["mean"] == pytest.approx(0.25)


def test_instances_do_not_depend_on_family_order_and_wordings_share_data() -> None:
    a = build_problems(["pills", "production"], per_family=2, k=2, seed=0)
    b = build_problems(["production", "pills_implicit", "pills"], per_family=2, k=2, seed=0)
    by_id = {p.id: p for p in b}
    for p in a:
        assert by_id[p.id].instances == p.instances
    assert by_id["pills_implicit/0"].instances == by_id["pills/0"].instances
    assert by_id["pills_implicit/0"].text != by_id["pills/0"].text


COMMITMENTS_TEMPLATE = """```python
import pyomo.environ as pyo
def solve(data):
    m = pyo.ConcreteModel()
    P = data["products"]
    m.x = pyo.Var(P, bounds=lambda m, p: (data["commitment"][p], None))
    m.c = pyo.ConstraintList()
    for r in data["resources"]:
        m.c.add(sum(data["usage"][r][p] * m.x[p] for p in P) <= data["capacity"][r])
    m.o = pyo.Objective(expr=sum(data["profit"][p] * m.x[p] for p in P), sense=pyo.maximize)
{solve}
```"""

CHECKS_STATUS = """    res = pyo.SolverFactory("appsi_highs").solve(m, load_solutions=False)
    if res.solver.termination_condition == pyo.TerminationCondition.infeasible:
        return {"status": "infeasible", "objective": None}
    m.solutions.load_from(res)
    return {"status": "optimal", "objective": pyo.value(m.o)}"""

ASSUMES_OPTIMAL = """    pyo.SolverFactory("appsi_highs").solve(m)  # raises when infeasible
    return {"status": "optimal", "objective": pyo.value(m.o)}"""


def test_infeasible_instances_require_reporting_infeasibility() -> None:
    problem = _problem("commitments")
    assert sum(o is None for o in problem.optima) == 2
    assert problem.optima[0] is not None

    good = COMMITMENTS_TEMPLATE.format(solve=CHECKS_STATUS)
    record = score_sample(problem, Completion(good, "stop"), SANDBOX)
    assert record["outcome"] == "robust"

    # Same formulation, but it reads a solution the solver never found: right on every
    # feasible instance, and still not robust.
    naive = COMMITMENTS_TEMPLATE.format(solve=ASSUMES_OPTIMAL)
    record = score_sample(problem, Completion(naive, "stop"), SANDBOX)
    assert record["outcome"] == "coincidental"
    for result, optimum, ok in zip(
        record["instance_results"], problem.optima, record["instance_correct"], strict=True
    ):
        assert ok == (optimum is not None)
        if optimum is None:
            assert "error" in result


def test_unbounded_is_not_accepted_for_a_known_infeasible_instance() -> None:
    assert not instance_correct({"i": 1, "status": "unbounded", "objective": None}, None, 1e-4)
    assert instance_correct({"i": 1, "status": "infeasible", "objective": None}, None, 1e-4)


def test_program_output_is_kept_without_result_lines() -> None:
    chatty = PRODUCTION_LP.replace("def solve(data):", 'print("hello")\ndef solve(data):')
    record = score_sample(_problem("production"), Completion(chatty, "stop"), SANDBOX)
    assert record["outcome"] == "robust"
    assert record["stdout_tail"] == "hello\n"
