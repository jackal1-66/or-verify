import textwrap
from typing import Any

import pyomo.environ as pyo
import pytest

from or_verify.eval.lint import replaced_components
from or_verify.eval.repair import (
    repair_duplicate_domain,
    repair_loop_constraints,
    repair_program,
    repair_solve_calls,
)

LOOP = textwrap.dedent(
    """
    import pyomo.environ as pyo
    m = pyo.ConcreteModel()
    m.x = pyo.Var([1, 2, 3], domain=pyo.NonNegativeReals)
    # one row per item
    for i in [1, 2, 3]:
        m.cap = pyo.Constraint(expr=m.x[i] <= i)  # capacity
        for j in [1]:
            m.links = pyo.ConstraintList()
            m.links.add(m.x[i] >= j)
    """
)


def run(code: str) -> dict[str, Any]:
    scope: dict[str, Any] = {}
    exec(compile(code, "<program>", "exec"), scope)
    return scope


def test_loop_constraints_become_a_list_created_once() -> None:
    fixed = repair_loop_constraints(LOOP)
    assert fixed is not None
    assert "# one row per item" in fixed  # comments survive
    assert replaced_components(fixed) == []
    m = run(fixed)["m"]
    assert len(m.cap) == 3
    assert len(m.links) == 3  # one per outer pass, no longer emptied each time
    assert "    m.cap.add(m.x[i] <= i)" in fixed
    assert fixed.index("m.cap = pyo.ConstraintList()") < fixed.index("for i in")


def test_rule_constraints_and_clean_programs_are_left_alone() -> None:
    rule = "for i in s:\n    m.c = Constraint(rule=lambda m: m.x <= i)\n"
    assert repair_loop_constraints(rule) is None
    assert repair_loop_constraints("m.c = Constraint(expr=m.x <= 1)\n") is None
    assert repair_program("x = (\n") is None


INFEASIBLE = textwrap.dedent(
    """
    from pyomo.environ import *

    def solve(bound):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 3))
        m.c = Constraint(expr=m.x >= bound)
        m.o = Objective(expr=m.x)
        SolverFactory("appsi_highs").solve(m)
        res = SolverFactory("appsi_highs").solve(m, tee=False)
        if res.solver.termination_condition == TerminationCondition.infeasible:
            return "infeasible", None
        return "optimal", value(m.o)
    """
)


def test_solve_calls_stop_raising_and_the_status_check_runs() -> None:
    with pytest.raises(RuntimeError, match="feasible solution was not found"):
        run(INFEASIBLE)["solve"](5)
    fixed = repair_solve_calls(INFEASIBLE)
    assert fixed is not None
    assert 'res = SolverFactory("appsi_highs").solve(m, tee=False, load_solutions=False)' in fixed
    assert 'results = SolverFactory("appsi_highs").solve(m, load_solutions=False)' in fixed
    solve = run(fixed)["solve"]
    assert solve(5) == ("infeasible", None)
    assert solve(1) == ("optimal", pytest.approx(1.0))


def test_solve_repair_uses_the_programs_pyomo_alias() -> None:
    code = "import pyomo.environ as pyo\nr = opt.solve(m)\n"
    fixed = repair_solve_calls(code)
    assert fixed is not None
    assert "pyo.TerminationCondition.optimal" in fixed
    assert repair_solve_calls("import pulp\nprob.solve(pulp.PULP_CBC_CMD())\n") is None


def test_repairs_compose() -> None:
    code = LOOP + "m.o = pyo.Objective(expr=sum(m.x.values()))\n"
    code += "res = pyo.SolverFactory('appsi_highs').solve(m)\n"
    fixed = repair_program(code)
    assert fixed is not None
    assert "load_solutions=False" in fixed
    assert "m.cap.add(" in fixed
    assert pyo.value(run(fixed)["m"].o) == pytest.approx(3.0)  # x_i >= 1 from links


def test_multiline_expressions_keep_their_formatting() -> None:
    code = textwrap.dedent(
        """
        for r in R:
            m.c = Constraint(
                expr=sum(u[r][p] * m.x[p] for p in P)
                <= cap[r]
            )
        res = opt.solve(
            m,
        )
        """
    )
    fixed = repair_program("from pyomo.environ import *\n" + code)
    assert fixed is not None
    assert "    m.c.add(sum(u[r][p] * m.x[p] for p in P)\n        <= cap[r])" in fixed
    assert "res = opt.solve(\n    m, load_solutions=False)" in fixed
    compile(fixed, "<repaired>", "exec")


def test_duplicate_domain_keeps_domain_and_the_rest_of_the_call() -> None:
    code = textwrap.dedent(
        """
        import pyomo.environ as pyo
        m = pyo.ConcreteModel()
        m.x = pyo.Var(within=pyo.NonNegativeIntegers, domain=pyo.NonNegativeIntegers)  # trips
        m.y = pyo.Var([1, 2], bounds=(0, 5),
                      domain=pyo.NonNegativeReals, within=pyo.NonNegativeReals)
        m.z = pyo.Var(domain=pyo.Binary)
        """
    )
    with pytest.raises(ValueError, match="Duplicate initialization"):
        run(code)
    fixed = repair_duplicate_domain(code)
    assert fixed is not None
    assert "within" not in fixed and "# trips" in fixed
    assert "pyo.Var([1, 2], bounds=(0, 5),\n" in fixed
    m = run(fixed)["m"]
    assert m.x.domain is pyo.NonNegativeIntegers and m.y[1].ub == 5
    assert repair_duplicate_domain(fixed) is None
