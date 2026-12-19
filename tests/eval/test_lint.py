import textwrap

import pyomo.environ as pyo

from or_verify.eval.lint import declares_integers, replaced_components


def lint(code: str) -> list[str]:
    return replaced_components(textwrap.dedent(code))


def test_constraint_assigned_in_a_loop() -> None:
    assert lint(
        """
        for r in resources:
            model.capacity = Constraint(expr=model.x[r] <= 1)
        """
    ) == ["capacity"]


def test_qualified_names_nested_loops_and_constraint_lists() -> None:
    code = """
        def solve(data):
            m = pyo.ConcreteModel()
            for p in products:
                if p:
                    m.commit = pyo.ConstraintList()
                    m.commit.add(m.x[p] >= 1)
            while True:
                for q in range(2):
                    m.obj: object = pyo.Objective(expr=m.x[q])
                break
        """
    assert lint(code) == ["commit", "obj"]


def test_correct_patterns_are_not_reported() -> None:
    code = """
        m.cap = Constraint(resources, rule=lambda m, r: m.x[r] <= 1)
        m.cuts = ConstraintList()
        for r in resources:
            m.cuts.add(m.x[r] <= 1)
            m.c[r] = 1
            setattr(m, f"c_{r}", Constraint(expr=m.x[r] <= 1))
            m.add_component(f"d_{r}", Constraint(expr=m.x[r] <= 1))
            value = m.x[r].value
            def rule(m):
                m.inner = Constraint(expr=m.x[r] <= 1)
        else:
            m.after = Constraint(expr=m.y <= 1)
        """
    assert lint(code) == []


def test_unparsable_code() -> None:
    assert lint("for x in :\n") == []


def test_the_pattern_really_drops_constraints() -> None:
    # Guards the premise: Pyomo keeps only the last component assigned to a name.
    m = pyo.ConcreteModel()
    m.x = pyo.Var()
    for bound in (1, 2, 3):
        m.c = pyo.Constraint(expr=m.x >= bound)
    constraints = list(m.component_data_objects(pyo.Constraint))
    assert len(constraints) == 1
    assert pyo.value(constraints[0].lower) == 3


def test_declares_integers() -> None:
    assert declares_integers("m.x = Var(domain=NonNegativeIntegers)")
    assert declares_integers('x = LpVariable("x", cat="Integer")')
    assert declares_integers("x = model.NewIntVar(0, 10, 'x')")
    assert not declares_integers("m.x = Var(domain=NonNegativeReals)")


def test_straight_line_reassignment() -> None:
    code = """
        m.makespan = Constraint(expr=m.t >= m.a + 5)
        m.makespan = Constraint(expr=m.t >= m.b + 9)
        m.idx = pyo.RangeSet(6)
        m.idx = pyo.Var(m.idx)
        """
    assert lint(code) == ["makespan", "idx"]


def test_alternative_branches_and_distinct_objects_are_fine() -> None:
    code = """
        if linear:
            m.obj = Objective(expr=m.x)
        else:
            m.obj = Objective(expr=m.x * m.x)
        m.c = Constraint(expr=m.x <= 1)
        n.c = Constraint(expr=n.x <= 1)
        m = ConcreteModel()
        m.c = Constraint(expr=m.x <= 2)
        """
    assert lint(code) == []
