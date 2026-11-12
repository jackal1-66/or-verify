import pytest

from or_verify.problems import facility_location as fl


def test_example_matches_hand_solution() -> None:
    inst = fl.example()
    for formulation in ("weak", "strong"):
        sol = fl.solve(inst, formulation)
        assert sol.open == [0]
        assert sol.objective == pytest.approx(113.0)
        assert fl.check(inst, sol) == []
        assert fl.lp_relaxation(inst, formulation) == pytest.approx(113.0)


@pytest.mark.parametrize("seed", range(5))
def test_weak_and_strong_have_same_optimum_but_strong_bound_is_tighter(seed: int) -> None:
    inst = fl.random_instance(n_facilities=8, n_customers=20, seed=seed)
    weak, strong = fl.solve(inst, "weak"), fl.solve(inst, "strong")
    assert fl.check(inst, weak) == []
    assert fl.check(inst, strong) == []
    assert weak.objective == pytest.approx(strong.objective, rel=1e-6)

    weak_lp, strong_lp = fl.lp_relaxation(inst, "weak"), fl.lp_relaxation(inst, "strong")
    assert weak_lp <= strong_lp + 1e-6 <= strong.objective + 2e-6


@pytest.mark.gurobi
def test_gurobi_agrees_with_highs() -> None:
    pytest.importorskip("gurobipy")
    inst = fl.random_instance(n_facilities=8, n_customers=20, seed=0)
    gurobi = fl.solve(inst, "strong", solver="gurobi")
    assert fl.check(inst, gurobi) == []
    assert gurobi.objective == pytest.approx(fl.solve(inst, "strong").objective, rel=1e-6)
