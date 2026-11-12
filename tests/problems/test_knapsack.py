import numpy as np
import pytest

from or_verify.problems import knapsack


def _random_instance(seed: int) -> knapsack.Instance:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 25))
    weight = rng.integers(1, 30, size=n)
    value = weight + rng.integers(0, 15, size=n)  # correlated values: harder for greedy
    return knapsack.Instance(
        value=value.tolist(), weight=weight.tolist(), capacity=int(weight.sum() // 3)
    )


def test_example_matches_hand_solution() -> None:
    inst = knapsack.example()
    sol = knapsack.solve(inst)
    assert sol.objective == pytest.approx(95.0)
    assert sorted(sol.chosen) == [0, 3]
    assert knapsack.check(inst, sol) == []


def test_example_bounds() -> None:
    inst = knapsack.example()
    assert knapsack.lp_bound(inst) == pytest.approx(99.0)
    assert knapsack.solve_lp_relaxation(inst) == pytest.approx(99.0)


@pytest.mark.parametrize("seed", range(20))
def test_milp_matches_dynamic_programming(seed: int) -> None:
    inst = _random_instance(seed)
    sol = knapsack.solve(inst)
    assert knapsack.check(inst, sol) == []
    assert sol.objective == pytest.approx(knapsack.solve_dp(inst))


@pytest.mark.parametrize("seed", range(20))
def test_dantzig_bound_equals_lp_relaxation_and_bounds_optimum(seed: int) -> None:
    inst = _random_instance(seed)
    bound = knapsack.lp_bound(inst)
    assert bound == pytest.approx(knapsack.solve_lp_relaxation(inst))
    assert bound >= knapsack.solve_dp(inst) - 1e-9


@pytest.mark.gurobi
@pytest.mark.parametrize("seed", range(5))
def test_gurobi_agrees_with_highs(seed: int) -> None:
    pytest.importorskip("gurobipy")
    inst = _random_instance(seed)
    assert knapsack.solve(inst, solver="gurobi").objective == pytest.approx(
        knapsack.solve(inst).objective
    )
