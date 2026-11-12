import numpy as np
import pytest

from or_verify.problems import transportation


def test_example_matches_hand_solution() -> None:
    sol = transportation.solve(transportation.example())
    assert sol.objective == pytest.approx(125.0)
    expected = np.array([[5, 0, 15], [5, 25, 0]])
    np.testing.assert_allclose(sol.shipment, expected, atol=1e-9)


def test_solution_passes_independent_check() -> None:
    inst = transportation.example()
    assert transportation.check(inst, transportation.solve(inst)) == []


@pytest.mark.parametrize("seed", range(20))
def test_lp_is_integral_and_matches_network_flow(seed: int) -> None:
    # Total unimodularity: with integer supplies and demands every LP vertex is integral,
    # so the continuous LP and an integer network-flow algorithm must agree.
    rng = np.random.default_rng(seed)
    n_plants, n_customers = rng.integers(2, 6), rng.integers(2, 8)
    demand = rng.integers(1, 30, size=n_customers)
    supply = rng.multinomial(int(demand.sum() * 1.3), np.ones(n_plants) / n_plants)
    cost = rng.integers(1, 20, size=(n_plants, n_customers))
    inst = transportation.Instance(
        supply=supply.tolist(), demand=demand.tolist(), cost=cost.tolist()
    )

    sol = transportation.solve(inst)
    assert transportation.check(inst, sol) == []
    np.testing.assert_allclose(sol.shipment, np.round(sol.shipment), atol=1e-9)
    assert sol.objective == pytest.approx(transportation.solve_min_cost_flow(inst))
