import pytest

from or_verify.problems import vehicle_routing as vrp


def test_example_matches_hand_solution() -> None:
    inst = vrp.example()
    for sol in (vrp.solve(inst, time_limit=1), vrp.solve_exact(inst)):
        assert vrp.check(inst, sol) == []
        assert sol.distance == 80
    assert vrp.solve_exact(inst).proven_optimal


@pytest.mark.parametrize("seed", range(4))
def test_heuristic_never_beats_proven_optimum(seed: int) -> None:
    inst = vrp.random_instance(n_customers=7, seed=seed)
    exact = vrp.solve_exact(inst)
    heuristic = vrp.solve(inst, time_limit=1)
    assert vrp.check(inst, exact) == []
    assert vrp.check(inst, heuristic) == []
    assert exact.proven_optimal
    assert heuristic.distance >= exact.distance


def test_check_detects_overloaded_route() -> None:
    inst = vrp.example()
    bad = vrp.Solution(
        routes=[[1, 2, 3, 4]], distance=vrp.route_distance(inst, [1, 2, 3, 4]), proven_optimal=False
    )
    assert any("load" in e for e in vrp.check(inst, bad))
