import numpy as np
import pytest

from or_verify.problems import assignment


def test_example_matches_hand_solution() -> None:
    inst = assignment.example()
    sol = assignment.solve(inst)
    assert sol.task_of == [1, 0, 2]
    assert sol.objective == pytest.approx(5.0)
    assert assignment.check(inst, sol) == []


@pytest.mark.parametrize("seed", range(20))
def test_lp_matches_combinatorial_solver(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 12))
    inst = assignment.Instance(cost=rng.integers(0, 50, size=(n, n)).tolist())
    sol = assignment.solve(inst)
    assert assignment.check(inst, sol) == []
    assert sol.objective == pytest.approx(assignment.solve_combinatorial(inst))


def test_simplex_returns_a_vertex_even_when_every_assignment_ties() -> None:
    # All n! permutations are optimal; any doubly stochastic matrix is too. Simplex must
    # still return a vertex, i.e. a permutation (solve raises otherwise).
    inst = assignment.Instance(cost=np.ones((6, 6)).tolist())
    sol = assignment.solve(inst)
    assert assignment.check(inst, sol) == []
