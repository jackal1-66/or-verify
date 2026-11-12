import numpy as np
import pytest

from or_verify.problems import bin_packing as bp

ENGINES: list[bp.Engine] = ["milp", "cpsat"]


@pytest.mark.parametrize("engine", ENGINES)
def test_examples(engine: bp.Engine) -> None:
    for inst, optimum in [(bp.example(), 3), (bp.hard_example(), 3)]:
        sol = bp.solve(inst, engine)
        assert bp.check(inst, sol) == []
        assert sol.proven_optimal
        assert sol.n_bins == optimum


def test_hard_example_lower_bound_is_not_tight() -> None:
    assert bp.lower_bound(bp.hard_example()) == 2


@pytest.mark.parametrize("seed", range(8))
def test_engines_and_symmetry_settings_agree(seed: int) -> None:
    rng = np.random.default_rng(seed)
    inst = bp.Instance(sizes=rng.integers(10, 60, size=12).tolist(), capacity=100)
    results = [
        bp.solve(inst, engine, symmetry_breaking=sym, time_limit=30)
        for engine in ENGINES
        for sym in (True, False)
    ]
    for sol in results:
        assert bp.check(inst, sol) == []
        assert sol.proven_optimal
    assert len({sol.n_bins for sol in results}) == 1
    assert bp.lower_bound(inst) <= results[0].n_bins <= max(bp.first_fit_decreasing(inst)) + 1
