import itertools
import json
import random
from typing import Any

import pytest
from ortools.math_opt.python import mathopt

from or_verify import families as fam
from or_verify.problems import knapsack


@pytest.mark.parametrize("name", sorted(fam.FAMILIES))
def test_base_instances_are_feasible_serialisable_and_described(name: str) -> None:
    family = fam.FAMILIES[name]
    for seed in range(5):
        data = family.generate(random.Random(seed))
        assert family.optimum(data) is not None
        assert json.loads(json.dumps(data)) == data
        text = family.describe(data)
        assert all(str(v) in text or f"{v:g}" in text for v in _leaf_numbers(data))


@pytest.mark.parametrize("name", sorted(fam.FAMILIES))
def test_perturbations_keep_structure_and_feasibility(name: str) -> None:
    family = fam.FAMILIES[name]
    rng = random.Random(0)
    base = family.generate(rng)
    for p in fam.perturbed_instances(family, base, 4, rng):
        assert _shape(p) == _shape(base)
        assert family.optimum(p) is not None


def _brute_force_cover(d: fam.Data) -> float:
    best = float("inf")
    for counts in itertools.product(range(40), repeat=len(d["items"])):
        x = dict(zip(d["items"], counts, strict=True))
        covered = all(
            sum(d["content"][n][i] * x[i] for i in x) >= d["requirement"][n] for n in d["nutrients"]
        )
        if covered:
            best = min(best, sum(d["cost"][i] * x[i] for i in x))
    return best


def test_pills_optimum_matches_brute_force_and_base_is_a_trap() -> None:
    for seed in range(5):
        d = fam.PILLS.generate(random.Random(seed))
        if len(d["items"]) > 2:
            continue  # enumeration over 40^3 points is slow; 2-item instances suffice
        assert fam.PILLS.optimum(d) == pytest.approx(_brute_force_cover(d))
        lp = fam.cover_optimum(d, integer=False)
        assert lp is not None and lp[0] == pytest.approx(fam.PILLS.optimum(d))


def test_perturbation_breaks_the_pills_trap_sometimes() -> None:
    rng = random.Random(1)
    broken = 0
    for _ in range(10):
        base = fam.PILLS.generate(rng)
        for p in fam.perturbed_instances(fam.PILLS, base, 4, rng):
            lp = fam.cover_optimum(p, integer=False)
            assert lp is not None
            broken += abs(lp[0] - (fam.PILLS.optimum(p) or 0)) > 1e-6
    assert broken > 5  # a continuous model would fail on these perturbed instances


def test_knapsack_base_is_a_trap() -> None:
    d = fam.KNAPSACK.generate(random.Random(0))
    inst = fam._knapsack_instance(d)
    assert knapsack.lp_bound(inst) == pytest.approx(knapsack.solve_dp(inst))


def _brute_force_fixed_charge(d: fam.Data) -> float:
    P, R = d["products"], d["resources"]
    ranges = [range(min(d["capacity"][r] // d["usage"][r][p] for r in R) + 1) for p in P]
    best = -float("inf")
    for units in itertools.product(*ranges):
        plan = dict(zip(P, units, strict=True))
        if all(sum(d["usage"][r][p] * plan[p] for p in P) <= d["capacity"][r] for r in R):
            setup = sum(d["setup_cost"][p] for p in P if plan[p] > 0)
            best = max(best, sum(d["margin"][p] * plan[p] for p in P) - setup)
    return best


def test_fixed_charge_matches_brute_force_on_a_small_instance() -> None:
    d: fam.Data = {
        "products": ["A", "B"], "resources": ["labour"], "margin": {"A": 30, "B": 50},
        "usage": {"labour": {"A": 3, "B": 7}}, "capacity": {"labour": 40},
        "setup_cost": {"A": 100, "B": 200},
    }  # fmt: skip
    assert fam.FIXED_CHARGE.optimum(d) == pytest.approx(_brute_force_fixed_charge(d))


def test_fixed_charge_base_is_a_trap_that_perturbation_can_break() -> None:
    rng = random.Random(0)
    base = fam.FIXED_CHARGE.generate(rng)
    right, wrong = (
        fam.fixed_charge_optimum(base),
        fam.fixed_charge_optimum(base, pay_setup_always=True),
    )
    assert right is not None and wrong is not None and right[0] == pytest.approx(wrong[0])
    differ = 0
    for _ in range(5):
        base = fam.FIXED_CHARGE.generate(rng)
        for p in fam.perturbed_instances(fam.FIXED_CHARGE, base, 4, rng):
            r, w = fam.fixed_charge_optimum(p), fam.fixed_charge_optimum(p, pay_setup_always=True)
            assert r is not None and w is not None
            differ += abs(r[0] - w[0]) > 1e-6
    assert differ > 0


def _leaf_numbers(data: object) -> list[float]:
    if isinstance(data, dict):
        return [x for v in data.values() for x in _leaf_numbers(v)]
    if isinstance(data, int | float) and not isinstance(data, bool):
        return [data]
    return []


def _shape(data: object) -> object:
    if isinstance(data, dict):
        return {k: _shape(v) for k, v in data.items()}
    if isinstance(data, list):
        return list(data)
    return type(data).__name__


def test_implicit_pills_differ_only_in_wording() -> None:
    d = fam.PILLS.generate(random.Random(0))
    assert fam.PILLS_IMPLICIT.optimum(d) == fam.PILLS.optimum(d)
    explicit, implicit = fam.PILLS.describe(d), fam.PILLS_IMPLICIT.describe(d)
    assert "cannot be split" in explicit and "cannot be split" not in implicit
    assert "nteger" not in fam.PILLS_IMPLICIT.schema
    assert implicit == explicit.replace(" Pills cannot be split.", "")


def test_trusted_milp_optima_are_proven_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    # A reference solved only to the default 1e-4 gap could disagree with a correct
    # program by as much as the scoring tolerance.
    seen: list[object] = []
    solve = mathopt.solve

    def recording_solve(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("params"))
        return solve(*args, **kwargs)

    monkeypatch.setattr(mathopt, "solve", recording_solve)
    for name in ("pills", "fixed_charge"):
        fam.FAMILIES[name].optimum(fam.FAMILIES[name].generate(random.Random(0)))
    assert seen
    assert all(p is fam.EXACT for p in seen)
    assert fam.EXACT.relative_gap_tolerance == 0.0
    assert fam.EXACT.absolute_gap_tolerance == 0.0
