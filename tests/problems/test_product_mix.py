import dataclasses

import pytest

from or_verify.problems import product_mix


def test_example_matches_hand_solution() -> None:
    sol = product_mix.solve(product_mix.example())
    assert sol.objective == pytest.approx(36.0)
    assert sol.production == pytest.approx({"door": 2.0, "window": 6.0})
    assert sol.shadow_price == pytest.approx({"plant1": 0.0, "plant2": 1.5, "plant3": 1.0})


def test_solution_passes_independent_check() -> None:
    inst = product_mix.example()
    assert product_mix.check(inst, product_mix.solve(inst)) == []


def test_shadow_price_predicts_effect_of_more_capacity() -> None:
    # One more hour in plant 3 should raise profit by its shadow price, as long as the
    # same constraints stay binding (a small change keeps the same optimal vertex).
    inst = product_mix.example()
    base = product_mix.solve(inst)
    delta = 0.5
    capacity = dict(inst.capacity, plant3=inst.capacity["plant3"] + delta)
    bumped = product_mix.solve(dataclasses.replace(inst, capacity=capacity))
    assert bumped.objective - base.objective == pytest.approx(base.shadow_price["plant3"] * delta)


def test_check_rejects_infeasible_production() -> None:
    inst = product_mix.example()
    sol = product_mix.solve(inst)
    bad = dataclasses.replace(sol, production={"door": 4.0, "window": 6.0}, objective=42.0)
    errors = product_mix.check(inst, bad)
    assert any("plant3 over capacity" in e for e in errors)
