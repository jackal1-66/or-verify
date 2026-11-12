import dataclasses

import pytest

from or_verify.problems import energy_dispatch as ed


def test_merit_order_and_marginal_price() -> None:
    sol = ed.economic_dispatch(ed.example())
    assert sol.output["coal", 0] == pytest.approx(100)
    assert sol.output["gas", 0] == pytest.approx(50)
    assert sol.output["peaker", 0] == pytest.approx(0)
    assert sol.price == pytest.approx([30.0])  # gas is the marginal unit
    assert sol.cost == pytest.approx(100 * 10 + 50 * 30)


def test_price_jumps_when_peaker_becomes_marginal() -> None:
    inst = dataclasses.replace(ed.example(), demand=[220.0])
    assert ed.economic_dispatch(inst).price == pytest.approx([80.0])


def test_unit_commitment_is_feasible_and_costs_at_least_economic_dispatch() -> None:
    inst = ed.daily_example()
    uc = ed.unit_commitment(inst)
    assert ed.check(inst, uc) == []
    # ED drops Pmin, ramps, min up/down, no-load and start-up costs: a relaxation.
    assert uc.cost >= ed.economic_dispatch(inst).cost - 1e-6


def test_min_up_time_keeps_unit_on() -> None:
    # Peaker is needed only in hour 1 but must stay on 3 hours once started.
    gens = [
        ed.Generator("base", p_min=0, p_max=100, marginal_cost=10, initially_on=True),
        ed.Generator("peaker", p_min=10, p_max=50, marginal_cost=50, min_up=3),
    ]
    inst = ed.Instance(generators=gens, demand=[90, 130, 90, 90, 90])
    uc = ed.unit_commitment(inst)
    assert ed.check(inst, uc) == []
    assert [uc.on["peaker", t] for t in range(5)] == [False, True, True, True, False]
    # While on, the peaker runs at its minimum (10 MW) and base covers the rest.
    assert uc.output["peaker", 2] == pytest.approx(10)


def test_check_catches_min_down_violation() -> None:
    gens = [ed.Generator("g", p_min=0, p_max=100, marginal_cost=1, min_down=3, initially_on=True)]
    inst = ed.Instance(generators=gens, demand=[0, 0, 0, 0])
    on = [True, False, True, True]
    bad = ed.Dispatch(
        output={("g", t): 0.0 for t in range(4)},
        on={("g", t): on[t] for t in range(4)},
        cost=0.0,
        price=[],
    )
    assert any("down run" in e for e in ed.check(inst, bad))
