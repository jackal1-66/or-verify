"""Energy dispatch: economic dispatch (LP, prices as duals) and unit commitment (MILP), in Pyomo.

Problem
-------
Generators ``g`` must meet an hourly electricity demand ``D_t`` over hours ``t = 0..T-1``.
A generator that is on produces between ``Pmin_g`` and ``Pmax_g`` MW at marginal cost
``c_g`` per MWh, pays a no-load cost ``f_g`` per hour on, and a start-up cost ``s_g``.
Thermal units cannot change output faster than ``R_g`` MW per hour, and once started
(stopped) must stay on (off) for at least ``UT_g`` (``DT_g``) hours.

Economic dispatch (ED): all units available, no on/off decisions
-----------------------------------------------------------------
    min  sum_gt c_g p_gt
    s.t. sum_g p_gt = D_t            for every t          dual: lambda_t, the price
         0 <= p_gt <= Pmax_g

An LP. The optimum follows the *merit order*: cheapest unit first until demand is met.
The dual ``lambda_t`` of the balance row is the cost of serving one more MWh in hour t,
i.e. the marginal cost of the *marginal* (partly loaded) unit. That is exactly how
wholesale electricity markets set the clearing price.

Unit commitment (UC): which units are on, and how much they produce
-------------------------------------------------------------------
Variables:
    u_gt in {0,1}                    unit g is on in hour t
    v_gt in {0,1}                    unit g starts up at the beginning of hour t
    p_gt >= 0                        output in MW

Objective:
    min  sum_gt (c_g p_gt + f_g u_gt + s_g v_gt)

Constraints:
    sum_g p_gt = D_t                                   balance
    Pmin_g u_gt <= p_gt <= Pmax_g u_gt                 output only when on
    v_gt >= u_gt - u_g,t-1                             start-up detection (u_g,-1 = initial state)
    -R_g <= p_gt - p_g,t-1 <= R_g      for t >= 1      ramping
    sum_{tau = t-UT_g+1 .. t} v_g,tau <= u_gt          minimum up time
    sum_{tau = t-DT_g+1 .. t} v_g,tau <= 1 - u_g,t-DT_g    minimum down time (t >= DT_g)

The min-up/min-down rows in this "turn-on inequality" form (Rajan & Takriti, 2005)
describe the convex hull of feasible on/off sequences of a single unit, so they are
much tighter than the naive pairwise form ``u_gt - u_g,t-1 <= u_g,tau``.

Prices in a MILP
----------------
A MILP has no duals: the integer constraints break the convexity that Lagrange
multipliers rely on. Markets compute prices by fixing the commitment ``u, v`` at the
MILP optimum and re-solving the remaining LP over ``p``. ``commitment_prices`` does that.
Such prices may not cover a unit's start-up and no-load costs, which is why real markets
add "uplift" payments.

Simplifications: the initial on/off state is given and assumed to have lasted long
enough for no min-up/down carry-over; ramping is not constrained in hour 0.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import pyomo.environ as pyo
from pyomo.contrib.solver.common.factory import SolverFactory

TOLERANCE = 1e-6


@dataclass(frozen=True)
class Generator:
    name: str
    p_min: float  # MW when on
    p_max: float  # MW
    marginal_cost: float  # per MWh
    no_load_cost: float = 0.0  # per hour on
    startup_cost: float = 0.0
    ramp: float = float("inf")  # MW per hour, up and down
    min_up: int = 1  # hours
    min_down: int = 1  # hours
    initially_on: bool = False


@dataclass(frozen=True)
class Instance:
    generators: Sequence[Generator]
    demand: Sequence[float]  # MW per hour


@dataclass(frozen=True)
class Dispatch:
    output: dict[tuple[str, int], float]  # (generator, hour) -> MW
    on: dict[tuple[str, int], bool]
    cost: float
    price: list[float]  # per hour; from duals (ED) or from the fixed-commitment LP (UC)


def _solve(m: pyo.ConcreteModel) -> None:
    result = SolverFactory("highs").solve(m, solver_options={"mip_rel_gap": 0.0})
    if result.termination_condition.name != "convergenceCriteriaSatisfied":
        raise RuntimeError(f"energy dispatch: {result.termination_condition}")


def economic_dispatch(instance: Instance) -> Dispatch:
    gens = {g.name: g for g in instance.generators}
    m = pyo.ConcreteModel("economic_dispatch")
    m.G = pyo.Set(initialize=list(gens))
    m.T = pyo.RangeSet(0, len(instance.demand) - 1)
    m.p = pyo.Var(m.G, m.T, bounds=lambda m, g, t: (0.0, gens[g].p_max))
    m.balance = pyo.Constraint(
        m.T, rule=lambda m, t: sum(m.p[g, t] for g in m.G) == instance.demand[t]
    )
    m.cost = pyo.Objective(expr=sum(gens[g].marginal_cost * m.p[g, t] for g in m.G for t in m.T))
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    _solve_with_duals(m)
    return Dispatch(
        output={(g, t): pyo.value(m.p[g, t]) for g in m.G for t in m.T},
        on={(g, t): pyo.value(m.p[g, t]) > TOLERANCE for g in m.G for t in m.T},
        cost=pyo.value(m.cost),
        price=[m.dual[m.balance[t]] for t in m.T],
    )


def _solve_with_duals(m: pyo.ConcreteModel) -> None:
    # The older solver interface ("appsi_highs") fills the dual Suffix; the newer one
    # used elsewhere in this module returns duals through a separate loader instead.
    result = pyo.SolverFactory("appsi_highs").solve(m)
    if result.solver.termination_condition != pyo.TerminationCondition.optimal:
        raise RuntimeError(f"energy dispatch LP: {result.solver.termination_condition}")


def build_unit_commitment(instance: Instance) -> pyo.ConcreteModel:
    gens = {g.name: g for g in instance.generators}
    T = len(instance.demand)
    m = pyo.ConcreteModel("unit_commitment")
    m.G = pyo.Set(initialize=list(gens))
    m.T = pyo.RangeSet(0, T - 1)
    m.u = pyo.Var(m.G, m.T, domain=pyo.Binary)
    m.v = pyo.Var(m.G, m.T, domain=pyo.Binary)
    m.p = pyo.Var(m.G, m.T, domain=pyo.NonNegativeReals)

    def u_prev(m: pyo.ConcreteModel, g: str, t: int) -> object:
        return m.u[g, t - 1] if t > 0 else int(gens[g].initially_on)

    m.cost = pyo.Objective(
        expr=sum(
            gens[g].marginal_cost * m.p[g, t]
            + gens[g].no_load_cost * m.u[g, t]
            + gens[g].startup_cost * m.v[g, t]
            for g in m.G
            for t in m.T
        )
    )
    m.balance = pyo.Constraint(
        m.T, rule=lambda m, t: sum(m.p[g, t] for g in m.G) == instance.demand[t]
    )
    m.p_lo = pyo.Constraint(m.G, m.T, rule=lambda m, g, t: m.p[g, t] >= gens[g].p_min * m.u[g, t])
    m.p_hi = pyo.Constraint(m.G, m.T, rule=lambda m, g, t: m.p[g, t] <= gens[g].p_max * m.u[g, t])
    m.startup = pyo.Constraint(
        m.G, m.T, rule=lambda m, g, t: m.v[g, t] >= m.u[g, t] - u_prev(m, g, t)
    )

    def ramp_up(m: pyo.ConcreteModel, g: str, t: int) -> object:
        if t == 0 or gens[g].ramp == float("inf"):
            return pyo.Constraint.Skip
        return m.p[g, t] - m.p[g, t - 1] <= gens[g].ramp

    def ramp_down(m: pyo.ConcreteModel, g: str, t: int) -> object:
        if t == 0 or gens[g].ramp == float("inf"):
            return pyo.Constraint.Skip
        return m.p[g, t - 1] - m.p[g, t] <= gens[g].ramp

    m.ramp_up = pyo.Constraint(m.G, m.T, rule=ramp_up)
    m.ramp_down = pyo.Constraint(m.G, m.T, rule=ramp_down)

    def min_up(m: pyo.ConcreteModel, g: str, t: int) -> object:
        # A start in any of the last UT hours means the unit must still be on now.
        window = range(max(0, t - gens[g].min_up + 1), t + 1)
        return sum(m.v[g, tau] for tau in window) <= m.u[g, t]

    def min_down(m: pyo.ConcreteModel, g: str, t: int) -> object:
        # If the unit was on at t - DT, a start within the following DT hours would mean
        # it was switched off for fewer than DT hours in between: forbidden. If it was
        # off at t - DT, at most one start fits in the window.
        if t < gens[g].min_down:
            return pyo.Constraint.Skip
        window = range(t - gens[g].min_down + 1, t + 1)
        return sum(m.v[g, tau] for tau in window) <= 1 - m.u[g, t - gens[g].min_down]

    m.min_up = pyo.Constraint(m.G, m.T, rule=min_up)
    m.min_down = pyo.Constraint(m.G, m.T, rule=min_down)
    return m


def unit_commitment(instance: Instance) -> Dispatch:
    m = build_unit_commitment(instance)
    _solve(m)
    on = {(g, t): pyo.value(m.u[g, t]) > 0.5 for g in m.G for t in m.T}
    return Dispatch(
        output={(g, t): pyo.value(m.p[g, t]) for g in m.G for t in m.T},
        on=on,
        cost=pyo.value(m.cost),
        price=commitment_prices(instance, on),
    )


def commitment_prices(instance: Instance, on: dict[tuple[str, int], bool]) -> list[float]:
    """Prices from the LP left after fixing the commitment: duals of the balance rows."""
    m = build_unit_commitment(instance)
    for (g, t), is_on in on.items():
        m.u[g, t].fix(int(is_on))
    for g in m.G:
        for t in m.T:
            # Start-ups are implied by the fixed u; fix them so no binary remains free.
            was_on = (
                on[g, t - 1]
                if t > 0
                else next(gen.initially_on for gen in instance.generators if gen.name == g)
            )
            m.v[g, t].fix(int(on[g, t] and not was_on))
    # Fixed binaries still make HiGHS treat the model as a MIP, which has no duals;
    # relaxing their domain (values stay fixed) leaves a pure LP.
    pyo.TransformationFactory("core.relax_integer_vars").apply_to(m)
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    _solve_with_duals(m)
    return [m.dual[m.balance[t]] for t in m.T]


def check(instance: Instance, dispatch: Dispatch, tol: float = TOLERANCE) -> list[str]:
    """Physical feasibility of a unit-commitment dispatch, and its cost."""
    errors: list[str] = []
    T = len(instance.demand)
    cost = 0.0
    for t in range(T):
        supplied = sum(dispatch.output[g.name, t] for g in instance.generators)
        if abs(supplied - instance.demand[t]) > tol:
            errors.append(f"hour {t}: supply {supplied} != demand {instance.demand[t]}")
    for g in instance.generators:
        on = [dispatch.on[g.name, t] for t in range(T)]
        p = [dispatch.output[g.name, t] for t in range(T)]
        history = [g.initially_on, *on]  # history[t + 1] = state in hour t
        for t in range(T):
            lo, hi = (g.p_min, g.p_max) if on[t] else (0.0, 0.0)
            if not lo - tol <= p[t] <= hi + tol:
                errors.append(f"{g.name} hour {t}: output {p[t]} outside [{lo}, {hi}]")
            if t > 0 and abs(p[t] - p[t - 1]) > g.ramp + tol:
                errors.append(f"{g.name} hour {t}: ramp {p[t] - p[t - 1]} exceeds {g.ramp}")
            started = on[t] and not history[t]
            cost += g.marginal_cost * p[t] + g.no_load_cost * on[t] + g.startup_cost * started
        errors += _check_min_run(g.name, on, g.initially_on, g.min_up, True)
        errors += _check_min_run(g.name, on, g.initially_on, g.min_down, False)
    if abs(cost - dispatch.cost) > tol * max(1.0, abs(cost)):
        errors.append(f"cost {dispatch.cost} != recomputed {cost}")
    return errors


def _check_min_run(
    name: str, on: list[bool], initially_on: bool, min_len: int, state: bool
) -> list[str]:
    """Every complete run of ``state`` (on or off) lasts at least ``min_len`` hours.

    Exempt: a run that continues the initial state (assumed to have started long ago),
    and a run cut off by the end of the horizon (it could continue beyond it).
    """
    errors, t, T = [], 0, len(on)
    while t < T:
        end = t
        while end < T and on[end] == on[t]:
            end += 1
        continues_initial = t == 0 and on[0] == initially_on
        if on[t] == state and not continues_initial and end < T and end - t < min_len:
            kind = "up" if state else "down"
            errors.append(f"{name}: {kind} run of {end - t} h from hour {t} < minimum {min_len}")
        t = end
    return errors


def example() -> Instance:
    """Three units, one hour, 150 MW: merit order gives coal 100, gas 50, price 30.

    The peaker (cost 80) stays off; gas is the marginal unit, so it sets the price.
    """
    return Instance(
        generators=[
            Generator("coal", p_min=0, p_max=100, marginal_cost=10),
            Generator("gas", p_min=0, p_max=100, marginal_cost=30),
            Generator("peaker", p_min=0, p_max=50, marginal_cost=80),
        ],
        demand=[150.0],
    )


def daily_example() -> Instance:
    """Twelve hours, a morning and an evening peak; coal is slow, the peaker is fast."""
    return Instance(
        generators=[
            Generator(
                "coal",
                80,
                200,
                12,
                no_load_cost=300,
                startup_cost=2000,
                ramp=40,
                min_up=6,
                min_down=6,
                initially_on=True,
            ),
            Generator(
                "ccgt",
                40,
                150,
                28,
                no_load_cost=150,
                startup_cost=600,
                ramp=80,
                min_up=3,
                min_down=2,
            ),
            Generator("peaker", 10, 60, 70, no_load_cost=20, startup_cost=100),
        ],
        demand=[150, 140, 160, 230, 300, 280, 220, 200, 240, 330, 290, 190],
    )
