"""Product mix: the textbook linear programme, solved with Pyomo + HiGHS.

Problem
-------
A plant makes products ``p in P``. Each unit of ``p`` earns profit ``c_p`` and consumes
``a_rp`` units of resource ``r in R`` (machine hours, labour, raw material). Resource ``r``
has capacity ``b_r`` per week. How much of each product should be made to maximise profit?

Formulation
-----------
Decision variables:
    x_p >= 0                         units of product p made per week (continuous)

Objective:
    max  sum_p c_p x_p

Constraints:
    sum_p a_rp x_p <= b_r            for every resource r            (capacity)

Why it is an LP and why that matters
------------------------------------
Everything is linear and the variables are continuous, so the feasible set is a convex
polytope and the optimum sits at a vertex. The simplex method walks from vertex to
vertex; interior-point methods cross the inside. Either way the solver returns a
*certificate* of optimality: a dual solution.

Duals (shadow prices)
---------------------
For each capacity constraint the solver returns a dual value ``y_r >= 0``. It is the
rate at which the optimal profit increases per extra unit of resource r,
``y_r = d(z*) / d(b_r)``, valid as long as the optimal vertex keeps the same set of
tight constraints. A physicist can read ``y_r`` as the Lagrange multiplier of the
constraint: the "force" with which the constraint pushes back on the optimum.
Complementary slackness says ``y_r * (b_r - sum_p a_rp x_p) = 0``: a resource that is
not fully used has zero shadow price.

The reduced cost of product p is ``c_p - sum_r a_rp y_r``: its profit minus the value of
the resources it consumes, priced at the shadow prices. At the optimum it is <= 0 for
every product (otherwise making more of it would pay), and it is 0 for every product
that is actually made.

Strong duality says the optimal profit equals the total value of the resources at their
shadow prices: ``sum_p c_p x_p = sum_r b_r y_r``. ``check`` verifies all of this without
calling the solver.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import pyomo.environ as pyo

TOLERANCE = 1e-6


@dataclass(frozen=True)
class Instance:
    profit: Mapping[str, float]  # c_p
    usage: Mapping[tuple[str, str], float]  # a_rp, keyed (resource, product); missing = 0
    capacity: Mapping[str, float]  # b_r

    @property
    def products(self) -> list[str]:
        return list(self.profit)

    @property
    def resources(self) -> list[str]:
        return list(self.capacity)

    def a(self, resource: str, product: str) -> float:
        return self.usage.get((resource, product), 0.0)


@dataclass(frozen=True)
class Solution:
    production: dict[str, float]  # x_p
    objective: float
    shadow_price: dict[str, float]  # y_r, dual of the capacity constraint of resource r
    reduced_cost: dict[str, float]  # c_p - sum_r a_rp y_r


def solve(instance: Instance) -> Solution:
    m = pyo.ConcreteModel("product_mix")
    m.P = pyo.Set(initialize=instance.products)
    m.R = pyo.Set(initialize=instance.resources)
    m.x = pyo.Var(m.P, domain=pyo.NonNegativeReals)

    m.profit = pyo.Objective(expr=sum(instance.profit[p] * m.x[p] for p in m.P), sense=pyo.maximize)

    def capacity_rule(m: pyo.ConcreteModel, r: str) -> object:
        return sum(instance.a(r, p) * m.x[p] for p in m.P) <= instance.capacity[r]

    m.capacity = pyo.Constraint(m.R, rule=capacity_rule)

    # Suffixes ask the solver to send back duals and reduced costs along with the primal.
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    m.rc = pyo.Suffix(direction=pyo.Suffix.IMPORT)

    result = pyo.SolverFactory("appsi_highs").solve(m)
    if result.solver.termination_condition != pyo.TerminationCondition.optimal:
        raise RuntimeError(f"product mix not solved to optimality: {result.solver}")

    return Solution(
        production={p: pyo.value(m.x[p]) for p in m.P},
        objective=pyo.value(m.profit),
        # Pyomo reports duals with the sign convention of a maximisation problem with <=
        # rows: non-negative, exactly the economic shadow price.
        shadow_price={r: m.dual[m.capacity[r]] for r in m.R},
        reduced_cost={p: m.rc[m.x[p]] for p in m.P},
    )


def check(instance: Instance, solution: Solution, tol: float = TOLERANCE) -> list[str]:
    """Verify primal feasibility, dual feasibility, complementary slackness, strong duality."""
    x, y = solution.production, solution.shadow_price
    errors: list[str] = []

    for p in instance.products:
        if x[p] < -tol:
            errors.append(f"negative production of {p}: {x[p]}")

    for r in instance.resources:
        used = sum(instance.a(r, p) * x[p] for p in instance.products)
        slack = instance.capacity[r] - used
        if slack < -tol:
            errors.append(f"resource {r} over capacity by {-slack}")
        if y[r] < -tol:
            errors.append(f"negative shadow price for {r}: {y[r]}")
        if abs(y[r] * slack) > tol:
            errors.append(f"complementary slackness fails for {r}: y={y[r]}, slack={slack}")

    for p in instance.products:
        reduced = instance.profit[p] - sum(instance.a(r, p) * y[r] for r in instance.resources)
        if reduced > tol:
            errors.append(f"dual infeasible: product {p} has positive reduced cost {reduced}")
        if abs(reduced - solution.reduced_cost[p]) > tol:
            errors.append(f"reported reduced cost of {p} inconsistent with shadow prices")

    primal = sum(instance.profit[p] * x[p] for p in instance.products)
    dual = sum(instance.capacity[r] * y[r] for r in instance.resources)
    if abs(primal - solution.objective) > tol:
        errors.append(f"objective {solution.objective} != recomputed {primal}")
    if abs(primal - dual) > tol:
        errors.append(f"strong duality fails: primal {primal} != dual {dual}")
    return errors


def example() -> Instance:
    """Hillier & Lieberman's Wyndor Glass problem; small enough to solve on paper.

    Two products (doors, windows), three plants. Optimum: 2 doors, 6 windows, profit 36.
    Plant 1 has slack (shadow price 0); plants 2 and 3 are binding (1.5 and 1).
    """
    return Instance(
        profit={"door": 3.0, "window": 5.0},
        usage={
            ("plant1", "door"): 1.0,
            ("plant2", "window"): 2.0,
            ("plant3", "door"): 3.0,
            ("plant3", "window"): 2.0,
        },
        capacity={"plant1": 4.0, "plant2": 12.0, "plant3": 18.0},
    )
