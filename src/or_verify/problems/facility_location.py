"""Capacitated facility location: the same MILP written weakly and strongly, with the gap measured.

Problem
-------
Candidate facilities ``i`` cost ``f_i`` to open and can serve at most ``Q_i`` units.
Customers ``j`` demand ``d_j``; serving all of j's demand from i costs ``c_ij``. Choose
which facilities to open and how to serve every customer at minimum total cost.

Formulation
-----------
Variables:
    y_i in {0, 1}                    facility i is open
    0 <= x_ij <= 1                   fraction of customer j's demand served by facility i

Objective:
    min  sum_i f_i y_i + sum_ij c_ij x_ij

Constraints:
    sum_i x_ij = 1                   for every customer j          (demand met)
    sum_j d_j x_ij <= Q_i y_i        for every facility i          (capacity; closed => 0)
    x_ij <= y_i                      for every i, j                (STRONG formulation only)

Weak versus strong
------------------
Both versions have exactly the same integer solutions: if ``y_i = 0`` the capacity row
already forces every ``x_ij = 0``, so the extra rows ``x_ij <= y_i`` remove no integer
point. They remove many *fractional* points. In the LP relaxation of the weak version
the cheapest choice is ``y_i = sum_j d_j x_ij / Q_i``: a facility serving 10% of its
capacity pays only 10% of its fixed cost. With ``x_ij <= y_i`` it must pay at least the
largest fraction of any customer it serves, which is much closer to the truth.

Geometrically, the strong formulation's LP polytope is a tighter hull around the same
integer points. The LP bound is higher (for a minimisation), so branch-and-bound prunes
more and explores fewer nodes. Adding n_facilities * n_customers rows makes every LP
larger, yet usually makes the whole MILP much faster. This trade (more constraints,
tighter relaxation) is the central skill of MILP modelling. ``compare_formulations``
measures it rather than asserting it.

Integrality gap reported here: ``(z_MILP - z_LP) / z_MILP`` for one instance.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pyomo.environ as pyo
from pyomo.contrib.solver.common.factory import SolverFactory

Formulation = Literal["weak", "strong"]
Solver = Literal["highs", "gurobi"]
TOLERANCE = 1e-6

# Name of each backend in Pyomo's newer solver interface, and the key under which it
# reports the branch-and-bound node count.
_PYOMO_SOLVER = {"highs": ("highs", "mip_node_count"), "gurobi": ("gurobi_persistent", "NodeCount")}


@dataclass(frozen=True)
class Instance:
    fixed_cost: Sequence[float]  # f_i
    capacity: Sequence[float]  # Q_i
    demand: Sequence[float]  # d_j
    serve_cost: Sequence[Sequence[float]]  # c_ij, facilities x customers

    @property
    def n_facilities(self) -> int:
        return len(self.fixed_cost)

    @property
    def n_customers(self) -> int:
        return len(self.demand)


@dataclass(frozen=True)
class Solution:
    open: list[int]  # facilities with y_i = 1
    serve: np.ndarray  # x_ij, shape (facilities, customers)
    objective: float
    nodes: int  # branch-and-bound nodes the solver explored
    seconds: float  # solver wall time


def build(instance: Instance, formulation: Formulation) -> pyo.ConcreteModel:
    m = pyo.ConcreteModel(f"facility_location_{formulation}")
    m.I = pyo.RangeSet(0, instance.n_facilities - 1)
    m.J = pyo.RangeSet(0, instance.n_customers - 1)
    m.y = pyo.Var(m.I, domain=pyo.Binary)
    m.x = pyo.Var(m.I, m.J, bounds=(0.0, 1.0))

    m.cost = pyo.Objective(
        expr=sum(instance.fixed_cost[i] * m.y[i] for i in m.I)
        + sum(instance.serve_cost[i][j] * m.x[i, j] for i in m.I for j in m.J)
    )
    m.demand = pyo.Constraint(m.J, rule=lambda m, j: sum(m.x[i, j] for i in m.I) == 1)
    m.capacity = pyo.Constraint(
        m.I,
        rule=lambda m, i: (
            sum(instance.demand[j] * m.x[i, j] for j in m.J) <= instance.capacity[i] * m.y[i]
        ),
    )
    if formulation == "strong":
        m.link = pyo.Constraint(m.I, m.J, rule=lambda m, i, j: m.x[i, j] <= m.y[i])
    return m


def solve(
    instance: Instance,
    formulation: Formulation = "strong",
    solver: Solver = "highs",
    plain_branch_and_bound: bool = False,
) -> Solution:
    """Solve to proven optimality.

    ``plain_branch_and_bound`` switches off Gurobi's presolve and cutting planes, so the
    node count reflects the formulation alone (HiGHS has no switch for cuts).
    """
    m = build(instance, formulation)
    name, node_key = _PYOMO_SOLVER[solver]
    # mip_rel_gap / MIPGap = 0: prove exact optimality, so both formulations and both
    # solvers must agree to numerical precision rather than to within 0.01%.
    options: dict[str, float] = {"mip_rel_gap": 0.0} if solver == "highs" else {"MIPGap": 0.0}
    if plain_branch_and_bound:
        if solver != "gurobi":
            raise ValueError("plain_branch_and_bound is only supported with gurobi")
        options |= {"Cuts": 0, "Presolve": 0}
    result = SolverFactory(name).solve(m, solver_options=options)
    if result.termination_condition.name != "convergenceCriteriaSatisfied":
        raise RuntimeError(f"facility location: {result.termination_condition}")

    serve = np.array([[pyo.value(m.x[i, j]) for j in m.J] for i in m.I])
    return Solution(
        open=[i for i in m.I if pyo.value(m.y[i]) > 0.5],
        serve=serve,
        objective=float(result.incumbent_objective),
        nodes=int(result.extra_info[node_key]),
        seconds=float(result.timing_info.wall_time),
    )


def lp_relaxation(instance: Instance, formulation: Formulation) -> float:
    m = build(instance, formulation)
    # Turns every Binary into a continuous variable on [0, 1], in place.
    pyo.TransformationFactory("core.relax_integer_vars").apply_to(m)
    result = SolverFactory("highs").solve(m)
    if result.termination_condition.name != "convergenceCriteriaSatisfied":
        raise RuntimeError(f"facility location LP: {result.termination_condition}")
    return float(result.incumbent_objective)


@dataclass(frozen=True)
class Comparison:
    formulation: Formulation
    lp_bound: float
    optimum: float
    integrality_gap: float  # (optimum - lp_bound) / optimum
    nodes: int
    seconds: float


def compare_formulations(
    instance: Instance, solver: Solver = "highs", plain_branch_and_bound: bool = False
) -> list[Comparison]:
    rows = []
    for formulation in ("weak", "strong"):
        bound = lp_relaxation(instance, formulation)
        sol = solve(instance, formulation, solver, plain_branch_and_bound)
        rows.append(
            Comparison(
                formulation=formulation,
                lp_bound=bound,
                optimum=sol.objective,
                integrality_gap=(sol.objective - bound) / sol.objective,
                nodes=sol.nodes,
                seconds=sol.seconds,
            )
        )
    return rows


def check(instance: Instance, solution: Solution, tol: float = TOLERANCE) -> list[str]:
    x = solution.serve
    errors: list[str] = []
    if (x < -tol).any() or (x > 1 + tol).any():
        errors.append("serve fractions outside [0, 1]")
    for j in range(instance.n_customers):
        if abs(x[:, j].sum() - 1) > tol:
            errors.append(f"customer {j} served {x[:, j].sum():.6f} of its demand")
    is_open = np.zeros(instance.n_facilities, dtype=bool)
    is_open[solution.open] = True
    demand = np.asarray(instance.demand, dtype=float)
    for i in range(instance.n_facilities):
        load = float(x[i] @ demand)
        if not is_open[i] and load > tol:
            errors.append(f"closed facility {i} serves load {load}")
        if load > instance.capacity[i] + tol:
            errors.append(f"facility {i} load {load} exceeds capacity {instance.capacity[i]}")
    cost = sum(instance.fixed_cost[i] for i in solution.open) + float(
        (np.asarray(instance.serve_cost) * x).sum()
    )
    if abs(cost - solution.objective) > tol * max(1.0, abs(cost)):
        errors.append(f"objective {solution.objective} != recomputed {cost}")
    return errors


def random_instance(
    n_facilities: int, n_customers: int, seed: int, capacity_ratio: float = 3.0
) -> Instance:
    """Points in the unit square; serving cost = distance x demand x 10.

    ``capacity_ratio`` = total capacity / total demand; large values approach the
    uncapacitated problem, where the weak formulation's relaxation is at its worst.
    """
    rng = np.random.default_rng(seed)
    facilities = rng.random((n_facilities, 2))
    customers = rng.random((n_customers, 2))
    demand = rng.integers(5, 36, size=n_customers).astype(float)
    distance = np.linalg.norm(facilities[:, None, :] - customers[None, :, :], axis=2)
    capacity = np.full(n_facilities, capacity_ratio * demand.sum() / n_facilities)
    fixed_cost = rng.uniform(100, 300, size=n_facilities)
    return Instance(
        fixed_cost=fixed_cost.tolist(),
        capacity=capacity.tolist(),
        demand=demand.tolist(),
        serve_cost=(10 * distance * demand[None, :]).tolist(),
    )


def example() -> Instance:
    """Two sites, two customers, solvable by hand. Optimum 113: open only site 0.

    Opening site 0 (100) and serving both customers from it (5 + 8) costs 113.
    Site 1 alone: 120 + 9 + 4 = 133. Both: 220 + 5 + 4 = 229. Site 0 has room (cap 20).
    Weak LP: y_0 = 20/20 = 1 already, so the bound is 113 too. The tiny case shows no
    gap; the gap appears on larger instances (``scripts/facility_location_gap.py``).
    """
    return Instance(
        fixed_cost=[100, 120],
        capacity=[20, 20],
        demand=[10, 10],
        serve_cost=[[5, 8], [9, 4]],
    )
