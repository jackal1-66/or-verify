"""Transportation problem: an LP whose optimum is integral for free, solved with raw HiGHS.

Problem
-------
Plants ``i`` have supply ``s_i``; customers ``j`` have demand ``d_j``; shipping one unit
from i to j costs ``c_ij``. Ship enough to meet every demand at minimum cost.

Formulation
-----------
Variables:
    x_ij >= 0                        units shipped from plant i to customer j

Objective:
    min  sum_ij c_ij x_ij

Constraints:
    sum_j x_ij <= s_i                for every plant i      (supply)
    sum_i x_ij >= d_j                for every customer j   (demand)

Total unimodularity
-------------------
The constraint matrix has one +1 per variable in a supply row and one +1 in a demand row:
it is the incidence matrix of a bipartite graph. Such matrices are *totally unimodular*
(every square sub-determinant is 0 or +-1). By Cramer's rule every vertex of
``{x : Ax <= b, x >= 0}`` is then integral whenever ``b`` is integral. So the LP
relaxation already returns whole units and no integer variables or branch-and-bound are
needed. The same holds for assignment, shortest path, max-flow and min-cost flow.

Why build the matrix by hand here
---------------------------------
Modelling layers (Pyomo, MathOpt, gurobipy) eventually hand the solver exactly this:
a cost vector, column bounds, and a sparse row matrix with row bounds. ``solve`` builds
that directly with ``highspy`` so the mapping from algebra to arrays is explicit.
``solve_min_cost_flow`` solves the same problem as a network flow, a combinatorial
algorithm that never sees a matrix, as an independent cross-check.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import highspy
import numpy as np
from ortools.graph.python import min_cost_flow

TOLERANCE = 1e-6


@dataclass(frozen=True)
class Instance:
    supply: Sequence[float]  # s_i
    demand: Sequence[float]  # d_j
    cost: Sequence[Sequence[float]]  # c_ij, len(supply) rows x len(demand) columns


@dataclass(frozen=True)
class Solution:
    shipment: np.ndarray  # x_ij, shape (plants, customers)
    objective: float


def solve(instance: Instance) -> Solution:
    n_plants, n_customers = len(instance.supply), len(instance.demand)
    n_vars = n_plants * n_customers

    def col(i: int, j: int) -> int:  # x_ij is stored row-major in the column vector
        return i * n_customers + j

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    inf = highspy.kHighsInf

    costs = np.asarray(instance.cost, dtype=float).reshape(n_vars)
    no_entries = np.array([], dtype=np.int32)
    h.addCols(n_vars, costs, np.zeros(n_vars), np.full(n_vars, inf), 0, no_entries, no_entries, [])

    # Rows are passed in compressed sparse row form: row r's nonzeros are
    # indices[starts[r]:starts[r+1]] with coefficients values[...] (all 1 here).
    supply_idx = [col(i, j) for i in range(n_plants) for j in range(n_customers)]
    h.addRows(
        n_plants,
        np.full(n_plants, -inf),  # row lower bounds
        np.asarray(instance.supply, dtype=float),  # row upper bounds
        n_vars,
        np.arange(0, n_vars, n_customers, dtype=np.int32),
        np.asarray(supply_idx, dtype=np.int32),
        np.ones(n_vars),
    )
    demand_idx = [col(i, j) for j in range(n_customers) for i in range(n_plants)]
    h.addRows(
        n_customers,
        np.asarray(instance.demand, dtype=float),
        np.full(n_customers, inf),
        n_vars,
        np.arange(0, n_vars, n_plants, dtype=np.int32),
        np.asarray(demand_idx, dtype=np.int32),
        np.ones(n_vars),
    )

    h.run()
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(f"transportation: {h.modelStatusToString(h.getModelStatus())}")
    x = np.asarray(h.getSolution().col_value).reshape(n_plants, n_customers)
    return Solution(shipment=x, objective=float(h.getInfo().objective_function_value))


def solve_min_cost_flow(instance: Instance) -> float:
    """Same problem as a network: source -> plants -> customers -> sink. Integer data only.

    Returns the optimal cost. Supplies and demands are node imbalances; arcs from plants to
    customers have unbounded capacity, so a single big number stands in for infinity.
    """
    n_plants, n_customers = len(instance.supply), len(instance.demand)
    total_demand = int(sum(instance.demand))
    flow = min_cost_flow.SimpleMinCostFlow()
    plants = range(n_plants)
    customers = range(n_plants, n_plants + n_customers)
    sink = n_plants + n_customers  # absorbs supply beyond demand at zero cost

    for i, p in enumerate(plants):
        flow.set_node_supply(p, int(instance.supply[i]))
        flow.add_arc_with_capacity_and_unit_cost(p, sink, int(instance.supply[i]), 0)
        for j, c in enumerate(customers):
            flow.add_arc_with_capacity_and_unit_cost(p, c, total_demand, int(instance.cost[i][j]))
    for j, c in enumerate(customers):
        flow.set_node_supply(c, -int(instance.demand[j]))
    flow.set_node_supply(sink, -int(sum(instance.supply) - total_demand))

    if flow.solve() != flow.OPTIMAL:
        raise RuntimeError("min cost flow did not find an optimum")
    return float(flow.optimal_cost())


def check(instance: Instance, solution: Solution, tol: float = TOLERANCE) -> list[str]:
    x = solution.shipment
    errors: list[str] = []
    if (x < -tol).any():
        errors.append("negative shipment")
    for i, s in enumerate(instance.supply):
        if x[i].sum() > s + tol:
            errors.append(f"plant {i} ships {x[i].sum()} > supply {s}")
    for j, d in enumerate(instance.demand):
        if x[:, j].sum() < d - tol:
            errors.append(f"customer {j} receives {x[:, j].sum()} < demand {d}")
    cost = float((np.asarray(instance.cost) * x).sum())
    if abs(cost - solution.objective) > tol:
        errors.append(f"objective {solution.objective} != recomputed {cost}")
    return errors


def example() -> Instance:
    """Two plants, three customers. Hand solution, optimum 125.

    Plant 1 serves customer 1 entirely (cost 1). Plant 0 cannot cover both customers 0 and
    2 (25 > 20), so 5 units go plant 1 -> customer 0 (extra cost 1 per unit, versus 2 for
    customer 2). Cost: 25*1 + 5*3 + 5*2 + 15*5 = 125.
    """
    return Instance(supply=[20, 30], demand=[10, 25, 15], cost=[[2, 4, 5], [3, 1, 7]])
