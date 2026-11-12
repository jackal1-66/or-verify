"""0/1 knapsack: the smallest interesting MILP, solved with MathOpt+HiGHS and with Gurobi.

Problem
-------
Items ``i`` have value ``v_i`` and weight ``w_i``; the knapsack holds weight ``C``. Pick a
subset of maximum total value that fits.

Formulation
-----------
Variables:
    x_i in {0, 1}                    1 if item i is packed

Objective:
    max  sum_i v_i x_i

Constraints:
    sum_i w_i x_i <= C               (capacity)

LP relaxation and branch-and-bound
----------------------------------
Replacing ``x_i in {0,1}`` by ``0 <= x_i <= 1`` gives the LP relaxation. Its optimum is
an *upper bound* on the integer optimum (we maximise over a larger set). For the
knapsack it has a closed form (Dantzig, 1957): sort items by value density ``v_i/w_i``,
pack greedily, and take the fraction of the first item that does not fit.

A MILP solver runs branch-and-bound on top of this. It solves the relaxation; if some
``x_i`` is fractional it branches into ``x_i = 0`` and ``x_i = 1`` and recurses. A
subtree is pruned when its relaxation bound is no better than the best integer
solution found so far (the *incumbent*). The solver stops when
``gap = (bound - incumbent) / |incumbent|`` is below a tolerance; HiGHS and Gurobi
default to a relative gap of about 1e-4. "Optimal" from a MILP solver therefore means
"within the gap tolerance", not "exactly".

Why also dynamic programming
----------------------------
With integer weights the knapsack can be solved exactly in ``O(n * C)`` by DP over the
remaining capacity. That is pseudo-polynomial: polynomial in the *value* of C, not in the
number of bits needed to write it. ``solve_dp`` is an exact reference that shares no code
or algorithm with the MILP solvers.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from ortools.math_opt.python import mathopt

TOLERANCE = 1e-6


@dataclass(frozen=True)
class Instance:
    value: Sequence[float]  # v_i
    weight: Sequence[int]  # w_i
    capacity: int  # C


@dataclass(frozen=True)
class Solution:
    chosen: list[int]  # indices i with x_i = 1
    objective: float


def solve(instance: Instance, solver: Literal["highs", "gurobi"] = "highs") -> Solution:
    if solver == "gurobi":
        return _solve_gurobi(instance)

    model = mathopt.Model(name="knapsack")
    x = [model.add_binary_variable(name=f"x[{i}]") for i in range(len(instance.value))]
    model.add_linear_constraint(
        sum(w * xi for w, xi in zip(instance.weight, x, strict=True)) <= instance.capacity
    )
    model.maximize(sum(v * xi for v, xi in zip(instance.value, x, strict=True)))

    result = mathopt.solve(model, mathopt.SolverType.HIGHS)
    if result.termination.reason != mathopt.TerminationReason.OPTIMAL:
        raise RuntimeError(f"knapsack: {result.termination}")
    # Binary variables come back as floats such as 0.9999999; round explicitly.
    chosen = [i for i, xi in enumerate(x) if result.variable_values(xi) > 0.5]
    return Solution(chosen=chosen, objective=result.objective_value())


def _solve_gurobi(instance: Instance) -> Solution:
    import gurobipy as gp  # optional dependency, imported only when asked for

    n = len(instance.value)
    with gp.Env(params={"OutputFlag": 0}) as env, gp.Model("knapsack", env=env) as model:
        x = model.addVars(n, vtype=gp.GRB.BINARY, name="x")
        model.addConstr(
            gp.quicksum(instance.weight[i] * x[i] for i in range(n)) <= instance.capacity
        )
        model.setObjective(gp.quicksum(instance.value[i] * x[i] for i in range(n)), gp.GRB.MAXIMIZE)
        model.optimize()
        if model.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f"knapsack (gurobi): status {model.Status}")
        return Solution(chosen=[i for i in range(n) if x[i].X > 0.5], objective=model.ObjVal)


def lp_bound(instance: Instance) -> float:
    """Dantzig's bound: the LP-relaxation optimum, computed greedily without a solver."""
    order = sorted(
        range(len(instance.value)),
        key=lambda i: instance.value[i] / instance.weight[i],
        reverse=True,
    )
    remaining, bound = float(instance.capacity), 0.0
    for i in order:
        take = min(1.0, remaining / instance.weight[i])
        bound += take * instance.value[i]
        remaining -= take * instance.weight[i]
        if remaining <= 0:
            break
    return bound


def solve_lp_relaxation(instance: Instance) -> float:
    """The same LP bound, but from a solver: binaries replaced by 0 <= x_i <= 1."""
    model = mathopt.Model(name="knapsack_lp")
    x = [model.add_variable(lb=0.0, ub=1.0) for _ in instance.value]
    model.add_linear_constraint(
        sum(w * xi for w, xi in zip(instance.weight, x, strict=True)) <= instance.capacity
    )
    model.maximize(sum(v * xi for v, xi in zip(instance.value, x, strict=True)))
    result = mathopt.solve(model, mathopt.SolverType.GLOP)
    if result.termination.reason != mathopt.TerminationReason.OPTIMAL:
        raise RuntimeError(f"knapsack LP: {result.termination}")
    return float(result.objective_value())


def solve_dp(instance: Instance) -> float:
    """Exact optimum by dynamic programming over capacity: best[c] = best value with weight <= c."""
    best = [0.0] * (instance.capacity + 1)
    for v, w in zip(instance.value, instance.weight, strict=True):
        # Iterate capacity downwards so each item is used at most once.
        for c in range(instance.capacity, w - 1, -1):
            best[c] = max(best[c], best[c - w] + v)
    return best[instance.capacity]


def check(instance: Instance, solution: Solution, tol: float = TOLERANCE) -> list[str]:
    errors: list[str] = []
    if len(set(solution.chosen)) != len(solution.chosen):
        errors.append("an item is chosen twice")
    weight = sum(instance.weight[i] for i in solution.chosen)
    if weight > instance.capacity:
        errors.append(f"weight {weight} exceeds capacity {instance.capacity}")
    value = sum(instance.value[i] for i in solution.chosen)
    if abs(value - solution.objective) > tol:
        errors.append(f"objective {solution.objective} != recomputed {value}")
    return errors


def example() -> Instance:
    """Four items, capacity 10. Optimum 95 = items 0 and 3 (weights 5 + 5 = 10).

    Densities v/w are 10, 7.5, 10, 9. Greedy by density packs items 0 and 2 (value 90,
    weight 9) and then nothing else fits, so greedy is suboptimal. The LP relaxation
    tops up with 1/5 of item 3: bound 90 + 45/5 = 99. So greedy 90 < optimum 95 < LP 99.
    """
    return Instance(value=[50, 30, 40, 45], weight=[5, 4, 4, 5], capacity=10)
