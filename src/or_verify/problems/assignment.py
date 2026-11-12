"""Assignment problem: integer answers from a continuous LP, checked by a combinatorial solver.

Problem
-------
``n`` workers, ``n`` tasks; worker i doing task j costs ``c_ij``. Give each worker exactly
one task and each task exactly one worker, at minimum total cost.

Formulation
-----------
Variables:
    0 <= x_ij <= 1                   (continuous!) 1 if worker i does task j

Objective:
    min  sum_ij c_ij x_ij

Constraints:
    sum_j x_ij = 1                   for every worker i
    sum_i x_ij = 1                   for every task j

Why no integer variables
------------------------
This is the transportation problem with unit supplies and demands, so its constraint
matrix is totally unimodular. The feasible polytope is the *Birkhoff polytope* (doubly
stochastic matrices), and its vertices are exactly the permutation matrices
(Birkhoff-von Neumann theorem). A simplex solver returns a vertex, hence a permutation.

The caveat: when several assignments tie for the optimum, the whole face between them is
optimal, and a solver that does not return a vertex (an interior-point method without
crossover, or a first-order method like PDLP) can return a fractional mixture of them.
``solve`` uses GLOP, a simplex code, so it always returns a vertex.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from ortools.graph.python import linear_sum_assignment
from ortools.math_opt.python import mathopt

TOLERANCE = 1e-6


@dataclass(frozen=True)
class Instance:
    cost: Sequence[Sequence[float]]  # c_ij, square

    @property
    def n(self) -> int:
        return len(self.cost)


@dataclass(frozen=True)
class Solution:
    task_of: list[int]  # task_of[i] = j such that x_ij = 1
    objective: float


def solve(instance: Instance) -> Solution:
    n = instance.n
    model = mathopt.Model(name="assignment")
    x = [
        [model.add_variable(lb=0.0, ub=1.0, name=f"x[{i},{j}]") for j in range(n)] for i in range(n)
    ]
    for i in range(n):
        model.add_linear_constraint(sum(x[i]) == 1)
    for j in range(n):
        model.add_linear_constraint(sum(x[i][j] for i in range(n)) == 1)
    model.minimize(sum(instance.cost[i][j] * x[i][j] for i in range(n) for j in range(n)))

    result = mathopt.solve(model, mathopt.SolverType.GLOP)
    if result.termination.reason != mathopt.TerminationReason.OPTIMAL:
        raise RuntimeError(f"assignment: {result.termination}")

    values = np.array([[result.variable_values(x[i][j]) for j in range(n)] for i in range(n)])
    if not np.allclose(values, np.round(values), atol=TOLERANCE):
        # Would mean the solver returned a non-vertex point; see module docstring.
        raise RuntimeError("assignment LP returned a fractional solution")
    return Solution(
        task_of=[int(np.argmax(row)) for row in values], objective=result.objective_value()
    )


def solve_combinatorial(instance: Instance) -> float:
    """Reference optimum from OR-Tools' linear-sum-assignment solver (integer costs)."""
    solver = linear_sum_assignment.SimpleLinearSumAssignment()
    for i, row in enumerate(instance.cost):
        for j, c in enumerate(row):
            solver.add_arc_with_cost(i, j, int(c))
    if solver.solve() != solver.OPTIMAL:
        raise RuntimeError("linear sum assignment failed")
    return float(solver.optimal_cost())


def check(instance: Instance, solution: Solution, tol: float = TOLERANCE) -> list[str]:
    errors: list[str] = []
    if sorted(solution.task_of) != list(range(instance.n)):
        errors.append(f"not a permutation: {solution.task_of}")
        return errors
    cost = sum(instance.cost[i][j] for i, j in enumerate(solution.task_of))
    if abs(cost - solution.objective) > tol:
        errors.append(f"objective {solution.objective} != recomputed {cost}")
    return errors


def example() -> Instance:
    """Three workers, three tasks. Optimum 5: worker 0->task 1, 1->0, 2->2 (cost 1+2+2).

    Picking each worker's cheapest task greedily (row minima 1, 2, 2 at tasks 1, 0, 2)
    happens to be a permutation here, which is what makes 5 easy to verify by hand: no
    assignment can beat the sum of the row minima.
    """
    return Instance(cost=[[4, 1, 3], [2, 5, 6], [3, 4, 2]])
