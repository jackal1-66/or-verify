"""Bin packing: one model, two engines (MILP branch-and-bound vs CP-SAT), and symmetry.

Problem
-------
Items ``i`` have sizes ``s_i``; every bin holds ``C``. Pack all items into as few bins
as possible.

Formulation (shared by both engines)
------------------------------------
``B`` is an upper bound on the number of bins, from the first-fit-decreasing heuristic.

Variables:
    x_ib in {0, 1}                   item i goes into bin b
    y_b  in {0, 1}                   bin b is used

Objective:
    min  sum_b y_b

Constraints:
    sum_b x_ib = 1                   for every item i    (packed exactly once)
    sum_i s_i x_ib <= C y_b          for every bin b     (capacity; unused => empty)
    x_ib <= y_b                      for every i, b      (tightening, as in facility_location)

Symmetry
--------
Bins are interchangeable: any solution can be relabelled in ``B!`` ways, all with the
same cost. Branch-and-bound cannot prune a subtree just because it is a relabelled copy
of one already explored, so symmetry multiplies the work. Two standard symmetry breakers,
used when ``symmetry_breaking=True``:

    y_b >= y_{b+1}                   use bins in order
    x_ib = 0  for b > i              with items sorted by decreasing size, item i may only
                                     go into the first i+1 bins (item 0 always in bin 0)

These keep at least one optimal solution (relabel any optimum so that bins are numbered
by their largest item) and cut off the rest.

Bounds
------
Lower bound L1 = ceil(sum_i s_i / C). The LP relaxation of the formulation above is
exactly ``sum_i s_i / C``, so the MILP's root bound is L1 and no better. When the true
optimum exceeds L1, the relaxation alone cannot prove it and the search must.

MILP versus CP-SAT
------------------
HiGHS solves LP relaxations and branches. CP-SAT is a SAT solver with clause learning
(it learns *why* a partial assignment failed and never repeats that conflict), extended
with integer propagation and its own LP relaxation, running several strategies in
parallel. On packing and scheduling problems with weak LP bounds CP-SAT is often much
faster; on problems with strong LP structure MILP solvers win.
"""

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Literal

from ortools.math_opt.python import mathopt
from ortools.sat.python import cp_model

Engine = Literal["milp", "cpsat"]


@dataclass(frozen=True)
class Instance:
    sizes: Sequence[int]  # s_i
    capacity: int  # C


@dataclass(frozen=True)
class Solution:
    bin_of: list[int]  # bin index of each item, in the original item order
    n_bins: int
    proven_optimal: bool  # False if the time limit stopped the search
    seconds: float


def lower_bound(instance: Instance) -> int:
    return math.ceil(sum(instance.sizes) / instance.capacity)


def first_fit_decreasing(instance: Instance) -> list[int]:
    """Largest item first, into the first bin with room. At most 11/9 OPT + 6/9 bins (Dosa 2007)."""
    order = sorted(range(len(instance.sizes)), key=lambda i: -instance.sizes[i])
    loads: list[int] = []
    bin_of = [0] * len(instance.sizes)
    for i in order:
        for b, load in enumerate(loads):
            if load + instance.sizes[i] <= instance.capacity:
                loads[b] += instance.sizes[i]
                bin_of[i] = b
                break
        else:
            loads.append(instance.sizes[i])
            bin_of[i] = len(loads) - 1
    return bin_of


def solve(
    instance: Instance,
    engine: Engine = "cpsat",
    symmetry_breaking: bool = True,
    time_limit: float = 60.0,
) -> Solution:
    # Sort items by decreasing size (needed by the symmetry breaker), remember where each
    # came from so the answer is reported in the caller's order.
    order = sorted(range(len(instance.sizes)), key=lambda i: -instance.sizes[i])
    sizes = [instance.sizes[i] for i in order]
    n_bins = max(first_fit_decreasing(instance)) + 1

    start = time.perf_counter()
    if engine == "milp":
        sorted_bin_of, proven = _solve_milp(
            sizes, instance.capacity, n_bins, symmetry_breaking, time_limit
        )
    else:
        sorted_bin_of, proven = _solve_cpsat(
            sizes, instance.capacity, n_bins, symmetry_breaking, time_limit
        )
    seconds = time.perf_counter() - start

    bin_of = [0] * len(sizes)
    for k, i in enumerate(order):
        bin_of[i] = sorted_bin_of[k]
    return Solution(bin_of=bin_of, n_bins=len(set(bin_of)), proven_optimal=proven, seconds=seconds)


def _allowed(i: int, b: int, symmetry_breaking: bool) -> bool:
    return not symmetry_breaking or b <= i


def _solve_milp(
    sizes: list[int], capacity: int, n_bins: int, symmetry_breaking: bool, time_limit: float
) -> tuple[list[int], bool]:
    items, bins = range(len(sizes)), range(n_bins)
    model = mathopt.Model(name="bin_packing")
    y = [model.add_binary_variable(name=f"y[{b}]") for b in bins]
    # Variables excluded by symmetry breaking are simply never created.
    x = {
        (i, b): model.add_binary_variable(name=f"x[{i},{b}]")
        for i in items
        for b in bins
        if _allowed(i, b, symmetry_breaking)
    }
    for i in items:
        model.add_linear_constraint(sum(x[i, b] for b in bins if (i, b) in x) == 1)
    for b in bins:
        in_bin = [(i, x[i, b]) for i in items if (i, b) in x]
        model.add_linear_constraint(sum(sizes[i] * v for i, v in in_bin) <= capacity * y[b])
        for _, v in in_bin:
            model.add_linear_constraint(v <= y[b])
    if symmetry_breaking:
        for b in range(n_bins - 1):
            model.add_linear_constraint(y[b] >= y[b + 1])
    model.minimize(sum(y))

    params = mathopt.SolveParameters(time_limit=timedelta(seconds=time_limit))
    result = mathopt.solve(model, mathopt.SolverType.HIGHS, params=params)
    reason = result.termination.reason
    if reason not in (mathopt.TerminationReason.OPTIMAL, mathopt.TerminationReason.FEASIBLE):
        raise RuntimeError(f"bin packing MILP: {result.termination}")
    bin_of = [
        next(b for b in bins if (i, b) in x and result.variable_values(x[i, b]) > 0.5)
        for i in items
    ]
    return bin_of, reason == mathopt.TerminationReason.OPTIMAL


def _solve_cpsat(
    sizes: list[int], capacity: int, n_bins: int, symmetry_breaking: bool, time_limit: float
) -> tuple[list[int], bool]:
    items, bins = range(len(sizes)), range(n_bins)
    model = cp_model.CpModel()
    y = [model.new_bool_var(f"y[{b}]") for b in bins]
    x = {
        (i, b): model.new_bool_var(f"x[{i},{b}]")
        for i in items
        for b in bins
        if _allowed(i, b, symmetry_breaking)
    }
    for i in items:
        model.add_exactly_one(x[i, b] for b in bins if (i, b) in x)
    for b in bins:
        in_bin = [(i, x[i, b]) for i in items if (i, b) in x]
        model.add(sum(sizes[i] * v for i, v in in_bin) <= capacity * y[b])
        for _, v in in_bin:
            model.add_implication(v, y[b])  # the logical form of x_ib <= y_b
    if symmetry_breaking:
        for b in range(n_bins - 1):
            model.add_implication(y[b + 1], y[b])
    model.minimize(sum(y))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = 8
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"bin packing CP-SAT: {solver.status_name(status)}")
    bin_of = [next(b for b in bins if (i, b) in x and solver.boolean_value(x[i, b])) for i in items]
    return bin_of, status == cp_model.OPTIMAL


def check(instance: Instance, solution: Solution) -> list[str]:
    errors: list[str] = []
    if len(solution.bin_of) != len(instance.sizes):
        return [f"{len(solution.bin_of)} assignments for {len(instance.sizes)} items"]
    loads: dict[int, int] = {}
    for i, b in enumerate(solution.bin_of):
        loads[b] = loads.get(b, 0) + instance.sizes[i]
    for b, load in loads.items():
        if load > instance.capacity:
            errors.append(f"bin {b} load {load} > capacity {instance.capacity}")
    if len(loads) != solution.n_bins:
        errors.append(f"reported {solution.n_bins} bins, used {len(loads)}")
    return errors


def example() -> Instance:
    """Six items, capacity 10, sizes sum to 30: L1 = 3, and 3 bins are reachable.

    {6, 4}, {5, 5}, {7, 3}. First-fit decreasing also finds 3 here.
    """
    return Instance(sizes=[4, 5, 6, 5, 7, 3], capacity=10)


def hard_example() -> Instance:
    """Optimum 3 but L1 = 2: three items of size 6 with capacity 10 cannot share bins.

    The LP bound says 18/10 -> 2 bins; any search must prove 2 impossible.
    """
    return Instance(sizes=[6, 6, 6], capacity=10)
