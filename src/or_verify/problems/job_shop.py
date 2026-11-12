"""Job-shop scheduling: CP-SAT interval variables versus the big-M disjunctive MILP.

Problem
-------
Each job ``j`` is a fixed sequence of operations; operation ``(j, k)`` must run on machine
``m_jk`` for ``p_jk`` time units, uninterrupted. A machine runs one operation at a time,
and an operation starts only after the previous operation of its job ends. Minimise the
makespan (the time the last operation finishes).

CP-SAT formulation
------------------
Variables:
    start_jk, end_jk in [0, H]       integer, H = sum of all durations (a trivial horizon)
    interval_jk = [start_jk, end_jk) with fixed size p_jk
    makespan in [0, H]

Constraints:
    end_jk <= start_j,k+1            precedence inside each job
    NoOverlap({interval_jk : m_jk = m})   for every machine m
    makespan >= end_j,last           for every job

Objective:
    min makespan

``NoOverlap`` is a *global constraint*: one constraint over all intervals on a machine,
with dedicated propagation algorithms (edge finding, not-first/not-last) that reason
about the whole set at once. For example: "these three operations need 12 units of time
and must all fit in [0, 10), so the model is infeasible."

MILP formulation (disjunctive, big-M)
-------------------------------------
For every pair of operations o, o' on the same machine, a binary ``z_oo'`` says which
goes first:

    s_o + p_o <= s_o' + M (1 - z_oo')      if z = 1, o before o'
    s_o' + p_o' <= s_o + M z_oo'           if z = 0, o' before o

With ``M = H`` these are valid but extremely weak. In the LP relaxation ``z = 1/2``
makes both rows slack by ``M/2``, so the root bound ignores machine conflicts entirely
and is just the longest job. The number of binaries grows quadratically in the
operations per machine. On FT06 (6x6) HiGHS still proves the optimum in under a second;
from 10x5 upwards it no longer closes the gap within 30 s while CP-SAT proves optimality
in seconds (measured in ``scripts/job_shop_engines.py``, see docs/notes.md). This is why
scheduling is usually done with CP, and why MILP scheduling models use time-indexed
formulations instead when they must.

Lower bound used in tests: ``max(longest job, most loaded machine)``.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from itertools import combinations, pairwise

from ortools.math_opt.python import mathopt
from ortools.sat.python import cp_model

# An operation is (machine, duration); a job is the ordered list of its operations.
Operation = tuple[int, int]


@dataclass(frozen=True)
class Instance:
    jobs: Sequence[Sequence[Operation]]

    @property
    def horizon(self) -> int:
        return sum(p for job in self.jobs for _, p in job)

    @property
    def machines(self) -> set[int]:
        return {m for job in self.jobs for m, _ in job}

    def operations(self) -> list[tuple[int, int]]:
        return [(j, k) for j, job in enumerate(self.jobs) for k in range(len(job))]


@dataclass(frozen=True)
class Solution:
    start: dict[tuple[int, int], int]  # start time of operation (job, position)
    makespan: int
    proven_optimal: bool
    seconds: float


def lower_bound(instance: Instance) -> int:
    longest_job = max(sum(p for _, p in job) for job in instance.jobs)
    machine_load = max(
        sum(p for job in instance.jobs for mm, p in job if mm == m) for m in instance.machines
    )
    return max(longest_job, machine_load)


def solve(instance: Instance, time_limit: float = 60.0) -> Solution:
    model = cp_model.CpModel()
    H = instance.horizon
    start: dict[tuple[int, int], cp_model.IntVar] = {}
    end: dict[tuple[int, int], cp_model.IntVar] = {}
    intervals_on: dict[int, list[cp_model.IntervalVar]] = {m: [] for m in instance.machines}
    for j, k in instance.operations():
        machine, duration = instance.jobs[j][k]
        start[j, k] = model.new_int_var(0, H, f"start[{j},{k}]")
        end[j, k] = model.new_int_var(0, H, f"end[{j},{k}]")
        intervals_on[machine].append(
            model.new_interval_var(start[j, k], duration, end[j, k], f"op[{j},{k}]")
        )
    for j, job in enumerate(instance.jobs):
        for k in range(len(job) - 1):
            model.add(end[j, k] <= start[j, k + 1])
    for intervals in intervals_on.values():
        model.add_no_overlap(intervals)

    makespan = model.new_int_var(0, H, "makespan")
    model.add_max_equality(makespan, [end[j, len(job) - 1] for j, job in enumerate(instance.jobs)])
    model.minimize(makespan)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = 8
    t0 = time.perf_counter()
    status = solver.solve(model)
    seconds = time.perf_counter() - t0
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"job shop CP-SAT: {solver.status_name(status)}")
    return Solution(
        start={op: solver.value(v) for op, v in start.items()},
        makespan=solver.value(makespan),
        proven_optimal=status == cp_model.OPTIMAL,
        seconds=seconds,
    )


def solve_milp(instance: Instance, time_limit: float = 60.0) -> Solution:
    model = mathopt.Model(name="job_shop_disjunctive")
    M = instance.horizon
    s = {op: model.add_variable(lb=0, ub=M, name=f"s[{op}]") for op in instance.operations()}

    def p(op: tuple[int, int]) -> int:
        return instance.jobs[op[0]][op[1]][1]

    for j, job in enumerate(instance.jobs):
        for k in range(len(job) - 1):
            model.add_linear_constraint(s[j, k] + p((j, k)) <= s[j, k + 1])
    for m in instance.machines:
        on_m = [op for op in instance.operations() if instance.jobs[op[0]][op[1]][0] == m]
        for a, b in combinations(on_m, 2):
            z = model.add_binary_variable(name=f"z[{a},{b}]")
            model.add_linear_constraint(s[a] + p(a) <= s[b] + M * (1 - z))
            model.add_linear_constraint(s[b] + p(b) <= s[a] + M * z)

    makespan = model.add_variable(lb=0, ub=M, name="makespan")
    for j, job in enumerate(instance.jobs):
        last = (j, len(job) - 1)
        model.add_linear_constraint(makespan >= s[last] + p(last))
    model.minimize(makespan)

    params = mathopt.SolveParameters(time_limit=timedelta(seconds=time_limit))
    t0 = time.perf_counter()
    result = mathopt.solve(model, mathopt.SolverType.HIGHS, params=params)
    seconds = time.perf_counter() - t0
    reason = result.termination.reason
    if reason not in (mathopt.TerminationReason.OPTIMAL, mathopt.TerminationReason.FEASIBLE):
        raise RuntimeError(f"job shop MILP: {result.termination}")
    # Start times are integral at a vertex here only up to solver tolerance; round them.
    start = {op: round(result.variable_values(v)) for op, v in s.items()}
    return Solution(
        start=start,
        makespan=round(result.objective_value()),
        proven_optimal=reason == mathopt.TerminationReason.OPTIMAL,
        seconds=seconds,
    )


def check(instance: Instance, solution: Solution) -> list[str]:
    errors: list[str] = []
    end = {}
    for j, k in instance.operations():
        duration = instance.jobs[j][k][1]
        if solution.start[j, k] < 0:
            errors.append(f"operation {(j, k)} starts before 0")
        end[j, k] = solution.start[j, k] + duration
        if k > 0 and solution.start[j, k] < end[j, k - 1]:
            errors.append(f"operation {(j, k)} starts before {(j, k - 1)} ends")
    for m in instance.machines:
        on_m = sorted(
            (solution.start[op], end[op], op)
            for op in instance.operations()
            if instance.jobs[op[0]][op[1]][0] == m
        )
        for (_, end_a, a), (start_b, _, b) in pairwise(on_m):
            if start_b < end_a:
                errors.append(f"machine {m}: {a} and {b} overlap")
    if max(end.values()) != solution.makespan:
        errors.append(f"makespan {solution.makespan} != last end {max(end.values())}")
    return errors


def example() -> Instance:
    """Three jobs on three machines; optimum makespan 11 (the OR-Tools tutorial instance).

    Lower bound: machine 1 has load 2 + 4 + 4 = 10 and job 1 has length 7, so >= 10.
    """
    return Instance(
        jobs=[
            [(0, 3), (1, 2), (2, 2)],
            [(0, 2), (2, 1), (1, 4)],
            [(1, 4), (2, 3)],
        ]
    )


def ft06() -> Instance:
    """Fisher & Thompson (1963) 6x6 benchmark from OR-Library; proven optimum makespan 55."""
    data = [
        [2, 1, 0, 3, 1, 6, 3, 7, 5, 3, 4, 6],
        [1, 8, 2, 5, 4, 10, 5, 10, 0, 10, 3, 4],
        [2, 5, 3, 4, 5, 8, 0, 9, 1, 1, 4, 7],
        [1, 5, 0, 5, 2, 5, 3, 3, 4, 8, 5, 9],
        [2, 9, 1, 3, 4, 5, 5, 4, 0, 3, 3, 1],
        [1, 3, 3, 3, 5, 9, 0, 10, 4, 4, 2, 1],
    ]
    return Instance(jobs=[list(zip(row[::2], row[1::2], strict=True)) for row in data])
