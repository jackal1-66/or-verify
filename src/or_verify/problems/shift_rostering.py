"""Shift rostering with CP-SAT: hard rules, soft wishes, and elastic coverage.

Problem
-------
Employees ``e`` are rostered over days ``d`` onto shifts ``s`` (e.g. early, late, night).
Each (day, shift) needs ``demand_ds`` people. Labour rules must hold; personal requests
("not on Saturday's night shift") should be honoured where possible.

Formulation
-----------
Variables:
    w_eds in {0, 1}                  employee e works shift s on day d
    short_ds in {0..demand_ds}       uncovered positions on (d, s)    (elastic coverage)

Hard constraints:
    sum_s w_eds <= 1                                  one shift per day
    w_e,d,s + w_e,d+1,s' <= 1   for (s, s') forbidden rest violations (night -> early)
    min_shifts <= sum_ds w_eds <= max_shifts          contract hours
    sum_{d in window} sum_s w_eds <= max_consecutive  every window of max_consecutive+1 days

Soft constraints (in the objective):
    sum_e w_eds + short_ds >= demand_ds               coverage, shortfall penalised
    request (e, d, s) with weight r: pay r * w_eds    wishes

Objective:
    min  SHORTFALL_PENALTY * sum_ds short_ds  +  sum_requests r * w_eds

Hard versus soft
----------------
A hard constraint that cannot be met makes the model infeasible, and "INFEASIBLE" says
nothing about *where* the staff is missing. Making coverage *elastic* (adding a shortfall
variable with a large penalty) keeps the model feasible and turns the answer into a
diagnosis: "Tuesday night is one person short". The penalty must dominate every other
term, so that the solver never trades a missing nurse for a granted wish. With requests
weighted at most ``max_request_weight`` each, a penalty above the total request weight
guarantees this lexicographic priority.

Why CP-SAT
----------
Everything is Boolean with small integer sums: the natural territory of SAT-based
solvers. The sliding-window rule is written as one linear constraint per window. CP-SAT
also offers ``add_automaton`` for arbitrary sequence rules (a regular-language constraint)
when patterns get more complex than windows.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ortools.sat.python import cp_model

Shift = int  # index into Instance.shifts


@dataclass(frozen=True)
class Instance:
    n_employees: int
    n_days: int
    shifts: Sequence[str]
    demand: Sequence[Sequence[int]]  # demand[d][s]
    min_shifts: int
    max_shifts: int
    max_consecutive: int
    forbidden_transitions: Sequence[tuple[Shift, Shift]]  # (s on day d, s' on day d+1)
    requests: Mapping[tuple[int, int, Shift], int] = field(default_factory=dict)  # (e,d,s)->weight

    @property
    def shortfall_penalty(self) -> int:
        # Strictly more than all requests together: coverage always wins (see docstring).
        return 1 + sum(self.requests.values())


@dataclass(frozen=True)
class Solution:
    shift_of: dict[tuple[int, int], Shift | None]  # (employee, day) -> shift or day off
    shortfall: dict[tuple[int, Shift], int]  # (day, shift) -> uncovered positions, nonzero only
    violated_requests: list[tuple[int, int, Shift]]
    objective: int


def solve(instance: Instance, time_limit: float = 30.0) -> Solution:
    E, D, S = range(instance.n_employees), range(instance.n_days), range(len(instance.shifts))
    model = cp_model.CpModel()
    w = {(e, d, s): model.new_bool_var(f"w[{e},{d},{s}]") for e in E for d in D for s in S}
    short = {
        (d, s): model.new_int_var(0, instance.demand[d][s], f"short[{d},{s}]") for d in D for s in S
    }

    for e in E:
        for d in D:
            model.add_at_most_one(w[e, d, s] for s in S)
        for d in range(instance.n_days - 1):
            for s, s_next in instance.forbidden_transitions:
                model.add_bool_or([w[e, d, s].Not(), w[e, d + 1, s_next].Not()])
        total = sum(w[e, d, s] for d in D for s in S)
        model.add_linear_constraint(total, instance.min_shifts, instance.max_shifts)
        window = instance.max_consecutive + 1
        for first in range(instance.n_days - window + 1):
            days = range(first, first + window)
            model.add(sum(w[e, d, s] for d in days for s in S) <= instance.max_consecutive)

    for d in D:
        for s in S:
            model.add(sum(w[e, d, s] for e in E) + short[d, s] >= instance.demand[d][s])

    model.minimize(
        instance.shortfall_penalty * sum(short.values())
        + sum(weight * w[key] for key, weight in instance.requests.items())
    )

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = 8
    status = solver.solve(model)
    if status != cp_model.OPTIMAL:
        # Every instance is feasible (elastic coverage), so anything else is a time-out.
        raise RuntimeError(f"rostering not solved to optimality: {solver.status_name(status)}")

    shift_of = {
        (e, d): next((s for s in S if solver.boolean_value(w[e, d, s])), None) for e in E for d in D
    }
    return Solution(
        shift_of=shift_of,
        shortfall={k: solver.value(v) for k, v in short.items() if solver.value(v) > 0},
        violated_requests=[k for k in instance.requests if solver.boolean_value(w[k])],
        objective=round(solver.objective_value),
    )


def check(instance: Instance, solution: Solution) -> list[str]:
    errors: list[str] = []
    E, D, S = range(instance.n_employees), range(instance.n_days), range(len(instance.shifts))
    works = {(e, d): solution.shift_of[e, d] is not None for e in E for d in D}
    forbidden = set(instance.forbidden_transitions)

    for e in E:
        total = sum(works[e, d] for d in D)
        if not instance.min_shifts <= total <= instance.max_shifts:
            errors.append(f"employee {e} works {total} shifts")
        for d in range(instance.n_days - 1):
            pair = (solution.shift_of[e, d], solution.shift_of[e, d + 1])
            if pair in forbidden:
                errors.append(f"employee {e} has forbidden transition {pair} on day {d}")
        run = 0
        for d in D:
            run = run + 1 if works[e, d] else 0
            if run > instance.max_consecutive:
                errors.append(f"employee {e} works more than {instance.max_consecutive} in a row")
                break

    shortfall_total = 0
    for d in D:
        for s in S:
            staffed = sum(solution.shift_of[e, d] == s for e in E)
            missing = max(0, instance.demand[d][s] - staffed)
            if missing != solution.shortfall.get((d, s), 0):
                errors.append(f"shortfall on {(d, s)} is {missing}, reported otherwise")
            shortfall_total += missing

    violated = [k for k in instance.requests if solution.shift_of[k[0], k[1]] == k[2]]
    if sorted(violated) != sorted(solution.violated_requests):
        errors.append("violated requests reported incorrectly")
    cost = instance.shortfall_penalty * shortfall_total + sum(
        instance.requests[k] for k in violated
    )
    if cost != solution.objective:
        errors.append(f"objective {solution.objective} != recomputed {cost}")
    return errors


def example() -> Instance:
    """Three people, three days, day and night shift, one person each: fully coverable.

    Six positions; each person works 2 (max 2). Night -> day forbidden. Person 0 asks for
    day 0 off (weight 3 for each shift). A roster honouring all of it exists (day shift
    on days 0, 1, 2: persons 1, 0, 0; night shift: persons 2, 1, 2), so the optimum is 0.
    """
    return Instance(
        n_employees=3,
        n_days=3,
        shifts=["day", "night"],
        demand=[[1, 1]] * 3,
        min_shifts=0,
        max_shifts=2,
        max_consecutive=2,
        forbidden_transitions=[(1, 0)],
        requests={(0, 0, 0): 3, (0, 0, 1): 3},
    )


def understaffed_example() -> Instance:
    """Twelve positions over three days but only nine shifts available (3 people x max 3).

    A hard coverage model would just say INFEASIBLE. Elastic coverage reports the
    minimum shortfall: exactly 3 positions, so the optimum is 3 * shortfall_penalty.
    """
    return Instance(
        n_employees=3,
        n_days=3,
        shifts=["day", "night"],
        demand=[[2, 2]] * 3,
        min_shifts=0,
        max_shifts=3,
        max_consecutive=3,
        forbidden_transitions=[],
    )
