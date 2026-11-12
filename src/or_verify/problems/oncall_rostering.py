"""On-call shift rostering for a physics experiment's data-taking run, with CP-SAT.

Problem
-------
During a run the control room is staffed around the clock in 8-hour slots (morning
06-14, afternoon 14-22, night 22-06). Several roles (e.g. shift leader, detector
expert, data-acquisition expert) need exactly one qualified person per slot. People
have qualifications, unavailable days (conferences, teaching), a contract fraction
(FTE), and some are senior. The roster must respect rest time and should spread the
burden fairly, where night and weekend shifts count for more.

Formulation
-----------
Index sets: people p, slots t = 3*day + k (k = 0 morning, 1 afternoon, 2 night), roles r.

Variables:
    x_ptr in {0,1}       p covers role r in slot t; created only if p is qualified for r
                         and available that day, so those rules hold by construction

Hard constraints:
    sum_p x_ptr = 1                            every role in every slot is covered
    sum_r x_ptr <= 1                           one role at a time
    sum_{t in W} sum_r x_ptr <= 1              every window W of w consecutive slots (rest)
    sum_{nights t of week} sum_r x_ptr <= N    at most N nights per person per week
    sum_{p senior} sum_r x_ptr >= 1            for every night slot t

The rest rule: two shifts j slots apart leave 8(j-1) hours between them, so a minimum
rest of H hours forbids j < 1 + ceil(H/8). Equivalently, at most one shift in any
window of w = 1 + ceil(H/8) consecutive slots. H = 11 h (the EU minimum) and
H = 16 h both give w = 3: at most one shift in any 24 h.

Fairness
--------
Weighted load: L_p = sum_tr weight_t x_ptr, with weight 2 for a normal slot, +1 for a
night, +1 on a weekend. The total load ``T = sum_p L_p`` is fixed by coverage, so person
p's fair share is ``T * fte_p / F`` with ``F = sum_p fte_p``. To stay in integers (which
CP-SAT requires), the deviation is scaled by F:

    dev_p = | F * L_p - fte_p * T |            (divide by F to read it in load units)

Three objectives, compared in ``scripts/oncall_fairness.py``:

* ``minmax``: min max_p dev_p. Protects the worst-off person, but says nothing about
  everyone else once the maximum is reached. Many optima, some of them lopsided.
* ``l1``: min sum_p dev_p. Minimises total unfairness, but may concentrate it on one
  person.
* ``lexicographic``: first minmax, then fix that maximum as a constraint and minimise
  the L1 sum. The standard way to combine priorities exactly, at the price of two solves.
"""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from ortools.sat.python import cp_model

Fairness = Literal["minmax", "l1", "lexicographic"]
SLOTS_PER_DAY = 3
NIGHT = 2
SLOT_HOURS = 8


@dataclass(frozen=True)
class Person:
    name: str
    roles: frozenset[str]  # roles this person is qualified for
    fte: int = 100  # contract fraction in percent
    senior: bool = False
    unavailable_days: frozenset[int] = frozenset()


@dataclass(frozen=True)
class Instance:
    people: Sequence[Person]
    roles: Sequence[str]
    n_days: int
    min_rest_hours: int = 16
    max_nights_per_week: int = 2
    first_weekday: int = 0  # 0 = Monday; days 5, 6 of each week are the weekend

    @property
    def n_slots(self) -> int:
        return self.n_days * SLOTS_PER_DAY

    @property
    def rest_window(self) -> int:
        return 1 + math.ceil(self.min_rest_hours / SLOT_HOURS)

    def weight(self, slot: int) -> int:
        day, kind = divmod(slot, SLOTS_PER_DAY)
        weekend = (day + self.first_weekday) % 7 >= 5
        return 2 + (kind == NIGHT) + weekend

    def available(self, p: Person, slot: int) -> bool:
        return slot // SLOTS_PER_DAY not in p.unavailable_days

    @property
    def total_load(self) -> int:
        return len(self.roles) * sum(self.weight(t) for t in range(self.n_slots))


@dataclass(frozen=True)
class Solution:
    assignment: dict[tuple[int, str], str]  # (slot, role) -> person name
    load: dict[str, int]  # weighted load per person
    deviation: dict[str, float]  # |L_p - fair share|, in load units
    max_deviation: float  # max_p deviation, in load units
    total_deviation: float  # sum_p deviation, in load units
    proven_optimal: bool


def solve(
    instance: Instance, fairness: Fairness = "lexicographic", time_limit: float = 30.0
) -> Solution:
    model, x, dev, by_person = _build(instance)
    max_dev = model.new_int_var(0, max(_dev_upper_bounds(instance)), "max_dev")
    model.add_max_equality(max_dev, list(dev.values()))

    if fairness == "l1":
        model.minimize(sum(dev.values()))
        solver, proven = _run(model, time_limit)
    else:
        model.minimize(max_dev)
        solver, proven = _run(model, time_limit)
        if fairness == "lexicographic":
            # Second stage: keep the best worst-case deviation, minimise the total.
            # Using the first solution as a hint lets CP-SAT start from a good point.
            best_max = solver.value(max_dev)
            for var in [v for vs in by_person.values() for v in vs]:
                model.add_hint(var, solver.value(var))
            model.add(max_dev <= best_max)
            model.minimize(sum(dev.values()))
            solver, proven_l1 = _run(model, time_limit)
            proven = proven and proven_l1

    assignment = {(t, r): p for (p, t, r), v in x.items() if solver.boolean_value(v)}
    load = {p.name: 0 for p in instance.people}
    for (t, _), name in assignment.items():
        load[name] += instance.weight(t)
    F = sum(p.fte for p in instance.people)
    return Solution(
        assignment=assignment,
        load=load,
        deviation={name: solver.value(d) / F for name, d in dev.items()},
        max_deviation=solver.value(max_dev) / F,
        total_deviation=sum(solver.value(d) for d in dev.values()) / F,
        proven_optimal=proven,
    )


def _build(
    instance: Instance,
) -> tuple[
    cp_model.CpModel,
    dict[tuple[str, int, str], cp_model.IntVar],
    dict[str, cp_model.IntVar],
    dict[str, list[cp_model.IntVar]],
]:
    model = cp_model.CpModel()
    slots = range(instance.n_slots)
    x = {
        (p.name, t, r): model.new_bool_var(f"x[{p.name},{t},{r}]")
        for p in instance.people
        for t in slots
        for r in instance.roles
        if r in p.roles and instance.available(p, t)
    }

    def works(name: str, t: int) -> list[cp_model.IntVar]:
        return [x[name, t, r] for r in instance.roles if (name, t, r) in x]

    for t in slots:
        for r in instance.roles:
            model.add_exactly_one(x[p.name, t, r] for p in instance.people if (p.name, t, r) in x)

    for p in instance.people:
        for t in slots:
            model.add_at_most_one(works(p.name, t))
        w = instance.rest_window
        for first in range(instance.n_slots - w + 1):
            model.add_at_most_one(v for t in range(first, first + w) for v in works(p.name, t))
        for week_start in range(0, instance.n_days, 7):
            nights = [
                v
                for day in range(week_start, min(week_start + 7, instance.n_days))
                for v in works(p.name, day * SLOTS_PER_DAY + NIGHT)
            ]
            model.add(sum(nights) <= instance.max_nights_per_week)

    for day in range(instance.n_days):
        t = day * SLOTS_PER_DAY + NIGHT
        model.add(sum(v for p in instance.people if p.senior for v in works(p.name, t)) >= 1)

    F, T = sum(p.fte for p in instance.people), instance.total_load
    dev, by_person = {}, {}
    for p, bound in zip(instance.people, _dev_upper_bounds(instance), strict=True):
        by_person[p.name] = [v for t in slots for v in works(p.name, t)]
        load = sum(instance.weight(t) * v for t in slots for v in works(p.name, t))
        dev[p.name] = model.new_int_var(0, bound, f"dev[{p.name}]")
        model.add_abs_equality(dev[p.name], F * load - p.fte * T)
    return model, x, dev, by_person


def _dev_upper_bounds(instance: Instance) -> list[int]:
    # Load is between 0 and T, so |F*L - fte*T| <= max(F - fte, fte) * T.
    F, T = sum(p.fte for p in instance.people), instance.total_load
    return [max(F - p.fte, p.fte) * T for p in instance.people]


def _run(model: cp_model.CpModel, time_limit: float) -> tuple[cp_model.CpSolver, bool]:
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = 8
    solver.parameters.random_seed = 0
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"on-call roster: {solver.status_name(status)}")
    return solver, status == cp_model.OPTIMAL


def check(instance: Instance, solution: Solution) -> list[str]:
    errors: list[str] = []
    people = {p.name: p for p in instance.people}
    shifts: dict[str, list[int]] = {name: [] for name in people}
    for t in range(instance.n_slots):
        for r in instance.roles:
            name = solution.assignment.get((t, r))
            if name is None:
                errors.append(f"slot {t} role {r} uncovered")
                continue
            p = people[name]
            if r not in p.roles:
                errors.append(f"{name} not qualified for {r}")
            if not instance.available(p, t):
                errors.append(f"{name} unavailable in slot {t}")
            shifts[name].append(t)
        if t % SLOTS_PER_DAY == NIGHT:
            crew = [solution.assignment.get((t, r)) for r in instance.roles]
            if not any(name is not None and people[name].senior for name in crew):
                errors.append(f"night slot {t} has no senior person")

    for name, ts in shifts.items():
        ts.sort()
        for a, b in itertools.pairwise(ts):
            if b - a < instance.rest_window:
                rest = SLOT_HOURS * (b - a - 1)
                errors.append(f"{name}: only {rest} h rest between slots {a} and {b}")
        for week_start in range(0, instance.n_days, 7):
            nights = sum(
                1
                for t in ts
                if t % SLOTS_PER_DAY == NIGHT and week_start <= t // SLOTS_PER_DAY < week_start + 7
            )
            if nights > instance.max_nights_per_week:
                errors.append(f"{name}: {nights} nights in week starting day {week_start}")
        load = sum(instance.weight(t) for t in ts)
        if load != solution.load[name]:
            errors.append(f"{name}: load {solution.load[name]} != recomputed {load}")
        F = sum(p.fte for p in instance.people)
        share = instance.total_load * people[name].fte / F
        if abs(abs(load - share) - solution.deviation[name]) > 1e-9:
            errors.append(f"{name}: deviation reported wrongly")
    return errors


def example() -> Instance:
    """Three people, one role, two days (six slots), 16 h rest.

    With at most one shift per three consecutive slots, each person works exactly two
    slots three apart: {0, 3}, {1, 4}, {2, 5}. Slots 2 and 5 are nights (weight 3), the
    rest weight 2, so loads are 4, 4, 6 against a fair share of 14/3. The worst
    deviation is forced: 6 - 14/3 = 4/3.
    """
    people = [Person(f"P{i}", frozenset({"shift_leader"}), senior=True) for i in range(3)]
    return Instance(people=people, roles=["shift_leader"], n_days=2, max_nights_per_week=7)


def synthetic_run(seed: int, n_people: int = 16, n_days: int = 28) -> Instance:
    """A four-week run with three roles; qualifications, FTEs, absences drawn at random.

    Everyone is qualified as shift leader; about half are detector experts and half DAQ
    experts; a third are senior. FTE is 100% or 50%. Each person is away for one random
    block of 3-6 days.
    """
    rng = np.random.default_rng(seed)
    roles = ["shift_leader", "detector_expert", "daq_expert"]
    people = []
    for i in range(n_people):
        qualified = {"shift_leader"} | {r for r in roles[1:] if rng.random() < 0.5}
        start, length = int(rng.integers(0, n_days)), int(rng.integers(3, 7))
        people.append(
            Person(
                name=f"P{i:02d}",
                roles=frozenset(qualified),
                fte=int(rng.choice([100, 100, 100, 50])),
                senior=i % 3 == 0,
                unavailable_days=frozenset(range(start, min(start + length, n_days))),
            )
        )
    return Instance(people=people, roles=roles, n_days=n_days)
