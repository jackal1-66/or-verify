"""Parametric families of word problems with trusted optima, for multi-instance checking.

A benchmark checks one number on one data instance, so a formulation can pass by
coincidence: a continuous model whose LP optimum happens to be integral (NL4OPT 195 in
the README), or a model that ignores a fixed cost which the optimal plan happens to pay
anyway. Checking the *same formulation* on several perturbed instances separates the
robustly correct from the coincidentally correct, but needs reference optima for every
instance, which benchmarks do not have. These families provide them: each instance's
optimum comes from a model in ``or_verify.problems`` (or one defined and tested here).

Every family offers:

* ``generate(rng)``: a base instance (a JSON-serialisable dict);
* ``describe(data)``: the problem in words, with the numbers;
* ``schema``: how ``data`` is laid out, given to the model so it can write ``solve(data)``;
* ``optimum(data)``: the trusted optimal objective, or None if infeasible;
* ``infeasible_share``: the share of perturbed instances drawn infeasible (default none).

Integer families draw their *base* instance so that the LP relaxation happens to be
integral (``trap=True``): the round-numbered situation of textbook word problems, where
a continuous model gets the right answer for the wrong reason. Perturbed instances
(every number scaled by a factor in [0.8, 1.2], integers re-rounded) are not filtered,
so they expose it. Fixed-charge production does the same for the fixed cost: its base
instance uses every product, so a model that always pays all setup costs agrees there.
"""

import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ortools.math_opt.python import mathopt

from or_verify.problems import knapsack, product_mix, transportation

Data = dict[str, Any]

# Trusted optima are proven exactly, not to the solver's default relative MIP gap (1e-4,
# the same size as the scoring tolerance): otherwise a reference could sit just inside
# the gap while a correct program's answer sits just outside the tolerance.
EXACT = mathopt.SolveParameters(relative_gap_tolerance=0.0, absolute_gap_tolerance=0.0)


@dataclass(frozen=True)
class Family:
    name: str
    generate: Callable[[random.Random], Data]
    describe: Callable[[Data], str]
    schema: str
    optimum: Callable[[Data], float | None]
    # Problems are drawn from a random stream keyed by this (default: the name), so that
    # two wordings of the same family can share identical data instances.
    instance_key: str = ""
    # Share of perturbed instances that must be infeasible (0: infeasible draws are
    # redrawn). A formulation is then also checked on whether it *reports* infeasibility.
    infeasible_share: float = 0.0

    @property
    def key(self) -> str:
        return self.instance_key or self.name


def perturb(data: Data, rng: random.Random, low: float = 0.8, high: float = 1.2) -> Data:
    """Scale every number by an independent factor in [low, high]; ints stay ints >= 1."""

    def scale(value: Any) -> Any:
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return max(1, round(value * rng.uniform(low, high)))
        if isinstance(value, float):
            return round(value * rng.uniform(low, high), 2)
        if isinstance(value, dict):
            return {k: scale(v) for k, v in value.items()}
        return value  # names, lists of names

    return {k: scale(v) for k, v in data.items()}


def perturbed_instances(family: Family, base: Data, k: int, rng: random.Random) -> list[Data]:
    """k perturbations of the base instance, ``round(k * infeasible_share)`` of them
    infeasible and the rest feasible, in the order drawn (surplus draws are discarded)."""
    want_infeasible = round(k * family.infeasible_share)
    feasible: list[Data] = []
    infeasible: list[Data] = []
    out: list[Data] = []
    for _ in range(MAX_TRIES):
        if len(out) == k:
            return out
        candidate = perturb(base, rng)
        group, quota = (
            (feasible, k - want_infeasible)
            if family.optimum(candidate) is not None
            else (infeasible, want_infeasible)
        )
        if len(group) < quota:
            group.append(candidate)
            out.append(candidate)
    if len(out) == k:
        return out
    raise RuntimeError(f"{family.name}: no {k} perturbations with the required feasibility")


MAX_TRIES = 10_000


def _draw_until(draw: Callable[[], Data], accept: Callable[[Data], bool], what: str) -> Data:
    """Rejection sampling with a bound, so a too-strict condition fails loudly."""
    for _ in range(MAX_TRIES):
        d = draw()
        if accept(d):
            return d
    raise RuntimeError(f"no {what} instance accepted in {MAX_TRIES} draws")


def _letters(n: int, prefix: str = "") -> list[str]:
    return [f"{prefix}{chr(ord('A') + i)}" for i in range(n)]


# ----------------------------------------------------------------------------- production


def _production_generate(rng: random.Random) -> Data:
    products, resources = (
        _letters(rng.randint(3, 4)),
        ["machining", "assembly", "steel"][: rng.randint(2, 3)],
    )
    return {
        "products": products,
        "resources": resources,
        "profit": {p: float(rng.randint(10, 60)) for p in products},
        "usage": {r: {p: float(rng.randint(1, 6)) for p in products} for r in resources},
        "capacity": {r: float(rng.randint(100, 400)) for r in resources},
    }


def _production_optimum(d: Data) -> float | None:
    usage = {(r, p): d["usage"][r][p] for r in d["resources"] for p in d["products"]}
    return product_mix.solve(product_mix.Instance(d["profit"], usage, d["capacity"])).objective


def _production_describe(d: Data) -> str:
    lines = [f"A workshop makes products {', '.join(d['products'])}."]
    for p in d["products"]:
        uses = ", ".join(f"{d['usage'][r][p]:g} units of {r}" for r in d["resources"])
        lines.append(
            f"Each unit of product {p} earns a profit of ${d['profit'][p]:g} and uses {uses}."
        )
    caps = ", ".join(f"{d['capacity'][r]:g} units of {r}" for r in d["resources"])
    lines.append(
        f"Each week the workshop has {caps} available. Fractional production quantities "
        "are allowed. How much of each product should be made to maximise weekly profit?"
    )
    return " ".join(lines)


PRODUCTION = Family(
    "production",
    _production_generate,
    _production_describe,
    "products: list of names; resources: list of names; profit[product]: float; "
    "usage[resource][product]: float; capacity[resource]: float. Maximise profit.",
    _production_optimum,
)

# ------------------------------------------------------------------------- transportation


def _transport_generate(rng: random.Random) -> Data:
    plants, customers = _letters(rng.randint(2, 3), "P"), _letters(rng.randint(3, 4), "C")
    demand = {c: rng.randint(20, 80) for c in customers}
    total = sum(demand.values())
    supply = {p: math.ceil(1.3 * total / len(plants)) + rng.randint(0, 20) for p in plants}
    cost = {p: {c: rng.randint(2, 20) for c in customers} for p in plants}
    return {
        "plants": plants,
        "customers": customers,
        "supply": supply,
        "demand": demand,
        "cost": cost,
    }


def _transport_optimum(d: Data) -> float | None:
    if sum(d["supply"].values()) < sum(d["demand"].values()):
        return None
    inst = transportation.Instance(
        supply=[d["supply"][p] for p in d["plants"]],
        demand=[d["demand"][c] for c in d["customers"]],
        cost=[[d["cost"][p][c] for c in d["customers"]] for p in d["plants"]],
    )
    return transportation.solve(inst).objective


def _transport_describe(d: Data) -> str:
    lines = [f"A company ships goods from plants {', '.join(d['plants'])} to customers "
             f"{', '.join(d['customers'])}."]  # fmt: skip
    lines += [f"Plant {p} can supply at most {d['supply'][p]} units." for p in d["plants"]]
    lines += [f"Customer {c} needs at least {d['demand'][c]} units." for c in d["customers"]]
    for p in d["plants"]:
        costs = ", ".join(f"${d['cost'][p][c]} to {c}" for c in d["customers"])
        lines.append(f"Shipping one unit from {p} costs {costs}.")
    lines.append("Find the shipping plan with the minimum total cost.")
    return " ".join(lines)


TRANSPORTATION = Family(
    "transportation",
    _transport_generate,
    _transport_describe,
    "plants, customers: lists of names; supply[plant]: int; demand[customer]: int; "
    "cost[plant][customer]: int (per unit). Minimise total cost.",
    _transport_optimum,
)

# ----------------------------------------------------------------- integer covering (pills)


def cover_optimum(d: Data, integer: bool = True) -> tuple[float, list[float]] | None:
    """min sum c_i x_i s.t. sum_i a_ni x_i >= b_n, x_i >= 0 (integer if asked)."""
    model = mathopt.Model()
    x = {i: model.add_variable(lb=0, is_integer=integer) for i in d["items"]}
    for n in d["nutrients"]:
        model.add_linear_constraint(
            sum(d["content"][n][i] * x[i] for i in d["items"]) >= d["requirement"][n]
        )
    model.minimize(sum(d["cost"][i] * x[i] for i in d["items"]))
    result = mathopt.solve(model, mathopt.SolverType.HIGHS, params=EXACT)
    if result.termination.reason != mathopt.TerminationReason.OPTIMAL:
        return None
    return result.objective_value(), [result.variable_values(x[i]) for i in d["items"]]


def _lp_is_integral(solution: list[float]) -> bool:
    return all(abs(v - round(v)) < 1e-6 for v in solution)


def _pills_generate(rng: random.Random) -> Data:
    def draw() -> Data:
        items, nutrients = _letters(rng.randint(2, 3), "Pill "), ["iron", "calcium"]
        return {
            "items": items,
            "nutrients": nutrients,
            "cost": {i: rng.randint(1, 6) for i in items},
            "content": {n: {i: rng.randint(1, 15) for i in items} for n in nutrients},
            "requirement": {n: rng.randint(20, 80) for n in nutrients},
        }

    def lp_integral(d: Data) -> bool:  # trap: the LP relaxation's optimum is integral
        lp = cover_optimum(d, integer=False)
        return lp is not None and _lp_is_integral(lp[1])

    return _draw_until(draw, lp_integral, "pills")


def _pills_text(d: Data, explicit: bool) -> str:
    lines = [f"A patient takes pills of types {', '.join(d['items'])} to meet daily needs."]
    for i in d["items"]:
        contents = " and ".join(f"{d['content'][n][i]} units of {n}" for n in d["nutrients"])
        lines.append(f"One {i} costs ${d['cost'][i]} and contains {contents}.")
    needs = " and ".join(f"{d['requirement'][n]} units of {n}" for n in d["nutrients"])
    split = " Pills cannot be split." if explicit else ""
    lines.append(
        f"The patient needs at least {needs} per day.{split} "
        "How many of each pill should the patient take to minimise the daily cost?"
    )
    return " ".join(lines)


def _pills_describe(d: Data) -> str:
    return _pills_text(d, explicit=True)


def _pills_describe_implicit(d: Data) -> str:
    # NL4OPT-style: integrality is implied by "how many pills", never stated.
    return _pills_text(d, explicit=False)


def _pills_optimum(d: Data) -> float | None:
    result = cover_optimum(d, integer=True)
    return None if result is None else result[0]


PILLS = Family(
    "pills",
    _pills_generate,
    _pills_describe,
    "items, nutrients: lists of names; cost[item]: int; content[nutrient][item]: int; "
    "requirement[nutrient]: int. Integer counts of each item; minimise cost.",
    _pills_optimum,
)

# Same data and trusted optimum, but neither the text nor the schema says the counts are
# integers: with the explicit wording every program declared integers, so it trapped nothing.
PILLS_IMPLICIT = Family(
    "pills_implicit",
    _pills_generate,
    _pills_describe_implicit,
    "items, nutrients: lists of names; cost[item]: int; content[nutrient][item]: int; "
    "requirement[nutrient]: int. Minimise cost.",
    _pills_optimum,
    instance_key="pills",
)

# ------------------------------------------------------------------------------- knapsack


def _knapsack_instance(d: Data) -> knapsack.Instance:
    return knapsack.Instance(
        value=[d["value"][i] for i in d["items"]],
        weight=[d["weight"][i] for i in d["items"]],
        capacity=d["capacity"],
    )


def _knapsack_generate(rng: random.Random) -> Data:
    def draw() -> Data:
        items = [f"item {k}" for k in range(rng.randint(5, 7))]
        return {
            "items": items,
            "value": {i: rng.randint(5, 40) for i in items},
            "weight": {i: rng.randint(2, 15) for i in items},
            "capacity": rng.randint(15, 40),
        }

    def lp_tight(d: Data) -> bool:  # trap: LP bound = integer optimum (greedy fills exactly)
        inst = _knapsack_instance(d)
        return abs(knapsack.lp_bound(inst) - knapsack.solve_dp(inst)) < 1e-9

    return _draw_until(draw, lp_tight, "knapsack")


def _knapsack_describe(d: Data) -> str:
    lines = [f"A hiker can carry at most {d['capacity']} kg."]
    lines += [f"The {i} weighs {d['weight'][i]} kg and is worth {d['value'][i]} points."
              for i in d["items"]]  # fmt: skip
    lines.append("Each item can be packed at most once and cannot be split. Which items "
                 "should be packed to maximise the total worth?")  # fmt: skip
    return " ".join(lines)


KNAPSACK = Family(
    "knapsack",
    _knapsack_generate,
    _knapsack_describe,
    "items: list of names; value[item]: int; weight[item]: int; capacity: int. "
    "Each item taken 0 or 1 times; maximise total value.",
    lambda d: knapsack.solve_dp(_knapsack_instance(d)),
)

# ------------------------------------------------------------------ fixed-charge production


def fixed_charge_optimum(
    d: Data, pay_setup_always: bool = False
) -> tuple[float, dict[str, int]] | None:
    """Integer production with a setup cost paid only for products actually made.

    ``pay_setup_always=True`` is the common mis-formulation (every setup cost paid
    regardless); it exists to build trap instances where both agree.
    """
    model = mathopt.Model()
    P = d["products"]
    x = {p: model.add_integer_variable(lb=0) for p in P}
    y = {p: model.add_binary_variable() for p in P}
    for r in d["resources"]:
        model.add_linear_constraint(sum(d["usage"][r][p] * x[p] for p in P) <= d["capacity"][r])
    for p in P:
        # Tightest valid big-M: the most units of p any single resource allows.
        big_m = min(d["capacity"][r] // d["usage"][r][p] for r in d["resources"])
        model.add_linear_constraint(x[p] <= big_m * y[p])
    setup = (
        sum(d["setup_cost"].values())
        if pay_setup_always
        else sum(d["setup_cost"][p] * y[p] for p in P)
    )
    model.maximize(sum(d["margin"][p] * x[p] for p in P) - setup)
    result = mathopt.solve(model, mathopt.SolverType.HIGHS, params=EXACT)
    if result.termination.reason != mathopt.TerminationReason.OPTIMAL:
        return None
    return result.objective_value(), {p: round(result.variable_values(x[p])) for p in P}


def _fixed_charge_generate(rng: random.Random) -> Data:
    # Three resources for three products: an LP vertex has at most as many non-zero
    # quantities as binding constraints, so with two resources an optimum making all
    # three products (needed for the trap) almost never occurs.
    def draw() -> Data:
        products, resources = _letters(3), ["labour", "material", "machine time"]
        return {
            "products": products,
            "resources": resources,
            "margin": {p: rng.randint(20, 100) for p in products},
            "usage": {r: {p: rng.randint(1, 8) for p in products} for r in resources},
            "capacity": {r: rng.randint(200, 600) for r in resources},
            "setup_cost": {p: rng.randint(50, 600) for p in products},
        }

    def every_product_made(d: Data) -> bool:
        # Then paying every setup cost regardless gives the same optimum: the trap.
        right = fixed_charge_optimum(d)
        return right is not None and all(v > 0 for v in right[1].values())

    return _draw_until(draw, every_product_made, "fixed-charge")


def _fixed_charge_describe(d: Data) -> str:
    lines = [f"A factory can make products {', '.join(d['products'])}, each on its own line."]
    for p in d["products"]:
        uses = " and ".join(f"{d['usage'][r][p]} units of {r}" for r in d["resources"])
        lines.append(
            f"Each unit of {p} gives a margin of ${d['margin'][p]} and uses {uses}. "
            f"Running the line for {p} at all this week costs a fixed "
            f"${d['setup_cost'][p]}, paid only if at least one unit is made."
        )
    caps = " and ".join(f"{d['capacity'][r]} units of {r}" for r in d["resources"])
    lines.append(f"The factory has {caps} this week. Units are whole. "
                 "Which products should be made, and how many, to maximise profit?")  # fmt: skip
    return " ".join(lines)


def _fixed_charge_value(d: Data) -> float | None:
    result = fixed_charge_optimum(d)
    return None if result is None else result[0]


FIXED_CHARGE = Family(
    "fixed_charge",
    _fixed_charge_generate,
    _fixed_charge_describe,
    "products, resources: lists of names; margin[product]: int; usage[resource][product]: "
    "int; capacity[resource]: int; setup_cost[product]: int (paid only if the product is "
    "made). Integer units; maximise margin minus setup costs.",
    _fixed_charge_value,
)

# ---------------------------------------------------------- production with commitments


def commitments_optimum(d: Data, honour_commitments: bool = True) -> float | None:
    """Product-mix LP with minimum deliveries ``x_p >= commitment_p``; None if infeasible.

    With non-negative usage, producing exactly the commitments is the cheapest plan in
    every resource, so the LP is feasible iff that plan fits: an independent check.
    """
    model = mathopt.Model()
    P = d["products"]
    lower = {p: d["commitment"][p] if honour_commitments else 0 for p in P}
    x = {p: model.add_variable(lb=lower[p]) for p in P}
    for r in d["resources"]:
        model.add_linear_constraint(sum(d["usage"][r][p] * x[p] for p in P) <= d["capacity"][r])
    model.maximize(sum(d["profit"][p] * x[p] for p in P))
    result = mathopt.solve(model, mathopt.SolverType.HIGHS, params=EXACT)
    reason = result.termination.reason
    if reason == mathopt.TerminationReason.INFEASIBLE:
        return None
    if reason != mathopt.TerminationReason.OPTIMAL:
        raise RuntimeError(f"commitments LP ended with {reason}")
    return float(result.objective_value())


def _commitments_generate(rng: random.Random) -> Data:
    def draw() -> Data:
        products, resources = _letters(3), ["machining", "assembly", "steel"][: rng.randint(2, 3)]
        usage = {r: {p: rng.randint(1, 6) for p in products} for r in resources}
        commitment = {p: rng.randint(5, 30) for p in products}
        # Commitments alone use 80-95% of every resource: feasible, but a +-20%
        # perturbation of the numbers often is not.
        load = {r: sum(usage[r][p] * commitment[p] for p in products) for r in resources}
        return {
            "products": products,
            "resources": resources,
            "profit": {p: rng.randint(10, 60) for p in products},
            "usage": usage,
            "capacity": {r: math.ceil(load[r] / rng.uniform(0.80, 0.95)) for r in resources},
            "commitment": commitment,
        }

    def commitments_matter(d: Data) -> bool:
        # Ignoring the contracts must change the base optimum, or a model that drops
        # them would pass the base instance by coincidence.
        right, relaxed = commitments_optimum(d), commitments_optimum(d, honour_commitments=False)
        return right is not None and relaxed is not None and abs(relaxed - right) > 1e-6

    return _draw_until(draw, commitments_matter, "commitments")


def _commitments_describe(d: Data) -> str:
    lines = [f"A workshop makes products {', '.join(d['products'])}."]
    for p in d["products"]:
        uses = ", ".join(f"{d['usage'][r][p]} units of {r}" for r in d["resources"])
        lines.append(
            f"Each unit of product {p} earns a profit of ${d['profit'][p]} and uses {uses}."
        )
    caps = ", ".join(f"{d['capacity'][r]} units of {r}" for r in d["resources"])
    contracts = ", ".join(f"{d['commitment'][p]} units of {p}" for p in d["products"])
    lines.append(
        f"Each week the workshop has {caps} available. It has signed contracts to deliver at "
        f"least {contracts} this week. Fractional production quantities are allowed. How much "
        "of each product should be made to maximise weekly profit?"
    )
    return " ".join(lines)


COMMITMENTS = Family(
    "commitments",
    _commitments_generate,
    _commitments_describe,
    "products, resources: lists of names; profit[product]: int; usage[resource][product]: int; "
    "capacity[resource]: int; commitment[product]: int (minimum units to deliver). Fractional "
    "quantities allowed; maximise profit.",
    commitments_optimum,
    infeasible_share=0.5,
)

FAMILIES = {
    f.name: f
    for f in [
        PRODUCTION,
        TRANSPORTATION,
        PILLS,
        PILLS_IMPLICIT,
        KNAPSACK,
        FIXED_CHARGE,
        COMMITMENTS,
    ]
}
