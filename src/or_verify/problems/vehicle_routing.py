"""Capacitated vehicle routing (CVRP): OR-Tools' routing heuristics versus an exact MTZ MILP.

Problem
-------
A depot (node 0) and customers ``i = 1..n`` with demands ``q_i``. Up to ``K`` identical
vehicles of capacity ``Q`` leave the depot, each visits a sequence of customers, and
returns. Every customer is visited exactly once. Minimise total distance.

Exact formulation (two-index, Miller-Tucker-Zemlin)
---------------------------------------------------
Variables:
    x_ij in {0, 1}                   some vehicle drives i -> j      (i != j)
    q_i <= u_i <= Q                  load delivered up to and including customer i

Objective:
    min  sum_ij d_ij x_ij

Constraints:
    sum_j x_ij = 1                   every customer is left once
    sum_i x_ij = 1                   every customer is entered once
    sum_j x_0j <= K                  at most K vehicles leave the depot
    u_j >= u_i + q_j - Q (1 - x_ij)  for customers i != j     (MTZ load propagation)

The degree constraints alone allow *subtours*: closed loops of customers that never touch
the depot. The MTZ rows forbid them. Along any arc in use the load strictly increases, so
a cycle that does not pass through the depot (where the load resets) is impossible. As
a side effect, u_j <= Q enforces capacity. MTZ is compact (O(n^2) rows) but weak: the
big-M term ``Q (1 - x_ij)`` makes its LP relaxation loose. Exact CVRP codes instead add
exponentially many *rounded capacity cuts* lazily, or use branch-and-price. MTZ is fine
for the ~10-customer instances used here as ground truth.

Heuristic (OR-Tools routing)
----------------------------
``solve`` builds a first solution by cheapest-arc insertion and improves it with *guided
local search*: local moves (2-opt, relocate, exchange between routes) plus penalties on
frequently used arcs to escape local minima. It returns good solutions to instances with
hundreds of customers but proves nothing about optimality. Its result depends on the time
limit, so a run is only reproducible with the same limit on similar hardware.
"""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2
from ortools.math_opt.python import mathopt


@dataclass(frozen=True)
class Instance:
    points: Sequence[tuple[float, float]]  # points[0] is the depot
    demand: Sequence[int]  # demand[0] = 0
    capacity: int  # Q
    n_vehicles: int  # K

    def distance(self, i: int, j: int) -> int:
        # Rounded Euclidean distance, the TSPLIB/CVRPLIB convention: integer costs keep
        # every solver exact and comparable.
        (xi, yi), (xj, yj) = self.points[i], self.points[j]
        return round(math.hypot(xi - xj, yi - yj))

    @property
    def n_nodes(self) -> int:
        return len(self.points)


@dataclass(frozen=True)
class Solution:
    routes: list[list[int]]  # customer sequences, depot omitted; empty routes dropped
    distance: int
    proven_optimal: bool


def route_distance(instance: Instance, route: Sequence[int]) -> int:
    path = [0, *route, 0]
    return sum(instance.distance(a, b) for a, b in itertools.pairwise(path))


def solve(instance: Instance, time_limit: float = 5.0) -> Solution:
    manager = pywrapcp.RoutingIndexManager(instance.n_nodes, instance.n_vehicles, 0)
    routing = pywrapcp.RoutingModel(manager)

    # The routing library works with internal "indices" (one start and end copy of the
    # depot per vehicle); the manager converts them back to our node numbers.
    def arc_cost(from_index: int, to_index: int) -> int:
        return instance.distance(manager.IndexToNode(from_index), manager.IndexToNode(to_index))

    def node_demand(index: int) -> int:
        return int(instance.demand[manager.IndexToNode(index)])

    routing.SetArcCostEvaluatorOfAllVehicles(routing.RegisterTransitCallback(arc_cost))
    # A "dimension" accumulates a quantity along each route; capping it at Q per vehicle
    # is exactly the capacity constraint.
    routing.AddDimensionWithVehicleCapacity(
        routing.RegisterUnaryTransitCallback(node_demand),
        0,  # no slack
        [instance.capacity] * instance.n_vehicles,
        True,  # load starts at zero
        "load",
    )

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    params.time_limit.FromTimedelta(timedelta(seconds=time_limit))
    assignment = routing.SolveWithParameters(params)
    if assignment is None:
        raise RuntimeError("routing found no feasible solution")

    routes = []
    for vehicle in range(instance.n_vehicles):
        index, route = routing.Start(vehicle), []
        index = assignment.Value(routing.NextVar(index))
        while not routing.IsEnd(index):
            route.append(manager.IndexToNode(index))
            index = assignment.Value(routing.NextVar(index))
        if route:
            routes.append(route)
    return Solution(
        routes=routes,
        distance=sum(route_distance(instance, r) for r in routes),
        proven_optimal=False,
    )


def solve_exact(instance: Instance, time_limit: float = 120.0) -> Solution:
    n, Q = instance.n_nodes, instance.capacity
    customers = range(1, n)
    model = mathopt.Model(name="cvrp_mtz")
    x = {
        (i, j): model.add_binary_variable(name=f"x[{i},{j}]")
        for i in range(n)
        for j in range(n)
        if i != j
    }
    u = {i: model.add_variable(lb=instance.demand[i], ub=Q, name=f"u[{i}]") for i in customers}

    for i in customers:
        model.add_linear_constraint(sum(x[i, j] for j in range(n) if j != i) == 1)
        model.add_linear_constraint(sum(x[j, i] for j in range(n) if j != i) == 1)
    model.add_linear_constraint(sum(x[0, j] for j in customers) <= instance.n_vehicles)
    for i in customers:
        for j in customers:
            if i != j:
                model.add_linear_constraint(u[j] >= u[i] + instance.demand[j] - Q * (1 - x[i, j]))
    model.minimize(sum(instance.distance(i, j) * v for (i, j), v in x.items()))

    params = mathopt.SolveParameters(time_limit=timedelta(seconds=time_limit))
    result = mathopt.solve(model, mathopt.SolverType.HIGHS, params=params)
    reason = result.termination.reason
    if reason not in (mathopt.TerminationReason.OPTIMAL, mathopt.TerminationReason.FEASIBLE):
        raise RuntimeError(f"CVRP MILP: {result.termination}")

    used = [arc for arc, v in x.items() if result.variable_values(v) > 0.5]
    # Each customer has exactly one successor; the depot has one per route, so it is kept
    # apart as the list of route starts.
    successor = {i: j for i, j in used if i != 0}
    routes = []
    for first in sorted(j for i, j in used if i == 0):
        route, node = [], first
        while node != 0:
            route.append(node)
            node = successor[node]
        routes.append(route)
    return Solution(
        routes=routes,
        distance=sum(route_distance(instance, r) for r in routes),
        proven_optimal=reason == mathopt.TerminationReason.OPTIMAL,
    )


def check(instance: Instance, solution: Solution) -> list[str]:
    errors: list[str] = []
    visited = [c for route in solution.routes for c in route]
    if sorted(visited) != list(range(1, instance.n_nodes)):
        errors.append(f"customers not visited exactly once: {sorted(visited)}")
    if len(solution.routes) > instance.n_vehicles:
        errors.append(f"{len(solution.routes)} routes for {instance.n_vehicles} vehicles")
    for k, route in enumerate(solution.routes):
        load = sum(instance.demand[c] for c in route)
        if load > instance.capacity:
            errors.append(f"route {k} load {load} > capacity {instance.capacity}")
    total = sum(route_distance(instance, r) for r in solution.routes)
    if total != solution.distance:
        errors.append(f"distance {solution.distance} != recomputed {total}")
    return errors


def random_instance(n_customers: int, seed: int, n_vehicles: int = 4) -> Instance:
    """Customers uniform on a 100x100 square, depot in the centre, demands 1..9.

    Capacity is set so that about three routes are needed.
    """
    rng = np.random.default_rng(seed)
    pts = [(50.0, 50.0)] + [(float(a), float(b)) for a, b in rng.integers(0, 101, (n_customers, 2))]
    demand = [0, *rng.integers(1, 10, n_customers).tolist()]
    return Instance(
        points=pts,
        demand=demand,
        capacity=math.ceil(sum(demand) / 3) + 5,
        n_vehicles=n_vehicles,
    )


def example() -> Instance:
    """Depot at the origin, two customers up each axis, capacity 2, two vehicles.

    Optimum 80: one vehicle goes up the y axis and back (10 + 10 + 20), the other along
    the x axis. Mixing axes costs more: 10 + 14 + 10 and 20 + 28 + 20 = 102.
    """
    return Instance(
        points=[(0, 0), (0, 10), (0, 20), (10, 0), (20, 0)],
        demand=[0, 1, 1, 1, 1],
        capacity=2,
        n_vehicles=2,
    )
