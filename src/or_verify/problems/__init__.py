"""Stage 0: classic operational-research problems, one small model per module.

Every module follows the same shape so they can be read side by side:

* an ``Instance`` dataclass holding the data,
* a ``Solution`` dataclass holding the decisions and objective value,
* ``solve(instance) -> Solution`` which builds and solves the model,
* ``check(instance, solution) -> list[str]`` which re-verifies feasibility and the
  objective *without* using the solver, returning human-readable violations
  (empty list = feasible and consistent),
* ``example()`` returning a small instance whose optimum is known by hand.

The module docstring of each problem gives the full mathematical formulation.
"""
