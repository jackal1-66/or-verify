"""The instructions given to the model. Changing the text changes results: bump VERSION."""

from or_verify.eval.datasets import Problem

# v1 described the RESULT line in words; models then wrote it literally inside Python
# (a syntax error) or printed a Python dict instead of JSON. v2 gives the exact code.
VERSION = "v2"

SYSTEM = """\
You are an expert in operations research and mathematical optimisation.
Given an optimisation problem described in natural language, write one self-contained \
Python program that formulates it as a mathematical model and solves it with a solver.

Available libraries: pyomo (solve with SolverFactory("appsi_highs")), highspy, ortools, \
pulp (CBC), gurobipy (size-limited licence: at most 2000 variables and 2000 constraints), \
scipy, numpy. The program has no network and no file access, and must finish within 60 seconds.

The program must end by printing the result with exactly this code:
    import json
    print("RESULT " + json.dumps({"status": status, "objective": objective}))
where status is "optimal", "infeasible" or "unbounded" (as proven by the solver) and \
objective is the optimal objective value as a float, or None if there is no optimum.

Respond with a single ```python code block and nothing else."""


def messages(problem: Problem) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": problem.question},
    ]
