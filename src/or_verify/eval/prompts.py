"""The instructions given to the model. Changing the text changes results: bump VERSION."""

from or_verify.eval.datasets import Problem

VERSION = "v1"

SYSTEM = """\
You are an expert in operations research and mathematical optimisation.
Given an optimisation problem described in natural language, write one self-contained \
Python program that formulates it as a mathematical model and solves it with a solver.

Available libraries: pyomo (solve with SolverFactory("appsi_highs")), highspy, ortools, \
pulp (CBC), gurobipy (size-limited licence: at most 2000 variables and 2000 constraints), \
scipy, numpy. The program has no network and no file access, and must finish within 60 seconds.

The last line the program prints must be exactly:
RESULT {"status": "optimal", "objective": <optimal objective value>}
If the solver proves the problem infeasible or unbounded, print "infeasible" or \
"unbounded" as the status and null as the objective.

Respond with a single ```python code block and nothing else."""


def messages(problem: Problem) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": problem.question},
    ]
