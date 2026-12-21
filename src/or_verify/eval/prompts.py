"""The instructions given to the model. Changing the text changes results: add a version.

v1 described the RESULT line in words; models then wrote it literally inside Python (a
syntax error) or printed a Python dict instead of JSON. v2 gives the exact code. v3 adds
one sentence, ``INFEASIBILITY``: on NL4OPT's infeasible problems, programs crashed reading
a solution the solver had not found instead of reporting it (``scripts/runtime_errors.py``).
``v2-domain`` adds a different sentence to v2, ``DOMAIN`` (and not v3's): many NL4OPT
programs crash on ``Var(within=D, domain=D)`` (``scripts/duplicate_domain.py``).
v2 stays the default, so every recorded run reproduces; pass ``--prompt`` to use another.
"""

from or_verify.eval.datasets import Problem

VERSION = "v2"  # the default

# Shared with the multi-instance prompt, so both protocols test the same intervention.
INFEASIBILITY = (
    "Check the solver's termination status before reading any value from the model: if "
    "the solver reports the model infeasible or unbounded, report that status instead of "
    "reading a solution."
)

DOMAIN = "In Pyomo, `within=` and `domain=` are the same argument of `Var`: pass only one of them."

SYSTEM_V2 = """\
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

_RESPOND = "\n\nRespond with a single ```python code block and nothing else."
assert SYSTEM_V2.endswith(_RESPOND)
SYSTEM_V3 = SYSTEM_V2.removesuffix(_RESPOND) + "\n\n" + INFEASIBILITY + _RESPOND

SYSTEM_V2_DOMAIN = SYSTEM_V2.removesuffix(_RESPOND) + "\n\n" + DOMAIN + _RESPOND

SYSTEMS = {"v2": SYSTEM_V2, "v3": SYSTEM_V3, "v2-domain": SYSTEM_V2_DOMAIN}
SYSTEM = SYSTEMS[VERSION]


def messages(problem: Problem, version: str = VERSION) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEMS[version]},
        {"role": "user", "content": problem.question},
    ]
