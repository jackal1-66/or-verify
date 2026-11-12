"""Executes one untrusted program inside the sandbox and reports how it ended.

This file is copied into the sandbox image and run there as ``python -I runner.py``
with the program on standard input, so it must only use the standard library.

After the program finishes, the runner prints one final line to stdout:

    __OR_VERIFY_RUNNER__ {"status": "ok" | "exit" | "exception", "solver_modules": [...]}

``solver_modules`` lists which known optimisation libraries the program imported. It is
a measurement used to spot programs that print an answer without solving anything, not
a security boundary: a hostile program could print a fake marker line, which is why the
harness reads only the last one.
"""

import json
import sys
import traceback

MARKER = "__OR_VERIFY_RUNNER__ "
SOLVER_MODULES = (
    "cvxpy",
    "docplex",
    "gurobipy",
    "highspy",
    "mip",
    "ortools",
    "pulp",
    "pyomo",
    "scipy.optimize",
)


def main() -> int:
    code = sys.stdin.read()
    status = "ok"
    try:
        exec(compile(code, "<program>", "exec"), {"__name__": "__main__"})
    except SystemExit as exc:
        if exc.code not in (None, 0):
            status = "exit"
    except BaseException:
        traceback.print_exc()
        status = "exception"
    sys.stdout.flush()
    loaded = sorted(m for m in SOLVER_MODULES if m in sys.modules)
    print(MARKER + json.dumps({"status": status, "solver_modules": loaded}), flush=True)
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
