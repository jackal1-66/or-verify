"""Measure how much one Pyomo pitfall costs: constraints overwritten inside a loop.

    for p in plants:
        model.supply = Constraint(expr=... <= supply[p])   # replaces the previous one

Each assignment to the same attribute *replaces* the earlier constraint (Pyomo only logs
a warning), so only the last row survives and the program solves a relaxation. The same
happens with ``model.c = ConstraintList()`` inside the loop: the list is re-created, and
emptied, on every iteration. This
script finds both patterns statically (an attribute assigned a ``Constraint(...)`` or
``ConstraintList()`` call inside a ``for`` loop), repairs them mechanically (a unique
name per constraint via ``add_component``; the list created only once), changes nothing
else, and re-scores the program on all
instances in the sandbox.

Usage: python scripts/repair_loop_constraints.py <multi-instance run dir>
"""

import ast
import json
import sys
from collections import Counter
from pathlib import Path

from or_verify.eval.backend import Completion
from or_verify.eval.extract import extract_code
from or_verify.eval.multi_instance import MultiProblem, score_sample
from or_verify.eval.sandbox import DockerSandbox, Limits

COUNTER = "_orv_counter"


def _call_name(node: ast.expr) -> str:
    if not isinstance(node, ast.Call):
        return ""
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")


class _Repair(ast.NodeTransformer):
    """In for loops, rewrite `obj.name = Constraint(...)` as
    `obj.add_component(<unique name>, Constraint(...))`."""

    def __init__(self) -> None:
        self.in_loop = 0
        self.changed = 0

    def visit_For(self, node: ast.For) -> ast.AST:
        self.in_loop += 1
        self.generic_visit(node)
        self.in_loop -= 1
        return node

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        target = node.targets[0]
        if not (self.in_loop and len(node.targets) == 1 and isinstance(target, ast.Attribute)):
            return node
        kind = _call_name(node.value)
        if kind == "ConstraintList":
            # Re-created every iteration, emptying it: create it once instead.
            self.changed += 1
            obj = ast.unparse(target.value)
            guard = ast.parse(f"if not hasattr({obj}, {target.attr!r}): pass").body[0]
            assert isinstance(guard, ast.If)
            guard.body = [node]
            return ast.copy_location(guard, node)
        if kind == "Constraint":
            self.changed += 1
            name = ast.parse(f'"{target.attr}_%d" % next({COUNTER})', mode="eval").body
            call = ast.Call(
                func=ast.Attribute(value=target.value, attr="add_component", ctx=ast.Load()),
                args=[name, node.value],
                keywords=[],
            )
            return ast.copy_location(ast.Expr(value=call), node)
        return node


def repair(code: str) -> str | None:
    """The repaired program, or None if it does not parse or the pattern does not occur."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None  # already scored as syntax_error
    fixer = _Repair()
    tree = fixer.visit(tree)
    if not fixer.changed:
        return None
    prelude = ast.parse(f"import itertools as _orv_itertools\n{COUNTER} = _orv_itertools.count()")
    tree.body = prelude.body + tree.body
    return ast.unparse(ast.fix_missing_locations(tree))


def main() -> None:
    run = Path(sys.argv[1])
    problems = {p["id"]: MultiProblem(**p) for p in json.loads((run / "problems.json").read_text())}
    records = [json.loads(line) for line in (run / "samples.jsonl").read_text().splitlines()]
    sandbox = DockerSandbox(Limits(wall_seconds=90.0))
    before: Counter[str] = Counter()
    after: Counter[str] = Counter()
    for r in records:
        code = extract_code(r["completion"])
        fixed = repair(code) if code else None
        if fixed is None:
            continue
        before[r["outcome"]] += 1
        rescored = score_sample(
            problems[r["problem_id"]], Completion(f"```python\n{fixed}\n```", "stop"), sandbox
        )
        after[rescored["outcome"]] += 1
    print(f"programs with the pattern: {sum(before.values())} of {len(records)}")
    print("| outcome | before repair | after repair |")
    print("|---|---|---|")
    for outcome in ("robust", "coincidental", "wrong", "crash", "timeout"):
        print(f"| {outcome} | {before[outcome]} | {after[outcome]} |")


if __name__ == "__main__":
    main()
