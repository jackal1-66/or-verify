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

Detection of component replacement in general lives in ``or_verify.eval.lint``; this
script rewrites only the two loop forms it can fix mechanically, and also prints how many
programs the detector flags that it leaves unrepaired (other components, or straight-line
reassignment).

Usage: python scripts/repair_loop_constraints.py <multi-instance run dir>
"""

import ast
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from or_verify.eval.backend import Completion
from or_verify.eval.extract import extract_code
from or_verify.eval.lint import component_kind, replaced_components
from or_verify.eval.multi_instance import MultiProblem, score_sample
from or_verify.eval.sandbox import DockerSandbox, Limits

COUNTER = "_orv_counter"
OUTCOMES = ("robust", "coincidental", "wrong", "crash", "timeout")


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
        kind = component_kind(node.value)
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

    def rescore(r: dict[str, str]) -> dict[str, str] | None:
        code = extract_code(r["completion"])
        fixed = repair(code) if code else None
        if fixed is None:
            return None
        completion = Completion(f"```python\n{fixed}\n```", "stop")
        after = score_sample(problems[r["problem_id"]], completion, sandbox)["outcome"]
        return {
            "problem_id": r["problem_id"],
            "family": r["family"],
            "before": r["outcome"],
            "after": after,
        }

    with ThreadPoolExecutor(24) as pool:
        repaired = [x for x in pool.map(rescore, records) if x is not None]
    with (run / "repair.jsonl").open("w") as f:
        f.writelines(json.dumps(x) + "\n" for x in repaired)

    flagged = sum(bool(replaced_components(extract_code(r["completion"]) or "")) for r in records)
    print(f"programs with the pattern: {len(repaired)} of {len(records)}")
    print(f"flagged by eval.lint: {flagged}; not repaired here: {flagged - len(repaired)}")
    groups = {
        "all families": repaired,
        "pills_implicit": [x for x in repaired if x["family"] == "pills_implicit"],
        "other families": [x for x in repaired if x["family"] != "pills_implicit"],
    }
    print("| families | programs | " + " | ".join(f"{o} before → after" for o in OUTCOMES) + " |")
    print("|---" * (len(OUTCOMES) + 2) + "|")
    for name, group in groups.items():
        before = Counter(x["before"] for x in group)
        after = Counter(x["after"] for x in group)
        cells = " | ".join(f"{before[o]} → {after[o]}" for o in OUTCOMES)
        print(f"| {name} | {len(group)} | {cells} |")


if __name__ == "__main__":
    main()
