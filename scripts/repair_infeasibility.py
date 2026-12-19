"""Measure what handling infeasibility is worth: make Pyomo's solve() stop raising.

Usage: python scripts/repair_infeasibility.py <run dir>...

With appsi solvers, ``SolverFactory(...).solve(m)`` loads the solution by default and
raises when there is none, so a program's own status check after the call never runs.
The repair rewrites every ``<obj>.solve(<model>, ...)`` call into a helper that passes
``load_solutions=False`` and loads the solution only if the solver found one. Nothing
else changes: a program that checks the termination condition now reaches its check, and
one that reads values without checking still fails. This is the most a solve-call fix
can recover, without changing how programs report.

Benchmark runs: pass@1 before and after, paired, on problems with an infeasible
reference and on the rest. Multi-instance runs: outcomes before and after, with this
repair alone and combined with the loop-constraint repair
(``scripts/repair_loop_constraints.py``), since most of those programs have both bugs.
"""

import ast
import json
import sys
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from repair_loop_constraints import repair as repair_loops

from or_verify.eval.backend import Completion
from or_verify.eval.extract import extract_code
from or_verify.eval.multi_instance import MultiProblem
from or_verify.eval.multi_instance import score_sample as score_multi
from or_verify.eval.sandbox import DockerSandbox, Limits
from or_verify.eval.scoring import execution_outcome
from or_verify.eval.stats import paired_difference

HELPER = "_orv_solve"
PRELUDE = f"""
def {HELPER}(_orv_opt, _orv_model, *_orv_args, **_orv_kwargs):
    if not hasattr(_orv_model, "solutions"):  # not a Pyomo model: leave the call alone
        return _orv_opt.solve(_orv_model, *_orv_args, **_orv_kwargs)
    import pyomo.environ as _orv_pyo
    _orv_kwargs.setdefault("load_solutions", False)
    _orv_res = _orv_opt.solve(_orv_model, *_orv_args, **_orv_kwargs)
    _orv_tc = _orv_res.solver.termination_condition
    _orv_found = (_orv_pyo.TerminationCondition.optimal, _orv_pyo.TerminationCondition.feasible)
    if _orv_tc in _orv_found and not _orv_kwargs.get("load_solutions"):
        _orv_model.solutions.load_from(_orv_res)
    return _orv_res
"""
MULTI_OUTCOMES = ("robust", "coincidental", "wrong", "crash", "timeout")


class _Rewrite(ast.NodeTransformer):
    def __init__(self) -> None:
        self.changed = 0

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "solve" and node.args:
            self.changed += 1
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id=HELPER, ctx=ast.Load()),
                    args=[func.value, *node.args],
                    keywords=node.keywords,
                ),
                node,
            )
        return node


def repair(code: str) -> str | None:
    """The program with solve calls rewritten, or None if there are none (or no parse)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    fixer = _Rewrite()
    tree = fixer.visit(tree)
    if not fixer.changed:
        return None
    tree.body = ast.parse(PRELUDE).body + tree.body
    return ast.unparse(ast.fix_missing_locations(tree))


def benchmark(run: Path, records: list[dict[str, Any]], sandbox: DockerSandbox) -> None:
    def rescore(r: dict[str, Any]) -> str:
        fixed = repair(extract_code(r["completion"]) or "")
        if fixed is None or r["outcome"] in ("truncated", "no_code", "syntax_error"):
            return str(r["outcome"])
        return execution_outcome(sandbox.run(fixed), r["reference"]).value

    with ThreadPoolExecutor(24) as pool:
        after = list(pool.map(rescore, records))
    ids = sorted({r["problem_id"] for r in records})
    n = len(records) // len(ids)
    infeasible = {r["problem_id"] for r in records if r["reference"] is None}
    changed = sum(a != r["outcome"] for a, r in zip(after, records, strict=True))
    print(f"\n{run}: outcomes changed in {changed}")
    print("| problems | count | before | after | after - before (paired) |\n|---|---|---|---|---|")
    for name, group in (
        ("infeasible reference", [i for i in ids if i in infeasible]),
        ("feasible reference", [i for i in ids if i not in infeasible]),
        ("all", ids),
    ):
        before_c = [
            sum(r["outcome"] == "correct" for r in records if r["problem_id"] == i) for i in group
        ]
        after_c = [
            sum(a == "correct" for a, r in zip(after, records, strict=True) if r["problem_id"] == i)
            for i in group
        ]
        diff = paired_difference(before_c, after_c, n, 1)
        print(f"| {name} | {len(group)} | {sum(before_c)} | {sum(after_c)} | {diff} |")


def multi(run: Path, records: list[dict[str, Any]], sandbox: DockerSandbox) -> None:
    problems = {p["id"]: MultiProblem(**p) for p in json.loads((run / "problems.json").read_text())}
    variants: dict[str, Callable[[str], str | None]] = {
        "solve call": repair,
        "loops": repair_loops,
        "loops + solve call": lambda code: repair(repair_loops(code) or code),
    }
    print(f"\n{run}")
    print(
        "| repair | "
        + " | ".join(MULTI_OUTCOMES)
        + " |\n|---" * 1
        + "|---" * len(MULTI_OUTCOMES)
        + "|"
    )
    print(
        "| none | "
        + " | ".join(str(sum(r["outcome"] == o for r in records)) for o in MULTI_OUTCOMES)
        + " |"
    )
    for name, fix in variants.items():

        def rescore(r: dict[str, Any], fix: Callable[[str], str | None] = fix) -> str:
            code = extract_code(r["completion"])
            fixed = fix(code) if code else None
            if fixed is None:
                return str(r["outcome"])
            completion = Completion(f"```python\n{fixed}\n```", "stop")
            return str(score_multi(problems[r["problem_id"]], completion, sandbox)["outcome"])

        with ThreadPoolExecutor(24) as pool:
            counts = Counter(pool.map(rescore, records))
        print(f"| {name} | " + " | ".join(str(counts[o]) for o in MULTI_OUTCOMES) + " |")


def main() -> None:
    sandbox = DockerSandbox(Limits(wall_seconds=90.0))
    for run in map(Path, sys.argv[1:]):
        records = [json.loads(line) for line in (run / "samples.jsonl").read_text().splitlines()]
        if (run / "problems.json").exists():
            multi(run, records, sandbox)
        else:
            benchmark(run, records, sandbox)


if __name__ == "__main__":
    main()
