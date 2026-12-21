"""How much ``Var(within=..., domain=...)`` costs on a benchmark run.

Pyomo treats ``within=`` and ``domain=`` as the same argument and raises "Duplicate
initialization" when a program passes both. This counts those crashes, re-runs the
crashed programs with ``within=`` dropped (``or_verify.eval.repair.repair_duplicate_domain``)
and reports pass@1 before and after, paired by problem. It also counts calls where the
two values differ, where keeping ``domain=`` is a choice, not just a fix.

Post hoc: the habit was found by reading the errors of runs that were already compared.

Usage: python scripts/duplicate_domain.py <benchmark run dir>...
"""

import ast
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from or_verify.eval.extract import extract_code
from or_verify.eval.repair import repair_duplicate_domain
from or_verify.eval.sandbox import DockerSandbox, Limits
from or_verify.eval.scoring import execution_outcome
from or_verify.eval.stats import paired_difference

CRASH = "Duplicate initialization"


def values_differ(code: str) -> bool:
    """True if some call passes ``within=`` and ``domain=`` with different expressions."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            kw = {k.arg: ast.dump(k.value) for k in node.keywords}
            if "within" in kw and "domain" in kw and kw["within"] != kw["domain"]:
                return True
    return False


def per_problem(records: list[dict[str, Any]], outcomes: list[str], ids: list[str]) -> list[int]:
    """Correct samples per problem, in the order of ``ids``."""
    correct = dict.fromkeys(ids, 0)
    for outcome, r in zip(outcomes, records, strict=True):
        correct[r["problem_id"]] += outcome == "correct"
    return [correct[i] for i in ids]


def main() -> None:
    sandbox = DockerSandbox(Limits(wall_seconds=90.0))
    print("| run | crashes | values differ | pass@1 before | after | after - before (paired) |")
    print("|---|---|---|---|---|---|")
    for run in map(Path, sys.argv[1:]):
        records = [json.loads(line) for line in (run / "samples.jsonl").read_text().splitlines()]
        crashed = [r for r in records if CRASH in (r.get("stderr_tail") or "")]

        def rescore(r: dict[str, Any]) -> str:
            if CRASH not in (r.get("stderr_tail") or ""):
                return str(r["outcome"])
            fixed = repair_duplicate_domain(extract_code(r["completion"]) or "")
            if fixed is None:
                return str(r["outcome"])
            return execution_outcome(sandbox.run(fixed), r["reference"]).value

        with ThreadPoolExecutor(24) as pool:
            after = list(pool.map(rescore, records))
        ids = sorted({r["problem_id"] for r in records})
        n = len(records) // len(ids)

        before_c = per_problem(records, [str(r["outcome"]) for r in records], ids)
        after_c = per_problem(records, after, ids)
        differ = sum(values_differ(extract_code(r["completion"]) or "") for r in crashed)
        print(
            f"| {run.parent.name}/{run.name} | {len(crashed)}/{len(records)} | {differ} "
            f"| {sum(before_c) / len(records):.3f} | {sum(after_c) / len(records):.3f} "
            f"| {paired_difference(before_c, after_c, n, 1)} |"
        )


if __name__ == "__main__":
    main()
