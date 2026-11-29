"""Why programs crash: runtime errors by cause, for two runs of the same benchmarks.

Usage: python scripts/runtime_errors.py <runs root A> <runs root B> [<label A> <label B>]

Each root holds one directory per benchmark (as written by ``scripts/baseline.sh``);
benchmarks present in both are compared. Cells are counts of ``runtime_error`` samples
with their share of that run's runtime errors. Categories: ``or_verify.eval.errors``.

Also printed: ``no_solution_loaded`` crashes on problems whose reference is infeasible.
There the solver found no feasible solution, as the reference says, but the program
crashed trying to read one instead of printing ``"status": "infeasible"`` (which would
have been scored correct). An upper bound on what handling infeasibility would recover.

    python scripts/runtime_errors.py runs/baseline/qwen3-4b-instruct-2507 \\
        runs/heldout/selftrain-iter2 base self-trained
"""

import json
import sys
from pathlib import Path
from typing import Any

from or_verify.eval.errors import CATEGORIES, classify, tally


def runtime_errors(run: Path) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in (run / "samples.jsonl").read_text().splitlines()]
    return [r for r in records if r["outcome"] == "runtime_error"]


def infeasible_unreported(errors: list[dict[str, Any]]) -> int:
    return sum(
        r["reference"] is None and classify(r["stderr_tail"]) == "no_solution_loaded"
        for r in errors
    )


def cell(count: int, total: int) -> str:
    return f"{count} ({count / total:.0%})" if total else "0"


def main() -> None:
    root_a, root_b = Path(sys.argv[1]), Path(sys.argv[2])
    label_a, label_b = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("A", "B")
    benchmarks = sorted(
        d.name
        for d in root_a.iterdir()
        if (d / "samples.jsonl").exists() and (root_b / d.name / "samples.jsonl").exists()
    )
    for benchmark in benchmarks:
        errors_a, errors_b = runtime_errors(root_a / benchmark), runtime_errors(root_b / benchmark)
        counts_a = tally(r["stderr_tail"] for r in errors_a)
        counts_b = tally(r["stderr_tail"] for r in errors_b)
        total_a, total_b = sum(counts_a.values()), sum(counts_b.values())
        print(f"\n{benchmark}: runtime errors {label_a} {total_a}, {label_b} {total_b}\n")
        print(f"| cause | {label_a} | {label_b} |")
        print("|---|---|---|")
        for category in CATEGORIES:
            if counts_a[category] or counts_b[category]:
                a, b = cell(counts_a[category], total_a), cell(counts_b[category], total_b)
                print(f"| {category} | {a} | {b} |")
        print(
            f"\nno_solution_loaded on an infeasible reference: {label_a} "
            f"{infeasible_unreported(errors_a)}, {label_b} {infeasible_unreported(errors_b)}"
        )


if __name__ == "__main__":
    main()
