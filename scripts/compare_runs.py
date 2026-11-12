"""Paired comparison of two runs on the problems they share.

Usage: python scripts/compare_runs.py <run dir A> <run dir B> [<label A> <label B>]
Prints pass@1 and pass@n of each run and the paired difference B - A with a 95% CI.
"""

import json
import sys
from pathlib import Path

from or_verify.eval.report import correct_counts
from or_verify.eval.scoring import PRIMARY_TOLERANCE
from or_verify.eval.stats import benchmark_pass_at_k, paired_difference


def per_problem(run_dir: Path) -> tuple[dict[str, int], int]:
    records = [json.loads(line) for line in (run_dir / "samples.jsonl").read_text().splitlines()]
    n = json.loads((run_dir / "run.json").read_text())["sampling"]["n"]
    ids = sorted({r["problem_id"] for r in records})
    return dict(zip(ids, correct_counts(records, PRIMARY_TOLERANCE), strict=True)), n


def main() -> None:
    dir_a, dir_b = Path(sys.argv[1]), Path(sys.argv[2])
    label_a, label_b = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("A", "B")
    a, n = per_problem(dir_a)
    b, n_b = per_problem(dir_b)
    if n != n_b:
        raise SystemExit("runs used different numbers of samples per problem")
    shared = sorted(a.keys() & b.keys())
    ca, cb = [a[p] for p in shared], [b[p] for p in shared]
    print(f"| metric | {label_a} | {label_b} | {label_b} - {label_a} (paired) |")
    print("|---|---|---|---|")
    for k in sorted({1, n}):
        ea, eb = benchmark_pass_at_k(ca, n, k), benchmark_pass_at_k(cb, n, k)
        diff = paired_difference(ca, cb, n, k)
        print(f"| pass@{k} ({len(shared)} problems) | {ea} | {eb} | {diff} |")


if __name__ == "__main__":
    main()
