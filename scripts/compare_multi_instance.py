"""Paired comparison of two multi-instance runs, per family and over all families.

Usage: python scripts/compare_multi_instance.py <run dir A> <run dir B> [<label A> <label B>]

Both runs must have been built from the same problems (same families, seed, per-family
count and perturbations); this is checked on ``problems.json``. For base-instance and
robust pass@1 it prints each run's score and the paired difference B - A with a 95% CI
(bootstrap over problems). Prints the self-trained vs base comparison in the README's
follow-up section when given ``runs/multi-v2/base runs/multi-v2/selftrain-iter2``.
"""

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from or_verify.eval.stats import benchmark_pass_at_k, paired_difference

BASE_PASS = ("robust", "coincidental")  # the base instance was answered correctly
METRICS = {"base-instance": BASE_PASS, "robust": ("robust",)}


def load(run: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records = [json.loads(line) for line in (run / "samples.jsonl").read_text().splitlines()]
    problems = json.loads((run / "problems.json").read_text())
    return records, problems


def counts(records: list[dict[str, Any]], ids: list[str], passing: tuple[str, ...]) -> list[int]:
    per_problem: Counter[str] = Counter(r["problem_id"] for r in records if r["outcome"] in passing)
    return [per_problem[pid] for pid in ids]


def samples_per_problem(records: list[dict[str, Any]]) -> int:
    sizes = set(Counter(r["problem_id"] for r in records).values())
    if len(sizes) != 1:
        raise SystemExit(f"uneven samples per problem: {sorted(sizes)}")
    return sizes.pop()


def main() -> None:
    dir_a, dir_b = Path(sys.argv[1]), Path(sys.argv[2])
    label_a, label_b = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("A", "B")
    (rec_a, prob_a), (rec_b, prob_b) = load(dir_a), load(dir_b)
    if prob_a != prob_b:
        raise SystemExit("the runs were built from different problems; a paired test is invalid")
    n = samples_per_problem(rec_a)
    if samples_per_problem(rec_b) != n:
        raise SystemExit("runs used different numbers of samples per problem")

    families = sorted({p["family"] for p in prob_a})
    header = f"{label_b} - {label_a} (paired)"
    print(f"| family | metric | problems | {label_a} | {label_b} | {header} |")
    print("|---|---|---|---|---|---|")
    for family in [*families, "all"]:
        ids = [p["id"] for p in prob_a if family in ("all", p["family"])]
        for metric, passing in METRICS.items():
            ca, cb = counts(rec_a, ids, passing), counts(rec_b, ids, passing)
            ea, eb = benchmark_pass_at_k(ca, n, 1), benchmark_pass_at_k(cb, n, 1)
            diff = paired_difference(ca, cb, n, 1)
            print(f"| {family} | {metric} pass@1 | {len(ids)} | {ea} | {eb} | {diff} |")


if __name__ == "__main__":
    main()
