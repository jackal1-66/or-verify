"""Explicit vs implicit integrality: the same pills instances, two wordings.

`pills` says "Pills cannot be split" and its data schema says "Integer counts";
`pills_implicit` says neither (NL4OPT style: "how many pills"). Both share their data
instances (families.PILLS_IMPLICIT.instance_key), so differences come from wording alone.

Usage: python scripts/integrality_wording.py <multi-instance run dir>...
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

from or_verify.eval.extract import extract_code
from or_verify.eval.stats import paired_difference

# Integer declarations across the libraries the sandbox offers.
INTEGER = re.compile(
    r"Integers|Binary|LpInteger|cat\s*=\s*['\"](Integer|Binary)|GRB\.INTEGER|GRB\.BINARY"
    r"|IntVar|NewIntVar|is_integer\s*=\s*True|integrality",
)
RAN = ("robust", "coincidental", "wrong")


def main() -> None:
    print("| run | wording | ran | declare integers | robust | coincidental | wrong | crash |")
    print("|---|---|---|---|---|---|---|---|")
    for run in map(Path, sys.argv[1:]):
        records = [json.loads(line) for line in (run / "samples.jsonl").read_text().splitlines()]
        robust_counts: dict[str, list[int]] = {}
        for family in ("pills", "pills_implicit"):
            group = [r for r in records if r["family"] == family]
            ran = [r for r in group if r["outcome"] in RAN]
            ints = sum(bool(INTEGER.search(extract_code(r["completion"]) or "")) for r in ran)
            outcomes = Counter(r["outcome"] for r in group)
            print(
                f"| {run.name} | {family} | {len(ran)} | {ints} | {outcomes['robust']}"
                f" | {outcomes['coincidental']} | {outcomes['wrong']} | {outcomes['crash']} |"
            )
            per_problem: Counter[str] = Counter()
            for r in group:
                per_problem[r["problem_id"].split("/")[1]] += r["outcome"] == "robust"
            robust_counts[family] = [per_problem[str(i)] for i in sorted(map(int, per_problem))]
        n = Counter(r["problem_id"] for r in records).most_common(1)[0][1]
        diff = paired_difference(robust_counts["pills"], robust_counts["pills_implicit"], n=n, k=1)
        print(f"| {run.name} | implicit - explicit, robust pass@1 (paired) | {diff} | | | | | |")


if __name__ == "__main__":
    main()
