"""How often programs redefine a Pyomo component inside a loop, and what it costs.

Usage: python scripts/replaced_components.py <run dir>...

Works on benchmark runs (``or_verify.eval.run``; a sample passes if ``correct``) and on
multi-instance runs (passes if the base instance is right: ``robust`` or
``coincidental``). For samples with and without the pattern (``or_verify.eval.lint``)
it prints their count and the share that pass. This is a description of the samples,
not a causal estimate: the samples that make this mistake may differ in other ways.
"""

import json
import sys
from pathlib import Path

from or_verify.eval.extract import extract_code
from or_verify.eval.lint import replaced_components

PASSING = {"correct", "robust", "coincidental"}


def share(passed: int, total: int) -> str:
    return f"{passed}/{total} ({passed / total:.0%})" if total else "0/0"


def main() -> None:
    print("| run | samples | with the pattern | pass, with | pass, without |")
    print("|---|---|---|---|---|")
    for run in map(Path, sys.argv[1:]):
        records = [json.loads(line) for line in (run / "samples.jsonl").read_text().splitlines()]
        flagged = [bool(replaced_components(extract_code(r["completion"]) or "")) for r in records]
        passed = [r["outcome"] in PASSING for r in records]
        n_with = sum(flagged)
        pass_with = sum(p for p, f in zip(passed, flagged, strict=True) if f)
        pass_without = sum(passed) - pass_with
        name = f"{run.parent.name}/{run.name}"
        print(
            f"| {name} | {len(records)} | {share(n_with, len(records))} "
            f"| {share(pass_with, n_with)} | {share(pass_without, len(records) - n_with)} |"
        )


if __name__ == "__main__":
    main()
