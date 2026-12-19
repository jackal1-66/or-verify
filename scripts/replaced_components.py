"""How often programs redefine a Pyomo component inside a loop, and what it costs.

Usage: python scripts/replaced_components.py <run dir>...

Works on benchmark runs (``or_verify.eval.run``; a sample passes if ``correct``) and on
multi-instance runs (passes if the base instance is right: ``robust`` or
``coincidental``). For samples with and without the pattern (``or_verify.eval.lint``)
it prints their count and the share that pass. This is a description of the samples,
not a causal estimate: the samples that make this mistake may differ in other ways.

Where the run stored stdout, it also checks the detector against Pyomo's own warning
("Implicitly replacing the Component attribute"), on programs that ran to the end (a
crash before the assignment means no warning). The comparison counts samples with
both, with the warning only (missed by the detector, or the tail was cut), and with the
detector's flag only.
"""

import json
import sys
from pathlib import Path

from or_verify.eval.extract import extract_code
from or_verify.eval.lint import replaced_components

PASSING = {"correct", "robust", "coincidental"}
WARNING = "Implicitly replacing the Component attribute"
NOT_RUN = {"truncated", "no_code", "syntax_error", "timeout", "killed", "runtime_error", "crash"}


def share(passed: int, total: int) -> str:
    return f"{passed}/{total} ({passed / total:.0%})" if total else "0/0"


def main() -> None:
    print(
        "| run | samples | with the pattern | pass, with | pass, without "
        "| ran: both | warning only | flag only |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for run in map(Path, sys.argv[1:]):
        records = [json.loads(line) for line in (run / "samples.jsonl").read_text().splitlines()]
        flagged = [bool(replaced_components(extract_code(r["completion"]) or "")) for r in records]
        passed = [r["outcome"] in PASSING for r in records]
        n_with = sum(flagged)
        pass_with = sum(p for p, f in zip(passed, flagged, strict=True) if f)
        pass_without = sum(passed) - pass_with
        name = f"{run.parent.name}/{run.name}"
        agreement = " | | "
        if records and "stdout_tail" in records[0]:
            ran = [
                (WARNING in " ".join(r["stdout_tail"].split()), f)
                for r, f in zip(records, flagged, strict=True)
                if r["outcome"] not in NOT_RUN
            ]
            agreement = " | ".join(
                str(sum(1 for w, f in ran if (w, f) == kind))
                for kind in ((True, True), (True, False), (False, True))
            )
        print(
            f"| {name} | {len(records)} | {share(n_with, len(records))} "
            f"| {share(pass_with, n_with)} | {share(pass_without, len(records) - n_with)} "
            f"| {agreement} |"
        )


if __name__ == "__main__":
    main()
