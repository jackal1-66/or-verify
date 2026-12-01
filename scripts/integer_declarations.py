"""How often programs declare integer variables, and how often they pass.

Usage: python scripts/integer_declarations.py <run dir>...

For each run (benchmark or multi-instance), among programs that ran to an answer: the
share that declares any integer or binary variable (``eval.lint.declares_integers``),
and the pass rate with and without one. Used to check whether training on robust
samples carries the implicit-integrality habit to NL4OPT, whose problems mostly ask
"how many" without saying that quantities are whole.
"""

import json
import sys
from pathlib import Path

from or_verify.eval.extract import extract_code
from or_verify.eval.lint import declares_integers

PASSING = {"correct", "robust", "coincidental"}
NOT_RUN = {"truncated", "no_code", "syntax_error", "timeout", "killed", "runtime_error", "crash"}


def share(part: int, total: int) -> str:
    return f"{part}/{total} ({part / total:.0%})" if total else "0/0"


def main() -> None:
    print("| run | ran | declare integers | pass, integers | pass, no integers |")
    print("|---|---|---|---|---|")
    for run in map(Path, sys.argv[1:]):
        records = [json.loads(line) for line in (run / "samples.jsonl").read_text().splitlines()]
        ran = [r for r in records if r["outcome"] not in NOT_RUN]
        ints = [declares_integers(extract_code(r["completion"]) or "") for r in ran]
        passed = [r["outcome"] in PASSING for r in ran]
        n_int = sum(ints)
        pass_int = sum(p for p, i in zip(passed, ints, strict=True) if i)
        name = f"{run.parent.name}/{run.name}"
        print(
            f"| {name} | {len(ran)} | {share(n_int, len(ran))} | {share(pass_int, n_int)} "
            f"| {share(sum(passed) - pass_int, len(ran) - n_int)} |"
        )


if __name__ == "__main__":
    main()
