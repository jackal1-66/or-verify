"""What programs do on instances that have no solution.

Usage: python scripts/infeasibility_handling.py <multi-instance run dir>...

Only families with infeasible perturbed instances count (``Family.infeasible_share``).
Among samples whose base instance is correct (so the formulation is right), each
infeasible instance is answered in one of four ways: ``infeasible`` (correct), another
status (e.g. "optimal" with a stale value), an exception raised inside solve (typically
reading a solution the solver never found), or no answer at all (the program died).
"""

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from or_verify.eval.stats import bootstrap_mean

ANSWERS = ("infeasible", "other status", "exception", "no answer")


def answer(result: dict[str, Any] | None) -> str:
    if result is None:
        return "no answer"
    if "error" in result:
        return "exception"
    return "infeasible" if result.get("status") == "infeasible" else "other status"


def main() -> None:
    header = " | ".join(ANSWERS)
    print(f"| run | samples | base correct | robust pass@1 | infeasible instances: {header} |")
    print("|---|---|---|---|" + "---|" * len(ANSWERS))
    for run in map(Path, sys.argv[1:]):
        problems = {p["id"]: p for p in json.loads((run / "problems.json").read_text())}
        records = [json.loads(line) for line in (run / "samples.jsonl").read_text().splitlines()]
        records = [r for r in records if None in problems[r["problem_id"]]["optima"]]
        if not records:
            print(f"| {run} | no family with infeasible instances | | | |")
            continue
        base_correct = [r for r in records if r["outcome"] in ("robust", "coincidental")]
        answers: Counter[str] = Counter()
        for r in base_correct:
            optima = problems[r["problem_id"]]["optima"]
            for result, optimum in zip(r["instance_results"], optima, strict=True):
                if optimum is None:
                    answers[answer(result)] += 1
        robust: dict[str, list[bool]] = {}
        for r in records:
            robust.setdefault(r["problem_id"], []).append(r["outcome"] == "robust")
        robust_pass = bootstrap_mean([sum(v) / len(v) for v in robust.values()])
        total = sum(answers.values())
        cells = " | ".join(
            f"{answers[a]} ({answers[a] / total:.0%})" if total else "0" for a in ANSWERS
        )
        print(f"| {run.name} | {len(records)} | {len(base_correct)} | {robust_pass} | {cells} |")


if __name__ == "__main__":
    main()
