"""Metrics from a run's samples, and Markdown tables across runs.

    python -m or_verify.eval.report runs/*/run.json

Everything here is recomputed from ``samples.jsonl``, so a run can be re-reported (for
example at another tolerance) without generating or executing anything again.
"""

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from or_verify.eval.extract import Result
from or_verify.eval.scoring import PRIMARY_TOLERANCE, Outcome, result_outcome
from or_verify.eval.stats import benchmark_pass_at_k

TOLERANCES = (1e-6, 1e-4, 1e-2)


def outcome_at(record: dict[str, Any], tol: float) -> str:
    """The record's outcome re-scored at another tolerance.

    Only samples that ran cleanly and printed a valid RESULT depend on the tolerance;
    every other outcome (crash, timeout, no code, ...) is unchanged.
    """
    if record["clean_exit"] and record["status"] is not None:
        result = Result(record["status"], record["objective"])
        return result_outcome(result, record["reference"], tol).value
    return str(record["outcome"])


def correct_counts(records: Sequence[dict[str, Any]], tol: float) -> list[int]:
    per_problem: dict[str, int] = defaultdict(int)
    for r in records:
        per_problem[r["problem_id"]] += outcome_at(r, tol) == Outcome.CORRECT
    return [per_problem[pid] for pid in sorted(per_problem)]


def summarize(records: Sequence[dict[str, Any]], n: int) -> dict[str, Any]:
    counts = correct_counts(records, PRIMARY_TOLERANCE)
    outcomes = Counter(r["outcome"] for r in records)
    ks = sorted({1, n})
    correct = [r for r in records if r["outcome"] == Outcome.CORRECT]
    return {
        "n_problems": len(counts),
        "n_samples": len(records),
        "tolerance": PRIMARY_TOLERANCE,
        "pass_at_k": {f"pass@{k}": vars(benchmark_pass_at_k(counts, n=n, k=k)) for k in ks},
        "pass@1_by_tolerance": {
            f"{tol:g}": vars(benchmark_pass_at_k(correct_counts(records, tol), n=n, k=1))
            for tol in TOLERANCES
        },
        "outcomes": {o.value: outcomes.get(o.value, 0) for o in Outcome},
        # Correct answers from programs that imported no optimisation library at all:
        # the first signal of "printing the answer instead of solving" (see stage 2).
        "correct_without_solver": sum(not r["solver_modules"] for r in correct),
        "median_exec_seconds": _median([r["seconds"] for r in records if r["seconds"] > 0]),
    }


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def _ci(estimate: dict[str, float]) -> str:
    return f"{estimate['mean']:.3f} [{estimate['low']:.3f}, {estimate['high']:.3f}]"


def markdown(runs: Iterable[dict[str, Any]]) -> str:
    runs = list(runs)
    lines = [
        "| benchmark | model | problems | n | pass@1 [95% CI] | pass@n [95% CI] "
        "| pass@1 tol 1e-6 | pass@1 tol 1e-2 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for run in runs:
        m, n = run["metrics"], run["sampling"]["n"]
        by_tol = m["pass@1_by_tolerance"]
        lines.append(
            f"| {run['benchmark']['name']} | {run['model']['id']} | {m['n_problems']} | {n} "
            f"| {_ci(m['pass_at_k']['pass@1'])} | {_ci(m['pass_at_k'][f'pass@{n}'])} "
            f"| {by_tol['1e-06']['mean']:.3f} | {by_tol['0.01']['mean']:.3f} |"
        )
    lines += ["", "| benchmark | " + " | ".join(o.value for o in Outcome) + " |",
              "|---" * (len(Outcome) + 1) + "|"]  # fmt: skip
    for run in runs:
        outcomes, total = run["metrics"]["outcomes"], run["metrics"]["n_samples"]
        cells = [f"{outcomes[o.value] / total:.1%}" for o in Outcome]
        lines.append(f"| {run['benchmark']['name']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="run.json files")
    args = parser.parse_args()
    print(markdown(json.loads(p.read_text()) for p in args.runs))


if __name__ == "__main__":
    main()
