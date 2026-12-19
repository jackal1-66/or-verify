"""Does the benchmark's answer depend on integrality? Relax correct programs and re-run.

Usage: python scripts/integrality_relaxation.py <benchmark run dir>... [--compare A B]

For every *correct* Pyomo program that declares integer or binary variables, integer
domains are replaced by their continuous counterparts (``NonNegativeIntegers`` →
``NonNegativeReals``, ``Binary`` → ``UnitInterval``, ...) and nothing else changes. The
program is re-run in the sandbox, and its new objective is compared with the reference.

A problem *needs integrality* if relaxing at least one of its correct programs changes
the answer away from the reference. On the other problems a model loses nothing by
treating "how many" as continuous, and a benchmark scored on the objective cannot reward
declaring integers there. Problems where no correct program declared integers are not
classified.

``--save`` writes the classification to a JSON file and ``--groups`` reads it back in
place of runs, so a split can be fixed before new runs exist.

With ``--compare A B`` (two runs of the benchmark), also prints the paired pass@1
difference B - A on the problems that need integrality and on the rest. That split was
chosen after seeing the overall result, so it is exploratory. Classify the problems from
runs *other* than A and B: a model that declares integers more often would otherwise
put more of the problems it solves into the "need integrality" group.
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from or_verify.eval.extract import extract_code, parse_result
from or_verify.eval.lint import declares_integers
from or_verify.eval.sandbox import DockerSandbox, Limits
from or_verify.eval.scoring import objective_matches
from or_verify.eval.stats import paired_difference

# Pyomo's integer domains and their continuous relaxations; longer names first.
RELAX = [
    (r"\bNonNegativeIntegers\b", "NonNegativeReals"),
    (r"\bNonPositiveIntegers\b", "NonPositiveReals"),
    (r"\bPositiveIntegers\b", "PositiveReals"),
    (r"\bNegativeIntegers\b", "NegativeReals"),
    (r"\bIntegers\b", "Reals"),
    (r"\bBinary\b", "UnitInterval"),
]


def relax(code: str) -> str | None:
    """The program with continuous domains, or None if integers remain declared."""
    for pattern, replacement in RELAX:
        code = re.sub(pattern, replacement, code)
    return None if declares_integers(code) else code


def records(run: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (run / "samples.jsonl").read_text().splitlines()]


def correct_counts(recs: list[dict[str, Any]], ids: list[str]) -> list[int]:
    return [sum(r["outcome"] == "correct" for r in recs if r["problem_id"] == i) for i in ids]


def classify(runs: list[Path]) -> tuple[set[str], set[str]]:
    """(problems classified, problems that need integrality), printing the re-run counts."""
    candidates = [
        r
        for run in runs
        for r in records(run)
        if r["outcome"] == "correct"
        and "pyomo" in r["solver_modules"]
        and declares_integers(extract_code(r["completion"]) or "")
    ]
    sandbox = DockerSandbox(Limits(wall_seconds=60.0))

    def rerun(r: dict[str, Any]) -> tuple[str, str]:
        relaxed = relax(extract_code(r["completion"]) or "")
        if relaxed is None:
            return r["problem_id"], "not relaxed"  # integers declared another way
        result = parse_result(sandbox.run(relaxed).stdout)
        if result is None or result.objective is None:
            return r["problem_id"], "no answer"
        same = objective_matches(result.objective, r["reference"])
        return r["problem_id"], "same answer" if same else "answer changes"

    with ThreadPoolExecutor(24) as pool:
        results = list(pool.map(rerun, candidates))

    kinds = ("same answer", "answer changes", "no answer", "not relaxed")
    print(f"correct Pyomo programs that declare integers: {len(results)}")
    for kind in kinds:
        print(f"  {kind}: {sum(k == kind for _, k in results)}")
    classified = {pid for pid, k in results if k in kinds[:2]}
    return classified, {pid for pid, k in results if k == "answer changes"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="*", help="runs to classify problems from")
    p.add_argument("--compare", type=Path, nargs=2, metavar=("A", "B"))
    p.add_argument("--save", type=Path, help="write the classification to this JSON file")
    p.add_argument("--groups", type=Path, help="read a saved classification instead of runs")
    args = p.parse_args()

    if args.groups:
        saved = json.loads(args.groups.read_text())
        classified, needs = set(saved["classified"]), set(saved["need_integrality"])
    else:
        classified, needs = classify(args.runs)
    print(f"problems classified: {len(classified)}; need integrality: {len(needs)}")
    if args.save:
        saved = {"classified": sorted(classified), "need_integrality": sorted(needs)}
        args.save.write_text(json.dumps(saved, indent=1) + "\n")

    if args.compare:
        rec_a, rec_b = records(args.compare[0]), records(args.compare[1])
        n = len(rec_a) // len({r["problem_id"] for r in rec_a})
        groups = {
            "need integrality": needs,
            "classified, do not": classified - needs,
            "not classified": {r["problem_id"] for r in rec_a} - classified,
        }
        print("\n| problems | count | B - A pass@1 (paired) |\n|---|---|---|")
        for name, ids in groups.items():
            ordered = sorted(ids)
            ca, cb = correct_counts(rec_a, ordered), correct_counts(rec_b, ordered)
            print(f"| {name} | {len(ids)} | {paired_difference(ca, cb, n, 1)} |")


if __name__ == "__main__":
    main()
