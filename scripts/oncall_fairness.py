"""Compare fairness objectives (min-max, L1, lexicographic) on synthetic four-week runs.

Two scenarios: the plain synthetic run, and the same run where one person (P01) is away
for 18 of the 28 days and so cannot reach a fair share whatever the roster.

Usage: python scripts/oncall_fairness.py [--time-limit 30]
Prints a Markdown table; the numbers in docs/notes.md come from this script.
"""

import argparse
import dataclasses
import time

from or_verify.problems import oncall_rostering as oc

SEEDS = range(3)
OBJECTIVES: list[oc.Fairness] = ["minmax", "l1", "lexicographic"]


def with_long_absence(inst: oc.Instance) -> oc.Instance:
    people = list(inst.people)
    people[1] = dataclasses.replace(people[1], unavailable_days=frozenset(range(5, 23)))
    return dataclasses.replace(inst, people=people)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-limit", type=float, default=30.0)
    args = parser.parse_args()

    print(
        "| scenario | seed | objective | max deviation | 2nd-largest deviation"
        " | total deviation | people off share by > 1 | proven | seconds |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for scenario in ("plain", "long absence"):
        for seed in SEEDS:
            inst = oc.synthetic_run(seed)
            if scenario == "long absence":
                inst = with_long_absence(inst)
            for objective in OBJECTIVES:
                t0 = time.perf_counter()
                try:
                    sol = oc.solve(inst, objective, args.time_limit)
                except RuntimeError as err:  # raised for INFEASIBLE or no solution in time
                    print(f"| {scenario} | {seed} | {objective} | {err} | | | | | |")
                    break
                seconds = time.perf_counter() - t0
                assert oc.check(inst, sol) == []
                devs = sorted(sol.deviation.values(), reverse=True)
                off = sum(d > 1 for d in devs)
                print(
                    f"| {scenario} | {seed} | {objective} | {devs[0]:.2f} | {devs[1]:.2f}"
                    f" | {sol.total_deviation:.2f} | {off} | {sol.proven_optimal}"
                    f" | {seconds:.1f} |",
                    flush=True,
                )


if __name__ == "__main__":
    main()
