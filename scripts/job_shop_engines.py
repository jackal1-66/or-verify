"""Compare CP-SAT (interval variables) with the big-M disjunctive MILP (HiGHS) on job shop.

Random Taillard-style instances: every job visits every machine once, in random order,
with durations uniform in 1..99.

Usage: python scripts/job_shop_engines.py [--time-limit 30]
Prints a Markdown table; the numbers in docs/notes.md come from this script.
"""

import argparse

import numpy as np

from or_verify.problems import job_shop as js

SIZES = [(6, 6), (10, 5), (10, 10), (15, 10)]
SEEDS = range(3)


def random_instance(n_jobs: int, n_machines: int, seed: int) -> js.Instance:
    rng = np.random.default_rng(seed)
    return js.Instance(
        jobs=[
            [(int(m), int(rng.integers(1, 100))) for m in rng.permutation(n_machines)]
            for _ in range(n_jobs)
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-limit", type=float, default=30.0)
    args = parser.parse_args()

    print(
        "| jobs x machines | seed | lower bound | CP-SAT makespan | CP-SAT proven | CP-SAT s"
        " | MILP makespan | MILP proven | MILP s |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for n_jobs, n_machines in SIZES:
        for seed in SEEDS:
            inst = random_instance(n_jobs, n_machines, seed)
            cp, milp = js.solve(inst, args.time_limit), js.solve_milp(inst, args.time_limit)
            assert js.check(inst, cp) == [] and js.check(inst, milp) == []
            print(
                f"| {n_jobs} x {n_machines} | {seed} | {js.lower_bound(inst)} | {cp.makespan}"
                f" | {cp.proven_optimal} | {cp.seconds:.1f} | {milp.makespan}"
                f" | {milp.proven_optimal} | {milp.seconds:.1f} |",
                flush=True,
            )


if __name__ == "__main__":
    main()
