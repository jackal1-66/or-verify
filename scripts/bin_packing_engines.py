"""Compare MILP (HiGHS) and CP-SAT on bin packing, with and without symmetry breaking.

Usage: python scripts/bin_packing_engines.py [--time-limit 20]
Prints a Markdown table; the numbers in docs/notes.md come from this script.
"""

import argparse
import statistics

import numpy as np

from or_verify.problems import bin_packing as bp

SEEDS = range(3)


def uniform(seed: int) -> bp.Instance:
    rng = np.random.default_rng(seed)
    return bp.Instance(sizes=rng.integers(20, 101, size=40).tolist(), capacity=150)


def triplets(seed: int, n_bins: int = 12, capacity: int = 1000) -> bp.Instance:
    """Every bin is filled exactly by three items, so OPT = L1 = n_bins; finding it is hard."""
    rng = np.random.default_rng(seed)
    sizes: list[int] = []
    for _ in range(n_bins):
        a = int(rng.integers(250, 500))
        b = int(rng.integers(max(250, capacity - a - 499), min(500, capacity - a - 250) + 1))
        sizes += [a, b, capacity - a - b]
    rng.shuffle(sizes)
    return bp.Instance(sizes=sizes, capacity=capacity)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-limit", type=float, default=20.0)
    args = parser.parse_args()

    print(
        "| family | engine | symmetry breaking | bins - L1 (per seed) | proven optimal"
        " | median seconds |"
    )
    print("|---|---|---|---|---|---|")
    for family in (uniform, triplets):
        instances = [family(s) for s in SEEDS]
        for engine in ("milp", "cpsat"):
            for sym in (True, False):
                sols = [bp.solve(inst, engine, sym, args.time_limit) for inst in instances]
                assert all(bp.check(i, s) == [] for i, s in zip(instances, sols, strict=True))
                excess = [
                    s.n_bins - bp.lower_bound(i) for i, s in zip(instances, sols, strict=True)
                ]
                proven = sum(s.proven_optimal for s in sols)
                secs = statistics.median(s.seconds for s in sols)
                print(
                    f"| {family.__name__} | {engine} | {sym} | {excess} | {proven}/{len(sols)}"
                    f" | {secs:.1f} |"
                )


if __name__ == "__main__":
    main()
