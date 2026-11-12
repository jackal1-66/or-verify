"""Measure LP bound, B&B nodes and time for the weak vs strong facility-location models.

Usage: python scripts/facility_location_gap.py [--solver highs|gurobi] [--plain]
``--plain`` (gurobi only) turns off presolve and cuts to isolate the formulation's effect.
Prints a Markdown table; the numbers in docs/notes.md come from this script.
"""

import argparse
import statistics

from or_verify.problems import facility_location as fl

SIZES = [(10, 40), (20, 60)]
CAPACITY_RATIOS = [1.5, 3.0]
SEEDS = range(5)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solver", choices=["highs", "gurobi"], default="highs")
    parser.add_argument("--plain", action="store_true", help="gurobi without presolve/cuts")
    args = parser.parse_args()

    print(
        "| facilities x customers | capacity ratio | formulation | median gap | median nodes"
        " | median seconds |"
    )
    print("|---|---|---|---|---|---|")
    for n_fac, n_cust in SIZES:
        for ratio in CAPACITY_RATIOS:
            rows = [
                fl.compare_formulations(
                    fl.random_instance(n_fac, n_cust, s, ratio), args.solver, args.plain
                )
                for s in SEEDS
            ]
            for k, name in enumerate(("weak", "strong")):
                gap = statistics.median(r[k].integrality_gap for r in rows)
                nodes = statistics.median(r[k].nodes for r in rows)
                secs = statistics.median(r[k].seconds for r in rows)
                print(
                    f"| {n_fac} x {n_cust} | {ratio} | {name} | {gap:.1%} | {nodes:.0f}"
                    f" | {secs:.2f} |"
                )


if __name__ == "__main__":
    main()
