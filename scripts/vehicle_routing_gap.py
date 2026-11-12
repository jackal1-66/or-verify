"""Gap of OR-Tools' routing heuristic to the proven optimum (MTZ MILP) on small CVRPs.

Usage: python scripts/vehicle_routing_gap.py
Prints a Markdown table; the numbers in docs/notes.md come from this script.
"""

from or_verify.problems import vehicle_routing as vrp

SIZES = [8, 10, 12]
SEEDS = range(4)
HEURISTIC_SECONDS = [0.1, 1.0]


def main() -> None:
    header = " | ".join(f"heuristic {s}s" for s in HEURISTIC_SECONDS)
    print(f"| customers | seed | exact | proven | {header} |")
    print("|---" * (4 + len(HEURISTIC_SECONDS)) + "|")
    for n in SIZES:
        for seed in SEEDS:
            inst = vrp.random_instance(n, seed)
            exact = vrp.solve_exact(inst, time_limit=120)
            assert vrp.check(inst, exact) == []
            cells = []
            for seconds in HEURISTIC_SECONDS:
                h = vrp.solve(inst, time_limit=seconds)
                assert vrp.check(inst, h) == []
                cells.append(
                    f"{h.distance} ({(h.distance - exact.distance) / exact.distance:+.1%})"
                )
            print(
                f"| {n} | {seed} | {exact.distance} | {exact.proven_optimal} | "
                + " | ".join(cells)
                + " |",
                flush=True,
            )


if __name__ == "__main__":
    main()
