"""Near-duplicate check between the training pool and every held-out benchmark.

Similarity is the Jaccard index of word 8-gram sets ("shingles"): two texts sharing a
long run of identical wording score high even if numbers or names around it changed.
Pairs above the threshold are printed for manual inspection.

Usage: python scripts/contamination.py [--threshold 0.5]
"""

import argparse
import re

from or_verify.eval.datasets import load

TRAIN = "mamo_easy"
HELD_OUT = ["nl4opt", "industryor", "optmath", "mamo_complex"]


def shingles(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + n]) for i in range(max(1, len(words) - n + 1))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    train = [(p.id, shingles(p.question)) for p in load(TRAIN)]
    print("| held-out benchmark | problems | max Jaccard to training | pairs above threshold |")
    print("|---|---|---|---|")
    flagged = []
    for name in HELD_OUT:
        best_overall = 0.0
        above = 0
        for p in load(name):
            s = shingles(p.question)
            best_id, best = max(
                ((tid, len(s & t) / len(s | t)) for tid, t in train), key=lambda x: x[1]
            )
            best_overall = max(best_overall, best)
            if best >= args.threshold:
                above += 1
                flagged.append((p.id, best_id, best))
        print(f"| {name} | {len(load(name))} | {best_overall:.2f} | {above} |")
    for held, tid, sim in flagged:
        print(f"- {held} ~ {tid}: {sim:.2f}")


if __name__ == "__main__":
    main()
