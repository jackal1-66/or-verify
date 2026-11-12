"""How much do the two "corrected" releases of IndustryOR and OptMATH disagree?

Each OptiMind problem is matched to the most similar SIRL problem by text. Pairs are
"identical" (same text), "revised" (similarity >= 0.6, so the same problem with an edited
statement) or unmatched. For matched pairs the reference answers are compared with the
scoring formula at the primary tolerance.

With ``--runs DIR``, the samples of ``DIR/<benchmark>/samples.jsonl`` (generated on the
OptiMind release) are also re-scored against the SIRL answers on the identical-text
problems only: same model outputs, same questions, different references.

Usage: python scripts/reference_disagreement.py [--runs runs/baseline/<model>]
"""

import argparse
import difflib
import json
from pathlib import Path

from or_verify.eval.datasets import Problem, load
from or_verify.eval.extract import Result
from or_verify.eval.scoring import PRIMARY_TOLERANCE, Outcome, objective_matches, result_outcome

PAIRS = [("industryor", "industryor_sirl"), ("optmath", "optmath_sirl")]
REVISED_THRESHOLD = 0.6


def match(problem: Problem, candidates: list[Problem]) -> tuple[Problem, float]:
    # quick_ratio on a prefix is a cheap upper bound to pick the candidate, then the
    # exact ratio on the full text decides how similar it really is.
    best = max(
        candidates,
        key=lambda c: difflib.SequenceMatcher(
            None, problem.question[:400], c.question[:400]
        ).quick_ratio(),
    )
    return best, difflib.SequenceMatcher(None, problem.question, best.question).ratio()


def answers_agree(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is b
    return objective_matches(a, b)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, help="baseline directory with samples.jsonl files")
    args = parser.parse_args()

    print(
        "| benchmark | OptiMind | SIRL | identical text | revised | unmatched"
        " | answers disagree (identical) | answers disagree (revised) |"
    )
    print("|---|---|---|---|---|---|---|---|")
    disagreements = []
    sirl_reference: dict[str, dict[str, float | None]] = {}
    for optimind_name, sirl_name in PAIRS:
        optimind, sirl = load(optimind_name), load(sirl_name)
        counts = {"identical": 0, "revised": 0, "unmatched": 0}
        disagree = {"identical": 0, "revised": 0}
        sirl_reference[optimind_name] = {}
        for p in optimind:
            other, similarity = match(p, sirl)
            if similarity > 0.999:
                kind = "identical"
                sirl_reference[optimind_name][p.id] = other.answer
            elif similarity >= REVISED_THRESHOLD:
                kind = "revised"
            else:
                counts["unmatched"] += 1
                continue
            counts[kind] += 1
            if not answers_agree(p.answer, other.answer):
                disagree[kind] += 1
                disagreements.append((p.id, other.id, kind, p.answer, other.answer))
        print(
            f"| {optimind_name} | {len(optimind)} | {len(sirl)} | {counts['identical']}"
            f" | {counts['revised']} | {counts['unmatched']} | {disagree['identical']}"
            f" | {disagree['revised']} |"
        )

    print("\nDisagreements on identical text (OptiMind id, SIRL id, OptiMind, SIRL):")
    for pid, oid, kind, a, b in disagreements:
        if kind == "identical":
            print(f"- {pid} / {oid}: {a} vs {b}")

    if args.runs:
        print(
            "\n| benchmark | identical-text problems | pass@1 vs OptiMind refs"
            " | pass@1 vs SIRL refs |"
        )
        print("|---|---|---|---|")
        for name, refs in sirl_reference.items():
            records = [
                json.loads(line)
                for line in (args.runs / name / "samples.jsonl").read_text().splitlines()
            ]
            records = [r for r in records if r["problem_id"] in refs]
            rate_own = sum(r["outcome"] == Outcome.CORRECT for r in records) / len(records)
            rate_sirl = sum(_correct_against(r, refs[r["problem_id"]]) for r in records) / len(
                records
            )
            print(f"| {name} | {len(refs)} | {rate_own:.3f} | {rate_sirl:.3f} |")


def _correct_against(record: dict[str, object], reference: float | None) -> bool:
    if not record["clean_exit"] or record["status"] is None:
        return False
    result = Result(str(record["status"]), record["objective"])  # type: ignore[arg-type]
    return result_outcome(result, reference, PRIMARY_TOLERANCE) == Outcome.CORRECT


if __name__ == "__main__":
    main()
