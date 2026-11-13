"""Recompute the three failure examples examined by hand in the README.

1. IndustryOR 21: the model's answer matches one "corrected" release and not the other;
   solving the problem under both readings of the text explains why.
2. NL4OPT strict inequalities: rewrite `a > b` as `a >= b + 1` in failed programs over
   integer variables and re-verify them in the sandbox.
3. NL4OPT 195: a program scored correct whose LP optimum is integral only by luck;
   perturbing one requirement exposes the missing integrality.

Usage: python scripts/failure_examples.py <self-trained held-out run dir>
       (e.g. runs/heldout/selftrain-iter2). Needs Docker and the sandbox image.
"""

import json
import re
import sys
from pathlib import Path
from typing import Any

import pyomo.environ as pyo

from or_verify.eval.extract import extract_code, parse_result
from or_verify.eval.sandbox import DockerSandbox, Limits
from or_verify.eval.scoring import objective_matches

SANDBOX = DockerSandbox(Limits(wall_seconds=30))


def samples(run: Path, benchmark: str) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in (run / benchmark / "samples.jsonl").read_text().splitlines()
    ]


def fixed_charge_production(fixed_cost_only_if_used: bool) -> float:
    """IndustryOR 21 by hand: shirts, short-sleeve shirts, casual clothes."""
    margin = {"shirt": 120 - 60, "short": 80 - 40, "casual": 180 - 80}
    labour = {"shirt": 3, "short": 2, "casual": 6}
    material = {"shirt": 4, "short": 3, "casual": 6}
    fixed = {"shirt": 2000, "short": 1500, "casual": 1000}
    m = pyo.ConcreteModel()
    m.x = pyo.Var(list(margin), domain=pyo.NonNegativeIntegers)
    m.y = pyo.Var(list(margin), domain=pyo.Binary)  # equipment p is used this week
    m.labour = pyo.Constraint(expr=sum(labour[p] * m.x[p] for p in margin) <= 1500)
    m.material = pyo.Constraint(expr=sum(material[p] * m.x[p] for p in margin) <= 1600)
    if fixed_cost_only_if_used:
        # Big-M link with the smallest valid M: material alone caps production of p.
        m.link = pyo.Constraint(
            list(margin), rule=lambda m, p: m.x[p] <= 1600 // material[p] * m.y[p]
        )
        fixed_cost = sum(fixed[p] * m.y[p] for p in margin)
    else:
        fixed_cost = sum(fixed.values())
    m.profit = pyo.Objective(
        expr=sum(margin[p] * m.x[p] for p in margin) - fixed_cost, sense=pyo.maximize
    )
    pyo.SolverFactory("appsi_highs").solve(m)
    return float(pyo.value(m.profit))


def example_1(run: Path) -> None:
    answers = [
        r["objective"] for r in samples(run, "industryor") if r["problem_id"] == "industryor/21"
    ]
    print("1. IndustryOR 21 -- model answers:", answers)
    print("   OptiMind reference 24000, SIRL reference 21500 (identical question text)")
    print(f"   fixed cost paid only if equipment used: {fixed_charge_production(True):.0f}")
    print(f"   fixed cost always paid:                 {fixed_charge_production(False):.0f}")


_STRICT = re.compile(r"expr\s*=\s*(.+?)\s*([<>])\s*(?!=)(.+?)\)\s*$")


def rewrite_strict(code: str) -> str | None:
    """`a > b` -> `a >= b + 1` on single-line constraints, only when variables are integer."""
    if "Integers" not in code:
        return None
    out, changed = [], False
    for line in code.splitlines():
        m = _STRICT.search(line) if "Constraint(" in line else None
        if m:
            lhs, op, rhs = m.groups()
            fixed = f"{lhs} >= {rhs} + 1" if op == ">" else f"{lhs} + 1 <= {rhs}"
            line, changed = line[: m.start(1)] + fixed + ")", True
        out.append(line)
    return "\n".join(out) if changed else None


def example_2(run: Path) -> None:
    failed = [r for r in samples(run, "nl4opt") if "strict inequality" in r["stderr_tail"]]
    fixable = correct = 0
    for r in failed:
        code = extract_code(r["completion"])
        rewritten = rewrite_strict(code) if code else None
        if rewritten is None:
            continue
        fixable += 1
        result = parse_result(SANDBOX.run(rewritten).stdout)
        if (
            result
            and result.objective is not None
            and objective_matches(result.objective, r["reference"])
        ):
            correct += 1
    print(
        f"2. NL4OPT strict inequalities: {len(failed)} failed samples, {fixable} rewritable,"
        f" {correct} correct after the one-line rewrite"
    )


def example_3(run: Path) -> None:
    sample = next(
        r for r in samples(run, "nl4opt")
        if r["problem_id"] == "nl4opt/195"
        and r["outcome"] == "correct"
        and "Integers" not in r["completion"]
    )  # fmt: skip
    code = extract_code(sample["completion"])
    assert code is not None and ">= 40" in code
    print("3. NL4OPT 195 (supplement pills, reference 16):")
    for label, variant in [
        ("model's program, iron >= 40", code),
        ("model's program, iron >= 42", code.replace(">= 40", ">= 42")),
        ("integer variables, iron >= 42",
         code.replace(">= 40", ">= 42").replace("NonNegativeReals", "NonNegativeIntegers")),
    ]:  # fmt: skip
        print(f"   {label:32s} -> {parse_result(SANDBOX.run(variant).stdout)}")


def main() -> None:
    run = Path(sys.argv[1])
    example_1(run)
    example_2(run)
    example_3(run)


if __name__ == "__main__":
    main()
