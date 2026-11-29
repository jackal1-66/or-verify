"""Turn solver-verified samples into supervised fine-tuning examples.

Solver-filtered self-training (also called rejection-sampling fine-tuning, or expert
iteration): sample several programs per training problem from the current model, keep
the ones the verifier accepts, fine-tune on them, repeat. The verifier here is the
stage-1 harness: the program must run cleanly in the sandbox and its optimum must match
the reference.

Selection rules, applied to every ``samples.jsonl`` record:

1. ``outcome == "correct"``, which already implies a clean exit and a matching optimum.
   For multi-instance samples the accepted outcomes are a choice (``accept``): what a
   single-instance verifier would accept (``robust`` or ``coincidental``: the base
   instance is right), or only ``robust`` (right on every instance).
2. The program imported a solver library (``solver_modules`` non-empty). A program that
   prints the right number without solving anything is the simplest form of reward
   hacking; it must never become training data, even though the scorer accepts it.
3. Identical programs (after normalising whitespace) for the same problem are kept once.
4. At most ``max_per_problem`` programs per problem. Easy problems produce 8 correct
   samples out of 8, hard ones 1; without a cap the easy ones would dominate the loss.

Each example is the chat prompt the model saw (system + problem) followed by the
completion it produced. Only the completion's tokens carry loss.

``subsample`` draws a seeded uniform subset of the selected samples, so that two
selections can be compared at equal size.
"""

import json
import random
from collections import defaultdict
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from or_verify.eval import multi_instance, prompts
from or_verify.eval.datasets import Problem
from or_verify.eval.multi_instance import MultiProblem


@dataclass(frozen=True)
class Example:
    problem_id: str
    messages: list[dict[str, str]]  # system, user, assistant


def _normalise(code: str) -> str:
    return "\n".join(line.rstrip() for line in code.strip().splitlines())


def select(
    records: Iterable[dict[str, Any]],
    max_per_problem: int = 4,
    seed: int = 0,
    accept: Collection[str] = ("correct",),
) -> list[dict[str, Any]]:
    """Apply selection rules 1-4; which duplicates/extras are dropped is seeded."""
    by_problem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for r in records:
        if r["outcome"] not in accept or not r["solver_modules"]:
            continue
        key = (r["problem_id"], _normalise(r["completion"]))
        if key in seen:
            continue
        seen.add(key)
        by_problem[r["problem_id"]].append(r)
    rng = random.Random(seed)
    selected = []
    for pid in sorted(by_problem):
        group = by_problem[pid]
        rng.shuffle(group)
        selected.extend(group[:max_per_problem])
    return selected


def build_examples(records: Sequence[dict[str, Any]], problems: Sequence[Problem]) -> list[Example]:
    by_id = {p.id: p for p in problems}
    return [
        Example(
            problem_id=r["problem_id"],
            messages=[
                *prompts.messages(by_id[r["problem_id"]]),
                {"role": "assistant", "content": r["completion"]},
            ],
        )
        for r in records
    ]


def build_multi_examples(
    records: Sequence[dict[str, Any]],
    problems: Sequence[MultiProblem],
    version: str = multi_instance.PROMPT_VERSION,
) -> list[Example]:
    """Examples for samples of a multi-instance run, with the prompt they were sampled with."""
    by_id = {p.id: p for p in problems}
    return [
        Example(
            problem_id=r["problem_id"],
            messages=[
                *multi_instance.messages(by_id[r["problem_id"]], version),
                {"role": "assistant", "content": r["completion"]},
            ],
        )
        for r in records
    ]


def subsample(records: Sequence[dict[str, Any]], size: int, seed: int = 0) -> list[dict[str, Any]]:
    """``size`` of the records (all if fewer), chosen with a fixed seed, in input order."""
    if size >= len(records):
        return list(records)
    keep = set(random.Random(seed).sample(range(len(records)), size))
    return [r for i, r in enumerate(records) if i in keep]


def read_samples(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_examples(examples: Sequence[Example], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for e in examples:
            f.write(json.dumps({"problem_id": e.problem_id, "messages": e.messages}) + "\n")
