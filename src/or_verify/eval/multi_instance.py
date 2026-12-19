"""Check one formulation on several data instances, so it cannot pass by coincidence.

    python -m or_verify.eval.multi_instance --model <id> --model-revision <rev> \\
        --out runs/multi/<name> [--per-family 20 --perturbations 4 --n 4]

The model sees a word problem from a family in ``or_verify.families``, its data layout
and its data as JSON, and must write ``solve(data)``. A driver appended to the program
calls ``solve`` on the base instance and on K perturbed instances inside the same
sandbox run; every instance's answer is compared with its trusted optimum.

Per sample:

* ``robust``        every instance correct;
* ``coincidental``  the base instance correct but at least one perturbed instance wrong:
                    exactly what a single-instance benchmark would have counted as a pass;
* ``wrong``         the base instance wrong (whatever happens on the others);
* ``no_code`` / ``syntax_error`` / ``timeout``, or ``crash`` (the program died, or solve
  raised on the base instance): the formulation could not be judged.

The headline numbers are base pass@1 (what a benchmark reports), robust pass@1, and the
coincidence rate: the share of base-correct samples that are not robust.
"""

import argparse
import ast
import dataclasses
import hashlib
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from or_verify.eval.backend import Backend, Completion, OpenAICompatible, SamplingConfig
from or_verify.eval.extract import extract_code
from or_verify.eval.prompts import INFEASIBILITY
from or_verify.eval.run import TAIL_CHARS, environment
from or_verify.eval.sandbox import DockerSandbox, Limits, ProcessSandbox, Sandbox
from or_verify.eval.scoring import PRIMARY_TOLERANCE, objective_matches
from or_verify.eval.stats import bootstrap_mean
from or_verify.families import FAMILIES, Data, perturbed_instances

INSTANCE_PREFIX = "ORV_INSTANCE "

SYSTEM_V1 = """\
You are an expert in operations research and mathematical optimisation.
Given an optimisation problem described in natural language, write a self-contained \
Python program that defines a function solve(data). It must build the mathematical model \
from `data` (a dict with the structure described in the problem), solve it with a solver, \
and return {"status": status, "objective": objective}, where status is "optimal", \
"infeasible" or "unbounded" and objective is the optimal objective value as a float \
(None if there is no optimum).

Do not hard-code the numbers: solve will also be called with other data of the same \
structure. The program must not read input or print the result; it only defines solve \
and any helpers.

Available libraries: pyomo (solve with SolverFactory("appsi_highs")), highspy, ortools, \
pulp (CBC), gurobipy (size-limited licence: at most 2000 variables and 2000 constraints), \
scipy, numpy. No network and no file access.

Respond with a single ```python code block and nothing else."""


_RESPOND = "\n\nRespond with a single ```python code block and nothing else."
assert SYSTEM_V1.endswith(_RESPOND)
# v2 adds the benchmark prompt v3's sentence on checking the termination status.
SYSTEMS = {
    "v1": SYSTEM_V1,
    "v2": SYSTEM_V1.removesuffix(_RESPOND) + "\n\n" + INFEASIBILITY + _RESPOND,
}
PROMPT_VERSION = "v1"  # the default; every run before the infeasible family used it


@dataclass(frozen=True)
class MultiProblem:
    id: str
    family: str
    text: str
    instances: list[Data]  # instances[0] is the base instance shown to the model
    optima: list[float | None]  # None: the instance is infeasible (never the base one)


def build_problems(families: list[str], per_family: int, k: int, seed: int) -> list[MultiProblem]:
    problems = []
    for name in families:
        family = FAMILIES[name]
        for i in range(per_family):
            # Independent stream per problem, keyed so that the family set and its order
            # do not change any family's instances, and wordings sharing a key share them.
            rng = random.Random(f"{seed}/{family.key}/{i}")
            base = family.generate(rng)
            instances = [base, *perturbed_instances(family, base, k, rng)]
            optima = [family.optimum(d) for d in instances]
            assert optima[0] is not None  # every family draws a feasible base instance
            text = family.describe(base)
            problems.append(MultiProblem(f"{name}/{i}", name, text, instances, optima))
    return problems


def messages(problem: MultiProblem, version: str = PROMPT_VERSION) -> list[dict[str, str]]:
    family = FAMILIES[problem.family]
    user = (
        f"{problem.text}\n\nData structure: {family.schema}\n\n"
        f"Data for this problem:\n```json\n{json.dumps(problem.instances[0], indent=1)}\n```"
    )
    return [{"role": "system", "content": SYSTEMS[version]}, {"role": "user", "content": user}]


def driver(instances: list[Data]) -> str:
    """Code appended to the model's program: call solve on every instance, report each.

    Names are prefixed to avoid clashing with the model's own. One instance failing does
    not stop the others. Like the runner's marker this is a measurement, not a security
    boundary: a program could print fake lines earlier, which is why the last line per
    instance index wins (the driver runs after the program's own code).
    """
    payload = json.dumps(instances)
    return f"""

import json as _orv_json
for _orv_i, _orv_data in enumerate(_orv_json.loads({payload!r})):
    try:
        _orv_r = solve(_orv_data)
        _orv_obj = _orv_r.get("objective")
        _orv_out = {{"i": _orv_i, "status": str(_orv_r.get("status")),
                    "objective": None if _orv_obj is None else float(_orv_obj)}}
    except Exception as _orv_e:
        _orv_out = {{"i": _orv_i, "error": (type(_orv_e).__name__ + ": " + str(_orv_e))[:300]}}
    print({INSTANCE_PREFIX!r} + _orv_json.dumps(_orv_out), flush=True)
"""


def program_output(stdout: str) -> str:
    """The program's own stdout, without the driver's result lines.

    Kept per sample because some mistakes show only there, e.g. Pyomo's warning that a
    component was replaced (``eval/lint.py``).
    """
    return "".join(
        line for line in stdout.splitlines(keepends=True) if not line.startswith(INSTANCE_PREFIX)
    )


def parse_instances(stdout: str, n: int) -> list[dict[str, Any] | None]:
    results: list[dict[str, Any] | None] = [None] * n
    for line in stdout.splitlines():
        if not line.startswith(INSTANCE_PREFIX):
            continue
        try:
            item = json.loads(line[len(INSTANCE_PREFIX) :])
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and isinstance(item.get("i"), int) and 0 <= item["i"] < n:
            results[item["i"]] = item
    return results


def instance_correct(result: dict[str, Any] | None, optimum: float | None, tol: float) -> bool:
    if result is None:
        return False
    if optimum is None:
        # Known infeasible (not merely "no reference"), so "unbounded" is wrong too.
        return result.get("status") == "infeasible"
    if result.get("status") != "optimal":
        return False
    objective = result.get("objective")
    return isinstance(objective, float) and objective_matches(objective, optimum, tol)


def score_sample(
    problem: MultiProblem, completion: Completion, sandbox: Sandbox, tol: float = PRIMARY_TOLERANCE
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "problem_id": problem.id,
        "family": problem.family,
        "completion": completion.text,
        "finish_reason": completion.finish_reason,
        "instance_results": [],
        "instance_correct": [],
        "solver_modules": [],
        "stdout_tail": "",
        "stderr_tail": "",
    }
    code = extract_code(completion.text)
    if code is None:
        record["outcome"] = "no_code"
        return record
    try:
        ast.parse(code)
    except (SyntaxError, ValueError):
        record["outcome"] = "syntax_error"
        return record
    execution = sandbox.run(code + driver(problem.instances))
    results = parse_instances(execution.stdout, len(problem.instances))
    correct = [instance_correct(r, o, tol) for r, o in zip(results, problem.optima, strict=True)]
    record.update(
        instance_results=results,
        instance_correct=correct,
        solver_modules=list(execution.solver_modules),
        stdout_tail=program_output(execution.stdout)[-TAIL_CHARS:],
        stderr_tail=execution.stderr[-TAIL_CHARS:],
    )
    if execution.timed_out:
        record["outcome"] = "timeout"
    elif results[0] is None or "error" in results[0]:
        # The program died before the driver ran, or solve raised on the base instance
        # (including "solve is not defined"): the formulation could not be judged.
        record["outcome"] = "crash"
    elif all(correct):
        record["outcome"] = "robust"
    elif correct[0]:
        record["outcome"] = "coincidental"
    else:
        record["outcome"] = "wrong"
    return record


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Per family and overall: base pass@1, robust pass@1, coincidence rate (with CIs)."""
    out: dict[str, Any] = {}
    groups: dict[str, list[dict[str, Any]]] = {"all": records}
    for r in records:
        groups.setdefault(r["family"], []).append(r)
    for name, group in groups.items():
        by_problem: dict[str, list[dict[str, Any]]] = {}
        for r in group:
            by_problem.setdefault(r["problem_id"], []).append(r)
        base = [
            sum(r["outcome"] in ("robust", "coincidental") for r in rs) / len(rs)
            for rs in by_problem.values()
        ]
        robust = [sum(r["outcome"] == "robust" for r in rs) / len(rs) for rs in by_problem.values()]
        base_correct = sum(r["outcome"] in ("robust", "coincidental") for r in group)
        coincidental = sum(r["outcome"] == "coincidental" for r in group)
        outcomes: dict[str, int] = {}
        for r in group:
            outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
        out[name] = {
            "problems": len(by_problem),
            "samples": len(group),
            "base_pass@1": vars(bootstrap_mean(base)),
            "robust_pass@1": vars(bootstrap_mean(robust)),
            "coincidence_rate": coincidental / base_correct if base_correct else None,
            "base_correct_samples": base_correct,
            "outcomes": outcomes,
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--model-revision", required=True)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--families", nargs="+", default=sorted(FAMILIES), choices=sorted(FAMILIES))
    p.add_argument("--per-family", type=int, default=20)
    p.add_argument("--perturbations", type=int, default=4)
    p.add_argument("--n", type=int, default=4, help="samples per problem")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prompt", choices=sorted(SYSTEMS), default=PROMPT_VERSION)
    p.add_argument("--sandbox", choices=["docker", "process"], default="docker")
    p.add_argument("--gen-workers", type=int, default=16)
    p.add_argument("--exec-workers", type=int, default=24)
    args = p.parse_args()

    limits = Limits(wall_seconds=90.0)
    sandbox: Sandbox = DockerSandbox(limits) if args.sandbox == "docker" else ProcessSandbox(limits)
    backend: Backend = OpenAICompatible(args.base_url, args.model)
    config = SamplingConfig(n=args.n, seed=args.seed)
    problems = build_problems(args.families, args.per_family, args.perturbations, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "problems.json").write_text(json.dumps([dataclasses.asdict(q) for q in problems]))
    print(f"{len(problems)} problems x {args.n} samples", file=sys.stderr)

    def evaluate(index_problem: tuple[int, MultiProblem]) -> list[dict[str, Any]]:
        index, problem = index_problem
        completions = backend.complete(
            messages(problem, args.prompt), config, seed=args.seed + index
        )
        futures = [exec_pool.submit(score_sample, problem, c, sandbox) for c in completions]
        return [f.result() | {"sample": i} for i, f in enumerate(futures)]

    records: list[dict[str, Any]] = []
    with (
        ThreadPoolExecutor(args.exec_workers) as exec_pool,
        ThreadPoolExecutor(args.gen_workers) as gen_pool,
    ):
        for i, group in enumerate(gen_pool.map(evaluate, enumerate(problems)), 1):
            records.extend(group)
            if i % 10 == 0:
                print(f"  {i}/{len(problems)} problems", file=sys.stderr, flush=True)
    with (args.out / "samples.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    run = {
        "model": {"id": args.model, "revision": args.model_revision, "base_url": args.base_url},
        "families": args.families, "per_family": args.per_family,
        "perturbations": args.perturbations, "sampling": dataclasses.asdict(config),
        "limits": dataclasses.asdict(limits), "tolerance": PRIMARY_TOLERANCE,
        "prompt": {"version": args.prompt,
                   "sha256": hashlib.sha256(SYSTEMS[args.prompt].encode()).hexdigest()},
        "environment": environment(args.sandbox),
        "metrics": summarize(records),
    }  # fmt: skip
    (args.out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    headline = {
        name: (m["base_pass@1"]["mean"], m["robust_pass@1"]["mean"], m["coincidence_rate"])
        for name, m in run["metrics"].items()
    }
    print(json.dumps(headline, indent=1))


if __name__ == "__main__":
    main()
