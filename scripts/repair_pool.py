"""Repair the programs of a multi-instance run and re-score them, as a new run directory.

Usage: python scripts/repair_pool.py <multi-instance run dir> <output dir>

Every program goes through ``or_verify.eval.repair.repair_program`` (loop constraints,
then solve calls). A changed program replaces the code inside the completion's fence,
everything else in the completion is kept, and it is re-scored on all instances in the
sandbox. Unchanged programs keep their record. Each record gets ``repaired`` and
``outcome_before``. ``problems.json`` and ``run.json`` are copied (the latter with a
``repaired_from`` note), so ``python -m or_verify.train.sft --multi-run <output dir>``
can select verified samples from it as from any run.

Prints outcome counts before and after, overall and per family.
"""

import json
import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from or_verify.eval.backend import Completion
from or_verify.eval.extract import extract_code
from or_verify.eval.multi_instance import MultiProblem, score_sample
from or_verify.eval.repair import repair_program
from or_verify.eval.sandbox import DockerSandbox, Limits

OUTCOMES = ("robust", "coincidental", "wrong", "crash", "timeout", "syntax_error", "no_code")


def main() -> None:
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy(source / "problems.json", out / "problems.json")
    run = json.loads((source / "run.json").read_text())
    run["repaired_from"] = {"run": str(source), "by": "scripts/repair_pool.py"}
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")

    problems = {
        p["id"]: MultiProblem(**p) for p in json.loads((source / "problems.json").read_text())
    }
    records = [json.loads(line) for line in (source / "samples.jsonl").read_text().splitlines()]
    sandbox = DockerSandbox(Limits(wall_seconds=90.0))

    def rescore(r: dict[str, Any]) -> dict[str, Any]:
        code = extract_code(r["completion"])
        fixed = repair_program(code) if code else None
        if code is None or fixed is None:
            return {**r, "repaired": False, "outcome_before": r["outcome"]}
        completion = Completion(r["completion"].replace(code, fixed, 1), r["finish_reason"])
        record = score_sample(problems[r["problem_id"]], completion, sandbox)
        return {**record, "sample": r["sample"], "repaired": True, "outcome_before": r["outcome"]}

    with ThreadPoolExecutor(24) as pool:
        repaired = list(pool.map(rescore, records))
    with (out / "samples.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in repaired)

    print(f"repaired programs: {sum(r['repaired'] for r in repaired)} of {len(repaired)}")
    print("| family | " + " | ".join(OUTCOMES) + " |\n|---" + "|---" * len(OUTCOMES) + "|")
    for family in [*sorted({r["family"] for r in repaired}), "all"]:
        group = [r for r in repaired if family in ("all", r["family"])]
        before = Counter(r["outcome_before"] for r in group)
        after = Counter(r["outcome"] for r in group)
        cells = " | ".join(f"{before[o]} → {after[o]}" for o in OUTCOMES)
        print(f"| {family} | {cells} |")


if __name__ == "__main__":
    main()
