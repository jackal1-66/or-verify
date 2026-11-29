"""End to end without a GPU: a scripted backend, the process sandbox, real scoring."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from or_verify.eval.backend import Completion, SamplingConfig
from or_verify.eval.datasets import Problem
from or_verify.eval.report import correct_counts, summarize
from or_verify.eval.run import completed_problems, evaluate_problem, sample_commits
from or_verify.eval.sandbox import Limits, ProcessSandbox

WYNDOR = """```python
import pyomo.environ as pyo
m = pyo.ConcreteModel()
m.d = pyo.Var(domain=pyo.NonNegativeReals); m.w = pyo.Var(domain=pyo.NonNegativeReals)
m.c1 = pyo.Constraint(expr=m.d <= 4); m.c2 = pyo.Constraint(expr=2 * m.w <= 12)
m.c3 = pyo.Constraint(expr=3 * m.d + 2 * m.w <= 18)
m.o = pyo.Objective(expr=3 * m.d + 5 * m.w, sense=pyo.maximize)
pyo.SolverFactory("appsi_highs").solve(m)
print('RESULT {"status": "optimal", "objective": %s}' % pyo.value(m.o))
```"""
HARDCODED = '```python\nprint(\'RESULT {"status": "optimal", "objective": 36}\')\n```'
WRONG = '```python\nprint(\'RESULT {"status": "optimal", "objective": 30}\')\n```'
CRASH = "```python\nimport pyomo.environ as pyo\npyo.undefined_thing()\n```"
SYNTAX = "```python\nprint(\n```"
PROSE = "I would model this as a linear programme."


class ScriptedBackend:
    def __init__(self, texts: list[str]) -> None:
        self.texts = texts

    def complete(
        self, messages: list[dict[str, str]], config: SamplingConfig, seed: int
    ) -> list[Completion]:
        assert messages[-1]["content"].startswith("Wyndor")
        return [Completion(t, "stop") for t in self.texts]


@pytest.fixture
def records() -> list[dict[str, object]]:
    problem = Problem(id="toy/0", question="Wyndor glass ...", answer=36.0)
    backend = ScriptedBackend([WYNDOR, HARDCODED, WRONG, CRASH, SYNTAX, PROSE])
    sandbox = ProcessSandbox(Limits(wall_seconds=20))
    with ThreadPoolExecutor(4) as pool:
        return evaluate_problem(problem, backend, sandbox, SamplingConfig(n=6), pool)


def test_each_sample_gets_the_expected_outcome(records: list[dict[str, object]]) -> None:
    assert [r["outcome"] for r in records] == [
        "correct", "correct", "wrong_objective", "runtime_error", "syntax_error", "no_code",
    ]  # fmt: skip
    assert [r["sample"] for r in records] == list(range(6))


def test_summary_counts_and_hardcoded_answer_flag(records: list[dict[str, object]]) -> None:
    summary = summarize(records, n=6)
    assert summary["pass_at_k"]["pass@1"]["mean"] == pytest.approx(2 / 6)
    assert summary["pass_at_k"]["pass@6"]["mean"] == 1.0
    assert summary["correct_without_solver"] == 1  # the hard-coded print
    # 30 vs 36: |30-36|/37 = 0.16, so only a very loose tolerance accepts it.
    assert correct_counts(records, tol=0.2) == [3]


def test_resume_skips_completed_problems(tmp_path: Path, records: list[dict[str, object]]) -> None:
    path = tmp_path / "samples.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    assert completed_problems(path, n=6) == {"toy/0"}
    assert completed_problems(path, n=8) == set()  # incomplete problems are redone


def test_sample_commits_accumulate_across_resumes(tmp_path: Path) -> None:
    run_json = tmp_path / "run.json"
    assert sample_commits(run_json, "aaa", generated_now=True) == ["aaa"]
    run_json.write_text(json.dumps({"environment": {"sample_commits": ["aaa"]}}))
    assert sample_commits(run_json, "bbb", generated_now=True) == ["aaa", "bbb"]
    assert sample_commits(run_json, "bbb", generated_now=False) == ["aaa"]  # re-report only


def test_evaluate_problem_sends_the_requested_prompt() -> None:
    from or_verify.eval import prompts

    seen: list[str] = []

    class Recording:
        def complete(
            self, messages: list[dict[str, str]], config: SamplingConfig, seed: int
        ) -> list[Completion]:
            seen.append(messages[0]["content"])
            return [Completion(PROSE, "stop")]

    problem = Problem(id="t/0", question="Wyndor", answer=36.0)
    config = SamplingConfig(n=1)
    with ThreadPoolExecutor(1) as pool:
        evaluate_problem(problem, Recording(), ProcessSandbox(), config, pool, "v3")
        evaluate_problem(problem, Recording(), ProcessSandbox(), config, pool)
    assert seen == [prompts.SYSTEM_V3, prompts.SYSTEM]
