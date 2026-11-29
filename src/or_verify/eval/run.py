"""Evaluate one model on one benchmark.

    python -m or_verify.eval.run --benchmark industryor \\
        --model Qwen/Qwen3-4B-Instruct-2507 --model-revision <sha> \\
        --base-url http://localhost:8000/v1 --out runs/qwen3-4b/industryor

Writes ``<out>/samples.jsonl`` (one record per sample, appended problem by problem, so
an interrupted run resumes where it stopped) and ``<out>/run.json`` (configuration,
environment and metrics). Every number reported in this project comes from a run.json.
"""

import argparse
import dataclasses
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from or_verify.eval import prompts
from or_verify.eval.backend import Backend, Completion, OpenAICompatible, SamplingConfig
from or_verify.eval.datasets import BENCHMARKS, Problem, load, split
from or_verify.eval.extract import extract_code, parse_result
from or_verify.eval.report import summarize
from or_verify.eval.sandbox import DEFAULT_IMAGE, DockerSandbox, Limits, ProcessSandbox, Sandbox
from or_verify.eval.scoring import execution_outcome, pre_execution_outcome

TAIL_CHARS = 2000  # how much program output to keep per sample, for later inspection


def evaluate_problem(
    problem: Problem,
    backend: Backend,
    sandbox: Sandbox,
    config: SamplingConfig,
    exec_pool: ThreadPoolExecutor,
    prompt: str = prompts.VERSION,
) -> list[dict[str, Any]]:
    # Per-problem seed: reproducible, and independent of the order problems are run in.
    seed = config.seed + int(problem.id.rsplit("/", 1)[1])
    completions = backend.complete(prompts.messages(problem, prompt), config, seed)
    futures = [exec_pool.submit(score_sample, problem, c, sandbox) for c in completions]
    records = []
    for i, future in enumerate(futures):
        record = future.result()
        record["sample"] = i
        records.append(record)
    return records


def score_sample(problem: Problem, completion: Completion, sandbox: Sandbox) -> dict[str, Any]:
    """Classify one completion; only runs the sandbox if the code parses."""
    record: dict[str, Any] = {
        "problem_id": problem.id,
        "reference": problem.answer,
        "completion": completion.text,
        "finish_reason": completion.finish_reason,
        "status": None,
        "objective": None,
        "clean_exit": False,
        "solver_modules": [],
        "seconds": 0.0,
        "stdout_tail": "",
        "stderr_tail": "",
    }
    outcome = pre_execution_outcome(completion.text, completion.finish_reason)
    if outcome is None:
        code = extract_code(completion.text)
        assert code is not None  # pre_execution_outcome checked it
        execution = sandbox.run(code)
        outcome = execution_outcome(execution, problem.answer)
        result = parse_result(execution.stdout)
        record.update(
            status=result.status if result else None,
            objective=result.objective if result else None,
            clean_exit=execution.runner_status == "ok" and execution.exit_code == 0,
            solver_modules=list(execution.solver_modules),
            seconds=round(execution.seconds, 3),
            stdout_tail=execution.stdout[-TAIL_CHARS:],
            stderr_tail=execution.stderr[-TAIL_CHARS:],
        )
    record["outcome"] = outcome.value
    return record


def completed_problems(samples_path: Path, n: int) -> set[str]:
    if not samples_path.exists():
        return set()
    counts: dict[str, int] = {}
    for line in samples_path.read_text().splitlines():
        pid = json.loads(line)["problem_id"]
        counts[pid] = counts.get(pid, 0) + 1
    return {pid for pid, c in counts.items() if c == n}


def environment(sandbox_kind: str) -> dict[str, Any]:
    def git(*args: str) -> str:
        # Ask the repository this code lives in, not whatever directory we were started from.
        repo = Path(__file__).resolve().parents[3]
        result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
        return result.stdout.strip()

    packages = ["or-verify", "openai", "numpy", "scipy", "ortools", "pyomo", "highspy",
                "gurobipy", "PuLP"]  # fmt: skip
    versions: dict[str, str | None] = {}
    for p in packages:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = None
    env: dict[str, Any] = {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "python": platform.python_version(),
        "packages": versions,
        "sandbox": sandbox_kind,
    }
    if sandbox_kind == "docker":
        env["sandbox_image_id"] = subprocess.run(
            ["docker", "image", "inspect", DEFAULT_IMAGE, "--format", "{{.Id}}"],
            capture_output=True, text=True,
        ).stdout.strip()  # fmt: skip
    return env


def sample_commits(previous_run: Path, current: str, generated_now: bool) -> list[str]:
    """Commits whose code produced the samples. A resumed run may span several."""
    commits: list[str] = []
    if previous_run.exists():
        commits = json.loads(previous_run.read_text())["environment"].get("sample_commits", [])
    if (generated_now or not commits) and current not in commits:
        commits.append(current)
    return commits


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--benchmark", required=True, choices=sorted(BENCHMARKS))
    p.add_argument("--model", required=True)
    p.add_argument("--model-revision", required=True, help="exact revision the server loaded")
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--n", type=int, default=8, help="samples per problem")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--split",
        choices=["all", "train", "dev"],
        default="all",
        help="train/dev part of a training pool (never used on held-out sets)",
    )
    p.add_argument("--limit", type=int, help="only the first N problems (smoke tests)")
    p.add_argument("--prompt", choices=sorted(prompts.SYSTEMS), default=prompts.VERSION)
    p.add_argument("--sandbox", choices=["docker", "process"], default="docker")
    p.add_argument("--wall-seconds", type=float, default=60.0)
    # Concurrency must match what the server can hold in its KV cache. With more
    # requests in flight than that, requests queue in the server; if a queue wait
    # exceeds the client timeout, the server aborts the request (discarding the work)
    # and the client retries at the back of the queue: a livelock seen in practice with
    # 32 x 8 long OptMATH samples on one V100.
    p.add_argument("--gen-workers", type=int, default=8, help="concurrent problems")
    p.add_argument("--request-timeout", type=float, default=3600.0, help="seconds")
    p.add_argument("--exec-workers", type=int, default=24, help="concurrent sandboxes")
    return p.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    if args.sandbox == "process":
        print("WARNING: process sandbox has no network/filesystem isolation", file=sys.stderr)
    limits = Limits(wall_seconds=args.wall_seconds)
    sandbox: Sandbox = DockerSandbox(limits) if args.sandbox == "docker" else ProcessSandbox(limits)
    config = SamplingConfig(args.n, args.temperature, args.top_p, args.max_tokens, args.seed)
    backend = OpenAICompatible(args.base_url, args.model, args.api_key_env, args.request_timeout)

    if args.split != "all" and BENCHMARKS[args.benchmark].split != "train":
        raise SystemExit(f"{args.benchmark} is a held-out benchmark; it has no train/dev split")
    problems = split(load(args.benchmark), args.split)[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    samples_path = args.out / "samples.jsonl"
    prompt_sha = hashlib.sha256(prompts.SYSTEMS[args.prompt].encode()).hexdigest()
    previous = args.out / "run.json"
    if previous.exists() and json.loads(previous.read_text())["prompt"]["sha256"] != prompt_sha:
        raise SystemExit(f"{args.out} was sampled with another prompt; refusing to mix them")
    done = completed_problems(samples_path, config.n)
    todo = [p for p in problems if p.id not in done]
    print(f"{args.benchmark}: {len(problems)} problems, {len(done)} already done", file=sys.stderr)

    # Records are written only here, on the main thread, one problem at a time.
    with (
        ThreadPoolExecutor(args.exec_workers) as exec_pool,
        ThreadPoolExecutor(args.gen_workers) as gen_pool,
    ):
        futures: list[Future[list[dict[str, Any]]]] = [
            gen_pool.submit(evaluate_problem, p, backend, sandbox, config, exec_pool, args.prompt)
            for p in todo
        ]
        for i, future in enumerate(futures, 1):
            records = future.result()
            with samples_path.open("a") as f:
                f.writelines(json.dumps(r) + "\n" for r in records)
            if i % 10 == 0 or i == len(futures):
                print(f"  {i}/{len(futures)} problems", file=sys.stderr, flush=True)

    benchmark = BENCHMARKS[args.benchmark]
    records = [json.loads(line) for line in samples_path.read_text().splitlines()]
    env = environment(args.sandbox)
    env["sample_commits"] = sample_commits(args.out / "run.json", env["git_commit"], bool(todo))
    run = {
        "benchmark": {"name": benchmark.name, "url": benchmark.url, "sha256": benchmark.sha256,
                      "licence": benchmark.licence, "n_problems": len(problems),
                      "limit": args.limit, "split": args.split},
        "model": {"id": args.model, "revision": args.model_revision, "base_url": args.base_url},
        "prompt": {"version": args.prompt, "sha256": prompt_sha},
        "sampling": dataclasses.asdict(config),
        "limits": dataclasses.asdict(limits),
        "environment": env,
        "metrics": summarize(records, n=config.n),
    }  # fmt: skip
    (args.out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(run["metrics"]["pass_at_k"], indent=2))


if __name__ == "__main__":
    main()
