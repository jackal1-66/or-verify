# or-verify

A small language model learns to write optimisation models, with a solver as the judge.

Status: stages 0 (classic OR models), 1 (evaluator) and 2 (solver-filtered self-training)
done. Stage 3 (write-up) follows.

## Stage 0: classic optimisation models

Each module in `src/or_verify/problems/` builds and solves one model. Its docstring gives
the full formulation, and a `check()` function verifies feasibility and the objective
without using the solver. The tests compare against optima computed by hand, a second solver or
an exact algorithm, and published benchmark optima. Everything measured (the `scripts/`
output) is in [`docs/notes.md`](docs/notes.md), together with the command that produced it.

| Module | Problem | Class | Solvers | What it shows |
|---|---|---|---|---|
| `product_mix` | Product mix | LP | Pyomo + HiGHS | Duals as shadow prices, verified as an optimality certificate |
| `transportation` | Transportation | LP | raw `highspy`, OR-Tools min-cost flow | Total unimodularity: integral without integer variables |
| `knapsack` | 0/1 knapsack | MILP | MathOpt + HiGHS, Gurobi, DP | LP bound, branch-and-bound, gap tolerance |
| `assignment` | Assignment | LP | MathOpt + GLOP, OR-Tools assignment | Birkhoff polytope; vertices vs interior solutions |
| `facility_location` | Capacitated facility location | MILP | Pyomo + HiGHS, Gurobi | Weak vs strong formulation, measured |
| `bin_packing` | Bin packing | MILP / CP | HiGHS, CP-SAT | Symmetry breaking, MILP vs CP-SAT, measured |
| `job_shop` | Job-shop scheduling | CP / MILP | CP-SAT, HiGHS | Interval variables vs big-M disjunctions, measured |
| `shift_rostering` | Shift rostering | CP | CP-SAT | Hard vs soft constraints, elastic coverage |
| `vehicle_routing` | Capacitated vehicle routing | Routing / MILP | OR-Tools routing, HiGHS (MTZ) | Heuristic gap to proven optimum, measured |
| `energy_dispatch` | Economic dispatch and unit commitment | LP / MILP | Pyomo + HiGHS | Market prices as duals; prices after fixing a commitment |
| `oncall_rostering` | On-call rostering for a physics experiment | CP | CP-SAT | Rest time, qualifications, fairness objectives compared |

## Stage 1: the evaluator

`src/or_verify/eval/` asks a model for a Python program per problem, runs every program
in an isolated container, and scores it against the reference optimum.

```
benchmark (pinned, sha256) -> prompt -> model (OpenAI-compatible API: local vLLM or hosted)
  -> extract code -> ast.parse -> Docker sandbox (no network, rlimits) -> RESULT line
  -> outcome (one of 11 classes) -> pass@k with bootstrap CIs -> run.json
```

```bash
docker build --network host -f sandbox/Dockerfile -t or-verify-sandbox:1 .
VLLM_VENV=... scripts/serve_vllm.sh Qwen/Qwen3-4B-Instruct-2507 cdbee75f17c01a7cc42f958dc650907174af0554
scripts/baseline.sh Qwen/Qwen3-4B-Instruct-2507 cdbee75f17c01a7cc42f958dc650907174af0554 runs/baseline/qwen3-4b
```

Outcome classes, checked in this order: `truncated`, `no_code`, `syntax_error`, `timeout`,
`killed`, `runtime_error`, `no_result`, `infeasible`, `unbounded`, `wrong_objective`,
`correct` (see `eval/scoring.py`).

### Baseline (measured)

Qwen3-4B-Instruct-2507, 8 samples per problem, temperature 0.7, tolerance 1e-4
(`|pred − ref| / (|ref| + 1)`). Details, outcome shares and caveats in
[`docs/notes.md`](docs/notes.md#stage-1-baseline--measured).

| benchmark | problems | pass@1 [95% CI] | pass@8 [95% CI] |
|---|---|---|---|
| NL4OPT | 245 | 0.312 [0.274, 0.349] | 0.665 [0.604, 0.722] |
| IndustryOR | 99 | 0.155 [0.107, 0.207] | 0.374 [0.273, 0.475] |
| MAMO-Complex | 210 | 0.129 [0.094, 0.165] | 0.271 [0.210, 0.333] |
| OptMATH | 128 | 0.045 [0.017, 0.080] | 0.086 [0.039, 0.141] |

Runtime errors are the largest outcome class on every benchmark (47–73% of samples).

### Datasets and licences

Downloaded at run time from pinned revisions, never redistributed here.

| Name | Source file | Problems | Licence |
|---|---|---|---|
| `nl4opt` | SIRL corrected NL4OPT (HF `chenyitian-shanshu/ORLMBenchmark`) | 245 | Apache-2.0 mirror; NL4Opt MIT |
| `industryor` | OptiMind cleaned IndustryOR (`microsoft/OptiGuide`) | 99 | MIT; IndustryOR Apache-2.0 |
| `optmath` | OptiMind cleaned OptMATH | 128 | MIT; OptMATH Apache-2.0 |
| `mamo_complex` | OptiMind cleaned MAMO-ComplexLP | 210 | MIT; MAMO CC-BY-SA-4.0 |
| `industryor_sirl` | SIRL corrected IndustryOR | 100 | Apache-2.0 |
| `optmath_sirl` | SIRL OptMATH-Bench | 166 | Apache-2.0 |
| `mamo_easy` | SIRL corrected MAMO-EasyLP (training pool, not evaluated) | 642 | Apache-2.0 mirror; MAMO CC-BY-SA-4.0 |

## Stage 2: solver-filtered self-training

Sample 8 programs per training problem, keep those the sandboxed solver verifies (and
that actually import a solver), LoRA-fine-tune the base model on them, repeat. Two
iterations on MAMO-EasyLP (542 training problems), selected on a 100-problem dev split,
then evaluated once on the held-out benchmarks. Qwen3-4B-Instruct-2507, LoRA r = 16, fp16
on one V100. Details in [`docs/notes.md`](docs/notes.md).

| held-out benchmark | base pass@1 | self-trained pass@1 | paired Δ [95% CI] |
|---|---|---|---|
| NL4OPT | 0.312 | 0.631 | +0.319 [0.281, 0.357] |
| IndustryOR | 0.155 | 0.240 | +0.085 [0.044, 0.130] |
| MAMO-Complex | 0.129 | 0.160 | +0.032 [0.010, 0.054] |
| OptMATH | 0.045 | 0.036 | −0.009 [−0.020, 0.001] |

pass@8 is essentially unchanged except on NL4OPT: the model became more reliable at what
it could already do, not more capable.

## Layout

| Path | Content |
|---|---|
| `src/or_verify/problems/` | Stage 0 models |
| `src/or_verify/eval/` | Stage 1 evaluator |
| `src/or_verify/train/` | Stage 2 data selection and LoRA fine-tuning |
| `sandbox/` | Image in which model-written programs run |
| `scripts/` | Measurement scripts; each prints the Markdown table quoted in `docs/notes.md` |
| `tests/` | `pytest` suite; tests marked `gurobi` need `gurobipy`, tests marked `gpu` need CUDA |

## Development

```bash
pip install -e ".[gurobi,dev]"
ruff check . && ruff format --check . && mypy && pytest -m "not gpu"
```

Measured with Python 3.12, OR-Tools 9.15, HiGHS 1.16.0, Pyomo 6.10.1 and Gurobi 14.0.0
(the size-limited licence bundled with the pip wheel: at most 2000 variables and 2000
constraints).

## Licence

MIT.
