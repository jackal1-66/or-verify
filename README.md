# or-verify

A small language model learns to write optimisation models, with a solver as the judge.

Status: stage 0 (classic OR models) done. Stages 1–3 (evaluator, solver-rewarded
fine-tuning, write-up) follow.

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

## Layout

| Path | Content |
|---|---|
| `src/or_verify/problems/` | Stage 0 models |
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
