# or-verify

A small language model learns to write optimisation models, with a solver as the judge.

Status: stage 0 (classic OR models) in progress. Stages 1–3 (evaluator, solver-rewarded
fine-tuning, write-up) follow.

## Layout

| Path | Content |
|---|---|
| `src/or_verify/problems/` | Stage 0: one module per classic OR problem, each with its formulation in the docstring |
| `tests/` | `pytest` suite; tests marked `gurobi` need `gurobipy`, tests marked `gpu` need CUDA |

## Development

```bash
pip install -e ".[gurobi,dev]"
ruff check . && ruff format --check . && mypy && pytest
```

## Licence

MIT.
