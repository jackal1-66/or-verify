#!/usr/bin/env bash
# Stage-1 baseline: one model, every held-out benchmark (plus the SIRL reference variants),
# 8 samples per problem. Needs a running server (scripts/serve_vllm.sh) and the sandbox
# image. Usage: scripts/baseline.sh <model id> <revision> <output dir>
set -euo pipefail
model=$1
revision=$2
out=$3
for benchmark in nl4opt industryor optmath mamo_complex industryor_sirl optmath_sirl; do
    python -m or_verify.eval.run --benchmark "$benchmark" --model "$model" \
        --model-revision "$revision" --out "$out/$benchmark" --n 8 --seed 0
done
python -m or_verify.eval.report "$out"/*/run.json > "$out/report.md"
