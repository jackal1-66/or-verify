#!/usr/bin/env bash
# Stage-1 baseline: one model, every held-out benchmark, 8 samples per problem.
# Needs a running server (scripts/serve_vllm.sh) and the sandbox image.
# Usage: scripts/baseline.sh <model id> <revision> <output dir>
#
# The SIRL reference variants are not re-generated: scripts/reference_disagreement.py
# re-scores these samples against SIRL's answers on identical-text problems, which
# answers the same question without another ~1.5 GPU-hours.
set -euo pipefail
model=$1
revision=$2
out=$3
for benchmark in nl4opt industryor optmath mamo_complex; do
    python -m or_verify.eval.run --benchmark "$benchmark" --model "$model" \
        --model-revision "$revision" --out "$out/$benchmark" --n 8 --seed 0
done
python -m or_verify.eval.report "$out"/*/run.json > "$out/report.md"
