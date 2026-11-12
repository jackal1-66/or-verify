#!/usr/bin/env bash
# Serve a local model with vLLM's OpenAI-compatible API on port 8000.
#
# Usage: scripts/serve_vllm.sh <model id or local path> <revision or "local"> [extra args...]
#
# vLLM lives in its own virtualenv (VLLM_VENV) because it pins its own torch. On this
# project's V100 (compute capability 7.0) the newest vLLM/torch builds no longer include
# Volta kernels; vLLM 0.9.2 with torch 2.7.0+cu126 does. V100s have no fast bfloat16, so
# weights are loaded in float16.
set -euo pipefail
model=$1
revision=$2
shift 2
revision_args=()
if [[ $revision != local ]]; then
    revision_args=(--revision "$revision")
fi
exec "${VLLM_VENV:?set VLLM_VENV to the vLLM virtualenv}/bin/vllm" serve "$model" \
    "${revision_args[@]}" \
    --dtype half \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.90 \
    --seed 0 \
    --port 8000 \
    "$@"
