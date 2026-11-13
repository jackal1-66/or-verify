#!/usr/bin/env bash
# Multi-instance evaluation of the base model and the self-trained checkpoint.
# Usage: scripts/multi_instance_compare.sh <self-trained merged dir> <output dir>
# Expects VLLM_VENV and OR_VERIFY_DATA in the environment, `python` = project env.
set -euo pipefail
trained=$1
out=$2
here=$(dirname "$0")
base=Qwen/Qwen3-4B-Instruct-2507
revision=cdbee75f17c01a7cc42f958dc650907174af0554

serve() {  # stop any server, start one for $1 ($2 = revision or "local"), wait until ready
    pkill -f "bin/vllm serve" || true
    while pgrep -f "bin/vllm serve" >/dev/null; do sleep 2; done
    "$here/serve_vllm.sh" "$1" "$2" >"$out/vllm-$(basename "$1").log" 2>&1 &
    until curl -sf localhost:8000/v1/models >/dev/null; do
        pgrep -f "bin/vllm serve" >/dev/null || { echo "vLLM failed to start" >&2; exit 1; }
        sleep 5
    done
}

mkdir -p "$out"
serve "$base" "$revision"
python -m or_verify.eval.multi_instance --model "$base" --model-revision "$revision" --out "$out/base"
serve "$trained" local
python -m or_verify.eval.multi_instance --model "$trained" \
    --model-revision "local:$(sha256sum "$trained/../adapter/adapter_model.safetensors" | cut -c1-16)" \
    --out "$out/selftrain-iter2"
pkill -f "bin/vllm serve" || true
