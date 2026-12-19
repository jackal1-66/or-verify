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

server=""
stop_own() {  # stop only the server this script started, never anyone else's
    if [[ -n $server ]] && kill -0 "$server" 2>/dev/null; then
        kill "$server"
        while kill -0 "$server" 2>/dev/null; do sleep 2; done
    fi
    server=""
}
trap stop_own EXIT

serve() {  # start a server for $1 ($2 = revision or "local") and wait until it serves $1
    stop_own
    if pgrep -f "bin/vllm serve" >/dev/null; then
        echo "another vLLM server is running; stop it first" >&2
        exit 1
    fi
    "$here/serve_vllm.sh" "$1" "$2" >"$out/vllm-$(basename "$1").log" 2>&1 &
    server=$!
    until curl -sf localhost:8000/v1/models 2>/dev/null | grep -qF "\"$1\""; do
        kill -0 "$server" 2>/dev/null || { echo "vLLM failed to start" >&2; exit 1; }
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
