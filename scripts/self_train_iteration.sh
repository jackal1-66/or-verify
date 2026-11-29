#!/usr/bin/env bash
# One iteration of solver-filtered self-training.
#
# Usage: scripts/self_train_iteration.sh <iteration> <samples.jsonl>...
#
#   1. stop any vLLM server (training needs the whole GPU)
#   2. LoRA-train from the *base* model on the verified samples in every given file
#   3. serve the merged checkpoint
#   4. score it on the dev split of the training pool
#   5. sample the training split with it, for the next iteration
#
# Outputs: $CHECKPOINTS/iter<i>/ (adapter, merged model, logs) and $RUNS/iter<i>/.
# Expects VLLM_VENV, CHECKPOINTS, RUNS and OR_VERIFY_DATA in the environment, and
# `python` to be the project's environment.
set -euo pipefail
iteration=$1
shift
base=Qwen/Qwen3-4B-Instruct-2507
revision=cdbee75f17c01a7cc42f958dc650907174af0554
ckpt=$CHECKPOINTS/iter$iteration
runs=$RUNS/iter$iteration
here=$(dirname "$0")

mkdir -p "$CHECKPOINTS" "$RUNS"  # tee below writes next to $ckpt before training creates it
pkill -f "bin/vllm serve" || true
while pgrep -f "bin/vllm serve" >/dev/null; do sleep 2; done

python -m or_verify.train.sft --samples "$@" --base-model "$base" --revision "$revision" \
    --out "$ckpt" 2>&1 | tee "$ckpt.train.log"

"$here/serve_vllm.sh" "$ckpt/merged" local >"$ckpt.vllm.log" 2>&1 &
until curl -sf localhost:8000/v1/models >/dev/null; do
    if ! pgrep -f "bin/vllm serve" >/dev/null; then echo "vLLM failed to start" >&2; exit 1; fi
    sleep 5
done

# The merged weights have no hub revision; identify them by the adapter's checksum.
checkpoint_id="local:$(sha256sum "$ckpt/adapter/adapter_model.safetensors" | cut -c1-16)"
for split in dev train; do
    out=$runs/$split; [[ $split == train ]] && out=$runs/train-samples
    python -m or_verify.eval.run --benchmark mamo_easy --split "$split" \
        --model "$ckpt/merged" --model-revision "$checkpoint_id" --out "$out" --n 8 --seed 0
done
