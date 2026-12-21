#!/usr/bin/env bash
# GPU runs behind the README's follow-up sections, one phase per argument:
#
#   scripts/followup_runs.sh infeasibility | prompt-v3 | multi-reward | transfer \
#                            | repaired | integrality | domain-hint ...
#
# Phases skip outputs that are already complete, so a phase can be re-run after an
# interruption. Analyses (scripts/*.py) are listed in the README and do not need a GPU.
#
# Environment:
#   VLLM_VENV       the vLLM virtualenv (required)
#   RUNS, CHECKPOINTS  where runs and checkpoints go (default: runs, checkpoints)
#   SELFTRAINED     the self-trained merged checkpoint (default: $CHECKPOINTS/selftrain/iter2/merged)
#   GPU_BUSY_PATTERN  extra `pgrep -f` pattern of processes to wait for, e.g. other jobs
#                   that use the GPU between their own servers (default: none)
#
# The script only ever stops the vLLM server it started itself. Before starting one, it
# waits until no other vLLM server runs, nothing matches GPU_BUSY_PATTERN and the GPU
# holds under 1 GB.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
RUNS=${RUNS:-runs}
CHECKPOINTS=${CHECKPOINTS:-checkpoints}
BASE=Qwen/Qwen3-4B-Instruct-2507
REV=cdbee75f17c01a7cc42f958dc650907174af0554
SELFTRAINED=${SELFTRAINED:-$CHECKPOINTS/selftrain/iter2/merged}
MR=$RUNS/multi-reward
MC=$CHECKPOINTS/multi-reward

log() { echo "$(date +%T) $*"; }

VLLM_PID=""
stop_own() {
    if [[ -n $VLLM_PID ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
        kill "$VLLM_PID"
        while kill -0 "$VLLM_PID" 2>/dev/null; do sleep 2; done
    fi
    VLLM_PID=""
}
trap stop_own EXIT

wait_gpu() {
    local said=""
    while pgrep -f "bin/vllm serve" >/dev/null \
        || { [[ -n ${GPU_BUSY_PATTERN:-} ]] && pgrep -f "$GPU_BUSY_PATTERN" >/dev/null; } \
        || (($(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) > 1000)); do
        [[ -n $said ]] || { log "GPU busy, waiting"; said=1; }
        sleep 60
    done
}

serve() {  # $1 model id or merged dir, $2 revision or "local", $3 log file
    stop_own
    wait_gpu
    mkdir -p "$(dirname "$3")"
    "$here/serve_vllm.sh" "$1" "$2" >"$3" 2>&1 &
    VLLM_PID=$!
    until curl -sf localhost:8000/v1/models 2>/dev/null | grep -qF "\"$1\""; do
        kill -0 "$VLLM_PID" 2>/dev/null || { echo "vLLM failed to start, see $3" >&2; exit 1; }
        sleep 5
    done
    log "serving $1"
}

adapter_rev() {  # revision string recorded for a checkpoint made by or_verify.train.sft
    echo "local:$(sha256sum "$1/../adapter/adapter_model.safetensors" | cut -c1-16)"
}

done_run() { [[ -f $1/run.json ]] && grep -q '"metrics"\|"summary"' "$1/run.json"; }

bench() {  # $1 model, $2 revision, $3 benchmark, $4 out, rest: extra run.py args
    local model=$1 rev=$2 benchmark=$3 out=$4
    shift 4
    done_run "$out" && return
    python -m or_verify.eval.run --benchmark "$benchmark" --n 8 --model "$model" \
        --model-revision "$rev" --out "$out" "$@"
    log "$benchmark -> $out"
}

multi() {  # $1 model, $2 revision, $3 out, rest: extra multi_instance args
    local model=$1 rev=$2 out=$3
    shift 3
    done_run "$out" && return
    python -m or_verify.eval.multi_instance --model "$model" --model-revision "$rev" \
        --out "$out" "$@"
    log "multi-instance -> $out"
}

train() {  # $1 pool run, $2 output dir, rest: extra sft args
    local pool=$1 out=$2
    shift 2
    [[ -f $out/merged/config.json ]] && return
    stop_own
    wait_gpu
    mkdir -p "$(dirname "$out")"
    python -m or_verify.train.sft --multi-run "$pool" --base-model "$BASE" --revision "$REV" \
        --out "$out" "$@" >"$out.train.log" 2>&1
    log "trained $out: $(head -1 "$out.train.log")"
}

EVAL_DRAW=(--seed 2000 --per-family 30 --perturbations 4 --n 4)

phase_infeasibility() {  # commitments family, multi-instance prompt v1 vs v2, both models
    local args=(--families commitments --per-family 60 --perturbations 4 --n 4 --seed 0)
    serve "$BASE" "$REV" "$RUNS/infeasible/vllm-base.log"
    multi "$BASE" "$REV" "$RUNS/infeasible/base-v1" "${args[@]}" --prompt v1
    multi "$BASE" "$REV" "$RUNS/infeasible/base-v2" "${args[@]}" --prompt v2
    serve "$SELFTRAINED" local "$RUNS/infeasible/vllm-selftrain.log"
    multi "$SELFTRAINED" "$(adapter_rev "$SELFTRAINED")" "$RUNS/infeasible/selftrain-v1" "${args[@]}" --prompt v1
    multi "$SELFTRAINED" "$(adapter_rev "$SELFTRAINED")" "$RUNS/infeasible/selftrain-v2" "${args[@]}" --prompt v2
}

phase_prompt_v3() {  # dev check, then NL4OPT once per model
    serve "$BASE" "$REV" "$RUNS/prompt-v3/vllm-base.log"
    bench "$BASE" "$REV" mamo_easy "$RUNS/prompt-v3/dev-base" --split dev --seed 0 --prompt v3
    bench "$BASE" "$REV" nl4opt "$RUNS/prompt-v3/nl4opt-base" --seed 0 --prompt v3
    serve "$SELFTRAINED" local "$RUNS/prompt-v3/vllm-selftrain.log"
    bench "$SELFTRAINED" "$(adapter_rev "$SELFTRAINED")" nl4opt "$RUNS/prompt-v3/nl4opt-selftrain" \
        --seed 0 --prompt v3
}

phase_multi_reward() {  # pool, three selection rules, evaluation on a fresh draw
    serve "$BASE" "$REV" "$MR/vllm-base.log"
    multi "$BASE" "$REV" "$MR/pool-base" --seed 1000 --per-family 100 --perturbations 4 --n 8
    multi "$BASE" "$REV" "$MR/eval-base" "${EVAL_DRAW[@]}"
    train "$MR/pool-base" "$MC/A-base-correct" --accept robust coincidental
    train "$MR/pool-base" "$MC/B-robust" --accept robust
    local size_b
    size_b=$(wc -l <"$MC/B-robust/examples.jsonl")
    train "$MR/pool-base" "$MC/A-matched" --accept robust coincidental --max-examples "$size_b"
    for name in A-base-correct A-matched B-robust; do
        serve "$MC/$name/merged" local "$MR/vllm-eval-$name.log"
        multi "$MC/$name/merged" "$(adapter_rev "$MC/$name/merged")" "$MR/eval-$name" "${EVAL_DRAW[@]}"
    done
}

phase_transfer() {  # held-out benchmarks for the three models; second training seed
    for name in A-matched B-robust A-base-correct; do
        serve "$MC/$name/merged" local "$MR/vllm-heldout-$name.log"
        for benchmark in nl4opt industryor; do
            bench "$MC/$name/merged" "$(adapter_rev "$MC/$name/merged")" "$benchmark" \
                "$MR/heldout-$name/$benchmark" --seed 0
        done
    done
    local size_b
    size_b=$(wc -l <"$MC/B-robust/examples.jsonl")
    train "$MR/pool-base" "$MC/A-matched-s1" --accept robust coincidental --max-examples "$size_b" --seed 1
    train "$MR/pool-base" "$MC/B-robust-s1" --accept robust --seed 1
    for name in A-matched-s1 B-robust-s1; do
        serve "$MC/$name/merged" local "$MR/vllm-eval-$name.log"
        multi "$MC/$name/merged" "$(adapter_rev "$MC/$name/merged")" "$MR/eval-$name" "${EVAL_DRAW[@]}"
    done
}

phase_repaired() {  # train on repaired, re-verified programs (scripts/repair_pool.py first)
    [[ -f $MR/pool-base-repaired/samples.jsonl ]] \
        || python "$here/repair_pool.py" "$MR/pool-base" "$MR/pool-base-repaired"
    local size_b
    size_b=$(wc -l <"$MC/B-robust/examples.jsonl")
    train "$MR/pool-base-repaired" "$MC/C-repaired" --accept robust --max-examples "$size_b"
    local model=$MC/C-repaired/merged
    serve "$model" local "$MR/vllm-eval-C-repaired.log"
    multi "$model" "$(adapter_rev "$model")" "$MR/eval-C-repaired" "${EVAL_DRAW[@]}"
    bench "$model" "$(adapter_rev "$model")" nl4opt "$MR/heldout-C-repaired/nl4opt" --seed 0
}

phase_integrality() {  # NL4OPT again with a new sampling seed, for the fixed integrality split
    for name in A-matched B-robust; do
        serve "$MC/$name/merged" local "$MR/vllm-heldout-$name.log"
        bench "$MC/$name/merged" "$(adapter_rev "$MC/$name/merged")" nl4opt \
            "$MR/heldout-$name-seed1/nl4opt" --seed 1
    done
}

phase_domain_hint() {  # NL4OPT with prompt v2-domain, same seed and settings as the v2 runs
    local out=$RUNS/domain-hint
    serve "$BASE" "$REV" "$out/vllm-base.log"
    bench "$BASE" "$REV" nl4opt "$out/nl4opt-base" --seed 0 --prompt v2-domain
    for name in B-robust C-repaired; do
        serve "$MC/$name/merged" local "$out/vllm-$name.log"
        bench "$MC/$name/merged" "$(adapter_rev "$MC/$name/merged")" nl4opt \
            "$out/nl4opt-$name" --seed 0 --prompt v2-domain
    done
    serve "$SELFTRAINED" local "$out/vllm-selftrain.log"
    bench "$SELFTRAINED" "$(adapter_rev "$SELFTRAINED")" nl4opt "$out/nl4opt-selftrain" \
        --seed 0 --prompt v2-domain
}

for phase in "$@"; do
    "phase_${phase//-/_}"
done
stop_own
log "done: $*"
