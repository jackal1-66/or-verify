"""LoRA supervised fine-tuning on solver-verified programs, as a plain PyTorch loop.

    python -m or_verify.train.sft --samples runs/.../train-samples/samples.jsonl \\
        --base-model Qwen/Qwen3-4B-Instruct-2507 --revision <sha> --out checkpoints/iter1
    python -m or_verify.train.sft --multi-run runs/multi-train/base --accept robust \
        --base-model Qwen/Qwen3-4B-Instruct-2507 --revision <sha> --out checkpoints/robust

LoRA
----
Instead of updating a weight matrix W (d x k), learn a low-rank correction
W + (alpha / r) * B A with B (d x r) and A (r x k), r << d. Only A and B train: here
about 0.8 % of the parameters, so optimizer state and gradients are small, and the
base model stays frozen in fp16. B starts at zero, so training starts exactly at the
base model. Adapters go on every linear projection of attention and MLP blocks.

Precision on a V100
-------------------
Volta has fp16 tensor cores but no fast bfloat16. fp16 has a narrow exponent range,
so: the frozen base weights are fp16; LoRA weights are kept in fp32 (peft upcasts
them); the forward pass runs under fp16 autocast; and a GradScaler multiplies the loss
by a large factor before backward so small gradients do not underflow to zero, then
divides it out before the optimizer step (skipping steps whose gradients overflowed).

Loss
----
Next-token cross-entropy on the assistant's tokens only (prompt tokens are labelled
-100). Each optimizer step covers ``sequences_per_step`` examples split into
micro-batches that fit in memory; the loss is the sum over all target tokens of the
step divided by their total count, so every token weighs the same regardless of how
the step was split.
"""

import argparse
import hashlib
import json
import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from torch.amp.grad_scaler import GradScaler
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from or_verify.eval import multi_instance, prompts
from or_verify.eval.datasets import load, split
from or_verify.eval.multi_instance import MultiProblem
from or_verify.train.data import (
    Example,
    build_examples,
    build_multi_examples,
    read_samples,
    select,
    subsample,
    write_examples,
)

IGNORE = -100


@dataclass(frozen=True)
class SFTConfig:
    base_model: str
    revision: str
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 1e-4
    epochs: int = 2
    warmup_fraction: float = 0.05
    sequences_per_step: int = 32
    tokens_per_micro_batch: int = 8192  # padded tokens; bounded by the logits' memory
    max_length: int = 3072
    max_grad_norm: float = 1.0
    max_per_problem: int = 4
    seed: int = 0


@dataclass(frozen=True)
class Tokenized:
    input_ids: list[int]
    labels: list[int]


def load_tokenizer(model: str, revision: str) -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)  # type: ignore[no-untyped-call]
    assert isinstance(tokenizer, PreTrainedTokenizerBase)
    return tokenizer


def _chat_ids(
    tokenizer: PreTrainedTokenizerBase,
    messages: list[dict[str, str]],
    add_generation_prompt: bool = False,
) -> list[int]:
    ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=add_generation_prompt
    )
    # With tokenize=True and one conversation the result is a flat list of token ids;
    # the library's return annotation covers every other combination of arguments too.
    if not isinstance(ids, list):
        raise TypeError(f"unexpected chat template output: {type(ids)}")
    out = []
    for i in ids:
        if not isinstance(i, int):
            raise TypeError(f"unexpected token id: {i!r}")
        out.append(i)
    return out


def tokenize(example: Example, tokenizer: PreTrainedTokenizerBase) -> Tokenized:
    prompt = _chat_ids(tokenizer, example.messages[:-1], add_generation_prompt=True)
    full = _chat_ids(tokenizer, example.messages)
    # The completion must extend the exact prompt the model was sampled with; if the
    # chat template rendered the prompt differently inside a full conversation, the
    # labels would be misaligned.
    if full[: len(prompt)] != prompt:
        raise ValueError(f"{example.problem_id}: chat template is not prefix-consistent")
    return Tokenized(full, [IGNORE] * len(prompt) + full[len(prompt) :])


def micro_batches(items: Sequence[Tokenized], tokens_per_micro_batch: int) -> list[list[Tokenized]]:
    """Greedy packing of length-sorted sequences into padded micro-batches."""
    batches: list[list[Tokenized]] = []
    current: list[Tokenized] = []
    for item in sorted(items, key=lambda t: len(t.input_ids)):
        # Sorted ascending, so the new item is the longest: it sets the padded width.
        if current and len(item.input_ids) * (len(current) + 1) > tokens_per_micro_batch:
            batches.append(current)
            current = []
        current.append(item)
    if current:
        batches.append(current)
    return batches


def collate(batch: Sequence[Tokenized], pad_id: int, device: str) -> dict[str, torch.Tensor]:
    width = max(len(t.input_ids) for t in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), IGNORE, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, t in enumerate(batch):
        n = len(t.input_ids)
        ids[i, :n] = torch.tensor(t.input_ids)
        labels[i, :n] = torch.tensor(t.labels)
        mask[i, :n] = 1
    return {
        "input_ids": ids.to(device),
        "labels": labels.to(device),
        "attention_mask": mask.to(device),
    }


def lr_lambda(total_steps: int, warmup_steps: int) -> Callable[[int], float]:
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))  # cosine down to 10 %

    return factor


def train(examples: Sequence[Example], config: SFTConfig, out: Path) -> None:
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    tokenizer = load_tokenizer(config.base_model, config.revision)
    tokenized = [tokenize(e, tokenizer) for e in examples]
    kept = [t for t in tokenized if len(t.input_ids) <= config.max_length]

    model = AutoModelForCausalLM.from_pretrained(
        config.base_model, revision=config.revision, torch_dtype=torch.float16,
        attn_implementation="sdpa",
    ).to("cuda")  # fmt: skip
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False  # the KV cache is useless in training and wastes memory
    lora = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:
        p.data = p.data.float()  # LoRA weights in fp32 (see module docstring)
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())

    steps_per_epoch = math.ceil(len(kept) / config.sequences_per_step)
    total_steps = steps_per_epoch * config.epochs
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda(total_steps, max(1, int(config.warmup_fraction * total_steps)))
    )
    scaler = GradScaler("cuda")

    out.mkdir(parents=True, exist_ok=True)
    log = (out / "train_log.jsonl").open("w")
    rng = random.Random(config.seed)
    step = 0
    model.train()
    for epoch in range(config.epochs):
        order = list(kept)
        rng.shuffle(order)
        for start in range(0, len(order), config.sequences_per_step):
            group = order[start : start + config.sequences_per_step]
            n_target = sum(sum(label != IGNORE for label in t.labels) for t in group)
            t0, loss_sum = time.perf_counter(), 0.0
            for mb in micro_batches(group, config.tokens_per_micro_batch):
                batch = collate(mb, tokenizer.pad_token_id, "cuda")
                with torch.autocast("cuda", dtype=torch.float16):
                    # num_items_in_batch makes the model return sum(loss) / n_target,
                    # i.e. this micro-batch's share of the step's token-mean loss.
                    loss = model(**batch, num_items_in_batch=n_target).loss
                scaler.scale(loss).backward()
                loss_sum += loss.item()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm).item()
            scaler.step(optimizer)  # skipped automatically if gradients contain inf/nan
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1
            record = {
                "step": step, "epoch": epoch, "loss": loss_sum, "grad_norm": grad_norm,
                "lr": scheduler.get_last_lr()[0], "loss_scale": scaler.get_scale(),
                "target_tokens": n_target,
                "tokens_per_s": sum(len(t.input_ids) for t in group) / (time.perf_counter() - t0),
            }  # fmt: skip
            log.write(json.dumps(record) + "\n")
            log.flush()
            if step % 5 == 0 or step == total_steps:
                print(
                    f"step {step}/{total_steps} loss {loss_sum:.4f} grad {grad_norm:.3f}"
                    f" scale {scaler.get_scale():.0f}",
                    flush=True,
                )
    log.close()

    model.save_pretrained(out / "adapter")
    summary = {
        "config": asdict(config),
        "examples": len(examples),
        "examples_trained": len(kept),
        "dropped_too_long": len(tokenized) - len(kept),
        "trainable_parameters": n_trainable,
        "total_parameters": n_total,
        "steps": total_steps,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def merge(base_model: str, revision: str, adapter: Path, out: Path) -> None:
    """Fold the LoRA correction into the base weights, so vLLM can serve a plain model."""
    from peft import PeftModel

    base = AutoModelForCausalLM.from_pretrained(
        base_model, revision=revision, torch_dtype=torch.float16
    )
    merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    merged.save_pretrained(out, safe_serialization=True)
    load_tokenizer(base_model, revision).save_pretrained(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--samples", type=Path, nargs="+", help="samples.jsonl files")
    source.add_argument(
        "--multi-run", type=Path, help="a multi-instance run directory (generated problems)"
    )
    p.add_argument("--pool", default="mamo_easy", help="training pool the samples came from")
    p.add_argument(
        "--accept",
        nargs="+",
        help='outcomes to train on (default: "correct"; for --multi-run, "robust")',
    )
    p.add_argument("--max-examples", type=int, help="seeded subsample to this many examples")
    p.add_argument("--base-model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--max-per-problem", type=int, default=4)
    p.add_argument(
        "--seed", type=int, default=0, help="sample selection, subsampling, LoRA init, order"
    )
    args = p.parse_args()

    config = SFTConfig(
        base_model=args.base_model, revision=args.revision, epochs=args.epochs,
        learning_rate=args.learning_rate, lora_rank=args.lora_rank, lora_alpha=2 * args.lora_rank,
        max_per_problem=args.max_per_problem, seed=args.seed,
    )  # fmt: skip
    if args.multi_run is not None:
        records, examples = _multi_run_examples(args, config)
    else:
        records, examples = _benchmark_examples(args, config)
    write_examples(examples, args.out / "examples.jsonl")
    print(
        f"{len(records)} samples -> {len(examples)} examples from "
        f"{len({e.problem_id for e in examples})} problems",
        flush=True,
    )
    train(examples, config, args.out)
    merge(config.base_model, config.revision, args.out / "adapter", args.out / "merged")


def _choose(records: list[dict[str, Any]], args: argparse.Namespace, config: SFTConfig,
            accept: list[str]) -> list[dict[str, Any]]:  # fmt: skip
    chosen = select(records, config.max_per_problem, config.seed, accept)
    if args.max_examples is not None:
        if args.max_examples > len(chosen):
            raise SystemExit(f"only {len(chosen)} examples selected, < --max-examples")
        chosen = subsample(chosen, args.max_examples, config.seed)
    return chosen


def _benchmark_examples(
    args: argparse.Namespace, config: SFTConfig
) -> tuple[list[dict[str, Any]], list[Example]]:
    for path in args.samples:
        run = json.loads((path.parent / "run.json").read_text())
        if run["prompt"]["sha256"] != hashlib.sha256(prompts.SYSTEM.encode()).hexdigest():
            raise SystemExit(f"{path} was sampled with a different prompt; refusing to train")
    records = [r for path in args.samples for r in read_samples(path)]
    chosen = _choose(records, args, config, args.accept or ["correct"])
    problems = split(load(args.pool), "train")
    train_ids = {p.id for p in problems}
    if any(r["problem_id"] not in train_ids for r in chosen):
        raise SystemExit("samples include problems outside the training split")
    return records, build_examples(chosen, problems)


def _multi_run_examples(
    args: argparse.Namespace, config: SFTConfig
) -> tuple[list[dict[str, Any]], list[Example]]:
    run = json.loads((args.multi_run / "run.json").read_text())
    version = run.get("prompt", {}).get("version")
    if version is None:
        raise SystemExit(f"{args.multi_run} does not record its prompt; refusing to train")
    sha = hashlib.sha256(multi_instance.SYSTEMS[version].encode()).hexdigest()
    if run["prompt"]["sha256"] != sha:
        raise SystemExit(f"{args.multi_run} prompt {version} has changed since it was sampled")
    problems = [
        MultiProblem(**p) for p in json.loads((args.multi_run / "problems.json").read_text())
    ]
    records = read_samples(args.multi_run / "samples.jsonl")
    chosen = _choose(records, args, config, args.accept or ["robust"])
    return records, build_multi_examples(chosen, problems, version)


if __name__ == "__main__":
    main()
