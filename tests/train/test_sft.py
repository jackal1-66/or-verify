import pytest

pytest.importorskip("torch")

from or_verify.train.sft import IGNORE, Tokenized, collate, lr_lambda, micro_batches


def _item(n: int) -> Tokenized:
    return Tokenized(list(range(n)), [IGNORE] * (n // 2) + list(range(n - n // 2)))


def test_micro_batches_respect_token_budget_and_keep_everything() -> None:
    items = [_item(n) for n in (10, 300, 50, 700, 120, 90, 400)]
    batches = micro_batches(items, tokens_per_micro_batch=800)
    for b in batches:
        assert max(len(t.input_ids) for t in b) * len(b) <= 800 or len(b) == 1
    assert sorted(len(t.input_ids) for b in batches for t in b) == sorted(
        len(t.input_ids) for t in items
    )


def test_collate_pads_and_masks() -> None:
    batch = collate([_item(3), _item(5)], pad_id=0, device="cpu")
    assert batch["input_ids"].shape == (2, 5)
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]
    assert batch["labels"][0, 3:].tolist() == [IGNORE, IGNORE]


def test_learning_rate_schedule() -> None:
    f = lr_lambda(total_steps=100, warmup_steps=10)
    assert f(0) == pytest.approx(0.1)
    assert f(9) == pytest.approx(1.0)
    assert f(10) == pytest.approx(1.0)
    assert f(99) == pytest.approx(0.1, abs=0.01)
    assert all(f(s) >= f(s + 1) - 1e-12 for s in range(10, 99))


@pytest.mark.network
def test_qwen_chat_template_is_prefix_consistent() -> None:
    from or_verify.train.data import Example
    from or_verify.train.sft import load_tokenizer, tokenize

    tok = load_tokenizer("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554")
    example = Example("p/0", [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "```python\nprint(1)\n```"},
    ])  # fmt: skip
    t = tokenize(example, tok)
    target = tok.decode(
        [i for i, label in zip(t.input_ids, t.labels, strict=True) if label != IGNORE]
    )
    assert target.startswith("```python\nprint(1)\n```")
    assert "<|im_end|>" in target  # the model learns to stop
