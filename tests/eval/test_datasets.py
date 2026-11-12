import dataclasses
from pathlib import Path

import pytest

from or_verify.eval import datasets


def test_parse_answer_formats() -> None:
    assert datasets.parse_answer("1160.0") == 1160.0
    assert datasets.parse_answer(" 25 ") == 25.0
    assert datasets.parse_answer("[18.0]") == 18.0
    assert datasets.parse_answer("No Best Solution") is None
    with pytest.raises(ValueError):
        datasets.parse_answer("[1.0, 2.0]")


def test_checksum_mismatch_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OR_VERIFY_DATA", str(tmp_path))
    bench = dataclasses.replace(datasets.BENCHMARKS["nl4opt"], name="tampered")
    target = tmp_path / "benchmarks" / "tampered.jsonl"
    target.parent.mkdir(parents=True)
    target.write_text('{"en_question": "q", "en_answer": "1"}\n')
    with pytest.raises(ValueError, match="sha256"):
        datasets.fetch(bench)


EXPECTED = {
    "nl4opt": (245, 17),
    "industryor": (99, 0),
    "optmath": (128, 0),
    "mamo_complex": (210, 0),
    "industryor_sirl": (100, 0),
    "optmath_sirl": (166, 0),
    "mamo_easy": (642, 0),
}


@pytest.mark.network
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_pinned_benchmarks_load(name: str) -> None:
    problems = datasets.load(name)
    n, n_infeasible = EXPECTED[name]
    assert len(problems) == n
    assert sum(p.answer is None for p in problems) == n_infeasible
    assert len({p.id for p in problems}) == n


@pytest.mark.network
def test_train_dev_split_is_fixed_disjoint_and_complete() -> None:
    pool = datasets.load("mamo_easy")
    train, dev = datasets.split(pool, "train"), datasets.split(pool, "dev")
    assert len(dev) == datasets.DEV_SIZE
    assert {p.id for p in train} | {p.id for p in dev} == {p.id for p in pool}
    assert not {p.id for p in train} & {p.id for p in dev}
    assert [p.id for p in datasets.split(pool, "dev")] == [p.id for p in dev]
