"""Benchmarks of natural-language optimisation problems, pinned and checksummed.

Every benchmark is a single file fetched from a fixed revision, verified against its
SHA-256 before use, and cached under ``$OR_VERIFY_DATA`` (default
``~/.cache/or-verify``). The data is never committed to this repository.

Several public benchmarks have wrong reference answers. Two groups published corrected
releases, and they disagree with each other (``scripts/reference_disagreement.py``):

* SIRL (Chen et al., 2025, arXiv:2505.11792) corrected NL4OPT, IndustryOR and MAMO; the
  files are mirrored with an Apache-2.0 licence on the Hugging Face dataset
  ``chenyitian-shanshu/ORLMBenchmark``. (The GitHub copy has no licence file.)
* OptiMind (Microsoft, 2025, arXiv:2509.22979) re-audited IndustryOR, MAMO-Complex and
  OptMATH with OR experts, reporting errors in roughly 40-50 % of items, and released
  the cleaned sets under MIT in microsoft/OptiGuide.

Default choice: OptiMind's sets where they exist (the more thorough audit, and it
documents residual errors in SIRL's IndustryOR), SIRL's NL4OPT otherwise. The SIRL
variants are kept as ``*_sirl`` to measure how much the choice of reference changes a
score. ``mamo_easy`` is reserved as a *training* pool for stage 2 and is never scored
as a held-out benchmark.
"""

import csv
import hashlib
import io
import json
import os
import random
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ORLM_BENCH = (
    "https://huggingface.co/datasets/chenyitian-shanshu/ORLMBenchmark/resolve/"
    "54ca621042b4619b90ce23ba3edd710611822e02/"
)
OPTIMIND = (
    "https://raw.githubusercontent.com/microsoft/OptiGuide/"
    "3da334a48c68af9f82035d6dece9e952a46626a9/optimind/data/"
)
INFEASIBLE_MARKERS = {"no best solution", "infeasible"}


@dataclass(frozen=True)
class Problem:
    id: str  # "<benchmark>/<row index in the source file>"
    question: str
    answer: float | None  # reference optimum; None means the reference says "infeasible"


@dataclass(frozen=True)
class Benchmark:
    name: str
    url: str
    sha256: str
    licence: str  # licence of the file we download, then of the upstream dataset
    parse: Callable[[bytes], list[tuple[str, str]]]  # -> (question, answer text) rows
    split: str = "test"


def _jsonl(raw: bytes) -> list[tuple[str, str]]:
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    return [(r["en_question"], str(r["en_answer"])) for r in rows]


def _optimind_csv(raw: bytes) -> list[tuple[str, str]]:
    # utf-8-sig: one of the files starts with a byte-order mark.
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    return [(r["question"], r["answer"]) for r in reader]


BENCHMARKS = {
    b.name: b
    for b in [
        Benchmark(
            "nl4opt",
            ORLM_BENCH + "NL4OPT.jsonl",
            "409b34856faba736bd6d4b3ab1569d74e7c513233389c691a9219bd2b9cc1689",
            "Apache-2.0 (SIRL mirror); NL4Opt competition data MIT",
            _jsonl,
        ),
        Benchmark(
            "industryor",
            OPTIMIND + "optimind_cleaned_classified_industryor.csv",
            "fd80b3061e13edc040a7ff395f4f664fd761ad26b651e5dc8dcbbd7d3a48b427",
            "MIT (OptiMind); IndustryOR (ORLM) Apache-2.0",
            _optimind_csv,
        ),
        Benchmark(
            "optmath",
            OPTIMIND + "optimind_cleaned_classified_optmath.csv",
            "a03c8a92ee594b1eb62b10638c1902f9636940e052c17b5b8bcc00858eb2f515",
            "MIT (OptiMind); OptMATH Apache-2.0",
            _optimind_csv,
        ),
        Benchmark(
            "mamo_complex",
            OPTIMIND + "optimind_cleaned_classified_mamo_complex.csv",
            "214df853487992f6c76c77f49d48a3f51c060958e635dc35515c0afc6b0947f8",
            "MIT (OptiMind); MAMO CC-BY-SA-4.0",
            _optimind_csv,
        ),
        Benchmark(
            "industryor_sirl",
            ORLM_BENCH + "IndustryOR_fixedV2.json",
            "756549264386d9c28f3bf15b442e4d45e345f809155f7c7951c9b7edfd25ee8b",
            "Apache-2.0 (SIRL mirror); IndustryOR (ORLM) Apache-2.0",
            _jsonl,
        ),
        Benchmark(
            "optmath_sirl",
            ORLM_BENCH + "OptMATH_Bench_166.jsonl",
            "7b38f66f1d42dd74b8dfaf6bc1e6f391fe76e5ec70214c42dd0244dbb6a2c351",
            "Apache-2.0 (SIRL mirror); OptMATH Apache-2.0",
            _jsonl,
        ),
        Benchmark(
            "mamo_easy",
            ORLM_BENCH + "MAMO_EasyLP_fixed.jsonl",
            "1f68e4cd6473cd0d09ff3a63c228da0c5427005096882fd29dd294fed36f9575",
            "Apache-2.0 (SIRL mirror); MAMO CC-BY-SA-4.0",
            _jsonl,
            split="train",
        ),
    ]
}


def data_dir() -> Path:
    return Path(os.environ.get("OR_VERIFY_DATA", Path.home() / ".cache" / "or-verify"))


def fetch(benchmark: Benchmark) -> bytes:
    """Return the benchmark file, downloading it once; refuse it if the checksum differs."""
    path = data_dir() / "benchmarks" / f"{benchmark.name}{Path(benchmark.url).suffix}"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(benchmark.url, timeout=60) as response:
            raw = response.read()
        _verify(benchmark, raw)
        path.write_bytes(raw)
    raw = path.read_bytes()
    _verify(benchmark, raw)
    return raw


def _verify(benchmark: Benchmark, raw: bytes) -> None:
    digest = hashlib.sha256(raw).hexdigest()
    if digest != benchmark.sha256:
        raise ValueError(f"{benchmark.name}: sha256 {digest} != pinned {benchmark.sha256}")


def parse_answer(text: str) -> float | None:
    """Reference answer as a float, or None for an infeasible reference.

    OptiMind's MAMO file wraps every answer in a one-element list, e.g. "[18.0]".
    """
    text = text.strip()
    if text.lower() in INFEASIBLE_MARKERS:
        return None
    if text.startswith("["):
        values = json.loads(text)
        if len(values) != 1:
            raise ValueError(f"expected one reference answer, got {text!r}")
        return float(values[0])
    return float(text)


def load(name: str) -> list[Problem]:
    """All problems of a benchmark, in file order. Rows with no question are skipped."""
    benchmark = BENCHMARKS[name]
    problems = []
    for i, (question, answer) in enumerate(benchmark.parse(fetch(benchmark))):
        if not question.strip():
            # OptiMind's OptMATH file contains two entirely empty rows (67 and 76).
            continue
        problems.append(Problem(id=f"{name}/{i}", question=question, answer=parse_answer(answer)))
    return problems


DEV_SIZE = 100
SPLIT_SEED = 0


def split(problems: list[Problem], part: str) -> list[Problem]:
    """A fixed train/dev partition of a training pool; "all" returns everything.

    The dev part (DEV_SIZE problems, chosen with a fixed seed) is used to compare
    training iterations and settings. Held-out benchmarks are never split or tuned on.
    """
    if part == "all":
        return problems
    order = list(range(len(problems)))
    random.Random(SPLIT_SEED).shuffle(order)
    dev = set(order[:DEV_SIZE])
    if part == "dev":
        return [p for i, p in enumerate(problems) if i in dev]
    if part == "train":
        return [p for i, p in enumerate(problems) if i not in dev]
    raise ValueError(f"unknown split {part!r}")
