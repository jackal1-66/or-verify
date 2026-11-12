import itertools
import math

import numpy as np
import pytest

from or_verify.eval.stats import benchmark_pass_at_k, bootstrap_mean, pass_at_k


def _brute_force_pass_at_k(n: int, c: int, k: int) -> float:
    samples = [True] * c + [False] * (n - c)
    subsets = list(itertools.combinations(samples, k))
    return sum(any(s) for s in subsets) / len(subsets)


@pytest.mark.parametrize(("n", "c", "k"), [(5, 0, 1), (5, 2, 1), (5, 2, 3), (8, 1, 4), (8, 7, 2)])
def test_pass_at_k_matches_enumeration(n: int, c: int, k: int) -> None:
    assert pass_at_k(n, c, k) == pytest.approx(_brute_force_pass_at_k(n, c, k))


def test_pass_at_k_special_cases() -> None:
    assert pass_at_k(10, 3, 1) == pytest.approx(0.3)
    assert pass_at_k(10, 0, 5) == 0.0
    assert pass_at_k(10, 6, 5) == 1.0
    assert pass_at_k(200, 1, 100) == pytest.approx(1 - math.comb(199, 100) / math.comb(200, 100))
    with pytest.raises(ValueError):
        pass_at_k(4, 5, 1)


def test_bootstrap_interval_covers_mean_and_shrinks_with_size() -> None:
    rng = np.random.default_rng(1)
    small = rng.random(50) < 0.4
    large = rng.random(5000) < 0.4
    est_small = bootstrap_mean(small.astype(float).tolist())
    est_large = bootstrap_mean(large.astype(float).tolist())
    assert est_small.low <= est_small.mean <= est_small.high
    assert (est_large.high - est_large.low) < (est_small.high - est_small.low)
    # Normal approximation for a proportion: half-width ~ 1.96 * sqrt(p(1-p)/N).
    half = 1.96 * math.sqrt(0.4 * 0.6 / 5000)
    assert est_large.high - est_large.low == pytest.approx(2 * half, rel=0.15)


def test_benchmark_pass_at_k_is_deterministic_for_a_seed() -> None:
    counts = [0, 1, 4, 8, 2, 0, 3]
    assert benchmark_pass_at_k(counts, n=8, k=1) == benchmark_pass_at_k(counts, n=8, k=1)
    assert benchmark_pass_at_k(counts, n=8, k=1).mean == pytest.approx(sum(counts) / 56)


def test_paired_difference_is_tighter_than_independent_intervals() -> None:
    from or_verify.eval.stats import paired_difference

    rng = np.random.default_rng(3)
    difficulty = rng.random(200)  # per-problem probability of success, shared by both runs
    a = rng.binomial(8, difficulty).tolist()
    b = rng.binomial(8, np.clip(difficulty + 0.05, 0, 1)).tolist()
    paired = paired_difference(a, b, n=8, k=1)
    ea, eb = benchmark_pass_at_k(a, n=8, k=1), benchmark_pass_at_k(b, n=8, k=1)
    assert paired.mean == pytest.approx(eb.mean - ea.mean)
    assert (paired.high - paired.low) < 0.5 * ((ea.high - ea.low) + (eb.high - eb.low))
    with pytest.raises(ValueError):
        paired_difference([1, 2], [1], n=8, k=1)
