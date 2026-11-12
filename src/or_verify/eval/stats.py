"""pass@k and bootstrap confidence intervals.

pass@k
------
pass@k is the probability that at least one of k samples for a problem is correct.
Drawing exactly k samples per problem gives a very noisy estimate. Instead draw n >= k
samples, count the c correct ones, and use the unbiased estimator (Chen et al., 2021,
"Evaluating Large Language Models Trained on Code"):

    pass@k = 1 - C(n - c, k) / C(n, k)

i.e. one minus the probability that a random size-k subset of the n samples contains no
correct one. ``1 - C(n-c,k)/C(n,k) = 1 - prod_{i=n-c+1}^{n} (1 - k/i)``; the product form
avoids huge binomial coefficients. pass@1 reduces to c/n.

Confidence intervals
--------------------
The benchmark score is the mean of per-problem pass@k values. Its uncertainty is
dominated by *which problems* happen to be in the benchmark (100-250 of them), not by
sampling noise within a problem. The percentile bootstrap resamples problems with
replacement, recomputes the mean each time, and reads the 2.5 % and 97.5 % quantiles.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def pass_at_k(n: int, c: int, k: int) -> float:
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n, got n={n}, c={c}, k={k}")
    if n - c < k:
        return 1.0  # every size-k subset contains a correct sample
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


@dataclass(frozen=True)
class Estimate:
    mean: float
    low: float  # 2.5 % bootstrap quantile
    high: float  # 97.5 % bootstrap quantile

    def __str__(self) -> str:
        return f"{self.mean:.3f} [{self.low:.3f}, {self.high:.3f}]"


def bootstrap_mean(values: Sequence[float], n_resamples: int = 10_000, seed: int = 0) -> Estimate:
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        raise ValueError("no values")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, data.size, size=(n_resamples, data.size))
    means = data[idx].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return Estimate(float(data.mean()), float(low), float(high))


def benchmark_pass_at_k(
    correct_counts: Sequence[int], n: int, k: int, n_resamples: int = 10_000, seed: int = 0
) -> Estimate:
    """Mean pass@k over problems with a bootstrap CI; every problem has n samples."""
    return bootstrap_mean([pass_at_k(n, c, k) for c in correct_counts], n_resamples, seed)


def paired_difference(
    correct_a: Sequence[int],
    correct_b: Sequence[int],
    n: int,
    k: int,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> Estimate:
    """pass@k(b) - pass@k(a) on the same problems, with a paired bootstrap CI.

    ``correct_a[i]`` and ``correct_b[i]`` must refer to the same problem. Resampling
    problems once and differencing within each resample cancels per-problem difficulty,
    which dominates the variance of each score on its own: the paired interval is much
    narrower than what two independent intervals suggest.
    """
    if len(correct_a) != len(correct_b):
        raise ValueError("runs must cover the same problems")
    diffs = [
        pass_at_k(n, b, k) - pass_at_k(n, a, k) for a, b in zip(correct_a, correct_b, strict=True)
    ]
    return bootstrap_mean(diffs, n_resamples, seed)
