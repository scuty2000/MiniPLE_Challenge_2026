"""Small, dependency-free statistics helpers shared by all phases."""
from __future__ import annotations

import math
import random
from typing import Sequence

BOOTSTRAP_SEED = 1337
BOOTSTRAP_SAMPLES = 10_000


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def bootstrap_ci(values: Sequence[float], *, level: float = 0.95,
                 samples: int = BOOTSTRAP_SAMPLES, seed: int = BOOTSTRAP_SEED
                 ) -> tuple[float | None, float | None]:
    """Percentile bootstrap CI of the mean, resampling examples with replacement."""
    n = len(values)
    if n == 0:
        return None, None
    rng = random.Random(seed)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    lo = means[int((1 - level) / 2 * samples)]
    hi = means[min(samples - 1, int((1 + level) / 2 * samples))]
    return lo, hi


def bootstrap_ratio_ci(pairs: Sequence[tuple[float, float]], *, level: float = 0.95,
                       samples: int = BOOTSTRAP_SAMPLES, seed: int = BOOTSTRAP_SEED
                       ) -> tuple[float | None, float | None]:
    """CI of sum(a)/sum(b) resampling examples: token-weighted loss per split."""
    n = len(pairs)
    if n == 0:
        return None, None
    rng = random.Random(seed)
    stats = []
    for _ in range(samples):
        num = den = 0.0
        for _ in range(n):
            a, b = pairs[rng.randrange(n)]
            num += a
            den += b
        stats.append(num / den if den else float("nan"))
    stats.sort()
    return stats[int((1 - level) / 2 * samples)], stats[min(samples - 1, int((1 + level) / 2 * samples))]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def summarize_binary(values: Sequence[int]) -> dict:
    lo, hi = bootstrap_ci(values)
    return {"n": len(values), "correct": int(sum(values)), "accuracy": mean(values),
            "ci95": [lo, hi]}
