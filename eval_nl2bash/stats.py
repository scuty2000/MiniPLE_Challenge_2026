"""Small, dependency-free statistics helpers shared by all phases."""
from __future__ import annotations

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


def summarize_binary(values: Sequence[int]) -> dict:
    lo, hi = bootstrap_ci(values)
    return {"n": len(values), "correct": int(sum(values)), "accuracy": mean(values),
            "ci95": [lo, hi]}
