"""Small-sample statistics for pass/fail evaluations (no third-party dependencies)."""

from __future__ import annotations

import math


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion; better behaved than the normal approximation at small n."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pairs b (only A right) and c (only B right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_diff_ci(b: int, c: int, n: int, z: float = 1.959964) -> tuple[float, float, float]:
    """Difference in accuracy (B - A) for paired outcomes with a Wald interval on the discordant pairs.

    b: items only A got right, c: items only B got right, n: all paired items.
    """
    if n <= 0:
        return (0.0, -1.0, 1.0)
    d = (c - b) / n
    var = ((b + c) / n - d * d) / n
    half = z * math.sqrt(max(var, 0.0))
    return (d, max(-1.0, d - half), min(1.0, d + half))
