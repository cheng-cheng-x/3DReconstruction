from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Tuple

import numpy as np


def bootstrap_ci(
    x: np.ndarray,
    *,
    stat_fn: Callable[[np.ndarray], float],
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float]:
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(int(seed))
    n = int(x.size)
    boots = np.empty((int(n_boot),), dtype=np.float64)
    for i in range(int(n_boot)):
        idx = rng.integers(0, n, size=n, endpoint=False)
        boots[i] = float(stat_fn(x[idx]))
    lo = float(np.quantile(boots, float(alpha / 2.0)))
    hi = float(np.quantile(boots, float(1.0 - alpha / 2.0)))
    return lo, hi


def lins_ccc(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]
    y = y[m]
    if x.size < 2:
        return float("nan")
    mx = float(np.mean(x))
    my = float(np.mean(y))
    vx = float(np.var(x, ddof=1))
    vy = float(np.var(y, ddof=1))
    cov = float(np.cov(x, y, ddof=1)[0, 1])
    if vx <= 0 or vy <= 0:
        return float("nan")
    return (2.0 * cov) / (vx + vy + (mx - my) ** 2)


def wilcoxon_signed_rank_zero(x: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank test of median(x)=0. Returns p-value.

    Tries to use scipy if available; otherwise uses normal approximation.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    x = x[x != 0]
    if x.size < 10:
        return float("nan")
    try:
        from scipy.stats import wilcoxon  # type: ignore

        return float(wilcoxon(x, zero_method="wilcox", correction=False, alternative="two-sided").pvalue)
    except Exception:
        # Normal approximation on signed ranks
        absx = np.abs(x)
        ranks = absx.argsort().argsort().astype(np.float64) + 1.0
        wpos = float(np.sum(ranks[x > 0]))
        wneg = float(np.sum(ranks[x < 0]))
        w = min(wpos, wneg)
        n = float(x.size)
        mu = n * (n + 1.0) / 4.0
        sigma = math.sqrt(n * (n + 1.0) * (2.0 * n + 1.0) / 24.0)
        if sigma <= 0:
            return float("nan")
        z = (w - mu) / sigma
        # two-sided
        p = 2.0 * (0.5 * (1.0 - math.erf(abs(z) / math.sqrt(2.0))))
        return float(min(max(p, 0.0), 1.0))

