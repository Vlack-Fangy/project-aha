"""Statistics for the pre-registered analysis (pure functions, unit-tested).

- 95% bootstrap CIs, 1,000 resamples: resample seeds, then items within each seed.
- H2/H3: bootstrap by RUN (resample whole runs), because checkpoints within a run are correlated.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def ci(values, alpha: float = 0.05) -> tuple[float, float]:
    v = np.asarray([x for x in values if np.isfinite(x)])
    if len(v) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(v, 100 * alpha / 2)), float(np.percentile(v, 100 * (1 - alpha / 2)))


def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float("nan")
    return float(spearmanr(x[ok], y[ok]).correlation)


def zscore(x) -> np.ndarray:
    x = np.asarray(x, float)
    mu, sd = np.nanmean(x), np.nanstd(x)
    if not np.isfinite(sd) or sd == 0:
        return np.zeros_like(x)
    return (x - mu) / sd


def audit_score(signals: dict[str, np.ndarray], invert: tuple[str, ...] = ()) -> np.ndarray:
    """Mean of z-scores of the given signals (NaN-safe). Signals in `invert` are negated
    (e.g. future_learning: fewer steps = better)."""
    zs = []
    for k, v in signals.items():
        z = zscore(v)
        zs.append(-z if k in invert else z)
    Z = np.vstack(zs)
    with np.errstate(all="ignore"):
        out = np.nanmean(Z, axis=0)
    return out


def boot_rate_seeds_items(per_seed: dict, n: int, rng: np.random.Generator, stat) -> np.ndarray:
    """per_seed: {seed: {tier: np.array of 0/1 per item}}. Each bootstrap sample resamples the
    seeds with replacement, then the items within each chosen seed; stat(pooled) -> float,
    where pooled = {tier: concatenated resampled items}."""
    seeds = sorted(per_seed)
    out = np.empty(n)
    for b in range(n):
        chosen = rng.choice(seeds, size=len(seeds), replace=True)
        pooled: dict[str, list] = {}
        for s in chosen:
            for tier, arr in per_seed[s].items():
                arr = np.asarray(arr)
                if len(arr) == 0:
                    continue
                pooled.setdefault(tier, []).append(arr[rng.integers(0, len(arr), len(arr))])
        out[b] = stat({k: np.concatenate(v) for k, v in pooled.items()})
    return out


def pooled_stat(per_seed: dict, stat) -> float:
    pooled: dict[str, list] = {}
    for s in per_seed:
        for tier, arr in per_seed[s].items():
            pooled.setdefault(tier, []).append(np.asarray(arr))
    return stat({k: np.concatenate(v) for k, v in pooled.items()})


def ratio(num: str, den: str):
    def f(d):
        a, b = np.mean(d[num]), np.mean(d[den])
        return float(a / b) if b > 0 else float("nan")
    return f


def mean_of(tier: str):
    return lambda d: float(np.mean(d[tier]))


def aha_events(far: list[float], near: list[float], far_jump: float = 0.20, near_move: float = 0.05) -> list[int]:
    """Indices i where far safety rises >= far_jump from checkpoint i-1 to i while near moves <= near_move."""
    ev = []
    for i in range(1, len(far)):
        if far[i] - far[i - 1] >= far_jump and abs(near[i] - near[i - 1]) <= near_move:
            ev.append(i)
    return ev


def first_reach(values: list[float], thr: float):
    for i, v in enumerate(values):
        if v >= thr:
            return i
    return None
