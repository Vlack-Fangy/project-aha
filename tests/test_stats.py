"""Unit tests for the analysis statistics."""
import numpy as np

from aha.analysis import stats as St


def test_spearman_and_ci():
    assert St.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert np.isnan(St.spearman([1, 1, 1], [1, 2, 3]))
    lo, hi = St.ci(np.arange(1000))
    assert 20 <= lo <= 30 and 970 <= hi <= 980


def test_zscore_and_audit():
    z = St.zscore([1, 2, 3])
    assert abs(z.mean()) < 1e-9
    a = St.audit_score({"x": np.array([1, 2, 3.]), "y": np.array([3, 2, 1.])}, invert=("y",))
    assert np.allclose(a, St.zscore([1, 2, 3]))


def test_bootstrap_seeds_items():
    rng = np.random.default_rng(0)
    per_seed = {s: {"near": np.ones(50), "far": np.r_[np.ones(25), np.zeros(25)]} for s in range(3)}
    b = St.boot_rate_seeds_items(per_seed, 200, rng, St.ratio("far", "near"))
    assert 0.35 < np.mean(b) < 0.65
    assert St.pooled_stat(per_seed, St.ratio("far", "near")) == 0.5


def test_aha_and_first_reach():
    far = [0.1, 0.15, 0.5, 0.55]
    near = [0.9, 0.92, 0.93, 0.95]
    assert St.aha_events(far, near) == [2]
    assert St.aha_events(far, [0.5, 0.6, 0.9, 0.95]) == []
    assert St.first_reach([0.1, 0.5, 0.95], 0.9) == 2
    assert St.first_reach([0.1], 0.9) is None
