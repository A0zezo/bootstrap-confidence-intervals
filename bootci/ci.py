"""Bootstrap confidence intervals for a statistic you can compute, plus the normal approximation.

Three interval styles, all from the same resampling draws:
  * percentile  - take the alpha/2 and 1-alpha/2 quantiles of the bootstrap distribution;
  * basic       - reflect the bootstrap distribution around the point estimate;
  * normal      - point estimate +/- z * standard error, the textbook shortcut.
"""
from __future__ import annotations

import numpy as np

Z_95 = 1.959963984540054


def bootstrap_samples(data, stat_fn=np.mean, n_resamples: int = 2000, seed: int = 0):
    """Resample `data` with replacement n_resamples times and return the statistic each time."""
    data = np.asarray(data, dtype=float)
    if data.ndim != 1 or len(data) < 2:
        raise ValueError("data must be a 1-D array with at least 2 values")
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(data), size=(n_resamples, len(data)))
    return np.apply_along_axis(stat_fn, 1, data[idx])


def percentile_ci(samples, alpha: float = 0.05):
    samples = np.asarray(samples, dtype=float)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    lo, hi = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def basic_ci(samples, point_estimate: float, alpha: float = 0.05):
    lo, hi = percentile_ci(samples, alpha)
    return 2 * point_estimate - hi, 2 * point_estimate - lo


def normal_ci(data, alpha: float = 0.05, z: float | None = None):
    data = np.asarray(data, dtype=float)
    if len(data) < 2:
        raise ValueError("need at least 2 values")
    if z is None:
        z = Z_95 if abs(alpha - 0.05) < 1e-12 else float(
            np.sqrt(2) * _erfinv(1 - alpha))
    se = data.std(ddof=1) / np.sqrt(len(data))
    m = data.mean()
    return float(m - z * se), float(m + z * se)


def _erfinv(y: float) -> float:
    """Newton iteration on erf for the few alphas we care about."""
    a = 0.147
    ln = np.log(1 - y * y)
    t = 2 / (np.pi * a) + ln / 2
    x = np.sign(y) * np.sqrt(np.sqrt(t * t - ln / a) - t)
    for _ in range(3):
        err = _erf(x) - y
        x -= err / (2 / np.sqrt(np.pi) * np.exp(-x * x))
    return float(x)


def _erf(x: float) -> float:
    # Abramowitz and Stegun 7.1.26, good to about 1.5e-7
    sign = np.sign(x)
    x = abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return float(sign * y)


def bootstrap_mean_ci(data, alpha: float = 0.05, n_resamples: int = 2000, seed: int = 0):
    """All three interval styles for the mean, from one set of draws."""
    data = np.asarray(data, dtype=float)
    draws = bootstrap_samples(data, np.mean, n_resamples=n_resamples, seed=seed)
    point = float(data.mean())
    return {
        "estimate": point,
        "percentile": percentile_ci(draws, alpha),
        "basic": basic_ci(draws, point, alpha),
        "normal": normal_ci(data, alpha),
    }


def difference_in_means_ci(a, b, alpha: float = 0.05, n_resamples: int = 2000, seed: int = 0):
    """Bootstrap CI for mean(a) - mean(b) by resampling each group independently."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 2 or len(b) < 2:
        raise ValueError("each group needs at least 2 values")
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(a), size=(n_resamples, len(a)))
    ib = rng.integers(0, len(b), size=(n_resamples, len(b)))
    diffs = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    point = float(a.mean() - b.mean())
    return point, percentile_ci(diffs, alpha)
