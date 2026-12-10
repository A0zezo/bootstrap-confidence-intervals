"""How often does each interval style actually contain the true mean?"""
import numpy as np

from bootci import bootstrap_mean_ci, difference_in_means_ci

rng = np.random.default_rng(0)
TRUE_MEAN = 1.0          # mean of the exponential(1) distribution
REPLICATIONS = 300
N = 30
N_RESAMPLES = 1000

hits = {"percentile": 0, "basic": 0, "normal": 0}
widths = {"percentile": [], "basic": [], "normal": []}
for _ in range(REPLICATIONS):
    data = rng.exponential(scale=1.0, size=N)
    out = bootstrap_mean_ci(data, n_resamples=N_RESAMPLES, seed=int(rng.integers(1 << 30)))
    for style in hits:
        lo, hi = out[style]
        widths[style].append(hi - lo)
        if lo <= TRUE_MEAN <= hi:
            hits[style] += 1

print(f"skewed data (exponential, true mean {TRUE_MEAN}), n={N}, {REPLICATIONS} simulated samples")
print("nominal coverage 95 percent")
print(f"{'style':<12}{'coverage':>10}{'misses':>8}{'mean width':>12}")
for style in ("percentile", "basic", "normal"):
    print(f"{style:<12}{hits[style] / REPLICATIONS:>10.3f}{REPLICATIONS - hits[style]:>8}"
          f"{np.mean(widths[style]):>12.3f}")

print()
print("== same study on well behaved normal data (true mean 0)")
hits = {"percentile": 0, "basic": 0, "normal": 0}
for _ in range(REPLICATIONS):
    data = rng.normal(0.0, 1.0, size=N)
    out = bootstrap_mean_ci(data, n_resamples=N_RESAMPLES, seed=int(rng.integers(1 << 30)))
    for style in hits:
        lo, hi = out[style]
        if lo <= 0.0 <= hi:
            hits[style] += 1
print(f"{'style':<12}{'coverage':>10}")
for style in ("percentile", "basic", "normal"):
    print(f"{style:<12}{hits[style] / REPLICATIONS:>10.3f}")

print()
print("== difference in means, two synthetic groups")
a = rng.normal(12.0, 2.0, size=150)
b = rng.normal(10.0, 2.0, size=150)
point, (lo, hi) = difference_in_means_ci(a, b, n_resamples=4000, seed=1)
print(f"  estimate {point:.3f}, 95 percent CI [{lo:.3f}, {hi:.3f}], excludes zero: {lo > 0}")
