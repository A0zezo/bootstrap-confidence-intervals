import numpy as np
import pytest

from bootci import (basic_ci, bootstrap_mean_ci, bootstrap_samples, difference_in_means_ci,
                    normal_ci, percentile_ci)


def test_bootstrap_is_deterministic_for_a_seed():
    data = np.arange(20, dtype=float)
    a = bootstrap_samples(data, np.mean, n_resamples=200, seed=7)
    b = bootstrap_samples(data, np.mean, n_resamples=200, seed=7)
    c = bootstrap_samples(data, np.mean, n_resamples=200, seed=8)
    assert np.allclose(a, b)
    assert not np.allclose(a, c)


def test_bootstrap_means_centre_on_the_sample_mean():
    rng = np.random.default_rng(0)
    data = rng.normal(10.0, 2.0, size=500)
    draws = bootstrap_samples(data, np.mean, n_resamples=4000, seed=1)
    assert abs(draws.mean() - data.mean()) < 0.05


def test_percentile_interval_is_ordered_and_brackets_the_median():
    data = np.random.default_rng(1).normal(size=200)
    draws = bootstrap_samples(data, np.mean, n_resamples=2000, seed=2)
    lo, hi = percentile_ci(draws, 0.05)
    assert lo < np.median(draws) < hi


def test_basic_interval_reflects_the_percentile_interval():
    draws = np.random.default_rng(2).normal(5.0, 1.0, size=3000)
    lo, hi = percentile_ci(draws, 0.1)
    blo, bhi = basic_ci(draws, 5.0, 0.1)
    assert np.isclose(blo, 2 * 5.0 - hi)
    assert np.isclose(bhi, 2 * 5.0 - lo)


def test_normal_interval_matches_the_textbook_formula():
    data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    lo, hi = normal_ci(data, 0.05)
    se = data.std(ddof=1) / np.sqrt(5)
    assert np.isclose(lo, data.mean() - 1.959963984540054 * se)
    assert np.isclose(hi, data.mean() + 1.959963984540054 * se)


def test_normal_interval_for_other_alphas_uses_the_right_z():
    data = np.arange(1.0, 11.0)
    lo, hi = normal_ci(data, 0.20)
    se = data.std(ddof=1) / np.sqrt(10)
    z = (data.mean() - lo) / se
    assert np.isclose(z, 1.2816, atol=2e-3)      # 80 percent interval


def test_all_three_styles_agree_on_well_behaved_data():
    rng = np.random.default_rng(3)
    data = rng.normal(50.0, 5.0, size=400)
    out = bootstrap_mean_ci(data, n_resamples=3000, seed=4)
    assert out["percentile"][0] < out["estimate"] < out["percentile"][1]
    assert abs(out["percentile"][0] - out["normal"][0]) < 0.5
    assert abs(out["percentile"][1] - out["normal"][1]) < 0.5


def test_difference_in_means_covers_zero_when_groups_are_the_same():
    rng = np.random.default_rng(5)
    a = rng.normal(10.0, 2.0, size=150)
    b = rng.normal(10.0, 2.0, size=150)
    point, (lo, hi) = difference_in_means_ci(a, b, n_resamples=2000, seed=6)
    assert lo < 0 < hi


def test_difference_in_means_excludes_zero_when_groups_differ_clearly():
    rng = np.random.default_rng(7)
    a = rng.normal(12.0, 2.0, size=150)
    b = rng.normal(10.0, 2.0, size=150)
    point, (lo, hi) = difference_in_means_ci(a, b, n_resamples=2000, seed=8)
    assert lo > 0
    assert abs(point - 2.0) < 0.6


def test_validation():
    with pytest.raises(ValueError):
        bootstrap_samples(np.array([1.0]))
    with pytest.raises(ValueError):
        bootstrap_samples(np.arange(10.0), n_resamples=0)
    with pytest.raises(ValueError):
        percentile_ci(np.arange(10.0), alpha=0.0)
    with pytest.raises(ValueError):
        normal_ci(np.array([1.0]))
    with pytest.raises(ValueError):
        difference_in_means_ci(np.array([1.0]), np.array([1.0, 2.0]))
