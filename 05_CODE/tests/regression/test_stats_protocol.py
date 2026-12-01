"""Tests for the statistical protocol itself.

A verification suite is only as trustworthy as the statistics it reports.  These
tests check the machinery in `tests/regression/stats.py` against published
values and against properties that must hold for any correct implementation.

The most important test here is
`test_single_seed_is_refused_as_conclusive`: the whole point of the protocol is
that one run is not a result.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tests.regression.stats import (
    bootstrap_ci,
    mean_ci,
    run_multiseed,
    student_t_ppf,
    student_t_sf,
    summarize,
    welch_t_test,
)


# --------------------------------------------------------------------------- #
# Student-t against published tables
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "df,q,expected",
    [
        # two-sided 95% critical values, standard tables
        (1, 0.975, 12.7062),
        (2, 0.975, 4.3027),
        (5, 0.975, 2.5706),
        (10, 0.975, 2.2281),
        (30, 0.975, 2.0423),
        (100, 0.975, 1.9840),
        (1000, 0.975, 1.9623),
        # 99.5%
        (1, 0.995, 63.6567),
        (10, 0.995, 3.1693),
        (30, 0.995, 2.7500),
    ],
)
def test_student_t_quantile_matches_published_tables(df: int, q: float, expected: float) -> None:
    """Known critical values.  A wrong tail probability invalidates every CI."""
    assert student_t_ppf(q, df) == pytest.approx(expected, abs=2e-3)


def test_student_t_sf_inverts_the_quantile() -> None:
    for df in (1, 3, 10, 50):
        for q in (0.9, 0.95, 0.975, 0.995):
            t = student_t_ppf(q, df)
            # sf returns the two-sided tail, so P(|T|>t) = 2(1-q)
            assert student_t_sf(t, df) == pytest.approx(2 * (1 - q), abs=1e-9)


def test_student_t_approaches_normal_for_large_df() -> None:
    """t_{inf} is standard normal; 1.96 at 97.5%."""
    assert student_t_ppf(0.975, 1e7) == pytest.approx(1.95996, abs=1e-3)


def test_student_t_rejects_bad_df() -> None:
    with pytest.raises(ValueError):
        student_t_sf(1.0, 0)
    with pytest.raises(ValueError):
        student_t_sf(1.0, -3)


# --------------------------------------------------------------------------- #
# Welch's t-test
# --------------------------------------------------------------------------- #
def test_welch_equal_samples_gives_t_zero() -> None:
    a = np.array([1.0, 2.0, 3.0, 4.0])
    r = welch_t_test(a, a.copy())
    assert r.t == pytest.approx(0.0)
    assert r.p_value == pytest.approx(1.0)
    assert not r.significant()


def test_welch_detects_a_clear_difference() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(10.0, 0.1, size=20)
    b = rng.normal(1.0, 0.1, size=20)
    r = welch_t_test(a, b)
    assert r.significant(1e-6)
    assert r.diff > 0


def test_welch_does_not_assume_equal_variance() -> None:
    """Welch must differ from Student's pooled t when variances are very unequal."""
    a = np.array([1.0, 1.0, 1.0, 1.001])
    b = np.array([1.0, 40.0, 1.0, 40.0])
    r = welch_t_test(a, b)
    # Welch-Satterthwaite df must be small here, not n_a+n_b-2 = 6
    assert r.df < 6.0


def test_welch_matches_a_hand_computation() -> None:
    """Compute t and df by hand from the definitions and compare."""
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = np.array([2.0, 4.0, 6.0])
    na, nb = len(a), len(b)
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se2 = va / na + vb / nb
    t = (ma - mb) / np.sqrt(se2)
    df = se2**2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    r = welch_t_test(a, b)
    assert r.t == pytest.approx(t, rel=1e-12)
    assert r.df == pytest.approx(df, rel=1e-12)


def test_welch_rejects_single_observation() -> None:
    with pytest.raises(ValueError, match="n>=2"):
        welch_t_test([1.0], [2.0, 3.0])


def test_welch_handles_constant_samples() -> None:
    r = welch_t_test([1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
    assert r.p_value == pytest.approx(1.0)
    r2 = welch_t_test([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])
    assert r2.p_value == 0.0


def test_welch_rejects_nonfinite() -> None:
    with pytest.raises(ValueError):
        welch_t_test([1.0, np.nan, 3.0], [1.0, 2.0])


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #
def test_bootstrap_ci_brackets_the_mean() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(5.0, 1.0, size=200)
    lo, hi = bootstrap_ci(x, n_boot=4000, seed=0)
    assert lo < x.mean() < hi
    assert hi - lo < 1.0  # tight for n=200, sd=1


def test_bootstrap_ci_is_reproducible() -> None:
    x = np.random.default_rng(2).normal(size=50)
    a = bootstrap_ci(x, n_boot=2000, seed=7)
    b = bootstrap_ci(x, n_boot=2000, seed=7)
    assert a == b


def test_bootstrap_ci_widens_with_fewer_samples() -> None:
    rng = np.random.default_rng(3)
    big = rng.normal(size=500)
    small = rng.normal(size=10)
    lo_b, hi_b = bootstrap_ci(big, n_boot=3000, seed=0)
    lo_s, hi_s = bootstrap_ci(small, n_boot=3000, seed=0)
    assert (hi_s - lo_s) > (hi_b - lo_b)


def test_bootstrap_rejects_tiny_samples() -> None:
    with pytest.raises(ValueError):
        bootstrap_ci([1.0])


# --------------------------------------------------------------------------- #
# The protocol's refusal to be conclusive on one seed
# --------------------------------------------------------------------------- #
def test_single_seed_is_refused_as_conclusive() -> None:
    """THE core guarantee: one run is never reported as a result."""
    s = summarize([42.0], "one_run")
    assert s.n_seeds == 1
    assert s.conclusive is False
    assert s.strength == "none"
    with pytest.raises(ValueError, match="single-seed"):
        s.assert_conclusive()


def test_single_seed_ci_is_flagged_as_none() -> None:
    s = summarize([42.0])
    assert s.ci_method == "none"
    assert s.ci_low == s.ci_high == 42.0


def test_mean_ci_refuses_a_single_value() -> None:
    with pytest.raises(ValueError, match=">= 2 seeds"):
        mean_ci([1.0])


def test_multi_seed_conclusive_with_enough_seeds() -> None:
    s = summarize([1.0, 2.0, 3.0, 4.0, 5.0], "five")
    assert s.conclusive
    assert s.strength == "ok"
    assert s.assert_conclusive() is s


def test_summary_reports_seed_count_and_interval_width() -> None:
    vals = [10.0, 10.2, 9.9, 10.1, 10.05]
    s = summarize(vals, "x")
    assert s.n_seeds == 5
    assert s.ci_low < s.mean < s.ci_high
    assert s.ci_halfwidth > 0
    d = s.as_dict()
    for k in ("n_seeds", "mean", "ci95_low", "ci95_high", "conclusive", "strength"):
        assert k in d


def test_summary_rejects_nonfinite() -> None:
    with pytest.raises(ValueError):
        summarize([1.0, np.inf])


# --------------------------------------------------------------------------- #
# Multi-seed runner
# --------------------------------------------------------------------------- #
def test_multiseed_runner_collects_metrics() -> None:
    def fn(seed: int):
        return {"sqnr": 30.0 + seed, "loss": 1.0 / (seed + 1)}

    res = run_multiseed(fn, [0, 1, 2, 3])
    assert res.n_seeds == 4
    assert "sqnr" in res.summaries
    assert res.summaries["sqnr"].mean == pytest.approx(31.5)
    assert res.summaries["sqnr"].n_seeds == 4


def test_multiseed_runner_supports_scalar_return() -> None:
    res = run_multiseed(lambda s: float(s * s), [1, 2, 3])
    assert res.summaries["value"].mean == pytest.approx((1 + 4 + 9) / 3)


def test_multiseed_runner_records_and_reraises_failures() -> None:
    def fn(seed: int):
        if seed == 2:
            raise RuntimeError("boom")
        return {"x": float(seed)}

    with pytest.raises(RuntimeError, match="seed 2"):
        run_multiseed(fn, [0, 1, 2, 3])
    res = run_multiseed(fn, [0, 1, 2, 3], strict=False)
    assert len(res.errors) == 1
    assert res.summaries["x"].n_seeds == 3


def test_multiseed_runner_requires_seeds() -> None:
    with pytest.raises(ValueError):
        run_multiseed(lambda s: 0.0, [])


# --------------------------------------------------------------------------- #
# Properties a correct CI must have
# --------------------------------------------------------------------------- #
def test_ci_covers_the_true_mean_at_roughly_the_nominal_rate() -> None:
    """A 95% CI must cover the true mean about 95% of the time.

    This is a calibration test of the *statistic*, not of any simulator.  We run
    400 independent experiments and require the coverage to be within a generous
    band around 0.95 — a CI that covers 60% or 100% is broken.
    """
    rng = np.random.default_rng(11)
    true_mean = 5.0
    covered = 0
    n_trials = 400
    for _ in range(n_trials):
        x = rng.normal(true_mean, 1.0, size=12)
        lo, hi, _ = mean_ci(x, method="t")
        if lo <= true_mean <= hi:
            covered += 1
    rate = covered / n_trials
    assert 0.88 < rate < 0.99, f"t-CI coverage {rate:.3f} is not ~0.95"


def test_ci_narrows_as_sqrt_n() -> None:
    """Width scales as 1/sqrt(n): 4x the samples halves the interval."""
    rng = np.random.default_rng(12)
    base = rng.normal(size=2000)
    _, w1 = None, None
    lo1, hi1, _ = mean_ci(base[:250], method="t")
    lo2, hi2, _ = mean_ci(base[:1000], method="t")
    ratio = (hi2 - lo2) / (hi1 - lo1)
    assert ratio == pytest.approx(0.5, abs=0.08)


def test_bootstrap_and_t_agree_for_large_n() -> None:
    """Two independent CI methods must agree when the sample is large."""
    x = np.random.default_rng(13).normal(3.0, 2.0, size=500)
    lo_t, hi_t, _ = mean_ci(x, method="t")
    lo_b, hi_b = bootstrap_ci(x, n_boot=5000, seed=0)
    assert abs((hi_t - lo_t) - (hi_b - lo_b)) < 0.15 * (hi_t - lo_t)
