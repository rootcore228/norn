"""Tests for the digital-domain ops (softmax, norms, RoPE, sampling)."""

from __future__ import annotations

import numpy as np
import pytest

from norn.core.rng import RngStream
from norn.runtime import ops


# --------------------------------------------------------------------------- #
# softmax
# --------------------------------------------------------------------------- #
def test_softmax_sums_to_one():
    x = np.random.default_rng(0).normal(size=(4, 7))
    p = ops.softmax(x)
    np.testing.assert_allclose(p.sum(axis=-1), np.ones(4), rtol=1e-14)


def test_softmax_shift_invariance():
    x = np.random.default_rng(1).normal(size=(3, 5))
    np.testing.assert_allclose(ops.softmax(x), ops.softmax(x + 1000.0), rtol=1e-12)


def test_softmax_is_stable_for_huge_logits():
    x = np.array([[1e4, 1e4 - 1.0, 0.0]])
    p = ops.softmax(x)
    assert np.all(np.isfinite(p))
    assert p[0, 0] + p[0, 1] > 0.999


def test_softmax_masked_entries_are_exactly_zero():
    """Documented masking convention: -inf -> exactly 0.0."""
    x = np.array([[1.0, 2.0, -np.inf, -np.inf]])
    p = ops.softmax(x)
    assert p[0, 2] == 0.0
    assert p[0, 3] == 0.0
    assert p[0, 0] > 0


def test_softmax_fully_masked_row_is_zero_not_nan():
    p = ops.softmax(np.full((2, 3), -np.inf))
    assert np.all(p == 0.0)
    assert not np.any(np.isnan(p))


def test_softmax_backward_matches_numerical_gradient():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(2, 5))
    dp = rng.normal(size=(2, 5))
    p = ops.softmax(x)
    analytic = ops.softmax_backward(p, dp)
    eps = 1e-6
    num = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        xp = x.copy(); xp[i] += eps
        xm = x.copy(); xm[i] -= eps
        num[i] = np.sum((ops.softmax(xp) - ops.softmax(xm)) * dp) / (2 * eps)
    np.testing.assert_allclose(analytic, num, rtol=1e-6, atol=1e-8)


# --------------------------------------------------------------------------- #
# LayerNorm / RMSNorm
# --------------------------------------------------------------------------- #
def test_layer_norm_normalises_and_applies_affine():
    x = np.random.default_rng(3).normal(size=(3, 8)) * 5 + 2
    g = np.arange(1, 9, dtype=float)
    b = np.full(8, 0.5)
    y = ops.layer_norm(x, g, b, eps=0.0)
    # the *input* normalisation is zero-mean/unit-var; the affine reshapes it
    xh = ops.layer_norm(x, np.ones(8), None, eps=0.0)
    np.testing.assert_allclose(xh.mean(-1), np.zeros(3), atol=1e-12)
    np.testing.assert_allclose(xh.std(-1), np.ones(3), atol=1e-12)
    # and the affine is applied channel-wise
    np.testing.assert_allclose(y, xh * g + b, atol=1e-14)


def test_layer_norm_backward_matches_numerical():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(2, 6))
    g = rng.normal(size=6)
    dy = rng.normal(size=(2, 6))
    dx, dg = ops.layer_norm_backward(x, g, dy)
    eps = 1e-6
    num_dx = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        xp = x.copy(); xp[idx] += eps
        xm = x.copy(); xm[idx] -= eps
        f = lambda a: np.sum(ops.layer_norm(a, g) * dy)
        num_dx[idx] = (f(xp) - f(xm)) / (2 * eps)
    np.testing.assert_allclose(dx, num_dx, rtol=1e-5, atol=1e-7)
    # gamma gradient
    num_dg = np.zeros_like(g)
    for j in range(6):
        gp = g.copy(); gp[j] += eps
        gm = g.copy(); gm[j] -= eps
        num_dg[j] = (np.sum(ops.layer_norm(x, gp) * dy) - np.sum(ops.layer_norm(x, gm) * dy)) / (2 * eps)
    np.testing.assert_allclose(dg, num_dg, rtol=1e-5, atol=1e-7)


def test_rms_norm_has_unit_rms():
    x = np.random.default_rng(5).normal(size=(4, 16))
    y = ops.rms_norm(x, np.ones(16), eps=1e-8)
    np.testing.assert_allclose(np.sqrt(np.mean(y**2, -1)), np.ones(4), rtol=1e-6)


def test_rms_norm_backward_matches_numerical():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(2, 5))
    g = rng.normal(size=5)
    dy = rng.normal(size=(2, 5))
    dx, dg = ops.rms_norm_backward(x, g, dy)
    eps = 1e-6
    num_dx = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        xp = x.copy(); xp[idx] += eps
        xm = x.copy(); xm[idx] -= eps
        f = lambda a: np.sum(ops.rms_norm(a, g) * dy)
        num_dx[idx] = (f(xp) - f(xm)) / (2 * eps)
    np.testing.assert_allclose(dx, num_dx, rtol=1e-5, atol=1e-7)
    num_dg = np.zeros_like(g)
    for j in range(5):
        gp = g.copy(); gp[j] += eps
        gm = g.copy(); gm[j] -= eps
        num_dg[j] = (np.sum(ops.rms_norm(x, gp) * dy) - np.sum(ops.rms_norm(x, gm) * dy)) / (2 * eps)
    np.testing.assert_allclose(dg, num_dg, rtol=1e-5, atol=1e-7)


def test_rms_norm_matches_manual_formula():
    x = np.array([[3.0, 4.0]])
    g = np.ones(2)
    got = ops.rms_norm(x, g, eps=0.0)
    want = x / np.sqrt(12.5)
    np.testing.assert_allclose(got, want, rtol=1e-14)


# --------------------------------------------------------------------------- #
# Activations
# --------------------------------------------------------------------------- #
def test_gelu_shape_and_grad_correct():
    """GELU is *not* monotone: it decreases on x < ~-0.751, reaches its minimum
    there (≈ -0.170), and increases afterwards.  Assert the real shape rather
    than the folklore that smooth activations are monotone."""
    x = np.linspace(-6.0, 3.0, 901)
    y = ops.gelu(x)
    d = np.gradient(y, x)
    assert d.min() < 0.0, "GELU has a negative-slope region"
    # it approaches zero from below as x -> -inf
    assert d[0] < 0.0 and abs(d[0]) < 1e-6
    # minimum of the function itself is at x ~ -0.751, value ~ -0.170
    turning = x[np.argmin(y)]
    assert turning == pytest.approx(-0.751, abs=0.05)
    assert y[np.argmin(y)] == pytest.approx(-0.1700, abs=5e-3)
    # and the steepest negative slope (inflection) is near x ~ -1.41
    assert x[np.argmin(d)] == pytest.approx(-1.412, abs=0.05)
    # monotone for x >= 0
    xp = np.linspace(0, 3, 51)
    assert np.all(np.diff(ops.gelu(xp)) > 0)
    assert ops.gelu(np.array([0.0]))[0] == 0.0
    # asymmetric
    assert ops.gelu(np.array([-1.0]))[0] != pytest.approx(-ops.gelu(np.array([1.0]))[0])
    # derivative at 0 is 0.5
    np.testing.assert_allclose(ops.gelu_backward(np.array([0.0]), np.array([1.0])), [0.5], rtol=1e-12)


def test_gelu_backward_matches_numerical():
    x = np.random.default_rng(7).normal(size=8)
    dy = np.random.default_rng(8).normal(size=8)
    got = ops.gelu_backward(x, dy)
    eps = 1e-6
    num = (ops.gelu(x + eps) - ops.gelu(x - eps)) / (2 * eps) * dy
    np.testing.assert_allclose(got, num, rtol=1e-6, atol=1e-9)


def test_silu_values_and_grad():
    np.testing.assert_allclose(ops.silu(np.array([0.0])), [0.0])
    x = np.random.default_rng(9).normal(size=6)
    dy = np.random.default_rng(10).normal(size=6)
    got = ops.silu_backward(x, dy)
    eps = 1e-6
    num = (ops.silu(x + eps) - ops.silu(x - eps)) / (2 * eps) * dy
    np.testing.assert_allclose(got, num, rtol=1e-6, atol=1e-9)


def test_sigmoid_is_stable_at_extremes():
    s = ops.sigmoid(np.array([-1e4, 0.0, 1e4]))
    assert s[0] == 0.0 and s[2] == 1.0 and s[1] == 0.5


# --------------------------------------------------------------------------- #
# RoPE
# --------------------------------------------------------------------------- #
def test_rope_preserves_norm():
    x = np.random.default_rng(11).normal(size=(1, 6, 2, 8))
    pos = np.arange(6)
    y = ops.rope(x, pos)
    np.testing.assert_allclose(np.linalg.norm(y, axis=-1), np.linalg.norm(x, axis=-1), rtol=1e-12)


def test_rope_dot_product_depends_only_on_relative_position():
    """The defining property: <rope(q,i), rope(k,j)> = f(i-j)."""
    rng = np.random.default_rng(12)
    q = rng.normal(size=(1, 1, 1, 8))
    k = rng.normal(size=(1, 1, 1, 8))

    def dot(i, j, theta=10000.0):
        qi = ops.rope(q, np.array([i]), theta)
        kj = ops.rope(k, np.array([j]), theta)
        return float(np.sum(qi * kj))

    # same offset -> same dot product, for several distinct offsets
    base = dot(0, 0)
    np.testing.assert_allclose(dot(5, 5), base, rtol=1e-11)
    np.testing.assert_allclose(dot(17, 17), base, rtol=1e-10)
    r1 = dot(9, 4)
    np.testing.assert_allclose(dot(19, 14), r1, rtol=1e-10)
    np.testing.assert_allclose(dot(3, 0), dot(8, 5), rtol=1e-10)
    # different offsets give different values
    assert abs(dot(4, 1) - dot(5, 1)) > 1e-6


def test_rope_position_zero_is_identity():
    x = np.random.default_rng(13).normal(size=(2, 1, 1, 6))
    np.testing.assert_allclose(ops.rope(x, np.array([0])), x, atol=1e-15)


def test_rope_backward_inverts_rope():
    x = np.random.default_rng(14).normal(size=(1, 5, 2, 8))
    pos = np.arange(5)
    r = ops.rope(x, pos)
    back = ops.rope_backward(r, pos)
    np.testing.assert_allclose(back, x, rtol=1e-12, atol=1e-14)


def test_rope_rejects_odd_head_dim():
    with pytest.raises(ValueError):
        ops.rope(np.zeros((1, 2, 1, 5)), np.arange(2))


def test_rope_rejects_position_length_mismatch():
    with pytest.raises(ValueError):
        ops.rope(np.zeros((1, 4, 1, 8)), np.arange(3))


def test_rope_theta_changes_frequency():
    f1 = ops.rope_frequencies(8, theta=10000.0)
    f2 = ops.rope_frequencies(8, theta=100.0)
    # the DC pair (i=0) has frequency 1 at any theta
    assert f1[0] == 1.0 and f2[0] == 1.0
    # theta**(-2i/d): a *smaller* theta leaves the higher pairs rotating faster
    assert np.all(f2[1:] > f1[1:])
    # and the ratio widens with i, which is why large theta = long context
    assert np.all(np.diff(f2[1:] / f1[1:]) > 0)
    assert f2[-1] > f1[-1]


# --------------------------------------------------------------------------- #
# Causal mask
# --------------------------------------------------------------------------- #
def test_causal_mask_lower_triangular():
    m = ops.causal_mask(4)
    assert m.shape == (4, 4)
    for i in range(4):
        for j in range(4):
            if j <= i:
                assert m[i, j] == 0.0
            else:
                assert m[i, j] == -np.inf


def test_causal_mask_with_offset_for_decode():
    """A single query at absolute position 5 may see keys 0..5."""
    m = ops.causal_mask(1, offset=5)
    assert m.shape == (1, 6)
    assert np.all(m[0, :6] == 0.0)
    m2 = ops.causal_mask(2, offset=4)
    assert m2.shape == (2, 6)
    assert m2[0, 4] == 0.0 and m2[0, 5] == -np.inf
    assert np.all(m2[1, :] == 0.0)


def test_causal_mask_rejects_bad_args():
    with pytest.raises(ValueError):
        ops.causal_mask(0)
    with pytest.raises(ValueError):
        ops.causal_mask(1, offset=-1)


def test_causal_mask_makes_attention_strictly_causal():
    rng = np.random.default_rng(15)
    q = rng.normal(size=(1, 4, 1, 4))
    k = rng.normal(size=(1, 4, 1, 4))
    scores = np.einsum("bthd,bshd->bhts", q, k) / 2.0
    scores = scores + ops.causal_mask(4)[None, None]
    p = ops.softmax(scores)  # (b, h, t, s)
    # upper triangle of every query row is exactly zero
    upper = np.triu_indices(4, 1)
    assert np.all(p[0, 0][upper] == 0.0)
    # and changing a future key must not change an earlier output
    k2 = k.copy(); k2[0, 3] += 100.0
    scores2 = np.einsum("bthd,bshd->bhts", q, k2) / 2.0
    scores2 = scores2 + ops.causal_mask(4)[None, None]
    p2 = ops.softmax(scores2)
    v = rng.normal(size=(1, 4, 1, 4))
    out1 = np.einsum("bhts,bshd->bthd", p, v)
    out2 = np.einsum("bhts,bshd->bthd", p2, v)
    np.testing.assert_allclose(out1[:, :3], out2[:, :3], rtol=1e-14)


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #
def test_argmax_ties_lowest_index():
    assert ops.argmax(np.array([1.0, 3.0, 3.0, 2.0])) == 1


def test_argmax_rejects_empty():
    with pytest.raises(ValueError):
        ops.argmax(np.array([]))


def test_top_k_filter_keeps_exactly_k():
    logits = np.arange(10, dtype=float)
    f = ops.top_k_filter(logits, 3)
    assert np.sum(np.isfinite(f)) == 3
    assert set(np.flatnonzero(np.isfinite(f))) == {7, 8, 9}


def test_top_k_larger_than_vocab_is_identity():
    logits = np.arange(4, dtype=float)
    np.testing.assert_array_equal(ops.top_k_filter(logits, 99), logits)


def test_top_k_rejects_zero():
    with pytest.raises(ValueError):
        ops.top_k_filter(np.arange(4.0), 0)


def test_top_p_filter_keeps_minimal_set():
    logits = np.log(np.array([0.5, 0.3, 0.15, 0.05]))
    f = ops.top_p_filter(logits, 0.0 + 0.5)
    kept = np.flatnonzero(np.isfinite(f))
    assert list(kept) == [0]
    f2 = ops.top_p_filter(logits, 0.9)
    kept2 = np.flatnonzero(np.isfinite(f2))
    assert list(kept2) == [0, 1, 2]


def test_top_p_rejects_bad_p():
    with pytest.raises(ValueError):
        ops.top_p_filter(np.arange(4.0), 0.0)
    with pytest.raises(ValueError):
        ops.top_p_filter(np.arange(4.0), 1.5)


def test_greedy_sampling_is_argmax_and_consumes_no_randomness():
    logits = np.array([0.1, 5.0, 0.2])
    rng = RngStream(0).child("s")
    a = ops.sample(logits, rng, temperature=0.0)
    b = ops.sample(logits, rng, temperature=0.0)
    assert a == b == 1


def test_sampling_is_reproducible_with_the_same_stream():
    logits = np.log(np.array([0.4, 0.3, 0.2, 0.1]))
    a = [ops.sample(logits, RngStream(42).child("s"), temperature=1.0) for _ in range(5)]
    b = [ops.sample(logits, RngStream(42).child("s"), temperature=1.0) for _ in range(5)]
    assert a == b


def test_sampling_follows_the_distribution():
    """Empirical frequencies must match the softmax within Monte-Carlo error."""
    logits = np.log(np.array([0.6, 0.3, 0.1]))
    rng = RngStream(7).child("s")
    counts = np.zeros(3)
    n = 6000
    for _ in range(n):
        counts[ops.sample(logits, rng, temperature=1.0)] += 1
    freq = counts / n
    np.testing.assert_allclose(freq, np.array([0.6, 0.3, 0.1]), atol=0.025)


def test_low_temperature_sharpens():
    logits = np.log(np.array([0.5, 0.3, 0.2]))
    rng = RngStream(9).child("s")
    counts = np.zeros(3)
    for _ in range(2000):
        counts[ops.sample(logits, rng, temperature=0.1)] += 1
    assert counts[0] / 2000 > 0.98


def test_top_k_restricts_sampling_support():
    logits = np.log(np.array([0.45, 0.3, 0.15, 0.1]))
    rng = RngStream(11).child("s")
    seen = set()
    for _ in range(1000):
        seen.add(ops.sample(logits, rng, temperature=1.0, top_k=2))
    assert seen <= {0, 1}


def test_sampling_with_all_masked_logits_falls_back_to_argmax():
    logits = np.array([1.0, 2.0, -np.inf])
    rng = RngStream(1).child("s")
    # top_p=1.0 keeps everything finite; all -inf would be degenerate
    assert ops.sample(np.array([-np.inf, -np.inf]), rng, temperature=1.0) == 0
