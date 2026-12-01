"""Contract-uniformity tests for the oracle.

The oracle is the metric by which everything else is judged, so its *conventions*
must be pinned down by tests: orientation, scaling, zero handling, and the
behaviour of per-K activation scales (which cannot be folded into a per-N weight
scale).  If any of these drift, every downstream accuracy number silently moves.
"""

from __future__ import annotations

import numpy as np
import pytest

from simulator.mathematical import (
    ReferenceBackend,
    affine_quantize_ref,
    affine_reference,
    exact_int_linear,
)
from norn.core.contracts import LayerShape, MatVecRequest


def test_affine_reference_orientation_matches_torch() -> None:
    """y = x @ W.T, with W shaped (N, K)."""
    x = np.array([[1.0, 2.0, 3.0]])
    w = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # (N=2, K=3)
    y = affine_reference(x, w)
    np.testing.assert_allclose(y, np.array([[1.0, 2.0]]))


def test_affine_reference_bias_broadcast() -> None:
    x = np.ones((4, 3))
    w = np.ones((2, 3))
    b = np.array([0.5, -1.5])
    y = affine_reference(x, w, b)
    np.testing.assert_allclose(y, np.array([[3.5, 1.5]] * 4))


def test_quantize_ref_roundtrip_error_within_half_step() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(16, 32))
    for bits in (4, 8):
        codes, scale = affine_quantize_ref(x, bits)
        qmax = 2 ** (bits - 1) - 1
        assert np.abs(codes).max() <= qmax
        err = np.abs(codes * scale - x)
        assert err.max() <= scale / 2 + 1e-12, f"bits={bits} err={err.max()} step={scale}"


def test_quantize_ref_zero_tensor() -> None:
    codes, scale = affine_quantize_ref(np.zeros((4, 4)), 8)
    assert scale == 1.0
    assert np.count_nonzero(codes) == 0


def test_quantize_ref_per_axis() -> None:
    x = np.array([[1.0, -1.0], [4.0, -4.0]])
    codes, scale = affine_quantize_ref(x, 4, axis=0)
    assert scale.shape == (2, 1)
    # row 0 max 1.0 -> scale 1/7; row 1 max 4.0 -> scale 4/7
    np.testing.assert_allclose(scale, np.array([[1 / 7], [4 / 7]]))
    np.testing.assert_array_equal(codes, np.array([[7, -7], [7, -7]], dtype=np.int32))


def test_exact_int_linear_equals_dequantised_matmul_pertensor() -> None:
    rng = np.random.default_rng(11)
    x = rng.integers(-7, 8, size=(3, 5)).astype(np.int32)
    w = rng.integers(-7, 8, size=(4, 5)).astype(np.int32)
    sx, sw = 0.25, 0.5
    got = exact_int_linear(x, w, sx, sw)
    want = (x.astype(np.float64) * sx) @ (w.astype(np.float64) * sw).T
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


def test_exact_int_linear_per_channel_weight_scale() -> None:
    rng = np.random.default_rng(12)
    x = rng.integers(-3, 4, size=(2, 4)).astype(np.int32)
    w = rng.integers(-3, 4, size=(3, 4)).astype(np.int32)
    sw = np.array([0.1, 0.2, 0.3])
    got = exact_int_linear(x, w, 0.5, sw)
    want = (x * 0.5) @ (w * sw[:, None]).T
    np.testing.assert_allclose(got, want, atol=1e-12)


def test_exact_int_linear_per_k_activation_scale_is_not_foldable() -> None:
    """A per-K activation scale must be applied *inside* the sum.

    Folding it into the per-output scale would be wrong; this test pins the
    correct semantics so a hardware shortcut can be shown to lose accuracy.
    """
    rng = np.random.default_rng(13)
    x = rng.integers(-3, 4, size=(2, 4)).astype(np.int32)
    w = rng.integers(-3, 4, size=(3, 4)).astype(np.int32)
    sx = np.array([0.1, 0.2, 0.3, 0.4])
    got = exact_int_linear(x, w, sx, 1.0)
    want = (x * sx) @ w.T
    np.testing.assert_allclose(got, want, atol=1e-12)

    # The naive fold (use mean scale) must differ materially.
    naive = exact_int_linear(x, w, float(sx.mean()), 1.0)
    assert not np.allclose(got, naive, atol=1e-3)


def test_exact_int_linear_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        exact_int_linear(np.zeros((2, 3), dtype=np.int32), np.zeros((4, 5), dtype=np.int32), 1.0, 1.0)


def test_exact_int_linear_rejects_wrong_per_channel_length() -> None:
    with pytest.raises(ValueError):
        exact_int_linear(
            np.zeros((1, 3), dtype=np.int32), np.zeros((2, 3), dtype=np.int32), 1.0, np.array([1.0])
        )


def test_reference_backend_protocol_and_stats() -> None:
    be = ReferenceBackend()
    cfg = LayerShape("ffn_down", out_features=6, in_features=4)
    w = np.arange(24, dtype=np.float64).reshape(6, 4) / 24.0
    be.prepare(cfg, w)
    r = MatVecRequest("ffn_down", x=np.ones((5, 4)))
    y = be.linear(r)
    np.testing.assert_allclose(y, np.ones((5, 4)) @ w.T)
    s = be.stats()
    assert s.tiles.matvecs == 1
    assert s.tiles.digital_macs == 5 * 24
    assert s.tiles.analog_macs == 0
    be.reset_stats()
    assert be.stats().tiles.matvecs == 0


def test_reference_backend_rejects_wrong_weight_shape() -> None:
    be = ReferenceBackend()
    with pytest.raises(ValueError):
        be.prepare(LayerShape("x", out_features=2, in_features=3), np.zeros((3, 2)))


def test_reference_backend_unknown_layer() -> None:
    with pytest.raises(KeyError):
        ReferenceBackend().linear(MatVecRequest("nope", x=np.zeros((1, 2))))


def test_reference_backend_1d_input_is_promoted() -> None:
    be = ReferenceBackend()
    be.prepare(LayerShape("l", out_features=2, in_features=3), np.eye(2, 3))
    y = be.linear(MatVecRequest("l", x=np.array([1.0, 2.0, 3.0])))
    assert y.shape == (1, 2)


def test_backend_stats_summary_has_pj_per_mac() -> None:
    be = ReferenceBackend()
    be.prepare(LayerShape("l", out_features=4, in_features=4), np.eye(4))
    be.linear(MatVecRequest("l", x=np.ones((1, 4))))
    s = be.stats()
    s.modelled_energy_j = 1.6e-11
    summ = s.summary()
    assert summ["backend"] == "reference"
    # 16 MACs at 1.6e-11 J -> 1 pJ/MAC
    assert summ["modelled_pj_per_mac"] == pytest.approx(1.0)
