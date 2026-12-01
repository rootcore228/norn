"""Quantisation: roundtrip bounds, calibration strategies, grouping, edges.

These tests are the evidence behind the claims in `docs/digital_cim.md`.  Each
one states the bound it is checking and why that bound is the right one for the
modelled hardware, so a future change that silently loosens accuracy fails here.
"""

from __future__ import annotations

import numpy as np
import pytest

from norn.core.contracts import QuantSpec, QuantTensor
from norn.core.fixedpoint import saturate_int
from norn.digital.quant import (
    GroupedQuantTensor,
    QuantCalibration,
    broadcast_scale,
    cosine_similarity,
    dequantize,
    error_report,
    normalize_axis,
    quantize,
    quantize_activations,
    quantize_per_group,
    sqnr_db,
)
from simulator.mathematical.reference import affine_quantize_ref


# --------------------------------------------------------------------------- #
# Roundtrip error bounds
# --------------------------------------------------------------------------- #
def _uniform_bound(a: np.ndarray, bits: int, scale) -> float:
    """Half a quantisation step: the max error of a nearest-rounding quantiser."""
    return float(np.max(np.asarray(scale))) / 2.0


def test_per_tensor_roundtrip_within_half_step() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(32, 64))
    for bits in (4, 8, 16):
        qt = quantize(x, QuantSpec(bits))
        err = np.max(np.abs(dequantize(qt) - x))
        assert err <= _uniform_bound(x, bits, qt.scale)


def test_per_channel_roundtrip_beats_per_tensor_on_skewed_rows() -> None:
    """Rows with very different scales must not share one scale.

    Measured on the *quiet* rows: with a per-tensor scale the loud row sets the
    step for everyone, so the quiet rows collapse to zero.  Total SQNR is a poor
    metric here because it is dominated by the loud row's own signal; the honest
    statement is per-channel recovers the quiet channels entirely.
    """
    rng = np.random.default_rng(1)
    w = rng.normal(size=(16, 64))
    w[0] *= 40.0  # one output channel with a large dynamic range
    a = quantize(w, QuantSpec(4, axis=None))
    b = quantize(w, QuantSpec(4, axis=0))
    assert sqnr_db(w, b.dequantize()) > sqnr_db(w, a.dequantize())
    quiet_a = sqnr_db(w[1:], a.dequantize()[1:])
    quiet_b = sqnr_db(w[1:], b.dequantize()[1:])
    # Under a per-tensor scale the quiet rows have 1-2 distinct codes left.
    assert quiet_a < 5.0
    assert quiet_b > 15.0
    assert b.dequantize()[1:].std() > 10 * a.dequantize()[1:].std()


def test_per_tensor_scale_is_max_over_abs() -> None:
    x = np.array([[1.0, -2.0], [3.0, 0.0]])
    qt = quantize(x, QuantSpec(8))
    assert qt.scale == pytest.approx(3.0 / 127)


def test_per_channel_scale_matches_oracle_definition() -> None:
    """`quantize` must be numerically identical to the oracle's max-abs rule."""
    rng = np.random.default_rng(2)
    w = rng.normal(size=(12, 20))
    for bits in (4, 8):
        qt = quantize(w, QuantSpec(bits, axis=0))
        ref_codes, ref_scale = affine_quantize_ref(w, bits, axis=0)
        np.testing.assert_array_equal(qt.codes, ref_codes)
        np.testing.assert_allclose(np.asarray(qt.scale).ravel(), np.asarray(ref_scale).ravel())
        np.testing.assert_allclose(qt.dequantize(), np.asarray(ref_codes) * np.asarray(ref_scale))


def test_oracle_equivalence_per_tensor() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(5, 17))
    for bits in (4, 8):
        qt = quantize(x, QuantSpec(bits))
        ref_codes, ref_scale = affine_quantize_ref(x, bits, axis=None)
        np.testing.assert_array_equal(qt.codes, ref_codes)
        assert float(qt.scale) == pytest.approx(float(ref_scale))


# --------------------------------------------------------------------------- #
# Edge cases: zeros, saturation, exact representation
# --------------------------------------------------------------------------- #
def test_zero_tensor_gets_unit_scale_and_zero_codes() -> None:
    for bits in (4, 8):
        qt = quantize(np.zeros((4, 4)), QuantSpec(bits))
        assert float(qt.scale) == 1.0
        assert np.all(qt.codes == 0)
        np.testing.assert_array_equal(qt.dequantize(), np.zeros((4, 4)))


def test_zero_rows_in_per_channel_do_not_divide_by_zero() -> None:
    w = np.zeros((3, 5))
    w[1] = [0.5, -1.0, 0.0, 0.25, 0.0]
    qt = quantize(w, QuantSpec(4, axis=0))
    s = np.asarray(qt.scale)
    assert np.all(np.isfinite(s))
    assert np.all(s > 0)
    assert np.all(qt.codes[0] == 0) and np.all(qt.codes[2] == 0)


def test_saturation_at_range_edges() -> None:
    """A value beyond the calibrated range must clamp to qmax, not wrap."""
    bits = 4
    qmax = (1 << (bits - 1)) - 1
    x = np.array([[-1.0, 1.0], [100.0, -100.0]])
    qt = quantize(x, QuantSpec(bits), scale=1.0)
    assert int(qt.codes.max()) == qmax
    assert int(qt.codes.min()) == -qmax
    # The clamped values are the extremes, and never two's-complement minima.
    assert -8 not in set(qt.codes.ravel().tolist())


def test_negative_full_scale_code_is_never_emitted() -> None:
    """Contract §3: the extra two's-complement level is unused."""
    rng = np.random.default_rng(4)
    x = rng.normal(size=(64, 64))
    for bits in (2, 4, 8):
        qt = quantize(x, QuantSpec(bits))
        assert int(qt.codes.min()) >= -(1 << (bits - 1)) + 1


def test_exact_representable_input_is_lossless() -> None:
    scale = 0.25
    codes = np.array([[-7, 0, 7], [3, -3, 1]], dtype=np.int32)
    x = codes.astype(np.float64) * scale
    qt = quantize(x, QuantSpec(4), scale=scale)
    np.testing.assert_array_equal(qt.codes, codes)


def test_rounding_is_rne_not_half_away() -> None:
    """0.5*scale must round to even, matching the hardware RNE adder."""
    scale = 1.0
    x = np.array([[0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5]])
    qt = quantize(x, QuantSpec(8), scale=scale)
    np.testing.assert_array_equal(qt.codes, np.array([[0, 2, 2, 4, 0, -2, -2]], dtype=np.int32))


def test_known_int4_vectors() -> None:
    """Hand-computed INT4 vectors: the format must be exactly right."""
    # scale = 1.0 -> codes are the rounded values, clipped to [-7, 7]
    vals = np.array([[0.0, 1.0, 1.4, 1.6, -1.4, -1.6, 7.0, -7.0, 9.0, -9.0]])
    qt = quantize(vals, QuantSpec(4), scale=1.0)
    np.testing.assert_array_equal(
        qt.codes, np.array([[0, 1, 1, 2, -1, -2, 7, -7, 7, -7]], dtype=np.int32)
    )
    assert qt.spec.qmax == 7
    assert dequantize(qt).tolist() == [[0.0, 1.0, 1.0, 2.0, -1.0, -2.0, 7.0, -7.0, 7.0, -7.0]]


def test_known_int8_vectors() -> None:
    qt = quantize(np.array([[127.0, -127.0, 0.0, 63.5]]), QuantSpec(8), scale=1.0)
    np.testing.assert_array_equal(qt.codes, np.array([[127, -127, 0, 64]], dtype=np.int32))


def test_rejects_nonfinite_input() -> None:
    with pytest.raises(ValueError):
        quantize(np.array([1.0, np.nan]), QuantSpec(8))
    with pytest.raises(ValueError):
        quantize(np.array([1.0]), QuantSpec(8), scale=np.nan)


def test_rejects_nonpositive_scale() -> None:
    with pytest.raises(ValueError):
        quantize(np.array([1.0]), QuantSpec(8), scale=0.0)
    with pytest.raises(ValueError):
        quantize(np.array([1.0]), QuantSpec(8), scale=-1.0)


def test_rejects_wrong_scale_shape() -> None:
    with pytest.raises(ValueError):
        quantize(np.zeros((3, 4)), QuantSpec(8, axis=0), scale=np.ones(4))


def test_quant_tensor_type_is_contract_type() -> None:
    qt = quantize(np.ones((2, 2)), QuantSpec(8))
    assert isinstance(qt, QuantTensor)
    assert qt.codes.dtype == np.int32


# --------------------------------------------------------------------------- #
# MSE calibration beats max-abs where it should
# --------------------------------------------------------------------------- #
def test_mse_search_beats_maxabs_on_heavy_tailed_data() -> None:
    """MSE search trims a sparse tail; max-abs spends range on it.

    Two regimes, both measured rather than asserted loosely:

    * heavy-tailed weights (Laplace / Student-t), where the tail is dense:
      20-27% MSE reduction at INT4, 1-3% at INT8;
    * Gaussian weights, where the optimum is still strictly below ``max|w|/qmax``
      because clipping a few extreme samples buys finer steps for the bulk:
      ~23% at INT4, ~4% at INT8.

    The gain is a *variance* reduction, not a max-error reduction, which is the
    right objective for a layer whose output is a sum: total SQNR changes little
    because the outliers that clip were contributing most of the signal too.
    """
    rng = np.random.default_rng(5)
    for dist in ("laplace", "student_t"):
        w = (
            rng.laplace(size=(16, 256))
            if dist == "laplace"
            else rng.standard_t(3, size=(16, 256))
        )
        mse = QuantCalibration.from_mse_search(w, 4, axis=0)
        base = QuantCalibration.from_tensor(w, 4, axis=0)
        assert mse.objective < base.objective
        assert mse.improvement > 0.15, (dist, mse.improvement)
        # The variance reduction shows up as a reconstruction-MSE win.
        err_mse = np.mean((mse.quantize(w).dequantize() - w) ** 2)
        err_base = np.mean((base.quantize(w).dequantize() - w) ** 2)
        assert err_mse < 0.8 * err_base

    # Sparse outliers: 1% of weights at 12 sigma.
    w = rng.normal(size=(16, 256))
    mask = rng.random(w.shape) < 0.01
    w[mask] *= 12.0
    mse = QuantCalibration.from_mse_search(w, 4, axis=0)
    base = QuantCalibration.from_tensor(w, 4, axis=0)
    assert mse.improvement > 0.15


def test_mse_search_never_worse_than_maxabs_on_gaussian() -> None:
    rng = np.random.default_rng(6)
    w = rng.normal(size=(32, 128))
    for bits in (4, 8):
        mse = QuantCalibration.from_mse_search(w, bits, axis=0)
        base = QuantCalibration.from_tensor(w, bits, axis=0)
        assert mse.objective <= base.objective * 1.001


def test_mse_scale_never_exceeds_maxabs_scale() -> None:
    rng = np.random.default_rng(7)
    w = rng.normal(size=(8, 64))
    mse = QuantCalibration.from_mse_search(w, 4, axis=0)
    base = QuantCalibration.from_tensor(w, 4, axis=0)
    assert np.all(np.asarray(mse.scale) <= np.asarray(base.scale) * 1.0001)


def test_mse_search_is_deterministic() -> None:
    rng = np.random.default_rng(8)
    w = rng.normal(size=(8, 32))
    a = QuantCalibration.from_mse_search(w, 4, axis=0)
    b = QuantCalibration.from_mse_search(w, 4, axis=0)
    np.testing.assert_array_equal(np.asarray(a.scale), np.asarray(b.scale))


def test_mse_search_handles_zero_tensor() -> None:
    cal = QuantCalibration.from_mse_search(np.zeros((4, 8)), 4, axis=0)
    assert np.all(np.asarray(cal.scale) == 1.0)
    assert np.all(cal.quantize(np.zeros((4, 8))).codes == 0)


def test_mse_search_per_tensor_returns_scalar_scale() -> None:
    rng = np.random.default_rng(9)
    w = rng.normal(size=(8, 32))
    cal = QuantCalibration.from_mse_search(w, 4, axis=None)
    assert np.ndim(cal.scale) == 0
    assert cal.spec.axis is None


def test_calibration_report_fields() -> None:
    rng = np.random.default_rng(10)
    w = rng.normal(size=(8, 32))
    d = QuantCalibration.from_mse_search(w, 4, axis=0).to_dict()
    for key in ("bits", "axis", "method", "objective", "baseline_objective", "improvement"):
        assert key in d
    assert d["method"] == "mse"


# --------------------------------------------------------------------------- #
# Grouped quantisation
# --------------------------------------------------------------------------- #
def test_group_quantisation_shrinks_error_monotonically() -> None:
    """Smaller groups must give lower error on data with a varying row scale."""
    rng = np.random.default_rng(11)
    w = rng.normal(size=(8, 512))
    # Amplitude modulates along K, so a single scale per row is a poor fit.
    w *= np.linspace(0.1, 4.0, 512)[None, :]
    errs = []
    for g in (512, 128, 32):
        qt = quantize_per_group(w, 4, g)
        errs.append(sqnr_db(w, qt.dequantize()))
    assert errs[0] < errs[1] < errs[2]


def test_group_quantisation_pads_and_trims_correctly() -> None:
    rng = np.random.default_rng(12)
    w = rng.normal(size=(3, 100))
    qt = quantize_per_group(w, 4, 32)
    assert qt.n_groups == 4  # 100 -> 4 groups of 32, 28 padded zeros
    assert qt.codes.shape == (3, 128)
    assert qt.k == 100
    assert qt.dequantize().shape == (3, 100)
    assert qt.padded_fraction == pytest.approx(1.0 - 100 / 128)


def test_group_quantisation_exact_when_divisible() -> None:
    rng = np.random.default_rng(13)
    w = rng.normal(size=(4, 128))
    qt = quantize_per_group(w, 8, 32)
    assert qt.padded_fraction == 0.0
    assert qt.dequantize().shape == w.shape


def test_group_dequantise_is_scale_per_block() -> None:
    w = np.array([[1.0, -1.0, 8.0, -8.0]])
    qt = quantize_per_group(w, 4, 2)
    np.testing.assert_allclose(qt.dequantize(), [[1.0, -1.0, 8.0, -8.0]], atol=1e-12)


def test_group_quantisation_zero_block() -> None:
    w = np.zeros((1, 8))
    qt = quantize_per_group(w, 4, 4)
    assert np.all(qt.codes == 0)
    np.testing.assert_array_equal(qt.dequantize(), np.zeros((1, 8)))


def test_group_quantisation_group_larger_than_k() -> None:
    w = np.ones((1, 5))
    qt = quantize_per_group(w, 4, 64)
    assert qt.n_groups == 1
    assert qt.codes.shape == (1, 64)
    assert qt.dequantize().shape == (1, 5)


def test_group_quantisation_rejects_bad_args() -> None:
    with pytest.raises(ValueError):
        quantize_per_group(np.ones((2, 4)), 4, 0)
    with pytest.raises(ValueError):
        quantize_per_group(np.ones((2, 4)), 1, 4)


def test_grouped_quant_tensor_codes_are_in_range() -> None:
    rng = np.random.default_rng(14)
    w = rng.normal(size=(6, 96))
    qt = quantize_per_group(w, 4, 32)
    assert isinstance(qt, GroupedQuantTensor)
    assert int(qt.codes.max()) <= 7 and int(qt.codes.min()) >= -7


# --------------------------------------------------------------------------- #
# Activation quantisation
# --------------------------------------------------------------------------- #
def test_per_token_activation_scale_beats_per_tensor_on_outlier_token() -> None:
    """One loud token must not destroy every other token's resolution.

    As with per-channel weights, the honest metric is the error on the *other*
    tokens: a per-tensor scale set by a 50x token leaves the remaining rows with
    about one bit of resolution, and their SQNR collapses from 44 dB to 11 dB.
    """
    rng = np.random.default_rng(15)
    x = rng.normal(size=(8, 128))
    x[0] *= 50.0  # one outlier token
    per_tok = quantize_activations(x, 8, per_token=True)
    per_tens = quantize_activations(x, 8, per_token=False)
    assert sqnr_db(x, per_tok.dequantize()) > sqnr_db(x, per_tens.dequantize())
    quiet_pt = sqnr_db(x[1:], per_tok.dequantize()[1:])
    quiet_ts = sqnr_db(x[1:], per_tens.dequantize()[1:])
    assert quiet_pt > 40.0
    assert quiet_ts < 15.0
    assert quiet_pt > quiet_ts + 25.0


def test_per_token_scale_has_one_entry_per_row() -> None:
    x = np.random.default_rng(16).normal(size=(5, 9))
    qt = quantize_activations(x, 8, per_token=True)
    assert np.asarray(qt.scale).shape == (5,)
    assert qt.spec.axis == 0


def test_per_tensor_activation_scale_is_scalar() -> None:
    x = np.random.default_rng(17).normal(size=(5, 9))
    qt = quantize_activations(x, 8, per_token=False)
    assert np.ndim(qt.scale) == 0


def test_1d_activations_are_promoted_to_a_batch() -> None:
    x = np.arange(7.0)
    qt = quantize_activations(x, 8)
    assert qt.codes.shape == (1, 7)


def test_activation_quantisation_rejects_3d() -> None:
    with pytest.raises(ValueError):
        quantize_activations(np.zeros((2, 3, 4)), 8)


# --------------------------------------------------------------------------- #
# Helpers and metrics
# --------------------------------------------------------------------------- #
def test_normalize_axis() -> None:
    assert normalize_axis(None, 2) is None
    assert normalize_axis(0, 2) == 0
    assert normalize_axis(-1, 2) == 1
    with pytest.raises(ValueError):
        normalize_axis(2, 2)


def test_broadcast_scale_puts_scale_on_the_right_axis() -> None:
    s = broadcast_scale(np.array([1.0, 2.0, 3.0]), 2, 0)
    assert s.shape == (3, 1)
    assert broadcast_scale(np.array([1.0, 2.0]), 2, 1).shape == (1, 2)
    assert np.ndim(broadcast_scale(2.5, 2, None)) == 0


def test_sqnr_identical_is_infinite() -> None:
    a = np.array([1.0, 2.0])
    assert sqnr_db(a, a) == float("inf")


def test_sqnr_matches_definition() -> None:
    ref = np.array([1.0, 1.0])
    est = np.array([1.0, 0.0])
    # signal 2, noise 1 -> 3.0103 dB
    assert sqnr_db(ref, est) == pytest.approx(3.0103, abs=1e-4)


def test_error_report_has_three_metrics() -> None:
    rng = np.random.default_rng(18)
    a = rng.normal(size=(4, 5))
    rep = error_report(a, a + 1e-3 * rng.normal(size=(4, 5)))
    assert set(rep) == {"sqnr_db", "max_abs_error", "cosine"}
    assert rep["cosine"] < 1.0 and rep["cosine"] > 0.99
    assert rep["max_abs_error"] > 0.0


def test_cosine_similarity_orthogonal_and_zero() -> None:
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0)
    assert cosine_similarity(np.zeros(3), np.zeros(3)) == 1.0


def test_saturate_int_used_by_quant_is_the_shared_kernel() -> None:
    """The quantiser must not re-implement rounding/saturation."""
    x = np.linspace(-3, 3, 61)
    qt = quantize(x, QuantSpec(4), scale=0.5)
    np.testing.assert_array_equal(qt.codes, saturate_int(x / 0.5, 4))
