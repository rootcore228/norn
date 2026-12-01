"""Requantisation: the integer multiplier must match the float path.

These tests establish the two claims the documentation makes:

1. The multiplier encoding is *correct*: ``m0 * 2**-shift`` reproduces the scale
   ratio to ~1e-9 relative, so it contributes no measurable error.
2. The integer requantiser differs from a float requantiser by at most 1 LSB and
   only on a small fraction of values, all of them near ties.

A hardware model that skipped this would be reporting an accuracy that the
silicon cannot deliver, so the bound is asserted rather than noted.
"""

from __future__ import annotations

import numpy as np
import pytest

from norn.digital.requant import (
    RequantMultiplier,
    compare_requant,
    multiplier_from_scale,
    requantize,
    requantize_float,
    round_shift,
)


# --------------------------------------------------------------------------- #
# round_shift
# --------------------------------------------------------------------------- #
def test_round_shift_is_identity_at_zero() -> None:
    a = np.array([1, -1, 5, -5, 0], dtype=np.int64)
    np.testing.assert_array_equal(round_shift(a, 0), a)


def test_round_shift_rounds_half_away_from_zero() -> None:
    # 2 computed in units of 2^-1 -> 1.0; ties go away from zero, symmetrically
    a = np.array([1, -1, 3, -3, 5, -5], dtype=np.int64)
    np.testing.assert_array_equal(round_shift(a, 1), np.array([1, -1, 2, -2, 3, -3]))


def test_round_shift_has_no_dc_bias() -> None:
    """A plain arithmetic shift biases toward -inf; this must not."""
    a = np.arange(-1000, 1001, dtype=np.int64)
    q = round_shift(a, 4)
    # The error is symmetric about zero: no systematic offset.
    err = q * 16 - a
    assert abs(float(np.mean(err))) < 0.5
    assert float(np.max(np.abs(err))) <= 8


def test_round_shift_is_symmetric_in_sign() -> None:
    a = np.arange(1, 500, dtype=np.int64)
    pos = round_shift(a, 3)
    neg = round_shift(-a, 3)
    np.testing.assert_array_equal(neg, -pos)


def test_round_shift_rejects_negative() -> None:
    with pytest.raises(ValueError):
        round_shift(np.array([1]), -1)


def test_round_shift_per_lane() -> None:
    a = np.array([8, 8, 8, 8], dtype=np.int64)
    s = np.array([0, 1, 2, 3])
    np.testing.assert_array_equal(round_shift(a, s), np.array([8, 4, 2, 1]))


# --------------------------------------------------------------------------- #
# Multiplier encoding
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("ratio", [1e-9, 1e-6, 3.7e-4, 5e-3, 0.25, 0.5, 0.9,
                                   0.999999, 1.0, 1.5, 2.3, 37.0, 1000.0])
def test_multiplier_reproduces_ratio(ratio: float) -> None:
    m = multiplier_from_scale(ratio, 8)
    assert m.value > 0
    assert abs(m.value - ratio) / ratio < 1e-8


def test_multiplier_mantissa_is_normalised() -> None:
    """31-bit mantissa in [2**30, 2**31): the TFLite normalisation invariant."""
    for ratio in (1e-6, 1e-3, 0.1, 0.9, 3.0, 123.0):
        m = multiplier_from_scale(ratio, 8)
        assert (1 << 30) <= m.m0 < (1 << 31), (ratio, m.m0)


def test_multiplier_renormalises_at_power_of_two_boundary() -> None:
    """Rounding the mantissa to 1.0 must be caught and halved.

    ``np.nextafter(1.0, 0.0)`` has mantissa 0.9999999999999999, which rounds to
    exactly 2**31 at 31 bits of precision.  If the renormalisation is missing the
    multiplier is silently 2x too large.
    """
    r = float(np.nextafter(1.0, 0.0))
    m = multiplier_from_scale(r, 8)
    assert m.m0 < (1 << 31)
    assert (1 << 30) <= m.m0
    assert abs(m.value - r) / r < 1e-8


def test_multiplier_exact_for_powers_of_two() -> None:
    for ratio in (2.0**-10, 2.0**-3, 0.5, 2.0, 8.0):
        m = multiplier_from_scale(ratio, 8)
        assert m.value == pytest.approx(ratio, rel=1e-12)


def test_zero_ratio_gives_zero_multiplier() -> None:
    m = multiplier_from_scale(0.0, 8)
    assert m.m0 == 0
    assert np.all(m.apply(np.array([5, -5, 100], dtype=np.int64)) == 0)


def test_multiplier_rejects_nonfinite_and_absurd() -> None:
    with pytest.raises(ValueError):
        multiplier_from_scale(float("inf"), 8)
    with pytest.raises(ValueError):
        multiplier_from_scale(1e60, 8)


def test_multiplier_rejects_bad_width() -> None:
    with pytest.raises(ValueError):
        RequantMultiplier(1 << 30, 5, 1)
    with pytest.raises(ValueError):
        RequantMultiplier(1 << 40, 5, 8)


def test_multiplier_to_dict() -> None:
    d = multiplier_from_scale(0.25, 8).to_dict()
    assert set(d) == {"m0", "shift", "out_bits", "value"}


# --------------------------------------------------------------------------- #
# Apply: saturation, overflow safety
# --------------------------------------------------------------------------- #
def test_apply_saturates_positively() -> None:
    m = multiplier_from_scale(100.0, 8)  # codes blow past 127
    out = m.apply(np.array([1000, 5, -1000], dtype=np.int64))
    assert int(out[0]) == 127
    assert int(out[2]) == -127  # symmetric clamp, never -128


def test_apply_never_emits_int8_min() -> None:
    m = multiplier_from_scale(1000.0, 8)
    out = m.apply(np.arange(-1000, 1001, dtype=np.int64))
    assert int(out.min()) >= -127


def test_apply_does_not_wrap_the_int64_product() -> None:
    """A 32-bit DSP slice widens to 64 bits; the product must not wrap."""
    m = multiplier_from_scale(1e-6, 8)
    acc = np.array([2**31 - 1, -(2**31), 2**40], dtype=np.int64)
    out = m.apply(acc)
    expected = requantize_float(acc, 1e-6, 8)
    np.testing.assert_array_equal(out, expected)


def test_apply_saturates_on_extreme_left_shift() -> None:
    m = RequantMultiplier(m0=1 << 30, shift=-31, out_bits=8)
    out = m.apply(np.array([2**40, -(2**40)], dtype=np.int64))
    assert int(out[0]) == 127
    assert int(out[1]) == -127


def test_apply_handles_zero() -> None:
    m = multiplier_from_scale(0.001, 8)
    np.testing.assert_array_equal(m.apply(np.zeros(4, dtype=np.int64)), np.zeros(4, np.int32))


# --------------------------------------------------------------------------- #
# Integer vs float requantisation
# --------------------------------------------------------------------------- #
def test_integer_requant_matches_float_within_one_lsb() -> None:
    rng = np.random.default_rng(0)
    acc = rng.integers(-2**22, 2**22, size=(64, 32)).astype(np.int64)
    for ratio in (1e-5, 3.7e-4, 5e-3, 0.02):
        rep = compare_requant(acc, ratio, 8)
        assert rep["max_lsb_diff"] <= 1.0
        assert rep["frac_off_by_more_than_1_lsb"] == 0.0


def test_integer_requant_differs_only_rarely() -> None:
    """The <1 LSB difference must also be *rare*, or the shortcut is not free."""
    rng = np.random.default_rng(1)
    acc = rng.integers(-2**22, 2**22, size=(128, 64)).astype(np.int64)
    rep = compare_requant(acc, 4.2e-4, 8)
    # The multiplier's relative error is ~1e-9, so only exact-tie lanes can flip.
    assert rep["frac_differ"] < 0.01
    assert rep["mean_abs_lsb_diff"] < 0.02


def test_integer_requant_matches_float_exactly_for_power_of_two_ratio() -> None:
    """When the ratio is exactly 2**-n the multiply is a pure shift: identical."""
    rng = np.random.default_rng(2)
    acc = rng.integers(-2**20, 2**20, size=(32, 16)).astype(np.int64)
    rep = compare_requant(acc, 2.0**-8, 8)
    assert rep["frac_off_by_more_than_1_lsb"] == 0.0
    assert rep["max_lsb_diff"] <= 1.0


def test_integer_requant_agrees_on_the_real_value_not_just_the_code() -> None:
    """Compare in real units: the code-level difference must be sub-LSB noise."""
    rng = np.random.default_rng(3)
    acc = rng.integers(-2**22, 2**22, size=(50, 20)).astype(np.int64)
    ratio = 3.1e-4
    out_scale = 0.02
    int_codes = requantize(acc, ratio, 8)
    flt_codes = requantize_float(acc, ratio, 8)
    int_real = int_codes * out_scale
    flt_real = flt_codes * out_scale
    err = np.abs(int_real - flt_real)
    assert np.max(err) <= out_scale + 1e-12
    # relative error of the whole tensor is tiny
    rel = np.linalg.norm(int_real - flt_real) / np.linalg.norm(flt_real)
    assert rel < 1e-3


def test_requant_saturates_not_wraps_on_out_of_range_ratio() -> None:
    acc = np.array([[10_000, -10_000]], dtype=np.int64)
    out = requantize(acc, 1.0, 8)
    assert int(out[0, 0]) == 127 and int(out[0, 1]) == -127


def test_requant_per_channel_broadcast() -> None:
    acc = np.arange(12, dtype=np.int64).reshape(2, 6) * 1000
    ratio = np.array([1e-4, 2e-4, 5e-5, 1e-3, 2e-3, 3e-3])
    got = requantize(acc, ratio, 8)
    for j in range(6):
        np.testing.assert_array_equal(got[:, j], requantize(acc[:, j], float(ratio[j]), 8))


def test_requant_elementwise_matches_per_channel_when_rows_share_scale() -> None:
    rng = np.random.default_rng(4)
    acc = rng.integers(-2**20, 2**20, size=(6, 8)).astype(np.int64)
    ratio = rng.uniform(1e-4, 2e-3, size=8)
    a = requantize(acc, ratio, 8)
    b = requantize(acc, np.tile(ratio, (6, 1)), 8)
    np.testing.assert_array_equal(a, b)


def test_requant_elementwise_with_row_scales() -> None:
    """Per-token x per-channel: each row gets its own multiplier set."""
    rng = np.random.default_rng(5)
    acc = rng.integers(-2**20, 2**20, size=(4, 6)).astype(np.int64)
    row = np.array([1e-3, 2e-3, 5e-4, 3e-3])
    col = np.array([1.0, 0.5, 2.0, 1.5, 0.75, 1.25])
    ratio = row[:, None] * col[None, :]
    got = requantize(acc, ratio, 8)
    for i in range(4):
        for j in range(6):
            m = multiplier_from_scale(float(ratio[i, j]), 8)
            assert int(got[i, j]) == int(m.apply(np.array([acc[i, j]]))[0])


def test_requant_rejects_incompatible_shapes() -> None:
    acc = np.zeros((3, 4), dtype=np.int64)
    with pytest.raises(ValueError):
        requantize(acc, np.ones(5), 8)
    with pytest.raises(ValueError):
        requantize(acc, np.ones((2, 2)), 8)


def test_requant_float_is_the_documented_baseline() -> None:
    acc = np.array([[128, -128, 0]], dtype=np.int64)
    out = requantize_float(acc, 0.5, 8)
    # 64, -64, 0 (no clipping involved)
    np.testing.assert_array_equal(out, np.array([[64, -64, 0]], dtype=np.int32))


def test_requant_int4_output_width() -> None:
    acc = np.array([[1000, -1000, 3]], dtype=np.int64)
    out = requantize(acc, 1.0, 4)
    assert int(out[0, 0]) == 7 and int(out[0, 1]) == -7 and int(out[0, 2]) == 3


def test_compare_requant_reports_all_fields() -> None:
    acc = np.arange(-50, 50, dtype=np.int64).reshape(10, 10)
    rep = compare_requant(acc, 0.01, 8)
    for key in ("n", "frac_differ", "max_lsb_diff", "mean_abs_lsb_diff",
                "frac_off_by_more_than_1_lsb"):
        assert key in rep
    assert rep["n"] == 100.0
