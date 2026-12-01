"""Integer MAC array: exactness, overflow detection, saturation, bit-serial.

The overflow tests are the important ones.  A hardware model that accumulates in
int64 and calls it done cannot fail, and therefore cannot tell you that a real
INT32 accumulator would have wrapped at some K.  These tests construct the exact
worst case for a given width and prove the model catches it.
"""

from __future__ import annotations

import numpy as np
import pytest

from norn.core.fixedpoint import accumulate_int
from norn.digital.mac import (
    AccumulatorResult,
    bit_serial_dot,
    bit_serial_passes,
    bits_needed,
    int4_dot,
    int8_dot,
    mac_array,
    mac_array_full,
    max_abs_accumulator,
    probe_widths,
)


# --------------------------------------------------------------------------- #
# Exactness against an int64 reference
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (4, 1), (3, 17), (16, 128)])
def test_exact_vs_int64_reference(bits: int, shape) -> None:
    rng = np.random.default_rng(bits * 100 + shape[0])
    qmax = (1 << (bits - 1)) - 1
    b, k = shape
    n = 11
    x = rng.integers(-qmax, qmax + 1, size=(b, k)).astype(np.int32)
    w = rng.integers(-qmax, qmax + 1, size=(n, k)).astype(np.int32)
    res = mac_array_full(x, w, acc_bits=32)
    np.testing.assert_array_equal(
        res.values, x.astype(np.int64) @ w.astype(np.int64).T
    )
    np.testing.assert_array_equal(res.saturated, res.values.astype(np.int32))
    assert not res.any_overflow


def test_mac_array_matches_shared_kernel() -> None:
    """`mac_array` must not re-implement the accumulation."""
    rng = np.random.default_rng(0)
    x = rng.integers(-127, 128, size=(5, 33)).astype(np.int32)
    w = rng.integers(-127, 128, size=(7, 33)).astype(np.int32)
    np.testing.assert_array_equal(
        mac_array(x, w, 32), accumulate_int(x, w, acc_bits=32).astype(np.int32)
    )


def test_k_equals_one_is_a_single_product() -> None:
    x = np.array([[3]], dtype=np.int32)
    w = np.array([[-5]], dtype=np.int32)
    assert int(mac_array(x, w)[0, 0]) == -15


def test_k_equals_4096_worst_case_int8_fits_int32() -> None:
    """127*127*4096 = 66,064,384, far below 2**31-1: the design point holds."""
    k = 4096
    x = np.full((1, k), 127, dtype=np.int32)
    w = np.full((1, k), 127, dtype=np.int32)
    res = mac_array_full(x, w, acc_bits=32)
    assert int(res.values[0, 0]) == 127 * 127 * k
    assert not res.any_overflow
    assert res.bits_required == bits_needed(k, 8, 8)


def test_all_negative_worst_case() -> None:
    k = 1024
    x = np.full((2, k), -127, dtype=np.int32)
    w = np.full((3, k), 127, dtype=np.int32)
    res = mac_array_full(x, w, acc_bits=32)
    assert int(res.values[0, 0]) == -127 * 127 * k
    assert not res.any_overflow


# --------------------------------------------------------------------------- #
# Accumulator width analysis
# --------------------------------------------------------------------------- #
def test_bits_needed_formula_examples() -> None:
    # 8 + 8 - 2 + ceil(log2 1024) + 1 = 25
    assert bits_needed(1024, 8, 8) == 25
    # 8 + 8 - 2 + 12 + 1 = 27
    assert bits_needed(4096, 8, 8) == 27
    # 4 + 4 - 2 + 12 + 1 = 19  (an INT16 accumulator is nearly enough)
    assert bits_needed(4096, 4, 4) == 19
    # 8 + 4 - 2 + 12 + 1 = 23
    assert bits_needed(4096, 8, 4) == 23
    # K = 1 has ceil(log2 1) = 0
    assert bits_needed(1, 8, 8) == 15


def test_bits_needed_ceil_log2_is_exact_for_powers_of_two() -> None:
    """The ``ceil(log2 K)`` term must not over-count at exact powers of two."""
    for e in range(0, 13):
        k = 1 << e
        assert bits_needed(k, 8, 8) == 8 + 8 - 2 + e + 1
    # one less than a power of two 2**e (e >= 2) still needs ceil(log2) = e
    for e in range(2, 13):
        assert bits_needed((1 << e) - 1, 8, 8) == 8 + 8 - 2 + e + 1
    # ceil(log2 1) = 0: a K=1 dot product needs only the product width
    assert bits_needed(1, 8, 8) == 15


def test_bits_needed_is_monotone_in_k() -> None:
    widths = [bits_needed(k, 8, 8) for k in range(1, 200)]
    assert all(b >= a for a, b in zip(widths, widths[1:]))


def test_bits_needed_bound_is_sufficient_for_worst_case() -> None:
    """The closed-form bound must contain the worst case, and be near-tight."""
    from norn.digital.mac import exact_bits_needed

    for k in (1, 7, 8, 9, 64, 1000, 4096):
        for a, w in ((4, 4), (8, 8), (8, 4)):
            bound = max_abs_accumulator(k, a, w)
            bits = bits_needed(k, a, w)
            exact = exact_bits_needed(k, a, w)
            # A `bits`-wide two's complement register holds up to 2**(bits-1)-1.
            assert bound <= (1 << (bits - 1)) - 1, (k, a, w, bits, bound)
            # The exact width is never larger than the proof-derived one, and it
            # is always enough.
            assert exact <= bits
            assert bound <= (1 << (exact - 1)) - 1
            assert bound > (1 << (exact - 2)) - 1
            # The closed form never over-provisions by more than one bit once
            # K >= 2 (the qmax asymmetry absorbs part of the headroom bit).
            assert bits - exact <= (0 if k == 1 else 1), (k, a, w, bits, exact)


def test_exact_bits_needed_matches_worked_example() -> None:
    from norn.digital.mac import exact_bits_needed

    # K=9, INT4: 9*7*7 = 441, which needs 10 signed bits, not the 11 the
    # closed form gives.  This is the documented difference between the
    # "prove it before you know K" and "size it for this K" answers.
    assert exact_bits_needed(9, 4, 4) == 10
    assert bits_needed(9, 4, 4) == 11
    # At the design points they agree.
    for k, a, w in ((1024, 8, 8), (4096, 8, 8), (4096, 4, 4)):
        assert exact_bits_needed(k, a, w) == bits_needed(k, a, w)


def test_bits_needed_rejects_bad_args() -> None:
    with pytest.raises(ValueError):
        bits_needed(0, 8, 8)
    with pytest.raises(ValueError):
        bits_needed(4, 1, 8)


# --------------------------------------------------------------------------- #
# Overflow detection and saturation at narrow widths
# --------------------------------------------------------------------------- #
def test_overflow_detected_acc_bits_8() -> None:
    """K=8, INT8 worst case: 127*127*8 = 129,032 does not fit an 8-bit acc."""
    x = np.full((1, 8), 127, dtype=np.int32)
    w = np.full((1, 8), 127, dtype=np.int32)
    res = mac_array_full(x, w, acc_bits=8)
    assert res.any_overflow
    assert int(res.values[0, 0]) == 127 * 127 * 8
    assert int(res.saturated[0, 0]) == 127  # saturated to +qmax of 8 bits
    assert res.overflow_fraction == 1.0


def test_overflow_detected_acc_bits_16() -> None:
    """K=64 INT8: 127*127*64 = 1,032,256 > 32767."""
    x = np.full((1, 64), 127, dtype=np.int32)
    w = np.full((1, 64), 127, dtype=np.int32)
    res = mac_array_full(x, w, acc_bits=16)
    assert res.any_overflow
    assert int(res.saturated[0, 0]) == 32767


def test_no_overflow_at_acc_bits_32_for_k_4096() -> None:
    x = np.full((1, 4096), 127, dtype=np.int32)
    w = np.full((1, 4096), 127, dtype=np.int32)
    assert not mac_array_full(x, w, acc_bits=32).any_overflow


def test_int32_overflow_needs_a_large_k() -> None:
    """Prove INT32 *does* break: 127*127*2**20 > 2**31.  No silent wrap."""
    k = 1 << 20
    # Use float-free construction to avoid a 1M-element allocation per lane.
    x = np.ones((1, k), dtype=np.int32) * 127
    w = np.ones((1, k), dtype=np.int32) * 127
    res = mac_array_full(x, w, acc_bits=32)
    assert int(res.values[0, 0]) == 127 * 127 * k
    assert res.any_overflow
    assert int(res.saturated[0, 0]) == 2**31 - 1


def test_negative_overflow_saturates_to_int32_min() -> None:
    k = 1 << 20
    x = np.ones((1, k), dtype=np.int32) * -127
    w = np.ones((1, k), dtype=np.int32) * 127
    res = mac_array_full(x, w, acc_bits=32)
    assert res.any_overflow
    assert int(res.saturated[0, 0]) == -(2**31)


def test_saturation_never_wraps_sign() -> None:
    """Wrapping would make a huge positive accumulator negative.  It must not."""
    k = 1 << 20
    x = np.ones((1, k), dtype=np.int32) * 127
    w = np.ones((1, k), dtype=np.int32) * 127
    sat = mac_array(x, w, acc_bits=32)
    assert sat[0, 0] > 0


def test_overflow_mask_is_per_lane() -> None:
    """One overflowing output channel must not mark the others."""
    x = np.array([[127, 127]], dtype=np.int32)
    w = np.array(
        [
            [127, 127],  # 32258, overflows 8 bits
            [1, 1],      # 254, overflows 8 bits too
            [1, 0],      # 127, exactly fits
        ],
        dtype=np.int32,
    )
    res = mac_array_full(x, w, acc_bits=8)
    np.testing.assert_array_equal(res.overflowed[0], np.array([True, True, False]))
    assert int(res.saturated[0, 2]) == 127


def test_overflow_mask_partial_across_batch() -> None:
    x = np.array([[127, 127], [0, 0]], dtype=np.int32)
    w = np.array([[127, 127]], dtype=np.int32)
    res = mac_array_full(x, w, acc_bits=8)
    np.testing.assert_array_equal(res.overflowed[:, 0], np.array([True, False]))


def test_result_summary_fields() -> None:
    x = np.array([[127, 127]], dtype=np.int32)
    w = np.array([[127, 127]], dtype=np.int32)
    s = mac_array_full(x, w, acc_bits=8, weight_bits=8, act_bits=8).summary()
    assert s["overflow_lanes"] == 1
    assert s["acc_bits"] == 8
    assert s["bits_required"] == bits_needed(2, 8, 8)
    assert s["max_abs_value"] == 127 * 127 * 2


def test_rejects_out_of_range_codes() -> None:
    with pytest.raises(ValueError):
        int4_dot(np.array([[8]], dtype=np.int32), np.array([[1]], dtype=np.int32))
    with pytest.raises(ValueError):
        int8_dot(np.array([[1]], dtype=np.int32), np.array([[-129]], dtype=np.int32))


def test_rejects_float_codes() -> None:
    with pytest.raises(TypeError):
        mac_array(np.array([[1.0]]), np.array([[1]]))


def test_rejects_shape_and_width_errors() -> None:
    with pytest.raises(ValueError):
        mac_array(np.zeros((2, 3), dtype=np.int32), np.zeros((2, 4), dtype=np.int32))
    with pytest.raises(ValueError):
        mac_array(np.zeros((1, 1), dtype=np.int32), np.zeros((1, 1), dtype=np.int32),
                  acc_bits=4)


def test_int4_and_int8_wrappers() -> None:
    x = np.array([[7, -7]], dtype=np.int32)
    w = np.array([[-7, 7]], dtype=np.int32)
    assert int(int4_dot(x, w)[0, 0]) == -98
    x8 = np.array([[127, -127]], dtype=np.int32)
    w8 = np.array([[-127, 127]], dtype=np.int32)
    assert int(int8_dot(x8, w8)[0, 0]) == -32258


# --------------------------------------------------------------------------- #
# Bit-serial / temporal encoding
# --------------------------------------------------------------------------- #
def test_bit_serial_passes_count() -> None:
    assert bit_serial_passes(4, 1) == 4
    assert bit_serial_passes(4, 2) == 2
    assert bit_serial_passes(4, 4) == 1
    assert bit_serial_passes(8, 2) == 4


@pytest.mark.parametrize("group_bits", [1, 2, 3, 4])
@pytest.mark.parametrize("bits", [4, 8])
def test_bit_serial_matches_parallel_exactly(bits: int, group_bits: int) -> None:
    """Bit-serial accumulation must be bit-identical, not approximately equal."""
    rng = np.random.default_rng(bits * 10 + group_bits)
    qmax = (1 << (bits - 1)) - 1
    x = rng.integers(-qmax, qmax + 1, size=(3, 40)).astype(np.int32)
    w = rng.integers(-qmax, qmax + 1, size=(6, 40)).astype(np.int32)
    got, cost = bit_serial_dot(x, w, group_bits=group_bits, acc_bits=32,
                               weight_bits=bits, act_bits=bits)
    ref = mac_array(x, w, acc_bits=32)
    np.testing.assert_array_equal(got, ref)
    assert cost["passes"] == bit_serial_passes(bits, group_bits)
    assert cost["multiplier_bits"] == min(group_bits, bits)
    assert cost["latency_multiplier"] == float(cost["passes"])


def test_bit_serial_handles_zeros_and_extremes() -> None:
    w = np.array([[0, 7, -7, 0, 3]], dtype=np.int32)
    x = np.array([[5, 5, 5, 0, -2]], dtype=np.int32)
    got, _ = bit_serial_dot(x, w, group_bits=1, weight_bits=4, act_bits=4)
    np.testing.assert_array_equal(got, mac_array(x, w))


def test_bit_serial_has_more_passes_than_parallel() -> None:
    """The documented tradeoff: bit-serial trades latency for multiplier width."""
    rng = np.random.default_rng(1)
    x = rng.integers(-7, 8, size=(2, 16)).astype(np.int32)
    w = rng.integers(-7, 8, size=(4, 16)).astype(np.int32)
    _, c1 = bit_serial_dot(x, w, group_bits=1, weight_bits=4, act_bits=4)
    _, c2 = bit_serial_dot(x, w, group_bits=2, weight_bits=4, act_bits=4)
    _, c4 = bit_serial_dot(x, w, group_bits=4, weight_bits=4, act_bits=4)
    assert c1["passes"] == 4 and c2["passes"] == 2 and c4["passes"] == 1
    assert c1["multiplier_bits"] == 1  # no multiplier at all: sign-controlled add
    assert c4["multiplier_bits"] == 4


def test_bit_serial_saturates_on_overflow() -> None:
    x = np.full((1, 64), 127, dtype=np.int32)
    w = np.full((1, 64), 127, dtype=np.int32)
    got, cost = bit_serial_dot(x, w, group_bits=2, acc_bits=16,
                               weight_bits=8, act_bits=8)
    assert got[0, 0] == 32767
    assert cost["overflow_lanes"] == 1


def test_bit_serial_rejects_bad_group() -> None:
    with pytest.raises(ValueError):
        bit_serial_passes(4, 0)
    with pytest.raises(ValueError):
        bit_serial_passes(1, 1)


# --------------------------------------------------------------------------- #
# Width table
# --------------------------------------------------------------------------- #
def test_probe_widths_table() -> None:
    rows = probe_widths(max_k=4096)
    assert all(set(r) >= {"act_bits", "weight_bits", "k", "bits_required"} for r in rows)
    i8 = [r for r in rows if r["act_bits"] == 8 and r["weight_bits"] == 8]
    assert {r["k"] for r in i8} == {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096}
    assert all(r["fits_int32"] for r in i8)


def test_accumulator_result_is_a_frozen_record() -> None:
    res = mac_array_full(np.array([[1]]), np.array([[1]]), acc_bits=32)
    assert isinstance(res, AccumulatorResult)
    with pytest.raises(Exception):
        res.acc_bits = 16  # type: ignore[misc]
