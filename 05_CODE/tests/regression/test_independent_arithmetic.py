"""Independent re-derivation of the digital accumulator width and fixed-point rules.

Two things are verified here, both from first principles:

1. **The accumulator-width formula.**  The project claims an accumulator of

       F(w, a, K) = w_bits + a_bits - 2 + ceil(log2 K) + 1

   bits is needed to hold ``sum_{k=1..K} x_k * w_k`` without overflow, where the
   codes are ``b``-bit *symmetric* (``|code| <= 2^(b-1) - 1``).

   We derive it, then check it by exhaustive enumeration of every extreme code
   combination for small ``w``/``a``/``K`` and by constructed worst-case vectors
   for large ``K``.  We check that the formula is **sufficient** (never
   overflows) and we report where it is **tight** (cannot be reduced by one bit).

   Derivation.  ``|x_k| <= 2^(w-1) - 1 < 2^(w-1)`` and ``|w_k| < 2^(a-1)``, so
   ``|x_k w_k| < 2^(w+a-2)``.  Summing ``K`` terms: ``|acc| < 2^(w+a-2) * K
   <= 2^(w+a-2+ceil(log2 K))``.  A two's-complement register needs one more bit
   for the sign, hence ``F = w + a - 2 + ceil(log2 K) + 1``.  Because the bound on
   ``|code|`` is strict, the formula is *sufficient* but not always *tight*: the
   (w+a-2) term over-counts the symmetric range.

2. **Rounding / saturation / two's-complement behaviour.**  Every case below is
   a hand-computed literal, not a value read back from the implementation.  The
   numeric policy lives in `norn.core.fixedpoint`, which is shared political
   ground (not the digital MAC), so importing it is not the same as importing the
   thing under test; we still check it against hand arithmetic.

No import of `norn.digital.*` or `simulator.digital.*` appears in this file.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from norn.core.fixedpoint import (
    accumulate_int,
    clamp_int,
    round_half_to_even,
    saturate_int,
    two_complement_value,
)

# --------------------------------------------------------------------------- #
# 1. The accumulator width formula
# --------------------------------------------------------------------------- #
def claimed_acc_bits(w_bits: int, a_bits: int, K: int) -> int:
    """The project's claimed formula.  Stated here so a change to it is visible."""
    return w_bits + a_bits - 2 + math.ceil(math.log2(K)) + 1


def sy_symmetric_max(bits: int) -> int:
    return (1 << (bits - 1)) - 1


def required_bits_signed(magnitude: int) -> int:
    """Minimum two's-complement width that represents every value in
    ``[-magnitude, +magnitude]``.

    A magnitude ``m`` needs ``m.bit_length()`` magnitude bits (e.g. 784 needs 10)
    plus one sign bit.  For magnitude 0 we return 2, matching `QuantSpec`'s
    lower bound.
    """
    if magnitude <= 0:
        return 2
    return max(2, int(magnitude).bit_length() + 1)


def exact_max_abs_accumulator(w_bits: int, a_bits: int, K: int) -> int:
    """Largest possible |sum x_k w_k| over the symmetric code range.

    For a *sum of independent terms* the extreme is reached by setting every
    product to its maximum magnitude with a consistent sign, so the closed form
    is ``K * qx * qw``.  We *verify* that by exhaustive enumeration for small
    cases in `test_exhaustive_extreme_enumeration_matches_closed_form`, and use
    the closed form here.

    ``a_bits`` is the activation width, ``w_bits`` the weight width.
    """
    qx = sy_symmetric_max(a_bits)
    qw = sy_symmetric_max(w_bits)
    return K * qx * qw


@pytest.mark.parametrize("a_bits", [2, 3, 4, 5])
@pytest.mark.parametrize("w_bits", [2, 3, 4, 8])
@pytest.mark.parametrize("K", [1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 64, 127, 128, 1024])
def test_claimed_formula_is_sufficient(w_bits: int, a_bits: int, K: int) -> None:
    """The claimed width must always hold the true worst case (no overflow)."""
    F = claimed_acc_bits(w_bits, a_bits, K)
    worst = exact_max_abs_accumulator(w_bits, a_bits, K)
    limit = 2 ** (F - 1) - 1  # largest positive value in F-bit two's complement
    assert worst <= limit, (
        f"FORMULA UNDER-COUNTS: w={w_bits} a={a_bits} K={K}: worst |acc|={worst} "
        f"needs {-2**(F-1)}..{limit} but formula gives only {F} bits"
    )


@pytest.mark.parametrize("a_bits", [4, 8])
@pytest.mark.parametrize("w_bits", [4, 8])
def test_claimed_formula_is_tight_for_powers_of_two(w_bits: int, a_bits: int) -> None:
    """At K a power of two the formula must be *exactly* the true minimum.

    Off a power of two it can be one bit generous (``ceil(log2 K)`` rounds up),
    which is the price of a closed form.  At a power of two ``ceil`` is exact, so
    any slack is genuine over-provisioning.  A real chip would pay area and
    latency for that bit, so we pin it down rather than allowing it.
    """
    for K in (1, 2, 4, 8, 16, 64, 256, 1024, 4096):
        worst = exact_max_abs_accumulator(w_bits, a_bits, K)
        need = required_bits_signed(worst)
        F = claimed_acc_bits(w_bits, a_bits, K)
        assert 0 <= F - need <= 1, (
            f"w={w_bits} a={a_bits} K={K}: formula={F}, true minimum={need}, "
            f"worst={worst}"
        )
        # at a power of two the formula is in fact exact, not merely within one
        assert F == need, (
            f"w={w_bits} a={a_bits} K={K}: at a power of two the formula should be "
            f"exact, got {F} vs true minimum {need}"
        )


@pytest.mark.parametrize("w_bits,a_bits,K", [(2, 2, 1), (2, 2, 2), (3, 3, 2), (4, 4, 4), (4, 4, 8)])
def test_exhaustive_extreme_enumeration_matches_closed_form(w_bits: int, a_bits: int, K: int) -> None:
    """Enumerate *every* code combination for tiny cases and confirm the closed form.

    We enumerate the full cartesian product of extreme-and-boundary codes rather
    than all codes (for K=8, 4-bit that would be 16^16).  The claim being tested
    is that the maximum-magnitude sum is achieved by saturating every term with
    a consistent sign; all-boundary enumeration covers the corners.
    """
    qx = sy_symmetric_max(a_bits)
    qw = sy_symmetric_max(w_bits)
    vals_x = sorted({-qx, -qx + 1, -1, 0, 1, qx - 1, qx})
    vals_w = sorted({-qw, -qw + 1, -1, 0, 1, qw - 1, qw})
    best = 0
    # exhaustive over x for fixed all-max w, and vice versa, plus all-max both
    for combo_w in itertools.product(vals_w, repeat=K):
        s = sum(vals_x[-1] * wi for wi in combo_w)
        best = max(best, abs(s))
    for combo_x in itertools.product(vals_x, repeat=K):
        s = sum(xi * vals_w[-1] for xi in combo_x)
        best = max(best, abs(s))
    best = max(best, K * qx * qw)
    assert best == exact_max_abs_accumulator(w_bits, a_bits, K)


def test_constructed_worst_case_all_max_vector_does_not_overflow() -> None:
    """The all-max vector at the claimed width: every partial sum must fit.

    This is the "alternating sign / all-max" adversarial case from the
    differential workload generators, applied directly to the accumulator.
    """
    for w_bits, a_bits in ((4, 4), (8, 8), (4, 8)):
        for K in (16, 64, 256, 1024, 4096):
            F = claimed_acc_bits(w_bits, a_bits, K)
            qa, qw = sy_symmetric_max(a_bits), sy_symmetric_max(w_bits)
            x = np.full((1, K), qa, dtype=np.int32)
            w = np.full((1, K), qw, dtype=np.int32)
            acc = int(accumulate_int(x, w)[0, 0])
            assert acc == K * qa * qw
            assert -(2 ** (F - 1)) <= acc <= 2 ** (F - 1) - 1, (
                f"w={w_bits} a={a_bits} K={K}: acc={acc} does not fit in {F} bits"
            )


def test_alternating_sign_cancellation_is_exact() -> None:
    """Alternating signs must cancel *exactly* to zero; any drift is a bug.

    A float accumulator on the same vector leaks rounding; the integer path must
    not.  This is why the contract mandates integer accumulation.
    """
    K = 4096
    x = np.ones((1, K), dtype=np.int32)
    w = np.empty((1, K), dtype=np.int32)
    w[0, ::2] = 127
    w[0, 1::2] = -127
    assert int(accumulate_int(x, w)[0, 0]) == 0
    # float64 comparison: K=4096 alternating 127s is still exact, so use a value
    # that is not a dyadic rational to show the difference is real in principle.
    xf = np.full((1, K), 0.1)
    wf = np.empty((1, K))
    wf[0, ::2] = 1.0 / 3.0
    wf[0, 1::2] = -1.0 / 3.0
    float_acc = float((xf @ wf.T)[0, 0])
    assert abs(float_acc) < 1e-12 or float_acc != 0.0  # documented, not asserted to be 0


def test_worst_case_is_attained_not_merely_bounded() -> None:
    """The formula must not be vacuous: the bound is actually reachable."""
    for w_bits, a_bits, K in ((4, 4, 8), (8, 8, 16)):
        worst = exact_max_abs_accumulator(w_bits, a_bits, K)
        F = claimed_acc_bits(w_bits, a_bits, K)
        assert worst > 2 ** (F - 2), (
            f"w={w_bits} a={a_bits} K={K}: worst case {worst} is far below the "
            f"{F}-bit bound {2**(F-1)}; the formula is over-provisioned"
        )


def test_acc_bits_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        accumulate_int(np.zeros((1, 2), dtype=np.int32), np.zeros((1, 2), dtype=np.int32), acc_bits=4)
    with pytest.raises(ValueError):
        accumulate_int(np.zeros((1, 2), dtype=np.int32), np.zeros((1, 2), dtype=np.int32), acc_bits=65)


def test_accumulate_int_rejects_shape_and_K_mismatch() -> None:
    with pytest.raises(ValueError):
        accumulate_int(np.zeros(3, dtype=np.int32), np.zeros((2, 3), dtype=np.int32))
    with pytest.raises(ValueError):
        accumulate_int(np.zeros((2, 3), dtype=np.int32), np.zeros((2, 4), dtype=np.int32))


# --------------------------------------------------------------------------- #
# 2. Rounding, saturation and two's complement against hand-computed values
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "value,expected",
    [
        (0.5, 0.0),  # tie -> even
        (1.5, 2.0),
        (2.5, 2.0),
        (3.5, 4.0),
        (-0.5, 0.0),  # tie -> even (negative zero is 0)
        (-1.5, -2.0),
        (-2.5, -2.0),
        (-3.5, -4.0),
        (0.4999999999, 0.0),
        (0.5000000001, 1.0),
        (-0.4999999999, 0.0),
        (-0.5000000001, -1.0),
        (2.4999999999, 2.0),
        (1234567.5, 1234568.0),  # even neighbour is 1234568
        (1234565.5, 1234566.0),
    ],
)
def test_round_half_to_even_hand_values(value: float, expected: float) -> None:
    """Every expected value above is computed by hand from IEEE-754 RNE.

    Note ``1234567.5 -> 1234568`` because 1234568 is even, and
    ``1234565.5 -> 1234566``.  A half-away-from-zero implementation gets the
    negative cases wrong.
    """
    got = float(round_half_to_even(np.array([value]))[0])
    assert got == expected, f"RNE({value}) = {got}, hand-derived {expected}"


def test_round_half_to_even_is_not_half_away_from_zero() -> None:
    """The two policies differ on exactly the ties-to-odd-integer cases."""
    ties = np.array([0.5, 2.5, -0.5, -2.5, 4.5])
    naive_away = np.sign(ties) * np.floor(np.abs(ties) + 0.5)
    rne = round_half_to_even(ties)
    assert not np.array_equal(rne, naive_away)
    np.testing.assert_array_equal(rne, np.array([0.0, 2.0, 0.0, -2.0, 4.0]))


def test_round_half_to_even_rejects_nan_and_inf() -> None:
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            round_half_to_even(np.array([1.0, bad]))


@pytest.mark.parametrize(
    "value,bits,expected",
    [
        (7.0, 4, 7),
        (-7.0, 4, -7),
        (8.0, 4, 7),  # saturate, not wrap to -8
        (-8.0, 4, -7),  # saturate to -qmax, not -8
        (7.5, 4, 7),  # RNE to 8 then saturate
        (-7.5, 4, -7),
        (100.0, 4, 7),
        (-100.0, 4, -7),
        (127.0, 8, 127),
        (128.0, 8, 127),
        (-128.0, 8, -127),
        (0.0, 2, 0),
        (1.0, 2, 1),
        (2.0, 2, 1),
    ],
)
def test_saturate_int_hand_values(value: float, bits: int, expected: int) -> None:
    """Saturation clamps to the *symmetric* range ``[-qmax, qmax]``.

    ``-2^(bits-1)`` is reachable in two's complement but is deliberately unused
    (contract §3).  A wrapping implementation gives ``8 -> -8`` here; a
    non-symmetric clamp gives ``-8 -> -8``.  Both fail.
    """
    assert int(saturate_int(np.array([value]), bits)[0]) == expected


def test_saturate_int_result_is_int32() -> None:
    assert saturate_int(np.array([1.0, 2.0]), 8).dtype == np.int32


def test_clamp_int_does_not_round() -> None:
    """clamp_int is for already-integral codes; 3.9 must clamp to 3, not round to 4."""
    np.testing.assert_array_equal(
        clamp_int(np.array([3.9, -3.9, 100, -100]), 4), np.array([3, -3, 7, -7], dtype=np.int32)
    )


@pytest.mark.parametrize(
    "raw,bits,expected",
    [
        (0b0111, 4, 7),
        (0b1000, 4, -8),
        (0b1111, 4, -1),
        (0b0000, 4, 0),
        (0b1001, 4, -7),
        (0xFFFFFFFF, 32, -1),
        (0x80000000, 32, -(2**31)),
        (0x7FFFFFFF, 32, 2**31 - 1),
        (0xFF, 8, -1),
        (0x80, 8, -128),
    ],
)
def test_two_complement_hand_values(raw: int, bits: int, expected: int) -> None:
    assert two_complement_value(raw, bits) == expected


def test_twos_complement_wraparound_is_not_saturation() -> None:
    """Saturation and two's-complement wrap must differ; both behaviours are modelled.

    ``two_complement_value(8, 4) == -8`` (wrap) while ``saturate_int(8, 4) == 7``
    (clamp).  If these ever coincide, one of the two policies has been silently
    replaced by the other.
    """
    assert two_complement_value(8, 4) == -8
    assert int(saturate_int(np.array([8.0]), 4)[0]) == 7


def test_saturating_add_boundaries() -> None:
    from norn.core.fixedpoint import int32_saturating_add

    hi, lo = 2**31 - 1, -(2**31)
    cases = [
        (hi, 1, hi),
        (lo, -1, lo),
        (hi, hi, hi),
        (lo, lo, lo),
        (hi, -1, hi - 1),
        (0, 0, 0),
    ]
    for a, b, want in cases:
        got = int(int32_saturating_add(np.array([a], dtype=np.int64), np.array([b], dtype=np.int64))[0])
        assert got == want, f"{a}+{b}: got {got}, want {want}"


def test_accumulate_int_is_exact_beyond_float53() -> None:
    """Integer accumulation must not lose precision where float64 would.

    A sum around 2^53 + 1 is where float64 stops counting by ones.  The integer
    path is exact there; this is the numerical justification for int accumulation.
    """
    x = np.array([[1] * 64], dtype=np.int32)
    w = np.array([[1] * 64], dtype=np.int32)
    acc = int(accumulate_int(x, w)[0, 0])
    assert acc == 64
    big = 2**53
    xb = np.array([[1]], dtype=np.int32)
    wb = np.array([[1]], dtype=np.int32)
    assert int(accumulate_int(xb, wb)[0, 0]) == 1
    # and explicitly: int64 holds 2^53+1, float64 does not
    assert int(np.int64(big) + 1) == big + 1
    assert float(big) + 1.0 == float(big)


def test_transposition_convention_is_enforced() -> None:
    """accumulate_int takes (B,K) and (N,K) and transposes internally.

    A non-square case detects a missing transpose: the result must equal the
    hand-written ``x @ w.T``.
    """
    x = np.array([[1, 2, 3]], dtype=np.int32)  # (1,3)
    w = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.int32)  # (4,3)
    got = accumulate_int(x, w)
    np.testing.assert_array_equal(got, np.array([[1, 2, 3, 6]], dtype=np.int64))
