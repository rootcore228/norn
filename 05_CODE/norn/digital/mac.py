"""Integer MAC arrays and the accumulator-width analysis.

Real digital CIM hardware does *not* accumulate in the width the host language
gives it.  It has a fixed, narrow accumulator (INT32 in every shipping NPU;
INT16/INT20 for some edge parts) and the width is chosen from the worst case of
the format and the dot length.  A simulator that accumulates in int64 and calls
that "the hardware" hides exactly the failure mode that matters: at INT8 x INT8
with K = 32768 the accumulator needs 29 bits and the margin to INT32 is 2 bits —
but at INT8 x INT8 with K = 2**20 it overflows, and the layer produces garbage
with no error message.  So this module always produces three things:

    values      exact int64 accumulator (what the arithmetic means)
    overflowed  bool mask of lanes whose exact value does not fit `acc_bits`
    saturated   int32 value a saturating accumulator would have yielded

`mac_array` follows the frozen contract (§8) and returns the ``int32`` array a
real datapath would produce; ``mac_array(..., full=True)`` returns the
`AccumulatorResult` with all three, which is what an experiment should log.

Accumulator width
=================
For activation codes in ``[-qa, qa]`` with ``qa = 2**(a-1) - 1`` and weight codes
in ``[-qw, qw]``, every product satisfies

    |x*w| <= qa*qw < 2**(a-1) * 2**(w-1) = 2**(a+w-2)

so a K-term dot product satisfies

    |acc| <= K * 2**(a+w-2) = 2**(a + w - 2 + ceil(log2 K))

A B-bit two's complement register holds ``[-2**(B-1), 2**(B-1) - 1]``, so
overflow is *impossible* when

    B >= a + w - 2 + ceil(log2 K) + 1          (signed headroom bit)

which is the formula implemented by `bits_needed`.  Two subtleties:

* ``ceil(log2 K)`` for non-power-of-two K is conservative by design; the exact
  bound is ``ceil(log2 K)`` because ``K <= 2**ceil(log2 K)``.
* the bound uses ``qmax``, not ``2**(b-1)``.  Using the full negative level
  ``-2**(b-1)`` would add one bit for the single corner case where every term
  hits it simultaneously; Norn's symmetric quantiser never emits that code, so
  the headroom bit is genuinely spare.

Worked values (from `experiments/a2/raw_data/accumulator_widths.csv`):

    INT8 x INT8, K=1024  -> 8+8-2+10+1 = 25 bits   (INT32 has 7 bits spare)
    INT8 x INT8, K=4096  -> 27 bits
    INT4 x INT4, K=4096  -> 4+4-2+12+1 = 19 bits   (INT16 would suffice)
    INT8 x INT4, K=4096  -> 23 bits

Bit-serial ("temporal") encoding
================================
Some digital CIMs store weights in SRAM banks one or two bits per pass and
accumulate shifted partial products instead of instantiating a full
multiplier.  `bit_serial_dot` models that: with ``group_bits=g`` the weight code
is sliced into ``ceil(w/g)`` g-bit groups, each pass contributes
``x * group * 2**(g*j)`` and the results are summed.  The arithmetic is exact
(same integer result), so the only thing that changes is *cost*:

    multiplier energy  ~ (width of the multiplier) ~ g bits instead of w bits
    passes             ~ ceil(w / g)
    latency            ~ ceil(w / g) x one pass

For INT4 weights, g=1 removes the multiplier entirely (sign-controlled
add/subtract) at 4 passes; g=2 halves multiplier width at 2 passes; g=4 is one
pass.  So the trade is area/energy versus latency, and the model exposes the
pass count so the scheduler can charge for it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from norn.core.fixedpoint import accumulate_int

__all__ = [
    "AccumulatorResult",
    "mac_array",
    "mac_array_full",
    "bits_needed",
    "max_abs_accumulator",
    "exact_bits_needed",
    "int4_dot",
    "int8_dot",
    "bit_serial_dot",
    "bit_serial_passes",
    "probe_widths",
]


def _ceil_log2(k: int) -> int:
    """``ceil(log2 k)`` for integer k >= 1 (exact, no floating point)."""
    if k < 1:
        raise ValueError("k must be >= 1")
    return (k - 1).bit_length()


def bits_needed(k: int, act_bits: int, weight_bits: int) -> int:
    """Accumulator width that provably cannot overflow for a K-term dot product.

        B = a + w - 2 + ceil(log2 K) + 1

    See the module docstring for the derivation.  This is a *sufficient* bound
    constructed from the worst-case product magnitude, so it is tight for
    adversarial inputs (all codes at ``+qmax``) and conservative for typical
    data by a few bits.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if act_bits < 2 or weight_bits < 2:
        raise ValueError("bit widths must be >= 2")
    return act_bits + weight_bits - 2 + _ceil_log2(k) + 1


def max_abs_accumulator(k: int, act_bits: int, weight_bits: int) -> int:
    """Exact worst-case ``|acc|``: ``K * qmax_a * qmax_w``."""
    qa = (1 << (act_bits - 1)) - 1
    qw = (1 << (weight_bits - 1)) - 1
    return k * qa * qw


def exact_bits_needed(k: int, act_bits: int, weight_bits: int) -> int:
    """Minimum signed accumulator width, computed from the exact worst case.

        B = bits(|acc|_max) + 1          # +1 for the sign

    This is never larger than `bits_needed` and is the number to use when
    sizing a real accumulator: for K = 4096 at INT8 x INT8 it gives 8 + 8 - 2 +
    12 + 1 = 27 (both agree), but at K = 9 / INT4 it gives 10 where the closed
    form says 11, because ``K*qmax**2 = 441 < 2**9``.  The closed form is what
    you use before you know the data (it is a proof); this one is what you use
    when you do.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    return max_abs_accumulator(k, act_bits, weight_bits).bit_length() + 1


@dataclass(frozen=True)
class AccumulatorResult:
    """Every view of one integer accumulation a hardware model needs.

    ``values``
        The exact mathematical result, int64.  This is what the *algorithm*
        wants; it is what `simulator.mathematical.reference.exact_int_linear`
        computes.
    ``overflowed``
        Boolean lane mask: ``|values| > 2**(acc_bits-1) - 1``.  A lane marked
        True is a hardware correctness failure, not a rounding error.
    ``saturated``
        The int32 value a *saturating* accumulator yields: ``+2**(acc_bits-1)-1``
        for positive overflow, ``-2**(acc_bits-1)`` for negative.  This is what
        the modelled datapath actually returns.
    """

    values: np.ndarray  # int64
    overflowed: np.ndarray  # bool
    saturated: np.ndarray  # int32
    acc_bits: int
    act_bits: int
    weight_bits: int
    k: int

    @property
    def overflow_fraction(self) -> float:
        return float(np.mean(self.overflowed)) if self.overflowed.size else 0.0

    @property
    def any_overflow(self) -> bool:
        return bool(np.any(self.overflowed))

    @property
    def bits_required(self) -> int:
        """Width sufficient for the worst case at this K and format."""
        return bits_needed(self.k, self.act_bits, self.weight_bits)

    @property
    def bits_required_exact(self) -> int:
        """Width actually needed for the worst case (never larger than above)."""
        return exact_bits_needed(self.k, self.act_bits, self.weight_bits)

    def summary(self) -> dict[str, float | int]:
        return {
            "k": self.k,
            "acc_bits": self.acc_bits,
            "bits_required": self.bits_required,
            "bits_required_exact": self.bits_required_exact,
            "overflow_lanes": int(np.count_nonzero(self.overflowed)),
            "overflow_fraction": self.overflow_fraction,
            "max_abs_value": int(np.max(np.abs(self.values))) if self.values.size else 0,
        }


def _infer_bits(a: np.ndarray) -> int:
    """Smallest signed width that holds every code (min 2)."""
    if a.size == 0:
        return 2
    m = int(np.max(np.abs(a)))
    return max(2, m.bit_length() + 1)


def _check_codes(a: np.ndarray, bits: int, what: str) -> None:
    if a.dtype.kind not in "iu":
        raise TypeError(f"{what} codes must be integers, got {a.dtype}")
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    if a.size and (int(a.max()) > qmax or int(a.min()) < qmin):
        raise ValueError(
            f"{what} codes outside {bits}-bit range [{qmin},{qmax}]: "
            f"observed [{int(a.min())},{int(a.max())}]"
        )


def mac_array_full(
    x_codes,
    w_codes,
    acc_bits: int = 32,
    *,
    act_bits: int | None = None,
    weight_bits: int | None = None,
) -> AccumulatorResult:
    """Integer accumulation with exact value, overflow mask and saturated value.

    ``x_codes``: ``(B, K)`` int; ``w_codes``: ``(N, K)`` int (PyTorch
    orientation, so the product is ``x @ w.T``).  ``acc_bits`` is the *modelled
    hardware* accumulator width; the exact product is always computed at int64
    so that overflow is observable instead of silently wrapping.

    ``act_bits``/``weight_bits`` are inferred from the code ranges when not
    given, so a caller that has a `QuantTensor` can pass ``.spec.bits`` to keep
    the reported `bits_required` honest even when all codes are small.
    """
    x = np.asarray(x_codes)
    w = np.asarray(w_codes)
    if x.ndim != 2 or w.ndim != 2:
        raise ValueError("mac_array expects x:(B,K) and w:(N,K)")
    if x.shape[1] != w.shape[1]:
        raise ValueError(f"K mismatch: x has {x.shape[1]}, w has {w.shape[1]}")
    if not 8 <= acc_bits <= 64:
        raise ValueError(f"acc_bits={acc_bits} out of modelled range 8..64")

    if act_bits is None:
        act_bits = _infer_bits(x)
    if weight_bits is None:
        weight_bits = _infer_bits(w)
    if x.dtype.kind not in "iu" or w.dtype.kind not in "iu":
        raise TypeError("mac_array expects integer code arrays")

    exact = accumulate_int(x, w, acc_bits=acc_bits)  # int64, unclamped
    hi = (1 << (acc_bits - 1)) - 1
    lo = -(1 << (acc_bits - 1))
    overflowed = (exact > hi) | (exact < lo)
    saturated = np.clip(exact, lo, hi).astype(np.int32)
    return AccumulatorResult(
        values=exact,
        overflowed=overflowed,
        saturated=saturated,
        acc_bits=acc_bits,
        act_bits=act_bits,
        weight_bits=weight_bits,
        k=x.shape[1],
    )


def mac_array(x_codes, w_codes, acc_bits: int = 32, *, full: bool = False):
    """Frozen-contract entry point (§8): returns the ``int32`` hardware result.

    With ``full=True`` returns the `AccumulatorResult` instead, which is what
    experiments use because it exposes the exact value and the overflow mask.
    The default int32 return is the *saturating* accumulator, matching the
    hardware model: wrapping would turn an overflow into a sign flip.
    """
    res = mac_array_full(x_codes, w_codes, acc_bits=acc_bits)
    return res if full else res.saturated


# --------------------------------------------------------------------------- #
# Format-specific convenience wrappers
# --------------------------------------------------------------------------- #
def _dot(a, b, bits_a: int, bits_b: int, acc_bits: int, full: bool):
    a = np.asarray(a)
    b = np.asarray(b)
    _check_codes(a, bits_a, "activation")
    _check_codes(b, bits_b, "weight")
    return mac_array_full(a, b, acc_bits=acc_bits, act_bits=bits_a, weight_bits=bits_b) \
        if full else mac_array(a, b, acc_bits=acc_bits, full=False)


def int4_dot(x_codes, w_codes, acc_bits: int = 32, *, full: bool = False):
    """INT4 x INT4 dot product, range-checked against the 4-bit code range."""
    return _dot(x_codes, w_codes, 4, 4, acc_bits, full)


def int8_dot(x_codes, w_codes, acc_bits: int = 32, *, full: bool = False):
    """INT8 x INT8 dot product, range-checked against the 8-bit code range."""
    return _dot(x_codes, w_codes, 8, 8, acc_bits, full)


# --------------------------------------------------------------------------- #
# Bit-serial / temporal encoding
# --------------------------------------------------------------------------- #
def bit_serial_passes(weight_bits: int, group_bits: int = 2) -> int:
    """Number of time-multiplexed passes to consume a weight of `weight_bits`."""
    if weight_bits < 2:
        raise ValueError("weight_bits must be >= 2")
    if group_bits < 1:
        raise ValueError("group_bits must be >= 1")
    return -(-weight_bits // group_bits)


def bit_serial_dot(
    x_codes,
    w_codes,
    group_bits: int = 2,
    acc_bits: int = 32,
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Accumulate a dot product by slicing weights into `group_bits`-wide groups.

    Signed weights are handled with the standard offset-binary trick: a
    two's-complement code is split into magnitude groups plus a sign term, and
    the sign group is applied as a conditional negate of the whole partial sum
    (that is one XOR + one add per pass, which is why bit-serial datapaths are
    small).  Because we do the negate once at the end of the serialised
    accumulation the result is *bit-identical* to the parallel multiplier; the
    test suite asserts that against `mac_array`.

    Returns ``(codes, cost)`` where ``cost`` reports the pass count so the
    scheduler can charge latency: ``latency ~= passes``.
    """
    x = np.asarray(x_codes)
    w = np.asarray(w_codes)
    if x.ndim != 2 or w.ndim != 2:
        raise ValueError("bit_serial_dot expects x:(B,K) and w:(N,K)")
    if x.shape[1] != w.shape[1]:
        raise ValueError("K mismatch")
    if weight_bits is None:
        weight_bits = _infer_bits(w)
    if act_bits is None:
        act_bits = _infer_bits(x)
    _check_codes(x, act_bits, "activation")
    _check_codes(w, weight_bits, "weight")

    passes = bit_serial_passes(weight_bits, group_bits)
    w64 = w.astype(np.int64)
    # Magnitude + sign decomposition, which is what a real serialiser stores in
    # SRAM: each cell holds magnitude bits plus a sign bit and does a
    # conditional add/subtract per pass.  The sign is applied *per weight cell*
    # before accumulation; applying it to the summed partial products would be
    # wrong whenever a column mixes signs (i.e. always), and the tests catch it.
    sign = np.sign(w64)                      # -1, 0, +1
    mag = np.abs(w64)
    total = np.zeros((x.shape[0], w.shape[0]), dtype=np.int64)
    mask = (1 << group_bits) - 1
    for j in range(passes):
        group = ((mag >> (group_bits * j)) & mask) * sign
        total = total + (accumulate_int(x, group) << (group_bits * j))

    hi = (1 << (acc_bits - 1)) - 1
    lo = -(1 << (acc_bits - 1))
    overflowed = (total > hi) | (total < lo)
    codes = np.clip(total, lo, hi).astype(np.int32)
    exact = accumulate_int(x, w)
    if not np.array_equal(np.clip(exact, lo, hi), codes):
        raise AssertionError("bit-serial accumulation diverged from parallel MAC")
    cost = {
        "passes": passes,
        "group_bits": group_bits,
        "weight_bits": weight_bits,
        "act_bits": act_bits,
        # Multiplier width is now one group + adder, not the full weight width.
        "multiplier_bits": min(group_bits, act_bits),
        "latency_multiplier": float(passes),
        "overflow_lanes": int(np.count_nonzero(overflowed)),
    }
    return codes, cost


def probe_widths(
    max_k: int = 4096,
    combos: tuple[tuple[int, int], ...] = ((4, 4), (8, 8), (8, 4)),
) -> list[dict[str, int]]:
    """Table of required accumulator widths for the supported formats.

    Used by the documentation and the experiment: one row per (act_bits,
    weight_bits, K).  ``acc_bits=32`` is the design point; a row with
    ``bits_required > 32`` is a configuration that *would* overflow INT32.
    """
    rows: list[dict[str, int]] = []
    k = 1
    while k <= max_k:
        for a, w in combos:
            rows.append(
                {
                    "act_bits": a,
                    "weight_bits": w,
                    "k": k,
                    "bits_required": bits_needed(k, a, w),
                    "max_abs_acc": max_abs_accumulator(k, a, w),
                    "fits_int32": int(bits_needed(k, a, w) <= 32),
                    "fits_int16": int(bits_needed(k, a, w) <= 16),
                }
            )
        k *= 2
    return rows
