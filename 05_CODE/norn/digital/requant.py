"""Requantisation: int32 accumulator -> narrow code, with one integer multiply.

The datapath
============
After a tile accumulates ``acc = sum_k xq[k] * wq[k]`` we hold an integer in the
tile's accumulator.  The real value it represents is

    y_real = acc * s_x * s_w                    (s_x, s_w the quantiser scales)

and the next layer wants a code at scale ``s_y``:

    yq = round(y_real / s_y) = round(acc * (s_x*s_w/s_y)) = round(acc * M)

with ``M = s_x*s_w/s_y``.  A float multiplier is expensive and non-deterministic
across platforms, so production inference engines (Jacob et al., CVPR 2018,
§2.2) use a *fixed-point* multiplier:

    M  = M0 * 2**-n,   M0 = round(M * 2**n) in [0.5, 1) * 2**31   (int32)
    yq = saturate( round_shift(acc * M0, n) )

with ``round_shift(a, n) = (a + (1 << (n-1))) >> n`` for ``a >= 0`` and the
symmetric variant for negatives.  This module implements exactly that, including
the int32 wraparound risk: ``acc * M0`` needs 32+n bits, so hardware uses a
64-bit product (one DSP slice) and then a shift.  `RequantMultiplier` stores
``m0`` and ``shift`` and `multiplier_from_scale` derives them the way TFLite's
`QuantizeMultiplier` does.

Why this is worth modelling
===========================
The fixed-point multiplier has three error sources the float path does not:
1. ``M0`` is quantised to 31 bits of mantissa (relative error <= 2**-31);
2. the right shift truncates, so rounding must be added explicitly — a naive
   ``>>`` biases the result toward -inf and that bias accumulates over 100+
   layers;
3. the int32 accumulator saturates *before* the multiply.

With a 31-bit multiplier the multiplier-quantisation error is ~1e-9 relative,
far below the code quantisation step, so the difference versus float
requantisation is dominated by (2) and (3).  We measure it rather than assert it:
`tests/unit/test_digital_requant.py` and `experiments/a2/raw_data/` report the
fraction of outputs whose int-requant code differs from the float-requant code.
The expected result is "a small fraction of ties, never more than 1 LSB", and
that is what makes the shortcut defensible.

Per-channel scales
==================
Per-output-channel scales mean one ``(m0, shift)`` pair per output column; the
unit stores them in a register file (``n`` entries) and applies them column-wise.
Per-group (block) quantisation needs one pair per group *per output*, which is
the area cost that makes INT4 block size a real design decision.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "RequantMultiplier",
    "multiplier_from_scale",
    "requantize",
    "requantize_float",
    "round_shift",
    "compare_requant",
    "_requantize_elementwise",
]


def round_shift(acc: np.ndarray, shift) -> np.ndarray:
    """Arithmetic right shift with round-half-away-from-zero on the magnitude.

    Jacob et al. use ``(x + (1 << (n-1))) >> n`` for non-negative x.  Applying
    the same rule to ``|x|`` and restoring the sign is the standard symmetric
    form: it has no DC bias (unlike a plain arithmetic shift) and no signed
    overflow corner case in the ``+ (1<<(n-1))`` term, because the addition
    happens on a non-negative magnitude.  ``shift = 0`` is the identity.

    ``shift`` may be an array of the same shape as ``acc`` (a per-lane shifter),
    which is what a per-token activation scale requires.
    """
    a = np.asarray(acc, dtype=np.int64)
    s = np.asarray(shift)
    if s.ndim == 0:
        n = int(s)
        if n < 0:
            raise ValueError("shift must be >= 0")
        if n == 0:
            return a.copy()
        mag = np.abs(a)
        q = (mag + (np.int64(1) << (n - 1))) >> n
        return np.where(a < 0, -q, q)
    if np.any(s < 0):
        raise ValueError("shift must be >= 0")
    s64 = s.astype(np.int64)
    mag = np.abs(a)
    # (1 << (s-1)) with s possibly 0: use where to avoid shifting by -1.
    half = np.where(s64 > 0, np.int64(1) << np.maximum(s64 - 1, 0), np.int64(0))
    q = np.where(s64 > 0, (mag + half) >> np.maximum(s64, 0), mag)
    return np.where(a < 0, -q, q)


@dataclass(frozen=True)
class RequantMultiplier:
    """A fixed-point multiplier ``M = m0 * 2**-shift`` plus its target format.

    ``m0``
        Mantissa in ``[2**30, 2**31)`` for a normalised multiplier
        (``0.5 <= m * 2**31 < 1``); ``0`` when the scale ratio is zero.
    ``shift``
        Right shift, ``-31 .. 62``.  **Negative values are a left shift** and
        occur only when ``M >= 1``, i.e. when the output scale is *coarser* than
        the input product scale.  That is the case where the requant unit emits a
        larger code than the accumulator, and it costs a shifter, not a
        multiplier — which is why the datapath has a bidirectional barrel
        shifter and no float multiplier at all.
    ``out_bits``
        Width of the produced code; saturation is symmetric
        ``[-qmax, qmax]``.
    """

    m0: int
    shift: int
    out_bits: int

    def __post_init__(self) -> None:
        if self.shift < -31 or self.shift > 62:
            raise ValueError(f"shift={self.shift} outside modelled range -31..62")
        if not 2 <= self.out_bits <= 32:
            raise ValueError(f"out_bits={self.out_bits} unsupported")
        if not 0 <= self.m0 < (1 << 32):
            raise ValueError(f"m0={self.m0} does not fit an unsigned/int32 multiplier")

    @property
    def qmax(self) -> int:
        return (1 << (self.out_bits - 1)) - 1

    @property
    def qmin(self) -> int:
        """Symmetric lower bound ``-qmax``.

        Contract §3: the two's-complement minimum ``-2**(b-1)`` exists but Norn's
        symmetric quantisers never emit it, so saturation clamps to ``-qmax`` and
        the whole datapath has one consistent integer range.  Using ``-2**(b-1)``
        here would also make the requantiser's output range differ from the
        quantiser's, which is exactly the kind of mismatch that produces an
        off-by-one-then-clipped DC bias after a few layers.
        """
        return -((1 << (self.out_bits - 1)) - 1)

    @property
    def value(self) -> float:
        """The real multiplier ``m0 * 2**-shift`` this register pair encodes."""
        return self.m0 * (2.0 ** -self.shift)

    def apply(self, acc) -> np.ndarray:
        """Requantise an accumulator array to ``out_bits`` codes.

        Three hardware behaviours are modelled explicitly:

        * the product ``acc * m0`` is taken in int64 because a 32-bit DSP slice
          widens to 64 bits — but int64 is itself finite, so a product that
          would leave int64 is *detected before the multiply* and saturated.  A
          naive ``a * m0`` wraps there and turns a large positive accumulator
          into a small negative code, which is the classic "one bad token
          destroys the layer" failure;
        * a right shift rounds symmetrically (no DC bias);
        * the result saturates to the symmetric range ``[-qmax, qmax]``.
        """
        a = np.asarray(acc, dtype=np.int64)
        m0 = np.int64(self.m0)
        # int64 headroom: saturate anything whose product would exceed 2**62.
        limit = np.int64(1) << np.int64(62)
        if self.m0 == 0:
            return np.zeros(a.shape, dtype=np.int32)
        # |a| * m0 <= 2**62  <=>  |a| <= 2**62 // m0
        max_acc = limit // m0
        big = np.abs(a) > max_acc
        safe_a = np.where(big, np.int64(0), a)
        prod = safe_a * m0

        if self.shift >= 0:
            q = round_shift(prod, self.shift)
        else:
            left = -self.shift
            # prod << left must stay inside int64 headroom too.
            room = limit >> np.int64(left)
            too_big = np.abs(prod) > room
            q = np.where(too_big, np.where(prod < 0, -limit, limit),
                         prod << np.int64(left))
        q = np.where(big, np.where(a < 0, -limit, limit), q)
        return np.clip(q, self.qmin, self.qmax).astype(np.int32)

    def to_dict(self) -> dict[str, int | float]:
        return {
            "m0": self.m0,
            "shift": self.shift,
            "out_bits": self.out_bits,
            "value": self.value,
        }


def multiplier_from_scale(ratio: float, out_bits: int = 8, *, max_shift: int = 62) -> RequantMultiplier:
    """Derive ``(m0, shift)`` for ``M = ratio`` exactly as TFLite does.

    Algorithm (from `tensorflow/lite/kernels/internal/quantization_util.cc`):

    1. write ``ratio = m * 2**e`` with ``m in [0.5, 1)``;
    2. quantise ``m`` to 31 bits of mantissa;
    3. if that rounds up to ``1.0``, halve it and increment ``e``.

    Step 3 is the subtle one: rounding ``m`` can push it to exactly ``1.0``,
    which no longer fits ``[0.5, 1)`` and silently doubles the multiplier if it is
    not renormalised.  A test with ``ratio`` just under a power of two covers it.
    ``shift = -e`` is negative for ``ratio >= 1``; see `RequantMultiplier`.
    """
    r = float(ratio)
    if not np.isfinite(r):
        raise ValueError("ratio must be finite")
    if r <= 0.0:
        # Degenerate scale (all-zero scale ratio).  A zero multiplier maps every
        # accumulator to code 0, which is the correct real value (0.0).
        return RequantMultiplier(m0=0, shift=0, out_bits=out_bits)
    m, e = np.frexp(r)  # r = m * 2**e, m in [0.5, 1)
    q = int(round(m * (1 << 31)))
    if q == (1 << 31):
        q //= 2
        e += 1
    # M = m * 2**e ~= (q * 2**-31) * 2**e = q * 2**(e-31), so shift = 31 - e.
    shift = 31 - int(e)
    if shift > max_shift:
        raise ValueError(f"scale ratio {ratio:.3e} needs shift {shift}, outside model")
    if shift < -31:
        raise ValueError(f"scale ratio {ratio:.3e} needs a left shift of {-shift} bits")
    return RequantMultiplier(m0=q, shift=shift, out_bits=out_bits)


def requantize(
    acc,
    ratio,
    out_bits: int = 8,
    *,
    returns_codes: bool = True,
):
    """Requantise ``acc`` by ``M = ratio`` using the integer multiplier path.

    ``ratio`` may be a scalar, one value per output column (per-channel
    requantisation, broadcast along rows) or a full array matching ``acc`` (per
    element, which is what per-token x per-channel requires).  Returns int32
    codes.
    """
    a = np.asarray(acc, dtype=np.int64)
    r = np.asarray(ratio, dtype=np.float64)
    if r.ndim == 0:
        return multiplier_from_scale(float(r), out_bits).apply(a)
    if r.shape == a.shape:
        return _requantize_elementwise(a, r, out_bits)
    if a.ndim >= 2 and r.ndim == 1:
        if r.shape[0] != a.shape[1]:
            raise ValueError(
                f"ratio has {r.shape[0]} entries, accumulator has {a.shape[1]} columns"
            )
        out = np.empty(a.shape, dtype=np.int32)
        for j, rj in enumerate(r):
            out[:, j] = multiplier_from_scale(float(rj), out_bits).apply(a[:, j])
        return out
    raise ValueError(f"ratio shape {r.shape} incompatible with accumulator {a.shape}")


def _requantize_elementwise(a: np.ndarray, r: np.ndarray, out_bits: int) -> np.ndarray:
    """One (m0, shift) pair per element.

    Vectorising the multiplier derivation is worth it because per-token x
    per-channel requantisation is the realistic serving case: B=32 tokens x
    N=4096 channels is 131k multiplier registers *computed per call*, and a
    Python loop over channels would dominate the simulation.  The mantissa and
    shift are computed in float here only to *derive* the register contents; the
    applied arithmetic is still integer, including the int64 headroom clamp.
    """
    m, e = np.frexp(r)
    q = np.rint(m * float(1 << 31)).astype(np.int64)
    bump = q == (1 << 31)
    q = np.where(bump, q // 2, q)
    e = e + bump
    shift = 31 - e.astype(np.int64)
    nonzero = r > 0.0
    q = np.where(nonzero, q, 0).astype(np.int64)

    limit = np.int64(1) << np.int64(62)
    max_acc = np.where(q > 0, limit // np.maximum(q, 1), limit)
    big = np.abs(a) > max_acc
    prod = np.where(big, np.int64(0), a) * q

    right = (~(shift < 0)) & nonzero
    left = (shift < 0) & nonzero
    qq = np.zeros(a.shape, dtype=np.int64)
    if np.any(right):
        s = np.maximum(shift, 0)
        mag = np.abs(prod)
        half = np.where(s > 0, np.int64(1) << np.maximum(s - 1, 0), np.int64(0))
        rounded = np.where(prod < 0, -((mag + half) >> s), (mag + half) >> s)
        qq = np.where(right, rounded, qq)
    if np.any(left):
        ls = np.maximum(-shift, 1)
        room = limit >> ls
        too_big = np.abs(prod) > room
        shifted = prod << ls
        qq = np.where(left, np.where(too_big, np.where(prod < 0, -limit, limit), shifted), qq)
    qq = np.where(big, np.where(a < 0, -limit, limit), qq)
    qmax = (1 << (out_bits - 1)) - 1
    return np.clip(qq, -qmax, qmax).astype(np.int32)


def requantize_float(acc, ratio, out_bits: int = 8) -> np.ndarray:
    """The float-scale requantisation this replaces (the accuracy baseline).

    ``round_half_to_even`` then saturate, exactly what a float pipeline does.
    Kept in the codebase so the integer path can be scored against it rather
    than against an idealisation.
    """
    a = np.asarray(acc, dtype=np.float64)
    r = np.asarray(ratio, dtype=np.float64)
    if r.ndim == 1:
        r = r[None, :]
    q = np.rint(a * r)
    qmax = (1 << (out_bits - 1)) - 1
    return np.clip(q, -qmax, qmax).astype(np.int32)


def compare_requant(acc, ratio, out_bits: int = 8) -> dict[str, float]:
    """Score the integer multiplier against the float requantiser.

    Returns the fraction of codes that differ, the max LSB difference, and the
    relative difference in the *real* values (after the common output scale).
    This is the measurement the documentation quotes.
    """
    int_codes = requantize(acc, ratio, out_bits)
    flt_codes = requantize_float(acc, ratio, out_bits)
    diff = int_codes.astype(np.int64) - flt_codes.astype(np.int64)
    a = np.abs(diff)
    return {
        "n": float(np.size(diff)),
        "frac_differ": float(np.mean(diff != 0)),
        "max_lsb_diff": float(a.max()) if a.size else 0.0,
        "mean_abs_lsb_diff": float(a.mean()) if a.size else 0.0,
        # Fraction of lanes that differ by more than one LSB: must be exactly 0
        # for a correct 31-bit multiplier, and it is asserted in the tests.
        "frac_off_by_more_than_1_lsb": float(np.mean(a > 1)),
    }
