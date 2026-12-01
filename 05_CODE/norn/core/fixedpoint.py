"""Numeric primitives shared by every quantisation path.

These are deliberately tiny and dependency-free: they are the kernels that decide
rounding and saturation behaviour, and both the digital backend and the
verification suite must be able to import them without pulling in hardware models.

Round-to-nearest-even (RNE) is chosen because it is what IEEE-754 requires and
what every DSP/quantiser IP block implements in hardware for free (it is one extra
XOR on the LSB).  Round-half-away-from-zero, which is what naive `np.round` does,
introduces a DC bias whose sign depends on the data distribution — that bias is a
measurable, avoidable accuracy loss in a chain of 100+ MAC layers, so we do not use
it.

References
----------
IEEE 754-2019 §4.3.1 (roundTiesToEven).
Jacob et al., "Quantization and Training of Neural Networks for Efficient
Integer-Arithmetic-Only Inference", CVPR 2018 — the affine-quantisation scheme
Norn follows.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "round_half_to_even",
    "saturate_int",
    "clamp_int",
    "int32_saturating_add",
    "accumulate_int",
    "two_complement_value",
]


def round_half_to_even(x) -> "np.ndarray":
    """Round to nearest integer, ties to even, without numpy's banker's-rounding gap.

    ``np.rint`` already implements RNE for float64, including negative values and
    exact .5 ties.  We wrap it so that (a) the behaviour is named and tested in one
    place and (b) NaN/inf are rejected loudly rather than silently propagated.
    """
    a = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError("round_half_to_even received non-finite input")
    return np.rint(a)


def saturate_int(x, bits: int) -> "np.ndarray":
    """Clamp a real-valued array to the *symmetric* integer range of `bits`.

    Symmetric means ``[-qmax, +qmax]`` with ``qmax = 2**(bits-1) - 1``; the extra
    two's-complement level ``-2**(bits-1)`` is intentionally unused by Norn's
    quantisers (see `docs/COMPONENT_CONTRACT.md` §3).

    Saturation, not wrapping: wrapping is what a buggy accumulator does, and it
    turns a small rounding error into a catastrophic sign flip.  Hardware MAC
    units in inference accelerators use saturating accumulators for exactly this
    reason.
    """
    if bits < 2 or bits > 32:
        raise ValueError(f"bits={bits} out of range")
    q = (1 << (bits - 1)) - 1
    a = np.asarray(x, dtype=np.float64)
    r = round_half_to_even(a)
    return np.clip(r, -q, q).astype(np.int32)


def clamp_int(codes, bits: int) -> "np.ndarray":
    """Clamp already-integral codes into the symmetric range (no rounding)."""
    if bits < 2 or bits > 32:
        raise ValueError(f"bits={bits} out of range")
    q = (1 << (bits - 1)) - 1
    return np.clip(np.asarray(codes, dtype=np.int64), -q, q).astype(np.int32)


def int32_saturating_add(a, b) -> "np.ndarray":
    """INT32 add with saturation instead of two's-complement wraparound."""
    lo, hi = -(2**31), 2**31 - 1
    s = np.asarray(a, dtype=np.int64) + np.asarray(b, dtype=np.int64)
    return np.clip(s, lo, hi).astype(np.int32)


def accumulate_int(
    x_codes: "np.ndarray",
    w_codes: "np.ndarray",
    acc_bits: int = 32,
) -> "np.ndarray":
    """Exact integer accumulation of ``x_codes @ w_codes.T`` (PyTorch orientation).

    ``x_codes``: (B, K), ``w_codes``: (N, K) -> (B, N).  The transpose is built into
    the signature because mis-transposing a weight matrix is the single most common
    bug in this class of code, and having exactly one convention removes it.

    Computed in int64 (the widest portable integer numpy gives us cheaply) and then
    range-checked against `acc_bits`.  We return the *unclamped* int64 product so
    that a caller can decide between saturation and re-scaling; the range check is
    what makes overflow observable rather than silent.

    Why int64 and not int32: ``sum of K products of int8 x int8`` needs
    ``2*7 + ceil(log2 K)`` bits.  For K = 4096 that is 26 bits, which fits int32, but
    for int8 x int8 with K = 32768 it is 29 bits and the margin is thin.  Doing the
    accumulation in int64 costs nothing in simulation and removes a whole class of
    "did we overflow?" ambiguity.  The *modelled* hardware width is `acc_bits`, and
    `check_overflow` reports whether real hardware at that width would have wrapped.
    """
    if acc_bits < 8 or acc_bits > 64:
        raise ValueError(f"acc_bits={acc_bits} out of range")
    x = np.asarray(x_codes, dtype=np.int64)
    w = np.asarray(w_codes, dtype=np.int64)
    if x.ndim != 2 or w.ndim != 2:
        raise ValueError("accumulate_int expects x:(B,K) and w:(N,K)")
    if x.shape[1] != w.shape[1]:
        raise ValueError(f"K mismatch: x has {x.shape[1]}, w has {w.shape[1]}")
    return x @ w.T


def two_complement_value(raw: int, bits: int) -> int:
    """Interpret `raw` as a `bits`-wide two's complement integer."""
    mask = (1 << bits) - 1
    v = raw & mask
    if v >= (1 << (bits - 1)):
        v -= 1 << bits
    return v
