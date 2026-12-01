"""Level 1: the mathematical reference model.

This module is the *oracle*.  It exists so that every hardware model in Norn can be
scored as "how far from the ideal float64 computation did you drift, and what did
that drift cost in joules".  It is intentionally boring: numpy dense matmul in
float64, plus an independent fixed-point emulation path for integer-exactness
checks.

It imports nothing from `norn.analog`, `norn.digital`, `simulator.analog` or
`simulator.digital`.  That isolation is the only thing that makes a differential
test meaningful — if the oracle shared arithmetic with the thing under test, a
shared bug would be invisible.  `tests/regression/test_oracle_isolation.py`
enforces this by static import analysis.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from norn.core.contracts import BackendStats, LayerShape, MatVecRequest, Provenance

__all__ = ["ReferenceBackend", "exact_int_linear", "affine_reference", "affine_quantize_ref"]


def affine_quantize_ref(x: np.ndarray, bits: int, axis: int | None = None):
    """Quantise a float tensor symmetrically, returning ``(codes, scale)``.

    Written from the definition rather than by calling `norn.digital.quant`, so the
    oracle and the implementation cannot share a bug:

        qmax   = 2**(bits-1) - 1
        scale  = max|x| / qmax            (per-tensor, or per slice along `axis`)
        code   = clip(round(x / scale), -qmax, qmax)
        x_hat  = code * scale

    A tensor that is all zeros gets ``scale = 1.0`` and ``codes = 0``, so
    dequantisation is exact instead of 0*inf.
    """
    a = np.asarray(x, dtype=np.float64)
    if bits < 2:
        raise ValueError("bits must be >= 2")
    qmax = (1 << (bits - 1)) - 1
    if axis is None:
        amax = float(np.max(np.abs(a))) if a.size else 0.0
        scale = amax / qmax if amax > 0 else 1.0
    else:
        red_axes = tuple(i for i in range(a.ndim) if i != axis)
        amax = np.max(np.abs(a), axis=red_axes, keepdims=True) if a.size else np.zeros(1)
        scale = np.where(amax > 0, amax / qmax, 1.0)
    codes = np.clip(np.rint(a / scale), -qmax, qmax).astype(np.int32)
    return codes, (float(scale) if axis is None else np.asarray(scale, dtype=np.float64))


def exact_int_linear(
    x_codes: np.ndarray,
    w_codes: np.ndarray,
    scale_x: float | np.ndarray,
    scale_w: float | np.ndarray,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """Integer-exact affine quantised linear layer, dequantised once at the end.

    Implements the Jacob et al. integer-only scheme *without* the float-multiplier
    trick: the product is accumulated exactly in int64, and the scale is applied
    once to the accumulator.  This is the mathematically correct answer, and it is
    what the digital backend must reproduce through hardware-shaped steps.

    ``x_codes``: (B, K) int32, ``w_codes``: (N, K) int32
    ``scale_x``: scalar (per-tensor) or (K,) (per-input-feature)
    ``scale_w``: scalar (per-tensor) or (N,) (per-output-channel)

    Returning the *mathematically exact* dequantisation matters: when
    ``scale_x`` is per-K it cannot be folded into the per-output scale, so a
    hardware design that requires folding must be shown to lose accuracy.
    """
    x = np.asarray(x_codes, dtype=np.int64)
    w = np.asarray(w_codes, dtype=np.int64)
    if x.ndim != 2 or w.ndim != 2:
        raise ValueError("expected x:(B,K) and w:(N,K)")
    if x.shape[1] != w.shape[1]:
        raise ValueError(f"K mismatch: {x.shape[1]} vs {w.shape[1]}")
    acc = x @ w.T  # (B, N), exact
    sw = np.asarray(scale_w, dtype=np.float64)
    if sw.ndim:
        if sw.shape[0] != w.shape[0]:
            raise ValueError("per-N weight scale has wrong length")
        sw = sw[None, :]
    sx = np.asarray(scale_x, dtype=np.float64)
    if sx.ndim == 0:
        out = acc.astype(np.float64) * (float(sx) * sw)
    else:
        if sx.shape[0] != x.shape[1]:
            raise ValueError("per-K activation scale has wrong length")
        out = (x.astype(np.float64) * sx[None, :]) @ w.T.astype(np.float64) * sw
    if bias is not None:
        out = out + np.asarray(bias, dtype=np.float64)[None, :]
    return out


def affine_reference(x: np.ndarray, w: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    """Unquantised float64 reference: ``x @ w.T + b``."""
    y = np.asarray(x, dtype=np.float64) @ np.asarray(w, dtype=np.float64).T
    if bias is not None:
        y = y + np.asarray(bias, dtype=np.float64)[None, :]
    return y


@dataclass
class ReferenceBackend:
    """The float64 oracle as a `ComputeBackend`.

    Records host wall-clock (as *time*, never as energy) and MAC counts so the
    energy report can price out a naive DRAM-fed digital design using the same
    accounting used for the hardware backends.
    """

    name: str = "reference"
    provenance: Provenance = "simulated"
    _weights: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    _stats: BackendStats = field(
        default_factory=lambda: BackendStats("reference", "simulated"), repr=False
    )

    def prepare(self, shape: LayerShape, weight: np.ndarray) -> None:
        w = np.asarray(weight, dtype=np.float64)
        expect = (shape.out_features, shape.in_features)
        if w.shape != expect:
            raise ValueError(f"layer {shape.name}: weight shape {w.shape} != {expect}")
        self._weights[shape.name] = w

    def linear(self, req: MatVecRequest) -> np.ndarray:
        w = self._weights.get(req.layer)
        if w is None:
            raise KeyError(f"layer {req.layer!r} not prepared")
        x = np.atleast_2d(np.asarray(req.x, dtype=np.float64))
        if x.shape[1] != w.shape[1]:
            raise ValueError(
                f"layer {req.layer}: x has K={x.shape[1]}, weight K={w.shape[1]}"
            )
        t0 = time.perf_counter()
        y = x @ w.T
        if req.bias is not None:
            y = y + np.asarray(req.bias, dtype=np.float64)[None, :]
        self._stats.simulation_seconds += time.perf_counter() - t0
        self._stats.tiles.matvecs += 1
        self._stats.tiles.digital_macs += req.batch * w.size
        self._stats.tiles.n_compared += int(y.size)
        return y

    def stats(self) -> BackendStats:
        return self._stats

    def reset_stats(self) -> None:
        self._stats = BackendStats(self._stats.backend, self._stats.provenance)

    def matmul(self, x, w, bias=None) -> np.ndarray:
        """Stateless helper for tests that do not want to program a layer."""
        return affine_reference(x, w, bias)
