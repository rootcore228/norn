"""The Norn component contract.

This module is the *only* agreed-upon coupling between Norn's subsystems.  Every
simulator, backend and device model imports from here; nothing imports across
subsystem boundaries except through these types (plus `norn.core.units` and
`norn.core.energy`).

Frozen decisions
================

1.  **Linear layer convention.**
    A Transformer linear layer is ``y = x @ W.T + b`` where ``W`` has shape
    ``(N, K)`` = ``(out_features, in_features)`` and ``x`` has shape
    ``(..., K)``.  This matches PyTorch ``nn.Linear``.  Everything else in Norn
    follows it.  A crossbar therefore stores ``G`` of shape ``(K, N)`` with
    ``G[k, n] = W[n, k]``.

2.  **Signed weights are differential.**
    Physical conductances are non-negative.  A signed weight is encoded as the
    pair ``(G_plus, G_minus)`` and the effective weight is the difference.
    There is no "negative conductance" anywhere in the code base.

3.  **Quantisation is affine, symmetric, per-tensor or per-output-channel.**
    ``w ~= scale * code`` with integer ``code`` in ``[-qmax, qmax]``.
    Activations use the same rule.  ``scale`` is float64 everywhere; only
    ``code`` is integral.  Accumulation is integer (or wide fixed-point) and is
    **not** re-quantised inside the array.

4.  **Accumulation is exact until an explicit requantise.**
    Digital MAC arrays accumulate into int32.  Analog arrays accumulate in the
    charge/current domain and are quantised once, by the ADC.  Any code path that
    silently rounds mid-accumulation is a bug.

5.  **All simulation results are float64.**
    Device physics is computed in float64 with SI units.  Int quantisation is
    applied at declared hardware boundaries only.  The reference model is pure
    float64 too, so numerical error is attributable to modelled hardware, not to
    the host language.

6.  **Randomness is seeded and explicit.**
    No module calls ``np.random.*`` global functions.  Every stochastic model
    takes a ``numpy.random.Generator``.  See `norn.core.rng`.

7.  **Energy is accounted, never invented.**
    Components do not report "efficiency".  They append `EnergyEvent`s to an
    `EnergyLedger`; the reported pJ/MAC is a derived quantity and the ledger
    always records the provenance (`measured`, `simulated`, `estimated`).

Coordinate conventions for the analog solver
============================================
A tile is a ``(K x N)`` grid of devices.
Row ``k`` is driven by input ``k`` -> node ``(k, j)``.
Column ``n`` is read out at the bottom node ``(K, n)`` into a transimpedance
amplifier at virtual ground (0 V ideal, or ``R_tia`` finite).
Wire segments have sheet resistance ``R_wire`` per unit segment for the row line
and the column line, and are solved by nodal analysis (see `norn.analog.solver`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol, Sequence, runtime_checkable

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from numpy.typing import NDArray

__all__ = [
    "Provenance",
    "QuantSpec",
    "QuantTensor",
    "LayerShape",
    "MatVecRequest",
    "MatVecResult",
    "TileStats",
    "BackendStats",
    "ComputeBackend",
    "NAUUHandle",
]

Provenance = Literal["measured", "simulated", "estimated"]


# --------------------------------------------------------------------------- #
# Quantisation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class QuantSpec:
    """Declarative description of a fixed-point format.

    ``bits`` is the width of the *code*, signed, two's complement.
    ``qmax`` is ``2**(bits-1) - 1``.
    ``axis=None`` means per-tensor; ``axis=0`` means per-output-channel for a
    ``(N, K)`` weight (one scale per row ``n``), which is what production
    hardware does because it costs N scale registers instead of one.
    """

    bits: int
    symmetric: bool = True
    axis: int | None = None

    def __post_init__(self) -> None:
        if self.bits < 2 or self.bits > 32:
            raise ValueError(f"unsupported bit width {self.bits}")
        if not self.symmetric:
            raise NotImplementedError(
                "Norn fixes symmetric affine quantisation (decision D2, see docs/design_decisions.md)"
            )

    @property
    def qmin(self) -> int:
        return -(1 << (self.bits - 1))

    @property
    def qmax(self) -> int:
        return (1 << (self.bits - 1)) - 1

    @property
    def levels(self) -> int:
        return 1 << self.bits


@dataclass(frozen=True)
class QuantTensor:
    """An integer code array plus its dequantisation scale(s).

    ``codes`` is int32 (never int8/int4) so that arithmetic does not depend on
    numpy's implicit promotion rules.  The *format* width is carried by
    ``spec.bits`` and is enforced by `norn.core.fixedpoint.quantize`.
    """

    codes: "NDArray[np.int32]"
    scale: "NDArray[np.float64] | float"
    spec: QuantSpec

    def __post_init__(self) -> None:
        c = np.asarray(self.codes)
        if c.dtype.kind not in "iu":
            raise TypeError(f"QuantTensor.codes must be integer, got {c.dtype}")
        if c.size and (c.max() > self.spec.qmax or c.min() < self.spec.qmin):
            raise ValueError(
                f"codes exceed {self.spec.bits}-bit range [{self.spec.qmin},{self.spec.qmax}]: "
                f"observed [{c.min()},{c.max()}]"
            )

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.codes.shape)

    def dequantize(self) -> "NDArray[np.float64]":
        """Return the real-valued tensor this code array approximates."""
        s = np.asarray(self.scale, dtype=np.float64)
        if s.ndim and self.spec.axis is not None:
            # broadcast per-channel scale along the declared axis
            shape = [1] * self.codes.ndim
            shape[self.spec.axis] = s.shape[0]
            s = s.reshape(shape)
        return self.codes.astype(np.float64) * s

    def zero_point_energy(self) -> int:
        """Number of nonzero codes — a proxy for how many devices must switch."""
        return int(np.count_nonzero(self.codes))


# --------------------------------------------------------------------------- #
# Shapes and requests
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LayerShape:
    """Geometry of one linear layer, in PyTorch orientation."""

    name: str
    out_features: int  # N
    in_features: int  # K

    @property
    def crossbar_shape(self) -> tuple[int, int]:
        """(rows, cols) of the conductance matrix G = W.T."""
        return (self.in_features, self.out_features)

    @property
    def macs(self) -> int:
        return self.in_features * self.out_features


@dataclass(frozen=True)
class MatVecRequest:
    """A single batched linear operation handed to a compute backend."""

    layer: str
    x: "NDArray[np.float64]"  # (batch, K) or (K,)
    bias: "NDArray[np.float64] | None" = None
    #: Batches smaller than this should not pay an ADC/DAC turnaround per row.
    min_batch: int = 1

    @property
    def batch(self) -> int:
        return int(np.shape(self.x)[0]) if np.ndim(self.x) > 1 else 1

    @property
    def in_features(self) -> int:
        return int(np.shape(self.x)[-1])


@dataclass
class TileStats:
    """Per-tile counters, merged upward into `BackendStats`."""

    matvecs: int = 0
    #: Number of individual device reads (= K*N per matvec before tiling splits)
    device_reads: int = 0
    adc_conversions: int = 0
    dac_conversions: int = 0
    digital_macs: int = 0
    analog_macs: int = 0
    max_abs_error: float = 0.0
    sum_sq_error: float = 0.0
    n_compared: int = 0

    def merge(self, other: "TileStats") -> None:
        self.matvecs += other.matvecs
        self.device_reads += other.device_reads
        self.adc_conversions += other.adc_conversions
        self.dac_conversions += other.dac_conversions
        self.digital_macs += other.digital_macs
        self.analog_macs += other.analog_macs
        self.max_abs_error = max(self.max_abs_error, other.max_abs_error)
        self.sum_sq_error += other.sum_sq_error
        self.n_compared += other.n_compared

    @property
    def rmse(self) -> float:
        if self.n_compared == 0:
            return 0.0
        return float(np.sqrt(self.sum_sq_error / self.n_compared))


@dataclass
class BackendStats:
    """Aggregate result of running a workload through one backend."""

    backend: str
    provenance: Provenance
    tiles: TileStats = field(default_factory=TileStats)
    #: Wall-clock of the *simulation*, not of the modelled hardware.
    simulation_seconds: float = 0.0
    #: Modelled hardware latency in seconds (sum over serialised tile passes).
    modelled_latency_s: float = 0.0
    #: Modelled hardware energy in joules (from the ledger).
    modelled_energy_j: float = 0.0
    extra: dict[str, float] = field(default_factory=dict)

    def summary(self) -> dict[str, float | str]:
        t = self.tiles
        macs = t.analog_macs + t.digital_macs
        out: dict[str, float | str] = {
            "backend": self.backend,
            "provenance": self.provenance,
            "matvecs": t.matvecs,
            "analog_macs": t.analog_macs,
            "digital_macs": t.digital_macs,
            "adc": t.adc_conversions,
            "dac": t.dac_conversions,
            "max_abs_error": t.max_abs_error,
            "rmse": t.rmse,
            "modelled_latency_s": self.modelled_latency_s,
            "modelled_energy_j": self.modelled_energy_j,
            "sim_seconds": self.simulation_seconds,
        }
        if macs:
            out["modelled_pj_per_mac"] = self.modelled_energy_j / macs * 1e12
        return out


# --------------------------------------------------------------------------- #
# The backend protocol
# --------------------------------------------------------------------------- #
@runtime_checkable
class ComputeBackend(Protocol):
    """Anything that can execute Norn's linear layers.

    The runtime only ever asks a backend for `linear`.  Softmax, LayerNorm,
    residual adds, RoPE and sampling are Digital Domain operations and are *not*
    part of this protocol: no Norn variant proposes doing those in a crossbar.

    Implementations
    ---------------
    - `simulator.mathematical.reference.ReferenceBackend`  (float64 oracle)
    - `simulator.digital.backend.DigitalBackend`
    - `simulator.analog.backend.AnalogBackend`
    - `simulator.hybrid.backend.HybridBackend`
    """

    name: str

    def prepare(self, shape: LayerShape, weight: "NDArray[np.float64]") -> None:
        """Program (or cache) the weights of one layer.  Idempotent."""

    def linear(self, req: MatVecRequest) -> "NDArray[np.float64]":
        """Return ``x @ W.T + bias`` as float64, shape ``(batch, N)``."""

    def stats(self) -> BackendStats:
        """Snapshot of counters.  Must not reset them."""

    def reset_stats(self) -> None:
        """Zero all counters."""


@runtime_checkable
class NAUUHandle(Protocol):
    """What the runtime needs from the adaptive update unit."""

    def active_lora_scale(self, layer: str) -> float:
        """Effective alpha/r scaling for a layer, 0.0 when no adapter is loaded."""

    def residual(self, layer: str, x: "NDArray[np.float64]") -> "NDArray[np.float64]":
        """Return the LoRA delta contribution ``x @ (B@A).T * scale`` for one layer."""

    def generation(self) -> int:
        """Monotonic update generation, used for KV-cache invalidation."""
