from __future__ import annotations

"""Norn core: contracts, units, energy accounting, fixed-point arithmetic."""

from .contracts import (
    BackendStats,
    ComputeBackend,
    LayerShape,
    MatVecRequest,
    NAUUHandle,
    Provenance,
    QuantSpec,
    QuantTensor,
    TileStats,
)
from .energy import DEFAULT_TECH, HOROWITZ_45NM, EnergyLedger, EnergyEvent, TechPoint
from .rng import RngStream
from .units import (
    FJ,
    GB,
    GHZ,
    K_B,
    MW,
    NJ,
    PJ,
    PS,
    Q_E,
    T_AMBIENT,
    VDD_ANALOG,
    VDD_LOGIC,
    V_REF_ANALOG,
    V_THERMAL,
)

__all__ = [
    "BackendStats",
    "ComputeBackend",
    "LayerShape",
    "MatVecRequest",
    "NAUUHandle",
    "Provenance",
    "QuantSpec",
    "QuantTensor",
    "TileStats",
    "EnergyLedger",
    "EnergyEvent",
    "TechPoint",
    "DEFAULT_TECH",
    "HOROWITZ_45NM",
    "RngStream",
    "FJ",
    "GB",
    "GHZ",
    "K_B",
    "MW",
    "NJ",
    "PJ",
    "PS",
    "Q_E",
    "T_AMBIENT",
    "VDD_ANALOG",
    "VDD_LOGIC",
    "V_REF_ANALOG",
    "V_THERMAL",
]
