"""Norn memory: the ROM-CIM weight store and the priced hierarchy."""

from .hierarchy import (
    DEFAULT_HIERARCHY,
    Hierarchy,
    MemoryLevel,
    decode_accesses,
    default_levels,
    prefill_accesses,
)
from .rom_cim import (
    ROMCIMConfig,
    ROMSpec,
    ROMTile,
    ROMWeightStore,
    footprint_report,
    quantise_weight_bits,
    storage_bytes,
)

__all__ = [
    "DEFAULT_HIERARCHY",
    "Hierarchy",
    "MemoryLevel",
    "ROMCIMConfig",
    "ROMSpec",
    "ROMTile",
    "ROMWeightStore",
    "decode_accesses",
    "default_levels",
    "footprint_report",
    "prefill_accesses",
    "quantise_weight_bits",
    "storage_bytes",
]
