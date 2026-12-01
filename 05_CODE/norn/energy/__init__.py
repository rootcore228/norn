"""Leakage / static-power accounting for Norn.

`norn.core.energy` owns the *dynamic* per-operation table and the ledger.  This
package owns the term that table deliberately does not contain: the energy a
powered circuit dissipates while doing nothing.

Why a separate package instead of an edit to `norn.core.energy`
---------------------------------------------------------------
Static energy is not a per-operation cost.  It is a *power* multiplied by a
*duration*, and it therefore depends on wall-clock time in a way no per-MAC or
per-bit table can express.  Keeping it in its own module makes it structurally
impossible to add a watt to a joule, which is the single most common way an
accelerator energy paper produces an implausible number.

Nothing in this package is `measured`.  There is no power meter in this
environment and no silicon.  Every figure is `estimated` from a published
power-density class and a documented area.
"""

from __future__ import annotations

from .leakage import (
    ENERGY_FIELDS,
    LEAKAGE_DENSITY_BAND_W_PER_MM2,
    LEAKAGE_DENSITY_NOMINAL_W_PER_MM2,
    STATIC_PROVENANCE_NOTE,
    LeakageConfig,
    StaticPower,
    UNIT_BY_KEY,
    WorkloadEnergy,
    converter_static_power_w,
    leakage_power_w,
    static_energy_j,
    static_power_w,
)

__all__ = [
    "ENERGY_FIELDS",
    "LEAKAGE_DENSITY_BAND_W_PER_MM2",
    "LEAKAGE_DENSITY_NOMINAL_W_PER_MM2",
    "STATIC_PROVENANCE_NOTE",
    "LeakageConfig",
    "StaticPower",
    "UNIT_BY_KEY",
    "WorkloadEnergy",
    "converter_static_power_w",
    "leakage_power_w",
    "static_energy_j",
    "static_power_w",
]
