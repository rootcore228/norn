"""Energy accounting: the only place where a joule is created in Norn.

Why this module exists
----------------------
The whole point of Norn is energy.  A project that reports "Norn is 40x more
efficient" is worthless unless every joule in that claim is traceable to either
(a) something we measured on this machine, (b) something our own simulator
computed from a physical model, or (c) a published component figure with a
citation.  So Norn forbids free-floating energy numbers:

* `EnergyLedger` collects `EnergyEvent` records.
* Every event carries a `Provenance` of ``measured`` / ``simulated`` /
  ``estimated`` and a provenance note (which model, which paper).
* Reports read the ledger; they never recompute.

Measured on this machine means: wall-clock seconds from `time.perf_counter`,
converted to joules only through an *explicitly stated* assumption about the
host's power draw.  There is no on-board power meter here, so **Norn reports zero
`measured` energy**.  Host wall-clock time is reported as time, not as energy.
That distinction is enforced by `EnergyLedger.add(..., provenance="measured")`
requiring the `measured=True` capability flag, which is off by default.

Digital energy basis
--------------------
Default table from Horowitz, "Computing's Energy Problem (and what we can do
about it)", ISSCC 2014 — 45 nm, 0.9 V, which is the most widely used public
breakdown and is *conservative* versus a modern 7 nm node.  Using a conservative
digital baseline makes any analog advantage we find harder to obtain, not easier.

Analog periphery
----------------
ADC energy from the Walden / Murmann figure-of-merit:

    E_conv = FoM_W * 2**ENOB

with FoM_W in J per conversion-step.  Murmann's ADC survey (1977-2023) puts
good SAR converters around 10-100 fJ/conv-step; we default to 50 fJ/conv-step and
sweep the range.  This term, not the crossbar itself, dominates analog CIM energy
at low precision, which is one of the central findings of this project.

Crossbar energy is *not* taken from a table.  It is computed from the electrical
solution: P = sum(V_cell * I_cell) over devices plus row-driver and TIA terms, fed
in via `EnergyLedger.add_crossbar`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Literal

import numpy as np

from .contracts import Provenance

__all__ = [
    "TechPoint",
    "HOROWITZ_45NM",
    "DEFAULT_TECH",
    "adc_energy",
    "dac_energy",
    "sram_read_energy",
    "dram_read_energy",
    "mac_energy",
    "EnergyEvent",
    "EnergyLedger",
]


# --------------------------------------------------------------------------- #
# Technology energy table
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TechPoint:
    """Per-operation energies for one technology point.  All values in joules."""

    name: str
    node_nm: int
    vdd: float
    #: 8-bit integer multiply-accumulate, logic only (no memory access).
    e_mac_int8: float
    #: 4-bit integer MAC.  Scales roughly with the multiplier area/energy ratio.
    e_mac_int4: float
    #: 32-bit integer add (accumulator update).
    e_add_int32: float
    #: 32-bit float add; used for the softmax / LayerNorm / sampling path.
    e_add_fp32: float
    e_mul_fp32: float
    #: One bit read from an on-chip SRAM (5 pJ per 32-bit word / 32).
    e_sram_bit: float
    #: One bit written to SRAM (2x read in Horowitz' table).
    e_sram_bit_write: float
    #: One bit read from external DRAM (640 pJ per 32-bit word / 32).
    e_dram_bit: float
    #: Clocked register / flop toggle, per bit.
    e_flop_bit: float
    #: One bit moved over an on-chip NoC link (per bit, per mm).
    e_noc_bit_mm: float
    #: One bit moved over a chip-to-chip SerDes link.
    e_serdes_bit: float
    #: Cost per ADC conversion-step (Walden FoM), J.
    fom_adc: float
    #: Cost per DAC conversion-step, J.
    fom_dac: float
    #: Leakage power density, W/mm^2 (for area-based leakage estimates).
    leakage_w_per_mm2: float
    #: Provenance note copied into every ledger event that uses this table.
    note: str


#: Horowitz ISSCC 2014, 45 nm, 0.9 V.  Values converted from his slide's pJ
#: figures: 32b int add 0.1 pJ, 32b float add 0.9 pJ, 32b float mul 3.7 pJ,
#: 32b SRAM read 5 pJ, 32b DRAM read 640 pJ, 32b register read 1 pJ.
HOROWITZ_45NM = TechPoint(
    name="horowitz45",
    node_nm=45,
    vdd=0.9,
    e_mac_int8=0.2e-12,  # 8b multiplier ~ 1/16 of 32b int mul (3.1 pJ) + add
    e_mac_int4=0.06e-12,
    e_add_int32=0.1e-12,
    e_add_fp32=0.9e-12,
    e_mul_fp32=3.7e-12,
    e_sram_bit=5.0e-12 / 32,  # 0.156 pJ/bit
    e_sram_bit_write=10.0e-12 / 32,
    e_dram_bit=640.0e-12 / 32,  # 20 pJ/bit
    e_flop_bit=1.0e-12 / 32,
    e_noc_bit_mm=0.6e-15,
    e_serdes_bit=5.0e-12,
    fom_adc=50e-15,
    fom_dac=5e-15,
    leakage_w_per_mm2=0.05,
    note="Horowitz, ISSCC 2014, 45nm/0.9V baseline (conservative vs. modern node)",
)

DEFAULT_TECH: TechPoint = HOROWITZ_45NM


# --------------------------------------------------------------------------- #
# Derived per-operation energies
# --------------------------------------------------------------------------- #
def adc_energy(bits: int, tech: TechPoint = DEFAULT_TECH) -> float:
    """Energy of one ADC sample, J.  Walden FoM: E = FoM_W * 2**ENOB."""
    if not 2 <= bits <= 12:
        raise ValueError(f"ADC resolution {bits} outside modelled range 2..12")
    return tech.fom_adc * (2 ** bits)


def dac_energy(bits: int, tech: TechPoint = DEFAULT_TECH) -> float:
    """Energy of one DAC sample, J.

    Binary-weighted capacitive DAC switching energy is *signal dependent*; the
    average over a uniformly distributed code is  (2**bits) * C_u * V_ref**2 / 2
    for a conventional array, which we express via the FoM form.  The linear-in-
    2**bits form is what matters architecturally: doubling resolution doubles
    the DAC budget, exactly like the ADC.
    """
    if not 2 <= bits <= 12:
        raise ValueError(f"DAC resolution {bits} outside modelled range 2..12")
    return tech.fom_dac * (2 ** bits)


def sram_read_energy(bits: int, tech: TechPoint = DEFAULT_TECH) -> float:
    """Energy to read `bits` bits from on-chip SRAM, J."""
    return tech.e_sram_bit * bits


def dram_read_energy(bits: int, tech: TechPoint = DEFAULT_TECH) -> float:
    """Energy to read `bits` bits from off-chip DRAM, J.

    This single number is the reason Norn exists: one DRAM bit costs ~128x one
    SRAM bit, and a weight fetched from DRAM is therefore ~100x more expensive
    than the MAC that consumes it for a 4-bit format.
    """
    return tech.e_dram_bit * bits


def mac_energy(bits: Literal[4, 8], tech: TechPoint = DEFAULT_TECH) -> float:
    """Energy of one digital integer MAC (multiply + accumulate), J."""
    if bits == 4:
        return tech.e_mac_int4 + tech.e_add_int32
    if bits == 8:
        return tech.e_mac_int8 + tech.e_add_int32
    raise ValueError("only INT4 and INT8 are modelled")


# --------------------------------------------------------------------------- #
# Ledger
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EnergyEvent:
    component: str
    operation: str
    energy_j: float
    provenance: Provenance
    note: str = ""
    count: int = 1

    def __post_init__(self) -> None:
        if self.energy_j < 0:
            raise ValueError(f"negative energy for {self.component}/{self.operation}")
        if not np.isfinite(self.energy_j):
            raise ValueError(f"non-finite energy for {self.component}/{self.operation}")


@dataclass
class EnergyLedger:
    """Accumulates energy events with provenance.  Append-only in normal use."""

    events: list[EnergyEvent] = field(default_factory=list)
    #: Set True only if a physical power measurement device is in the loop.
    measured_capability: bool = False

    def add(
        self,
        component: str,
        operation: str,
        energy_j: float,
        provenance: Provenance,
        note: str = "",
        count: int = 1,
    ) -> EnergyEvent:
        if provenance == "measured" and not self.measured_capability:
            raise PermissionError(
                "Norn has no power meter attached; refusing to label an energy figure "
                "'measured'. Use 'estimated' with an explicit note, and report host "
                "wall-clock time as time instead."
            )
        ev = EnergyEvent(component, operation, float(energy_j), provenance, note, count)
        self.events.append(ev)
        return ev

    def add_crossbar(
        self,
        energy_j: float,
        note: str = "",
        component: str = "analog_cim",
    ) -> EnergyEvent:
        """Register energy obtained from the electrical solve (always 'simulated')."""
        return self.add(component, "crossbar_dissipation", energy_j, "simulated", note)

    # -- aggregation ------------------------------------------------------- #
    @property
    def total_j(self) -> float:
        return float(sum(e.energy_j * e.count for e in self.events))

    def by_component(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for e in self.events:
            out[e.component] = out.get(e.component, 0.0) + e.energy_j * e.count
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def by_provenance(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for e in self.events:
            out[e.provenance] = out.get(e.provenance, 0.0) + e.energy_j * e.count
        return out

    def merge(self, other: "EnergyLedger") -> None:
        if other.measured_capability and not self.measured_capability:
            self.measured_capability = True
        self.events.extend(other.events)

    def clear(self) -> None:
        self.events.clear()

    def report(self) -> dict[str, object]:
        return {
            "total_j": self.total_j,
            "by_component_j": self.by_component(),
            "by_provenance_j": self.by_provenance(),
            "n_events": len(self.events),
        }

    def __len__(self) -> int:
        return len(self.events)

    def __iter__(self) -> Iterable[EnergyEvent]:
        return iter(self.events)
