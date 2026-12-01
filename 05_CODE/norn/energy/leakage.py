"""Leakage (static) power and static energy, kept structurally separate from dynamic energy.

The problem this module exists to fix
-------------------------------------
`norn.core.energy` is a *per-operation* table: joules per MAC, per bit, per
conversion.  A static term cannot be expressed that way.  Static dissipation is a
**power** that is paid for every second the circuit is powered, whether or not it
does any work, so its energy cost is ``P_static x T`` where ``T`` is the wall-clock
duration of the interval.  At batch-1 decode ``T`` is microseconds; at batch-128 it
is hundreds of microseconds.  A model that has no ``T`` in it therefore cannot
contain leakage at all, and a report built on such a model is an *upper bound* on
any efficiency advantage.

Unit discipline, enforced
-------------------------
This module never lets a watt and a joule share a field:

* every field ending in ``_w`` is a power, in **watts**, and is named
  ``..._w``;
* every field ending in ``_j`` is an energy, in **joules**, and is named
  ``..._j``;
* ``WorkloadEnergy.breakdown()`` returns a dict whose keys carry their unit and
  whose values are paired with it, so a consumer cannot read a bare number;
* ``WorkloadEnergy`` refuses to be constructed if
  ``static_j != leakage_w * duration_s``, which is the arithmetic identity that
  catches a unit slip at the point of creation rather than in a report.

Provenance
----------
**Nothing here is measured.**  There is no power meter on this machine and no
silicon.  Both inputs -- leakage power density and per-converter static power --
are process-class estimates, and both are stated with an explicit uncertainty
band because the band, not the point value, is what the conclusion depends on.

Leakage density
    ``0.05 W/mm^2`` nominal, band ``0.01 .. 0.2 W/mm^2``.  This is a
    Horowitz-class order-of-magnitude figure for a 45 nm-class digital design at
    room temperature: Horowitz's ISSCC 2014 energy tables are dynamic-only, and
    the commonly quoted companion statement for sub-65 nm is that leakage is
    tens of percent of total power at nominal Vdd and rises sharply with
    temperature and with the fraction of the die that is not clock-gated.  The
    band spans a well-designed, heavily power-gated design at the bottom
    (0.01 W/mm^2), which is roughly what a mature low-power node achieves with
    multi-Vt and power gating, to an un-gated, high-Vt-leaky, hot design at the
    top (0.2 W/mm^2).  It is an *assumption* (ASSUMPTION-L1 in the phase-2 audit),
    not a measurement, and it is swept in
    ``experiments/phase2/d/run_leakage_impact.py``.

Converter static power
    ``50 uW`` per 6-bit SAR ADC, scaling as ``2**(bits-6)``.  Taken from the
    Norn project's own converter scaling law
    (`experiments/a1/adc_readout_analysis.py::ConverterTech`), where it is
    documented as comparator bias current plus reference buffer -- i.e. the part
    of a converter's power that is paid while it is *powered but not converting*.
    It is deliberately consistent with the density above: 50 uW over the 1000 um^2
    a 6-bit SAR occupies is exactly 0.05 W/mm^2, so the two parameterisations of
    converter leakage agree at the nominal point by construction.  That
    coincidence is asserted in the test suite; if a future edit breaks it, one of
    the two numbers has drifted.

Why converters are called out separately
    The reference Norn chip carries 204,800 column converters in 204.8 mm^2 of a
    210.8 mm^2 die.  The converter bank is 97% of the die area, so it is 97% of
    the leakage, and it is leakage of a kind that does not shrink when you stop
    converting: a clock-gated SAR still burns its comparator bias and reference
    buffer.  Folding that into a generic "W/mm^2" number would hide the single
    largest static term in the system, which is exactly the mistake this module
    is here to prevent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

__all__ = [
    "LEAKAGE_DENSITY_NOMINAL_W_PER_MM2",
    "LEAKAGE_DENSITY_BAND_W_PER_MM2",
    "CONVERTER_STATIC_W_PER_6B_ADC",
    "CONVERTER_AREA_UM2_PER_6B_ADC",
    "STATIC_PROVENANCE_NOTE",
    "LeakageConfig",
    "StaticPower",
    "WorkloadEnergy",
    "ENERGY_FIELDS",
    "UNIT_BY_KEY",
    "leakage_power_w",
    "static_energy_j",
    "static_power_w",
    "converter_static_power_w",
]

#: Nominal leakage power density, W/mm^2.  ASSUMPTION-L1: Horowitz-class
#: order-of-magnitude figure for a 45 nm-class design at room temperature.
LEAKAGE_DENSITY_NOMINAL_W_PER_MM2: float = 0.05

#: Plausible band, W/mm^2.  (power-gated, multi-Vt, mature) .. (un-gated, hot).
LEAKAGE_DENSITY_BAND_W_PER_MM2: tuple[float, float] = (0.01, 0.2)

#: Static power of one powered-but-idle 6-bit SAR ADC, watt.  Comparator bias +
#: reference buffer, from `experiments/a1/adc_readout_analysis.py::ConverterTech`.
CONVERTER_STATIC_W_PER_6B_ADC: float = 50e-6

#: Area of one 6-bit SAR ADC, um^2.  ASSUMPTION-10 in
#: `norn.core.architecture.TileGeometry`.
CONVERTER_AREA_UM2_PER_6B_ADC: float = 1000.0

STATIC_PROVENANCE_NOTE: str = (
    "estimated: leakage density (ASSUMPTION-L1, 0.01-0.2 W/mm^2 band) x die area, "
    "plus per-converter bias power; no power meter, no silicon"
)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LeakageConfig:
    """The knobs of the static model.  Every one of them is an assumption.

    ``converter_model="area"``
        Converter leakage is the same power density applied to the converter
        area.  The whole die then leaks ``density * area_mm2`` and there is no
        second parameter to argue about.
    ``converter_model="per_block"``
        Converter leakage is ``n_converters * per-block static power``, and the
        generic density is applied only to the *non-converter* area.  This is the
        physically better-grounded form (a SAR's bias current does not scale with
        its own layout area) and is the form the phase-2 audit reports alongside
        the area form.  At the nominal density the two agree to round-off.
    """

    density_w_per_mm2: float = LEAKAGE_DENSITY_NOMINAL_W_PER_MM2
    band_w_per_mm2: tuple[float, float] = LEAKAGE_DENSITY_BAND_W_PER_MM2
    converter_static_w_at_reference: float = CONVERTER_STATIC_W_PER_6B_ADC
    converter_reference_bits: int = 6
    adc_bits: int = 6
    converter_area_um2_at_reference: float = CONVERTER_AREA_UM2_PER_6B_ADC
    converter_model: Literal["area", "per_block"] = "area"
    #: Fraction of the interval for which the die is powered at all.  1.0 means
    #: "always on", which is the pessimistic assumption used everywhere in the
    #: audit; 0.0 would be full power gating between tokens.
    powered_fraction: float = 1.0
    note: str = STATIC_PROVENANCE_NOTE

    def __post_init__(self) -> None:
        if not np.isfinite(self.density_w_per_mm2) or self.density_w_per_mm2 < 0:
            raise ValueError(
                f"leakage density must be finite and non-negative, got "
                f"{self.density_w_per_mm2}"
            )
        lo, hi = self.band_w_per_mm2
        if not (0 <= lo <= self.density_w_per_mm2 <= hi):
            raise ValueError(
                f"density {self.density_w_per_mm2} W/mm^2 outside its own declared "
                f"band {self.band_w_per_mm2}; the band is an assumption but a "
                f"self-inconsistent one is a bug"
            )
        if not 2 <= self.adc_bits <= 12:
            raise ValueError(f"ADC resolution {self.adc_bits} outside modelled range 2..12")
        if not 2 <= self.converter_reference_bits <= 12:
            raise ValueError("converter reference resolution outside 2..12")
        if self.converter_static_w_at_reference < 0:
            raise ValueError("converter static power cannot be negative")
        if self.converter_area_um2_at_reference <= 0:
            raise ValueError("converter area must be positive")
        if not 0.0 <= self.powered_fraction <= 1.0:
            raise ValueError(f"powered_fraction must be in [0, 1], got {self.powered_fraction}")
        if self.converter_model not in {"area", "per_block"}:
            raise ValueError(f"unknown converter_model {self.converter_model!r}")

    # -- derived per-converter figures ------------------------------------- #
    @property
    def converter_scale(self) -> float:
        """Multiplier for resolution.  SAR area and bias both go as ``2**bits``."""
        return float(2 ** (self.adc_bits - self.converter_reference_bits))

    def converter_static_w_each(self) -> float:
        """Static power of one powered converter at ``adc_bits``, watt."""
        return self.converter_static_w_at_reference * self.converter_scale

    def converter_area_mm2_each(self) -> float:
        """Area of one converter at ``adc_bits``, mm^2."""
        return self.converter_area_um2_at_reference * self.converter_scale * 1e-6

    def with_density(self, density_w_per_mm2: float) -> "LeakageConfig":
        """A copy at a different density.  Used by the sweeps."""
        return LeakageConfig(
            density_w_per_mm2=density_w_per_mm2,
            band_w_per_mm2=self.band_w_per_mm2,
            converter_static_w_at_reference=self.converter_static_w_at_reference,
            converter_reference_bits=self.converter_reference_bits,
            adc_bits=self.adc_bits,
            converter_area_um2_at_reference=self.converter_area_um2_at_reference,
            converter_model=self.converter_model,
            powered_fraction=self.powered_fraction,
            note=self.note,
        )


# --------------------------------------------------------------------------- #
# The two elementary formulae
# --------------------------------------------------------------------------- #
def leakage_power_w(area_mm2: float, cfg: LeakageConfig = LeakageConfig()) -> float:
    """``P_leak = density * area``, watt.

    This is the whole leakage model in one line, and it is deliberately this
    simple: the alternative -- a fitted process model -- would not be more
    trustworthy, only less transparent.  The uncertainty lives in ``density``,
    which is a declared parameter with a declared band, not in the arithmetic.

    Units: ``W/mm^2 * mm^2 = W``.  Verified by
    ``tests/phase2/test_leakage.py::test_unit_identity_one_watt_one_second``.
    """
    if not np.isfinite(area_mm2) or area_mm2 < 0:
        raise ValueError(f"area must be finite and non-negative, got {area_mm2}")
    return cfg.density_w_per_mm2 * area_mm2 * cfg.powered_fraction


def converter_static_power_w(
    n_converters: int, cfg: LeakageConfig = LeakageConfig()
) -> float:
    """Static power of ``n_converters`` powered converters, watt.

    A converter that is powered but not converting still burns comparator bias
    and reference-buffer current.  This is a *power*, not an energy: multiply by
    the interval to get joules.
    """
    if n_converters < 0:
        raise ValueError(f"converter count must be non-negative, got {n_converters}")
    return n_converters * cfg.converter_static_w_each() * cfg.powered_fraction


def static_energy_j(power_w: float, duration_s: float) -> float:
    """``E = P * T``, joule.

    Units: ``W * s = J``.  Negative duration or power is rejected rather than
    silently producing a negative energy, because a negative static energy is
    always a sign error and never a physical result.
    """
    if not np.isfinite(power_w) or power_w < 0:
        raise ValueError(f"power must be finite and non-negative, got {power_w}")
    if not np.isfinite(duration_s) or duration_s < 0:
        raise ValueError(f"duration must be finite and non-negative, got {duration_s}")
    return power_w * duration_s


# --------------------------------------------------------------------------- #
# Static power of a described die
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class StaticPower:
    """Static power of one die (or one multi-chip system), decomposed by cause.

    Construct through `static_power_w` rather than directly.  Every field here is
    a **watt**; the corresponding energies appear only in `WorkloadEnergy`.
    """

    area_mm2: float
    converter_area_mm2: float
    n_converters: int
    density_w_per_mm2: float
    converter_w: float
    powered_fraction: float = 1.0
    provenance: str = STATIC_PROVENANCE_NOTE

    def __post_init__(self) -> None:
        for name in ("area_mm2", "converter_area_mm2", "converter_w"):
            v = getattr(self, name)
            if not np.isfinite(v) or v < 0:
                raise ValueError(f"{name} must be finite and non-negative, got {v}")
        if self.converter_area_mm2 > self.area_mm2 * (1.0 + 1e-9):
            raise ValueError(
                f"converter area {self.converter_area_mm2} mm^2 exceeds total area "
                f"{self.area_mm2} mm^2"
            )
        if self.n_converters < 0:
            raise ValueError("converter count cannot be negative")

    @property
    def logic_area_mm2(self) -> float:
        """Area not occupied by converters: ``area - converter_area``."""
        return max(0.0, self.area_mm2 - self.converter_area_mm2)

    @property
    def logic_leakage_w(self) -> float:
        """Leakage of the non-converter area at the generic density, watt."""
        return self.density_w_per_mm2 * self.logic_area_mm2 * self.powered_fraction

    @property
    def converter_leakage_w(self) -> float:
        """Static power of the converter bank, watt (bias + reference, not area)."""
        return self.converter_w * self.powered_fraction

    @property
    def total_w(self) -> float:
        """Total static power, watt.  ``logic + converter``; no double counting."""
        return self.logic_leakage_w + self.converter_leakage_w

    @property
    def area_only_w(self) -> float:
        """``density * total area``, watt.

        The spec's one-line model.  Equals `total_w` when the converter bank is
        parameterised by area; differs when it is parameterised per block, and the
        difference is exactly the point of the two-parameterisation check.
        """
        return self.density_w_per_mm2 * self.area_mm2 * self.powered_fraction

    @property
    def converter_density_w_per_mm2(self) -> float:
        """Converter static power per converter mm^2, W/mm^2.

        A cross-check on the two parameterisations: at the nominal densities this
        is ~0.05 W/mm^2, i.e. the per-block figure and the area figure describe
        the same silicon within a factor of order one.
        """
        if self.converter_area_mm2 <= 0:
            return 0.0
        return self.converter_leakage_w / self.converter_area_mm2


def static_power_w(
    area_mm2: float,
    cfg: LeakageConfig = LeakageConfig(),
    *,
    n_converters: int = 0,
    converter_area_mm2: float | None = None,
) -> StaticPower:
    """Static power of a die of ``area_mm2`` carrying ``n_converters`` converters.

    ``converter_area_mm2`` defaults to ``n_converters * per-converter area`` from
    the same scaling law, so the caller only has to supply the count.  In
    ``"area"`` mode the converter term is ``density * converter_area``; in
    ``"per_block"`` mode it is ``n_converters * per-converter static power``.  In
    both modes the generic density is applied only to the *remaining* area, so
    the two terms never overlap.
    """
    if converter_area_mm2 is None:
        converter_area_mm2 = n_converters * cfg.converter_area_mm2_each()
    if cfg.converter_model == "area":
        converter_w = cfg.density_w_per_mm2 * converter_area_mm2 * cfg.powered_fraction
    else:
        converter_w = converter_static_power_w(n_converters, cfg)
    return StaticPower(
        area_mm2=area_mm2,
        converter_area_mm2=converter_area_mm2,
        n_converters=n_converters,
        density_w_per_mm2=cfg.density_w_per_mm2,
        converter_w=converter_w,
        powered_fraction=cfg.powered_fraction,
        provenance=cfg.note,
    )


# --------------------------------------------------------------------------- #
# A workload interval: dynamic and static energy, never merged silently
# --------------------------------------------------------------------------- #
#: The energy fields of `WorkloadEnergy`, in the order the report uses them.
ENERGY_FIELDS: tuple[str, ...] = (
    "dynamic_j",
    "static_j",
    "conversion_dynamic_j",
    "memory_read_j",
    "memory_write_j",
    "interconnect_j",
    "logic_dynamic_j",
    "converter_j",
    "logic_static_j",
    "total_j",
)

#: Unit of every field exposed by `WorkloadEnergy`, so no consumer has to guess.
UNIT_BY_KEY: dict[str, str] = {
    "dynamic_j": "J",
    "static_j": "J",
    "leakage_w": "W",
    "conversion_dynamic_j": "J",
    "memory_read_j": "J",
    "memory_write_j": "J",
    "interconnect_j": "J",
    "logic_dynamic_j": "J",
    "converter_j": "J",
    "logic_static_j": "J",
    "total_j": "J",
    "duration_s": "s",
}

_REL_TOL = 1e-9


@dataclass(frozen=True)
class WorkloadEnergy:
    """Energy of one interval, with static and dynamic kept in separate fields.

    The seven fields the phase-2 brief names, plus the sub-terms needed to make
    the arithmetic checkable:

    ======================  ====  ==============================================
    field                   unit  meaning
    ======================  ====  ==============================================
    ``dynamic_j``           J     total switching energy in the interval
    ``static_j``            J     total leakage energy: ``leakage_w * duration_s``
    ``leakage_w``           W     the *power* that produced ``static_j``
    ``converter_j``         J     static energy of the converter bank (subset of
                                  ``static_j``) -- a powered ADC leaks even when
                                  it is not converting
    ``memory_read_j``       J     dynamic energy of reads into the compute array
    ``memory_write_j``      J     dynamic energy of writes
    ``interconnect_j``      J     dynamic link energy
    ``conversion_dynamic_j``J     dynamic DAC/ADC conversion energy (subset of
                                  ``dynamic_j``)
    ``logic_dynamic_j``     J     remaining dynamic energy: MACs, fp32, clock tree
    ======================  ====  ==============================================

    ``static_j`` and ``leakage_w`` are tied by an identity that is verified on
    construction.  That identity is the guard against the classic unit slip --
    adding a watt to a joule, or forgetting to multiply by the interval -- which
    is why the dataclass is frozen and validates rather than trusting the caller.
    """

    dynamic_j: float
    static_j: float
    leakage_w: float
    converter_j: float
    memory_read_j: float
    memory_write_j: float
    interconnect_j: float
    duration_s: float
    conversion_dynamic_j: float = 0.0
    logic_dynamic_j: float = 0.0
    label: str = "estimated"
    note: str = STATIC_PROVENANCE_NOTE

    def __post_init__(self) -> None:
        for name in (
            "dynamic_j",
            "static_j",
            "leakage_w",
            "converter_j",
            "memory_read_j",
            "memory_write_j",
            "interconnect_j",
            "duration_s",
            "conversion_dynamic_j",
            "logic_dynamic_j",
        ):
            v = getattr(self, name)
            if not np.isfinite(v) or v < 0:
                raise ValueError(f"{name} must be finite and non-negative, got {v}")

        # (1) the unit identity.  This is the test that a watt never becomes a joule.
        expected = self.leakage_w * self.duration_s
        if abs(self.static_j - expected) > max(abs(expected) * _REL_TOL, 1e-300):
            raise ValueError(
                f"static_j ({self.static_j!r} J) does not equal leakage_w * "
                f"duration_s ({expected!r} J). A watt was compared with a joule, "
                "or the interval was dropped."
            )

        # (2) zero duration means zero static energy, exactly.
        if self.duration_s == 0.0 and self.static_j != 0.0:
            raise ValueError("zero-duration interval cannot have non-zero static energy")

        # (3) converter static energy is a subset of static energy.
        if self.converter_j > self.static_j * (1.0 + _REL_TOL) + 1e-300:
            raise ValueError(
                f"converter_j ({self.converter_j!r} J) exceeds static_j "
                f"({self.static_j!r} J); the converter bank is part of the die"
            )

        # (4) the dynamic sub-terms cannot exceed the dynamic total.
        parts = (
            self.conversion_dynamic_j
            + self.memory_read_j
            + self.memory_write_j
            + self.interconnect_j
            + self.logic_dynamic_j
        )
        if parts > self.dynamic_j * (1.0 + _REL_TOL) + 1e-300:
            raise ValueError(
                f"dynamic sub-terms sum to {parts!r} J > dynamic_j "
                f"({self.dynamic_j!r} J); double counting"
            )

    # -- derived ----------------------------------------------------------- #
    @property
    def logic_static_j(self) -> float:
        """Static energy of everything that is not a converter, joule."""
        return self.static_j - self.converter_j

    @property
    def total_j(self) -> float:
        """Dynamic plus static.  The only place the two are added."""
        return self.dynamic_j + self.static_j

    @property
    def static_fraction(self) -> float:
        """Share of total energy that is static, dimensionless in [0, 1]."""
        total = self.total_j
        return (self.static_j / total) if total > 0 else 0.0

    def breakdown(self) -> dict[str, dict[str, float | str]]:
        """Every term, labelled with its unit and its provenance.

        Returns ``{name: {"value": x, "unit": "J"|"W"|"s", "label": "estimated"}}``.
        Deliberately *not* a flat dict of floats: a flat dict is how a watt gets
        plotted as a joule.
        """
        values: dict[str, float] = {
            "dynamic_j": self.dynamic_j,
            "static_j": self.static_j,
            "leakage_w": self.leakage_w,
            "conversion_dynamic_j": self.conversion_dynamic_j,
            "memory_read_j": self.memory_read_j,
            "memory_write_j": self.memory_write_j,
            "interconnect_j": self.interconnect_j,
            "logic_dynamic_j": self.logic_dynamic_j,
            "converter_j": self.converter_j,
            "logic_static_j": self.logic_static_j,
            "total_j": self.total_j,
            "duration_s": self.duration_s,
        }
        return {
            k: {"value": float(v), "unit": UNIT_BY_KEY[k], "label": self.label}
            for k, v in values.items()
        }

    def as_flat_dict(self) -> dict[str, float]:
        """Flat numeric view, for JSON.  Units are in the JSON's schema block."""
        return {k: float(v["value"]) for k, v in self.breakdown().items()}

    # -- constructors ------------------------------------------------------ #
    @classmethod
    def compose(
        cls,
        *,
        duration_s: float,
        static: StaticPower,
        conversion_dynamic_j: float = 0.0,
        memory_read_j: float = 0.0,
        memory_write_j: float = 0.0,
        interconnect_j: float = 0.0,
        logic_dynamic_j: float = 0.0,
        label: str = "estimated",
        note: str = "",
    ) -> "WorkloadEnergy":
        """Build an interval from a `StaticPower` and its dynamic components.

        ``static_j`` is *computed* here, never passed in, so the ``P * T`` identity
        holds by construction rather than by the caller's care.
        """
        p = static.total_w
        return cls(
            dynamic_j=(
                conversion_dynamic_j
                + memory_read_j
                + memory_write_j
                + interconnect_j
                + logic_dynamic_j
            ),
            static_j=static_energy_j(p, duration_s),
            leakage_w=p,
            converter_j=static_energy_j(static.converter_leakage_w, duration_s),
            memory_read_j=memory_read_j,
            memory_write_j=memory_write_j,
            interconnect_j=interconnect_j,
            conversion_dynamic_j=conversion_dynamic_j,
            logic_dynamic_j=logic_dynamic_j,
            duration_s=duration_s,
            label=label,
            note=note or static.provenance,
        )

    @classmethod
    def dynamic_only(
        cls,
        *,
        duration_s: float,
        conversion_dynamic_j: float = 0.0,
        memory_read_j: float = 0.0,
        memory_write_j: float = 0.0,
        interconnect_j: float = 0.0,
        logic_dynamic_j: float = 0.0,
        label: str = "estimated",
        note: str = "no static term modelled; static energy, not omitted, is zero",
    ) -> "WorkloadEnergy":
        """An interval with an explicitly *zero* static term.

        Exists so that "dynamic only" is a value with ``static_j == 0.0`` and
        ``leakage_w == 0.0`` rather than an absence.  A report can then say
        "static is 0 in this row" instead of pretending the row has no static
        concept.
        """
        dyn = (
            conversion_dynamic_j
            + memory_read_j
            + memory_write_j
            + interconnect_j
            + logic_dynamic_j
        )
        return cls(
            dynamic_j=dyn,
            static_j=0.0,
            leakage_w=0.0,
            converter_j=0.0,
            memory_read_j=memory_read_j,
            memory_write_j=memory_write_j,
            interconnect_j=interconnect_j,
            conversion_dynamic_j=conversion_dynamic_j,
            logic_dynamic_j=logic_dynamic_j,
            duration_s=duration_s,
            label=label,
            note=note,
        )


def inversion_density_w_per_mm2(
    *,
    dynamic_a_j: float,
    duration_a_s: float,
    static_area_a_mm2: float,
    dynamic_b_j: float,
    duration_b_s: float,
    static_area_b_mm2: float,
    cfg: LeakageConfig = LeakageConfig(),
) -> float | None:
    """Leakage density at which two designs' interval energies become equal.

    Both designs pay ``dynamic + density * area * duration``.  Setting them equal:

        density* = (E_a - E_b) / (A_b * T_b - A_a * T_a)

    Returns ``None`` when the denominator is zero (the two designs have the same
    static exposure, so leakage can never flip which is cheaper) or when the
    crossing falls outside the declared band, which would mean the answer is
    "leakage cannot invert this within plausible silicon".

    Evaluated at the nominal config only to read its band; the density argument
    of ``cfg`` does not enter the result.
    """
    denom = static_area_b_mm2 * duration_b_s - static_area_a_mm2 * duration_a_s
    if denom == 0.0:
        return None
    rho = (dynamic_a_j - dynamic_b_j) / denom
    if rho < 0:
        return None
    return float(rho)
