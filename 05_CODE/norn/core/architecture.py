"""Norn's machine-readable architecture configuration.

This module is the single source of truth for *geometry*: how many devices a tile
has, how long a tile read takes, what one MATVEC costs, how big a chip is, and how
big the model shapes are.  Every other agent imports these numbers rather than
re-deriving them, so that the analog energy in a report, the tile size in an
electrical sweep, and the area in a scaling argument cannot drift apart.

What is here
------------
* `TileGeometry`  -- one crossbar tile and its derived cost model.
* `ChipConfig`    -- a 2-D array of tiles + SRAM + NoC + SerDes.
* `SystemConfig`  -- a named multi-chip machine.
* `ModelPreset`   -- transformer shapes for the roofline study.
* `SMALL_SYSTEM` / `DEFAULT_SYSTEM` -- the two endorsed configurations.
* `MODEL_PRESETS` -- tiny-20M, 125M, 1.3B, 7B.
* `estimate_weight_bytes`, `estimate_kv_cache_bytes`.

Units are SI (see `norn.core.units`).  Energy is always in joules, time in
seconds, area in mm^2 (an explicitly suffixed exception: mm^2 is the industry
unit for die area and converting it to m^2 in every formula made the code
unreadable).  Every constant below carries its provenance.

Provenance of the constants
--------------------------
Most geometry constants are *assumptions* derived from published device work,
not measurements on this machine.  They are marked `ASSUMPTION-n` and audited in
`research/assumptions.md`.  The energy-per-conversion numbers are *not* repeated
here: they come from `norn.core.energy` so that there is exactly one energy
table in the project.

Known deviations from the project brief (documented, not accidental)
--------------------------------------------------------------------
The brief specifies some shapes whose parameter counts do not match their stated
scale.  Rule: the derived count must match the scale within 15%, so the shape is
fixed, never the claim.  See `DEVIATIONS` at the bottom of this file.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .energy import DEFAULT_TECH, adc_energy, dac_energy
from .units import VDD_ANALOG, VDD_LOGIC

__all__ = [
    "TileGeometry",
    "ChipConfig",
    "SystemConfig",
    "ModelPreset",
    "SMALL_SYSTEM",
    "DEFAULT_SYSTEM",
    "MODEL_PRESETS",
    "DEVIATIONS",
    "estimate_weight_bytes",
    "estimate_kv_cache_bytes",
]


# --------------------------------------------------------------------------- #
# Tile
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TileGeometry:
    """Physical and cost geometry of one crossbar tile.

    A tile stores ``G : (rows, cols)`` with ``G[k, n] = W[n, k]`` (PyTorch
    orientation, see `docs/COMPONENT_CONTRACT.md` §2).  ``rows`` is K (input
    dimension), ``cols`` is N (output dimension).

    Derived quantities, with their formulas
    ---------------------------------------
    devices
        ``rows * cols`` -- one weight (or one half of a differential pair) per
        cell.
    is_differential
        Signed weights are always stored as ``G+ - G-`` (contract §2), so this is
        True unless the caller explicitly asks for an unsigned tile.
    physical_devices
        ``devices * 2`` for a differential tile.  This is why a 4-bit weight
        costs two devices, not one, and why area is 2x what a naive cell count
        suggests.
    area_mm2
        ``physical_devices * cell_area_factor_f2 * F^2 * 1e6 * peripheral_overhead``
        where ``F`` is the feature size in metres, ``cell_area_factor_f2`` is the
        cell footprint in F^2 (1T1R: ~12F^2 including the selector; a bare 4F^2
        ReRAM cell has no selector and cannot be addressed), and
        ``peripheral_overhead`` accounts for row drivers, DACs, ADCs, TIAs and
        wiring, which are *not* inside the array.  ISAAC reports the array as
        roughly half of a processing element's area; 6x is deliberately
        pessimistic for a first-pass estimate.
    read_latency_s
        ``2.2 * R_col_total * C_col_total + 1 / fs_adc``.
        ``R_col_total = rows * r_wire_col_ohm`` (the column line is a series of
        ``rows`` wire segments), ``C_col_total = rows * c_device_f`` (one
        device/wire junction per row, dominated by device capacitance).
        ``2.2 R C`` is the 10-90% settling time of a single-pole RC, used here as
        an *upper-bound-ish* lumped approximation of a distributed RC line; a
        true distributed line settles in ``0.38 R C`` per section but has
        ``rows`` sections, and the lumped form is the standard conservative
        choice.  This is a timing model, not a circuit simulation: the electrical
        solver in `simulator/analog/solver.py` is the ground truth for IR drop.
        The ADC term is the inverse of the FoM-derived sample rate
        ``fs = P_adc / (FoM * 2^adc_bits)`` -- a converter that spends a fixed
        power budget gets slower as resolution rises.
    adc_samples_per_matvec
        ``cols`` -- one ADC per column, because every column is a separate dot
        product.  This is the term that makes big tiles cheap per MAC.
    dac_updates_per_matvec
        ``rows`` -- one row-driver update per input element.  Rows are driven in
        parallel in a real tile; this counter is about *count*, not serialisation.
    energy_per_matvec_j
        DAC + ADC + crossbar conduction + TIA for one KxN MATVEC:
        ``rows*dac_energy(dac_bits) + cols*adc_energy(adc_bits)
          + V_read^2 * sum(G) * t_read + cols*P_tia*t_read``.
        The conduction term is an **ideal lower bound**: it assumes every device
        sits at the nominal read voltage and dissipates ``V^2 G``.  In a real
        crossbar the wire IR drop means the actual field, and therefore the
        actual dissipation, comes from the nodal solve
        (`EnergyLedger.add_crossbar`, provenance ``simulated``).  This function
        is an *estimate* and must be labelled as such.

    All energies returned by this class are ``estimated``.  There is no power
    meter on this machine.
    """

    rows: int
    cols: int
    weight_bits: int = 4
    act_bits: int = 4
    adc_bits: int = 6
    dac_bits: int = 4
    #: Column wire resistance per row segment, ohm.  ASSUMPTION-1: a 20 nm-class
    #: metal line crossing one 20 nm cell pitch is a few ohm; 10 ohm is the
    #: pessimistic end of the range quoted in IR-drop studies of ReRAM arrays.
    r_wire_col_ohm: float = 10.0
    #: Row wire resistance per column segment, ohm.  ASSUMPTION-1 (rows use a
    #: wider metal stack than columns in most layouts, hence lower).
    r_wire_row_ohm: float = 5.0
    #: Per-junction capacitance (device + wire), farad.  ASSUMPTION-2: ReRAM
    #: crossbars present ~1 fF per cell junction (device capacitance plus the
    #: line segment it loads); Xia & Yang 2019 report fF-scale array parasitics.
    c_device_f: float = 1.0e-15
    #: Programmed conductance range, siemens.  ASSUMPTION-3: on/off ratio 100 at
    #: 10 uS / 0.1 uS.  The absolute value is the single biggest lever on
    #: crossbar conduction energy (it enters linearly), so it is deliberately at
    #: the low-current end of the reported HfO2 range rather than the 100 uS of
    #: small demonstrator arrays.  High conductance would put a 512-row column at
    #: tens of mA, which no plausible driver or TIA can sink.  This is an
    #: assumption, not a measurement, and it is swept in the A3 device studies.
    g_min_s: float = 0.1e-6
    g_max_s: float = 10.0e-6
    #: Row read voltage, volt.  From `norn.core.units.VDD_ANALOG` (0.2 V): analog
    #: CIM keeps the swing in the linear, low-field regime of the device.
    v_read_v: float = VDD_ANALOG
    #: Tile clock, hertz.  ASSUMPTION-4: 1 GHz is a conservative digital periphery
    #: clock for a 20 nm-class design; the analog settling time is usually longer.
    clock_hz: float = 1.0e9
    #: Feature size, metre.  ASSUMPTION-5: 20 nm BEOL ReRAM cell pitch.
    feature_size_m: float = 20e-9
    #: Cell footprint in F^2 including selector.  ASSUMPTION-6: 1T1R ~12F^2;
    #: a selectorless 4F^2 cell is not addressable in a large array.
    cell_area_factor_f2: float = 12.0
    #: Multiplier on cell area for drivers, converters, wiring.  ASSUMPTION-7.
    peripheral_overhead: float = 6.0
    #: Power budget of one column ADC, watt.  ASSUMPTION-8: 5 mW per converter is
    #: a mid-range SAR budget; combined with the Walden FoM in
    #: `norn.core.energy` it fixes the achievable sample rate.
    adc_power_w: float = 5.0e-3
    #: Power of one column TIA, watt.  ASSUMPTION-9: 100 uW per transimpedance
    #: amplifier, a low-power but not aggressive design.
    tia_power_w: float = 1.0e-4
    #: Area of one column ADC including its share of the reference and bias
    #: network, um^2.  ASSUMPTION-10: ~1000 um^2 for a 6-bit SAR at a 20 nm-class
    #: node (Murmann's survey gives 6-bit SARs in the 10^2..10^3 um^2 range).
    #: This term is *not* covered by `peripheral_overhead`; it is added
    #: separately because at large tile counts the converters own the die.
    adc_area_um2: float = 1000.0
    #: True for the differential (G+ - G-) encoding mandated by the contract.
    signed: bool = True

    # -- basic derived geometry -------------------------------------------- #
    @property
    def devices(self) -> int:
        """Number of weight cells (a differential pair counts as one)."""
        return self.rows * self.cols

    @property
    def is_differential(self) -> bool:
        return self.signed

    @property
    def physical_devices(self) -> int:
        """Devices actually fabricated: 2x for differential encoding."""
        return self.devices * (2 if self.is_differential else 1)

    @property
    def cell_area_mm2(self) -> float:
        """Area of the cells alone, mm^2 (no periphery)."""
        # F^2 is in m^2; 1 m^2 = 1e6 mm^2.
        return self.physical_devices * self.cell_area_factor_f2 * self.feature_size_m**2 * 1e6

    @property
    def area_mm2(self) -> float:
        return self.cell_area_mm2 * self.peripheral_overhead

    @property
    def weight_bytes(self) -> float:
        """Bytes of *logical* weights this tile holds (not device count)."""
        return self.devices * self.weight_bits / 8.0

    # -- timing ------------------------------------------------------------- #
    @property
    def r_col_total_ohm(self) -> float:
        return self.rows * self.r_wire_col_ohm

    @property
    def c_col_total_f(self) -> float:
        return self.rows * self.c_device_f

    @property
    def rc_settling_s(self) -> float:
        """10-90% settling of the lumped column RC, seconds."""
        return 2.2 * self.r_col_total_ohm * self.c_col_total_f

    def adc_sample_rate_hz(self, adc_bits: int | None = None) -> float:
        """FoM-derived per-ADC sample rate at the fixed power budget, hertz.

        ``fs = P / (FoM * 2^bits)`` because the Walden FoM is
        ``P / (2^ENOB * fs)`` (Walden 1999; Murmann's survey).
        """
        b = self.adc_bits if adc_bits is None else adc_bits
        return self.adc_power_w / (DEFAULT_TECH.fom_adc * (2**b))

    def adc_conversion_s(self, adc_bits: int | None = None) -> float:
        return 1.0 / self.adc_sample_rate_hz(adc_bits)

    def read_latency_s(self, adc_bits: int | None = None) -> float:
        """RC settling + one ADC conversion, seconds.  Derivation in class doc."""
        return self.rc_settling_s + self.adc_conversion_s(adc_bits)

    # -- per-MATVEC counts -------------------------------------------------- #
    @property
    def adc_samples_per_matvec(self) -> int:
        return self.cols

    @property
    def dac_updates_per_matvec(self) -> int:
        return self.rows

    # -- energy ------------------------------------------------------------- #
    @property
    def sum_conductance_s(self) -> float:
        """Sum of device conductances seen by the column, siemens.

        Differential encoding drives one device high and one low per weight, so a
        pair contributes ``g_max + g_min``; a single-ended tile contributes the
        mid-range conductance.  This is a *nominal* value: the real sum depends
        on the programmed matrix and is what the nodal solve produces.
        """
        if self.is_differential:
            return self.devices * (self.g_min_s + self.g_max_s)
        return self.devices * 0.5 * (self.g_min_s + self.g_max_s)

    def energy_breakdown_j(
        self, dac_bits: int | None = None, adc_bits: int | None = None
    ) -> dict[str, float]:
        """Per-MATVEC energy split, joules.  All values are estimates."""
        db = self.dac_bits if dac_bits is None else dac_bits
        ab = self.adc_bits if adc_bits is None else adc_bits
        t = self.read_latency_s(ab)
        return {
            "dac": self.rows * dac_energy(db),
            "adc": self.cols * adc_energy(ab),
            # Ideal-conduction lower bound; real value from the nodal solve.
            "crossbar": (self.v_read_v**2) * self.sum_conductance_s * t,
            "tia": self.cols * self.tia_power_w * t,
        }

    def energy_per_matvec_j(
        self, dac_bits: int | None = None, adc_bits: int | None = None
    ) -> float:
        """Total estimated energy of one KxN MATVEC, joules."""
        return float(sum(self.energy_breakdown_j(dac_bits, adc_bits).values()))

    def energy_per_mac_j(
        self, dac_bits: int | None = None, adc_bits: int | None = None
    ) -> float:
        """Estimated analog energy per MAC, joules.

        ``(rows*dac + cols*adc + crossbar + tia) / (rows*cols)``.  ADC cost per
        MAC is ``adc/rows``; DAC cost per MAC is ``dac/cols``.  This is the
        tile-size tradeoff: with columns fixed, taller tiles buy cheaper ADCs per
        MAC and pay for it in RC settling (which grows like ``rows^2``).
        """
        return self.energy_per_matvec_j(dac_bits, adc_bits) / self.devices

    # -- coherence ---------------------------------------------------------- #
    def validate(self) -> None:
        """Raise ValueError if the geometry cannot describe a real tile."""
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError(f"tile must have positive rows/cols, got {self.rows}x{self.cols}")
        for name, bits, lo, hi in (
            ("weight_bits", self.weight_bits, 2, 8),
            ("act_bits", self.act_bits, 2, 8),
            ("adc_bits", self.adc_bits, 2, 12),
            ("dac_bits", self.dac_bits, 2, 12),
        ):
            if not (lo <= bits <= hi):
                raise ValueError(f"{name}={bits} outside modelled range {lo}..{hi}")
        if self.r_wire_col_ohm < 0 or self.r_wire_row_ohm < 0:
            raise ValueError("wire resistance cannot be negative")
        if self.c_device_f <= 0:
            raise ValueError("device capacitance must be positive")
        if not (0 < self.g_min_s < self.g_max_s):
            raise ValueError(f"require 0 < g_min < g_max, got {self.g_min_s}, {self.g_max_s}")
        if self.v_read_v <= 0:
            raise ValueError("read voltage must be positive")
        if self.clock_hz <= 0:
            raise ValueError("clock must be positive")
        if self.feature_size_m <= 0:
            raise ValueError("feature size must be positive")
        if self.cell_area_factor_f2 <= 0:
            raise ValueError("cell area factor must be positive")
        if self.peripheral_overhead < 1.0:
            raise ValueError("peripheral overhead cannot be below 1.0")
        if self.adc_power_w <= 0 or self.tia_power_w < 0:
            raise ValueError("converter power must be positive, TIA power non-negative")
        if self.adc_area_um2 <= 0:
            raise ValueError("ADC area must be positive")

    def __post_init__(self) -> None:
        self.validate()


# --------------------------------------------------------------------------- #
# Chip
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ChipConfig:
    """A 2-D array of identical tiles plus everything around them."""

    name: str
    tile: TileGeometry
    tiles_rows: int
    tiles_cols: int
    #: On-chip SRAM, bytes (KV cache, activations, digital scratch).
    sram_bytes: int = 32 * 1024 * 1024
    #: Aggregate on-chip NoC bandwidth, bytes/s.
    noc_bw_bytes_per_s: float = 2.0e12
    #: NoC energy per bit per mm travelled (from the Horowitz table).
    noc_energy_j_per_bit_mm: float = DEFAULT_TECH.e_noc_bit_mm
    #: Chip-to-chip SerDes bandwidth per link, bytes/s.
    serdes_bw_bytes_per_s: float = 100e9
    #: SerDes energy per bit (from the Horowitz table; 5 pJ/bit).
    serdes_energy_j_per_bit: float = DEFAULT_TECH.e_serdes_bit
    #: Chip clock, hertz.
    clock_hz: float = 1.0e9

    @property
    def n_tiles(self) -> int:
        return self.tiles_rows * self.tiles_cols

    @property
    def total_devices(self) -> int:
        return self.n_tiles * self.tile.physical_devices

    @property
    def total_area_mm2(self) -> float:
        """Cell array + periphery factor + the ADC bank, mm^2.

        Pads, clocking, the NoC and the SRAM macros are *not* included; this is
        a lower bound on die area, not a floorplan.
        """
        return self.array_area_mm2 + self.adc_area_mm2

    @property
    def weight_capacity_bytes(self) -> float:
        """Bytes of logical weights the array can hold (differential included)."""
        return self.n_tiles * self.tile.weight_bytes

    @property
    def n_adcs(self) -> int:
        """Total column converters on the die.  Usually the area/power wall."""
        return self.n_tiles * self.tile.cols

    @property
    def array_area_mm2(self) -> float:
        """Cell + generic periphery area, from `TileGeometry.area_mm2`."""
        return self.n_tiles * self.tile.area_mm2

    @property
    def adc_area_mm2(self) -> float:
        """Converters alone: n_adcs * adc_area_um2, expressed in mm^2."""
        return self.n_adcs * self.tile.adc_area_um2 * 1e-6

    def validate(self) -> None:
        if self.tiles_rows <= 0 or self.tiles_cols <= 0:
            raise ValueError(
                f"chip must have a positive tile array, got "
                f"{self.tiles_rows}x{self.tiles_cols}"
            )
        self.tile.validate()
        if self.sram_bytes <= 0:
            raise ValueError("SRAM must be positive")
        if self.noc_bw_bytes_per_s <= 0:
            raise ValueError("NoC bandwidth must be positive")
        if self.serdes_bw_bytes_per_s <= 0:
            raise ValueError("SerDes bandwidth must be positive")
        if self.clock_hz <= 0:
            raise ValueError("chip clock must be positive")

    def __post_init__(self) -> None:
        self.validate()


# --------------------------------------------------------------------------- #
# System
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SystemConfig:
    """A named collection of chips and the link topology between them."""

    name: str
    chips: tuple[ChipConfig, ...]
    topology: str = "mesh"
    #: Bytes per second per direction on each inter-chip link.
    link_bw_bytes_per_s: float = 100e9
    #: Energy per bit on an inter-chip link.
    link_energy_j_per_bit: float = DEFAULT_TECH.e_serdes_bit
    #: Logical description used by the scheduler.
    notes: str = ""

    @property
    def n_chips(self) -> int:
        return len(self.chips)

    @property
    def total_devices(self) -> int:
        return sum(c.total_devices for c in self.chips)

    @property
    def total_area_mm2(self) -> float:
        return sum(c.total_area_mm2 for c in self.chips)

    @property
    def total_adc_area_mm2(self) -> float:
        return sum(c.adc_area_mm2 for c in self.chips)

    @property
    def total_sram_bytes(self) -> int:
        return sum(c.sram_bytes for c in self.chips)

    @property
    def weight_capacity_bytes(self) -> float:
        return sum(c.weight_capacity_bytes for c in self.chips)

    @property
    def total_adcs(self) -> int:
        return sum(c.n_adcs for c in self.chips)

    def validate(self) -> None:
        if not self.chips:
            raise ValueError("system must contain at least one chip")
        for c in self.chips:
            c.validate()
        if self.link_bw_bytes_per_s <= 0:
            raise ValueError("link bandwidth must be positive")
        if self.link_energy_j_per_bit < 0:
            raise ValueError("link energy cannot be negative")
        if self.topology not in {"mesh", "ring", "crossbar", "torus", "point-to-point"}:
            raise ValueError(f"unknown topology {self.topology!r}")

    def describe(self) -> dict[str, object]:
        first = self.chips[0]
        return {
            "name": self.name,
            "n_chips": self.n_chips,
            "topology": self.topology,
            "tile_rows": first.tile.rows,
            "tile_cols": first.tile.cols,
            "weight_bits": first.tile.weight_bits,
            "adc_bits": first.tile.adc_bits,
            "dac_bits": first.tile.dac_bits,
            "chips": [c.name for c in self.chips],
            "total_devices": self.total_devices,
            "total_area_mm2": self.total_area_mm2,
            "total_adc_area_mm2": self.total_adc_area_mm2,
            "total_sram_bytes": self.total_sram_bytes,
            "weight_capacity_bytes": self.weight_capacity_bytes,
            "total_adcs": self.total_adcs,
            "clock_hz": first.clock_hz,
            "link_bw_bytes_per_s": self.link_bw_bytes_per_s,
            "link_energy_j_per_bit": self.link_energy_j_per_bit,
            "notes": self.notes,
        }

    def __post_init__(self) -> None:
        self.validate()


# --------------------------------------------------------------------------- #
# Model shapes
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelPreset:
    """A decoder-only transformer shape, PyTorch orientation (N, K) per layer.

    ``layers`` counts decoder blocks.  ``n_kv_heads`` may be smaller than
    ``n_heads`` (grouped-query attention); ``head_dim`` is explicit so 7B-class
    shapes with 128-wide heads and GQA are representable.
    """

    name: str
    layers: int
    d_model: int
    d_ff: int
    n_heads: int
    n_kv_heads: int
    vocab: int
    head_dim: int
    #: Stated scale this preset is supposed to represent, billions of params.
    target_params_b: float
    #: True when the token embedding matrix is reused as the LM head (GPT-2
    #: style).  LLaMA-style models untie them and pay for a second matrix.
    tie_embeddings: bool = False
    #: Notes on how the shape was chosen / where it deviates from the brief.
    note: str = ""

    # -- shapes ------------------------------------------------------------- #
    @property
    def attn_dim(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    def layer_shapes(self) -> dict[str, tuple[int, int]]:
        """(out_features, in_features) per linear layer, PyTorch convention."""
        d = self.d_model
        return {
            "q_proj": (self.attn_dim, d),
            "k_proj": (self.kv_dim, d),
            "v_proj": (self.kv_dim, d),
            "o_proj": (d, self.attn_dim),
            "gate_proj": (self.d_ff, d),
            "up_proj": (self.d_ff, d),
            "down_proj": (d, self.d_ff),
            "lm_head": (self.vocab, d),
        }

    @staticmethod
    def _params(shape: tuple[int, int]) -> int:
        return shape[0] * shape[1]

    @property
    def params_per_layer(self) -> int:
        s = self.layer_shapes()
        return sum(self._params(s[k]) for k in ("q_proj", "k_proj", "v_proj", "o_proj",
                                               "gate_proj", "up_proj", "down_proj"))

    @property
    def attn_params(self) -> int:
        s = self.layer_shapes()
        return sum(self._params(s[k]) for k in ("q_proj", "k_proj", "v_proj", "o_proj"))

    @property
    def ffn_params(self) -> int:
        s = self.layer_shapes()
        return sum(self._params(s[k]) for k in ("gate_proj", "up_proj", "down_proj"))

    @property
    def embedding_params(self) -> int:
        """Token embedding, untied from the LM head (GPT-style default here)."""
        return self.vocab * self.d_model

    @property
    def lm_head_params(self) -> int:
        return self._params(self.layer_shapes()["lm_head"])

    @property
    def total_params(self) -> int:
        head = 0 if self.tie_embeddings else self.lm_head_params
        return self.layers * self.params_per_layer + self.embedding_params + head

    @property
    def total_params_b(self) -> float:
        return self.total_params / 1e9

    @property
    def params_error_vs_target(self) -> float:
        """Relative error of the derived count against the stated scale."""
        return self.total_params_b / self.target_params_b - 1.0

    # -- per-token work ------------------------------------------------------ #
    @property
    def macs_per_token(self) -> int:
        """MACs for one token through the whole model (weights, no attention score)."""
        return self.total_params

    def kv_bytes_per_token(self, bits: int = 4) -> float:
        """Bytes of KV cache added per token: 2 * layers * kv_dim * bits/8."""
        return 2 * self.layers * self.kv_dim * bits / 8.0


# --------------------------------------------------------------------------- #
# Byte estimators
# --------------------------------------------------------------------------- #
def estimate_weight_bytes(n_params: int, bits: int = 4) -> int:
    """Bytes to store ``n_params`` weights at ``bits`` each.

    ``ceil(n_params * bits / 8)``.  No metadata, no scales, no alignment padding:
    this is the *payload* only.  Per-output-channel scales add
    ``n_output_channels * 4`` bytes (fp32) and are accounted separately in the
    roofline script.
    """
    if n_params < 0:
        raise ValueError("parameter count cannot be negative")
    if not 1 <= bits <= 32:
        raise ValueError(f"bit width {bits} outside 1..32")
    return int(math.ceil(n_params * bits / 8.0))


def estimate_kv_cache_bytes(
    cfg: ModelPreset | dict, seq_len: int, batch: int = 1, bits: int = 4
) -> int:
    """KV cache size in bytes.

    ``2 * layers * n_kv_heads * head_dim * seq_len * batch * bits / 8``

    The leading 2 is K and V.  ``head_dim`` is explicit rather than
    ``d_model / n_heads`` because GQA models keep the head width of the full
    model while shrinking the number of KV heads.  ``bits`` is the storage
    format (4 by default, matching the hardware weight format).
    """
    if seq_len < 0 or batch < 0:
        raise ValueError("seq_len and batch must be non-negative")
    if isinstance(cfg, dict):
        layers = int(cfg["layers"])
        kv_dim = int(cfg.get("n_kv_heads", cfg["n_heads"])) * int(
            cfg.get("head_dim", cfg["d_model"] // cfg["n_heads"])
        )
    else:
        layers = cfg.layers
        kv_dim = cfg.kv_dim
    return int(math.ceil(2 * layers * kv_dim * seq_len * batch * bits / 8.0))


# --------------------------------------------------------------------------- #
# Endorsed configurations
# --------------------------------------------------------------------------- #
#: The laptop-feasible configuration: one small chip whose electrical solve and
#: digital reference both fit in this machine's memory budget.
#:
#: 4x4 tiles of 128x128 = 16 tiles = 262,144 devices = 131,072 four-bit weights
#: (64 KiB).  Small on purpose: `experiments/a1/run_roofline.py` and the A3
#: solver both have to run here, and the analog studies need many tile passes.
SMALL_SYSTEM = SystemConfig(
    name="norn-small",
    chips=(
        ChipConfig(
            name="small-chip-0",
            tile=TileGeometry(rows=128, cols=128, weight_bits=4, act_bits=4,
                              adc_bits=6, dac_bits=4),
            tiles_rows=4,
            tiles_cols=4,
            sram_bytes=4 * 1024 * 1024,
            noc_bw_bytes_per_s=0.5e12,
            noc_energy_j_per_bit_mm=DEFAULT_TECH.e_noc_bit_mm,
            serdes_bw_bytes_per_s=25e9,
            serdes_energy_j_per_bit=DEFAULT_TECH.e_serdes_bit,
            clock_hz=1.0e9,
        ),
    ),
    topology="point-to-point",
    link_bw_bytes_per_s=25e9,
    link_energy_j_per_bit=DEFAULT_TECH.e_serdes_bit,
    notes="single chip, sized so the whole A1 cost model runs on this laptop",
)

#: The reference product configuration endorsed by A1 for a ~1.3B model.
#:
#: 16 chips in a 4x4 mesh, 400 tiles of 512x512 per chip.  400 tiles hold
#: 400 * 262,144 = 104.9M four-bit weights = 52.4 MB per chip, so the machine
#: holds 839 MB of weights: the 1.3B preset needs 682 MB at 4 bits, leaving 23%
#: headroom for per-channel scales and a resident adapter.
#:
#: Tile size is 512x512, not the square 128x128 of the small system, because the
#: sizing argument is dominated by the converter count: ADCs per weight is
#: ``1/rows``, so going from 128 to 512 rows cuts the ADC bank 4x.  The price is
#: RC settling: ``2.2 * (rows*R) * (rows*C)`` grows with ``rows^2``, so 512 rows
#: costs ~5.8 ns against 0.36 ns at 128 rows.  That crossing point is quantified
#: in `tests/unit/test_architecture.py::test_tile_size_tradeoff`.
#:
#: At 512 columns the die still carries 400*512 = 204,800 converters, i.e.
#: ~205 mm^2 of ADC alone, more than the 6 mm^2 of cell array.  This is the
#: honest headline of the architecture study: **the ADC bank, not the crossbar,
#: owns the die.**  See `docs/limitations.md` L3.
DEFAULT_SYSTEM = SystemConfig(
    name="norn-ref-1.3b",
    chips=tuple(
        ChipConfig(
            name=f"ref-chip-{i}",
            tile=TileGeometry(rows=512, cols=512, weight_bits=4, act_bits=4,
                              adc_bits=6, dac_bits=4),
            tiles_rows=20,
            tiles_cols=20,
            sram_bytes=32 * 1024 * 1024,
            noc_bw_bytes_per_s=4.0e12,
            noc_energy_j_per_bit_mm=DEFAULT_TECH.e_noc_bit_mm,
            serdes_bw_bytes_per_s=200e9,
            serdes_energy_j_per_bit=DEFAULT_TECH.e_serdes_bit,
            clock_hz=1.0e9,
        )
        for i in range(16)
    ),
    topology="mesh",
    link_bw_bytes_per_s=200e9,
    link_energy_j_per_bit=DEFAULT_TECH.e_serdes_bit,
    notes="16-chip mesh for a 1.3B model at 4-bit weights; 7B needs ~83 chips",
)


# --------------------------------------------------------------------------- #
# Model presets
# --------------------------------------------------------------------------- #
MODEL_PRESETS: dict[str, ModelPreset] = {
    # 20M-class research model.  The brief listed d_ff=1024 with these dimensions;
    # that derives 8.39M params (58% below the stated 20M), so d_ff was raised to
    # 3584 to satisfy the 15% rule.  See DEVIATIONS.
    "tiny-20m": ModelPreset(
        name="tiny-20m",
        layers=6,
        d_model=256,
        d_ff=3584,
        n_heads=8,
        n_kv_heads=8,
        vocab=8192,
        head_dim=32,
        target_params_b=0.020,
        tie_embeddings=True,
        note="research-scale; d_ff raised from the brief's 1024 to match 20M",
    ),
    # GPT-2-small-like.  GPT-2's real MLP is 2 matrices (c_fc, c_proj) with
    # d_ff=3072, which gives 124M including tied embeddings.  A gated FFN has
    # three matrices, so d_ff=2048 keeps the derived count at ~123.5M.
    "gpt2-125m": ModelPreset(
        name="gpt2-125m",
        layers=12,
        d_model=768,
        d_ff=2048,
        n_heads=12,
        n_kv_heads=12,
        vocab=50257,
        head_dim=64,
        target_params_b=0.125,
        tie_embeddings=True,
        note="GPT-2 small dimensions with a gated FFN; d_ff 2048 not 3072",
    ),
    # LLaMA-1.3B-like.
    "llama-1.3b": ModelPreset(
        name="llama-1.3b",
        layers=24,
        d_model=2048,
        d_ff=5632,
        n_heads=16,
        n_kv_heads=16,
        vocab=32000,
        head_dim=128,
        target_params_b=1.3,
        note="LLaMA-1.3B shape",
    ),
    # 7B-class with GQA-8.  The brief's d_ff=11008 with only 8 KV heads derives
    # 5.80B (-17%), so d_ff was widened to 14336 -> 7.11B.  See DEVIATIONS.
    "llama-7b": ModelPreset(
        name="llama-7b",
        layers=32,
        d_model=4096,
        d_ff=14336,
        n_heads=32,
        n_kv_heads=8,
        vocab=32000,
        head_dim=128,
        target_params_b=7.0,
        note="LLaMA-7B with GQA-8; d_ff widened from 11008 to match 7B",
    ),
}


#: Every deviation between the brief's literal shapes and the presets above.
#: The rule the brief imposes: fix the config, never the claimed scale.
DEVIATIONS: tuple[dict[str, object], ...] = (
    {
        "preset": "tiny-20m",
        "brief": "d_model 256, 6 layers, d_ff 1024, 8 heads, vocab 8192",
        "derived_with_brief": 8_388_608,
        "action": "d_ff raised 1024 -> 3584",
        "derived_final": MODEL_PRESETS["tiny-20m"].total_params,
        "reason": "brief shape derives 8.39M, 58% below the stated 20M",
    },
    {
        "preset": "gpt2-125m",
        "brief": "GPT-2 small (d_ff 3072, 2-matrix MLP)",
        "derived_with_brief": 151_843_584,
        "action": "gated FFN with d_ff 2048",
        "derived_final": MODEL_PRESETS["gpt2-125m"].total_params,
        "reason": "three FFN matrices at d_ff 3072 would overshoot 125M by 21%",
    },
    {
        "preset": "llama-7b",
        "brief": "d_model 4096, 32 layers, d_ff 11008, 32 heads, GQA 8, vocab 32000",
        "derived_with_brief": 5_932_843_008,
        "action": "d_ff raised 11008 -> 14336",
        "derived_final": MODEL_PRESETS["llama-7b"].total_params,
        "reason": "GQA-8 halves K/V; brief shape derives 5.93B, 15.2% below 7B",
    },
)

# Reference digital machine constants used by the roofline script.  They live here
# rather than in the experiment so that every agent compares against the same
# machine.  All are order-of-magnitude figures for a 2023-class accelerator.
REFERENCE_ACCELERATOR: dict[str, float] = {
    # 100 INT4 TOPS = 50 TMAC/s; typical dense INT4 throughput of a 300 W part.
    "peak_macs_per_s": 50e12,
    # 1 TB/s HBM-class off-chip bandwidth.
    "dram_bw_bytes_per_s": 1.0e12,
    # 20 TB/s aggregate on-chip SRAM bandwidth.
    "sram_bw_bytes_per_s": 20e12,
    # 200 MB of on-chip SRAM: the "SRAM-resident" feasibility budget.
    "sram_budget_bytes": 200 * 1024 * 1024,
    # DRAM energy per bit from the Horowitz table (20 pJ/bit at 45 nm).
    "dram_energy_j_per_bit": DEFAULT_TECH.e_dram_bit,
    # On-chip SRAM energy per bit.
    "sram_energy_j_per_bit": DEFAULT_TECH.e_sram_bit,
    # INT4 MAC energy from the Horowitz table.
    "mac_energy_j": DEFAULT_TECH.e_mac_int4 + DEFAULT_TECH.e_add_int32,
    # FP32 add/mul for the non-linear path.
    "fp32_add_j": DEFAULT_TECH.e_add_fp32,
    "fp32_mul_j": DEFAULT_TECH.e_mul_fp32,
    # Logic supply, volt (documentation only).
    "vdd_logic_v": VDD_LOGIC,
}
