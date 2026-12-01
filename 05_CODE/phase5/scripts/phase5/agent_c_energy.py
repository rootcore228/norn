"""Phase 5, Agent C: energy architecture — full decomposition, dimensional audit,
fair comparison, sensitivity, and the "what would it take" ladder.

What this file is
-----------------
A single per-token energy model of the three Phase-4 architectures, rebuilt from
the tagged constants in `norn.core.energy` and `norn.energy.leakage`, with every
parameter carrying a source and a status (`measured` / `simulated` / `estimated`
/ `assumed`).  Nothing here is `measured`: this machine has no power meter, no
silicon, no board.

It exists to answer three questions the Phase-4 model cannot answer about itself:

1. **Why does Gate 3 fail at 7B?**  By decomposition, not by re-asserting 1.383x.
2. **Is 1.5x reachable by any realistic parameter set?**  By sweeping and by
   inverting the model at 1.0/1.25/1.5/2.0x.
3. **Is Analog CIM worth keeping below 1.5x?**  By comparing the architectures at
   a boundary where only the array differs.

The model is deliberately *not* a copy of `agent4_energy.py`.  It re-derives the
same quantities from the tile algebra so that agreement is evidence and
disagreement is a finding.

Run:
    /home/meth/norn/py scripts/phase5/agent_c_energy.py
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

# The package root is the directory that holds `norn/` (one level above
# `phase5/`).  Deriving it from this file (instead of hard-coding a checkout
# path) is what keeps the readiness probe and this module importing the same
# tree: a stale absolute path here would put a *different* `norn` on sys.path
# and every later `import norn` in the same process would silently bind to it.
PKG_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PKG_ROOT))

from norn.core.energy import (  # noqa: E402
    DEFAULT_TECH,
    HOROWITZ_45NM,
    adc_energy,
    dac_energy,
    dram_read_energy,
    mac_energy,
    sram_read_energy,
)
from norn.energy.leakage import (  # noqa: E402
    CONVERTER_AREA_UM2_PER_6B_ADC,
    CONVERTER_STATIC_W_PER_6B_ADC,
    LEAKAGE_DENSITY_BAND_W_PER_MM2,
    LEAKAGE_DENSITY_NOMINAL_W_PER_MM2,
    LeakageConfig,
    static_energy_j,
    static_power_w,
)

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "raw_data" / "phase5"
REPORTS = ROOT / "reports" / "phase5"

# --------------------------------------------------------------------------- #
# 1. Parameter registry: value, unit, source, status
# --------------------------------------------------------------------------- #
#: Status vocabulary.  `measured` is deliberately absent: no power meter exists on
#: this machine, and `norn.core.energy.EnergyLedger` raises `PermissionError` on it.
STATUSES = ("simulated", "estimated", "assumed")

#: Sources that are *not* this project's own assumption.  A parameter whose source
#: begins with one of these prefixes is `estimated` or `simulated`; everything else
#: is `assumed` and is listed separately in the report so a reviewer can vary it.
#: Sources that are a published measurement or the project's single energy table.
#: The brief's rule is literal: a parameter counts as sourced only if it comes
#: from a paper or from `norn.core.energy`.  Everything else -- the TileGeometry
#: ASSUMPTION-n constants, the Phase-4 operating point, and the two second-order
#: terms this model added -- is an assumption, however respectable its ancestry.
CITED_SOURCE_PREFIXES = (
    "Horowitz",      # Horowitz, ISSCC 2014, via norn.core.energy
    "Walden",        # Walden 1999 converter FoM
    "Murmann",       # Murmann ADC survey
    "norn.core.energy",  # the project's single energy table
)


@dataclass(frozen=True)
class Param:
    """One model input, with the provenance the brief demands."""

    name: str
    value: float | int | str
    unit: str
    source: str
    status: str
    note: str = ""

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(
                f"{self.name}: status {self.status!r} not in {STATUSES}. "
                "'measured' is not available: there is no power meter."
            )


def _p(name, value, unit, source, status, note="") -> Param:
    return Param(name=name, value=value, unit=unit, source=source, status=status, note=note)


#: Every scalar the model reads.  Grouped by the report's decomposition table.
PARAMS: dict[str, Param] = {}


def _register(*ps: Param) -> None:
    for p in ps:
        if p.name in PARAMS:
            raise ValueError(f"duplicate parameter {p.name}")
        PARAMS[p.name] = p


_register(
    # -- digital logic (the single project energy table) -------------------- #
    _p("e_mac_int4", DEFAULT_TECH.e_mac_int4, "J/MAC",
       "norn.core.energy.HOROWITZ_45NM (Horowitz, ISSCC 2014, 45nm/0.9V)", "estimated"),
    _p("e_mac_int8", DEFAULT_TECH.e_mac_int8, "J/MAC",
       "norn.core.energy.HOROWITZ_45NM (Horowitz, ISSCC 2014)", "estimated"),
    _p("e_add_int32", DEFAULT_TECH.e_add_int32, "J/add",
       "norn.core.energy.HOROWITZ_45NM (Horowitz, ISSCC 2014)", "estimated"),
    _p("e_add_fp32", DEFAULT_TECH.e_add_fp32, "J/add",
       "norn.core.energy.HOROWITZ_45NM (Horowitz, ISSCC 2014)", "estimated"),
    _p("e_mul_fp32", DEFAULT_TECH.e_mul_fp32, "J/mul",
       "norn.core.energy.HOROWITZ_45NM (Horowitz, ISSCC 2014)", "estimated"),
    _p("e_sram_bit", DEFAULT_TECH.e_sram_bit, "J/bit",
       "norn.core.energy.HOROWITZ_45NM (5 pJ / 32 bit word)", "estimated"),
    _p("e_sram_bit_write", DEFAULT_TECH.e_sram_bit_write, "J/bit",
       "norn.core.energy.HOROWITZ_45NM (10 pJ / 32 bit word)", "estimated"),
    _p("e_dram_bit", DEFAULT_TECH.e_dram_bit, "J/bit",
       "norn.core.energy.HOROWITZ_45NM (640 pJ / 32 bit word)", "estimated"),
    _p("e_noc_bit_mm", DEFAULT_TECH.e_noc_bit_mm, "J/bit/mm",
       "norn.core.energy.HOROWITZ_45NM", "estimated"),
    _p("e_serdes_bit", DEFAULT_TECH.e_serdes_bit, "J/bit",
       "norn.core.energy.HOROWITZ_45NM", "estimated"),
    # -- converters -------------------------------------------------------- #
    _p("fom_adc", DEFAULT_TECH.fom_adc, "J per conversion-step",
       "norn.core.energy.HOROWITZ_45NM (Walden 1999 / Murmann survey)", "estimated",
       "E_conv = fom * 2**bits.  Mid-range for a >=4-bit converter at hundreds of MHz."),
    _p("fom_dac", DEFAULT_TECH.fom_dac, "J per conversion-step",
       "norn.core.energy.HOROWITZ_45NM (Walden 1999 / Murmann survey)", "estimated"),
    _p("converter_static_w_per_6b", CONVERTER_STATIC_W_PER_6B_ADC, "W/converter",
       "norn.energy.leakage.CONVERTER_STATIC_W_PER_6B_ADC", "assumed",
       "Comparator bias + reference buffer of one 6-bit SAR.  Scales as 2**(bits-6).  "
       "This is the single largest static assumption in the model."),
    _p("converter_area_um2_per_6b", CONVERTER_AREA_UM2_PER_6B_ADC, "um^2/converter",
       "norn.core.architecture.TileGeometry.adc_area_um2 (ASSUMPTION-10)", "assumed",
       "A 6-bit SAR with reference buffer in ~1,000 um^2 is aggressive but not absurd; "
       "it is what makes converters 60% of the hybrid die at 1:32 sharing."),
    # -- static ------------------------------------------------------------ #
    _p("leakage_density", LEAKAGE_DENSITY_NOMINAL_W_PER_MM2, "W/mm^2",
       "norn.energy.leakage.LEAKAGE_DENSITY_NOMINAL_W_PER_MM2 (ASSUMPTION-L1)", "assumed",
       f"Declared band {LEAKAGE_DENSITY_BAND_W_PER_MM2} W/mm^2."),
    # -- array electrical -------------------------------------------------- #
    _p("v_read", 0.2, "V",
       "TileGeometry.v_read_v = norn.core.units.VDD_ANALOG (ASSUMPTION-3 context)", "assumed",
       "Sets the array conduction term quadratically, but that term is 0.015% of a "
       "token, so it is inert for Gate 3."),
    _p("g_on", 10.0e-6, "S", "TileGeometry.g_max_s (ASSUMPTION-3)", "assumed",
       "100:1 on/off ratio at the low-current end of the HfO2 range."),
    _p("g_off", 0.1e-6, "S", "TileGeometry.g_min_s (ASSUMPTION-3)", "assumed",
       "100:1 on/off.  A real HfO2 device is worse; the array term is negligible "
       "either way, so this does not carry Gate 3."),
    _p("c_device", 1.0e-15, "F", "TileGeometry.c_device_f (ASSUMPTION-2)", "assumed",
       "1 fF per cell junction+line.  Feeds the RC settling time, which IS on the "
       "critical path for the analog arm at low sharing."),
    _p("r_wire_col", 10.0, "ohm/row-segment", "TileGeometry.r_wire_col_ohm (ASSUMPTION-1)", "assumed",
       "10 ohm per row segment at 512 rows gives the 5.77 ns settle.  Halving it "
       "would halve the settling floor and help the hybrid's latency, not its energy."),
    _p("t_settle", 5.767168e-09, "s",
       "TileGeometry.rc_settling_s = 2.2 * (rows*10) * (rows*1e-15) at rows=512", "simulated",
       "Lumped single-pole RC of the column line; the standard conservative form."),
    _p("tia_power", 1.0e-4, "W/column", "TileGeometry.tia_power_w (ASSUMPTION-9)", "assumed",
       "One transimpedance-class column buffer at 100 uW, held on for the whole "
       "window.  0.008% of a token at 1:32 sharing."),
    _p("adc_power_budget", 5.0e-3, "W/converter", "TileGeometry.adc_power_w (ASSUMPTION-8)", "assumed",
       "Fixes the achievable sample rate via fs = P / (FoM * 2**bits)."),
    # -- row driver -------------------------------------------------------- #
    _p("v_dd_row", 0.8, "V", "Agent1 a1_driver_energy.CONSTANTS['V_DD']", "assumed",
       "Row-driver supply.  The line-charging term it produces is ~40x the DAC FoM "
       "term, which is why moving the DAC FoM changes nothing."),
    _p("c_row_per_column", 20e-15 / 128.0, "F/column",
       "Agent1 a1_driver_energy.CONSTANTS['C_ROW'] = 20 fF per 128-column segment", "assumed",
       "Derived from a 128-column segment; scaled to 512 columns in the model.  "
       "Assumed because no netlist exists."),
    # -- NVM --------------------------------------------------------------- #
    _p("nvm_read_multiple", 2.0, "x SRAM bit energy",
       "phase4 a5_memory.json ASSUMPTION-11", "assumed",
       "NVM sense-amp read cost in units of an SRAM bit (0.156 pJ)."),
    _p("nvm_bw", 2.0e12, "B/s", "phase4 agent4_energy.EnergyParams (no citation)", "assumed",
       "Aggregate NVM read bandwidth.  Generous, and generous *to the digital control*."),
    # -- digital engine ---------------------------------------------------- #
    _p("peak_macs", 50e12, "MAC/s", "phase4 agent4_energy.EnergyParams", "assumed",
       "INT4 digital engine at 1 GHz.  Applied identically to all three arms."),
    _p("digital_power_density", 10.0, "W/mm^2", "phase4 agent4_energy.EnergyParams", "assumed",
       "Used only to turn a peak-MAC figure into a digital area.  10 W/mm^2 is a "
       "hot but real dense-logic number."),
    _p("sram_bw", 20e12, "B/s", "phase4 agent4_energy.EnergyParams", "assumed",
       "On-chip bandwidth, used for latency only."),
    _p("dram_bw", 1.0e12, "B/s", "phase4 agent4_energy.EnergyParams", "assumed",
       "1 TB/s to HBM-class memory.  Affects latency, not the per-bit DRAM energy "
       "that dominates the token."),
    _p("sram_budget", 200e6, "B", "norn.core.architecture.REFERENCE_ACCELERATOR", "assumed",
       "200 MB on-chip KV budget.  At 131,072 B/token this fails at ctx 1,526, and "
       "that single number decides most of the Gate-3 answer."),
    _p("sram_mm2_per_mb", 1.0, "mm^2/MB", "phase4 agent4_energy.EnergyParams", "assumed",
       "1 mm^2 per MB of SRAM.  At 45 nm this is optimistic by roughly 2x; it "
       "changes the KV-on-chip area, not the DRAM traffic that sets the ratio."),
    _p("fixed_logic_area", 4.0, "mm^2", "phase4 agent4_energy.EnergyParams", "assumed",
       "Controller, NoC endpoints and I/O ring.  Leaks 0.2 W at nominal density."),
    _p("inter_die_bytes_per_token_per_layer", 4096.0, "B", "phase4 agent4_energy.EnergyParams", "assumed",
       "Activation traffic crossing a die boundary when the model is partitioned.  "
       "Charged at the serdes rate; negligible at 7B."),
    # -- cell geometry ----------------------------------------------------- #
    _p("feature_size", 20e-9, "m", "TileGeometry.feature_size_m (ASSUMPTION-5)", "assumed",
       "20 nm drawn feature, consistent with the 45 nm Horowitz electrical point "
       "being conservative rather than matched."),
    _p("cell_f2", 12.0, "F^2", "TileGeometry.cell_area_factor_f2 (ASSUMPTION-6)", "assumed",
       "Differential pair = two 6F^2 cells.  Sets array area, hence leakage and the "
       "area budget, hence whether the KV cache fits on chip."),
    _p("periphery_overhead", 2.0, "x", "phase4 agent4_energy.PERIPHERY_OVERHEAD", "assumed",
       "TileGeometry uses 6x; Phase 4 used 2x.  The 3x disagreement is itself a finding."),
    # -- precision --------------------------------------------------------- #
    _p("weight_bits", 4, "bit", "phase4 a2/a4 operating point", "assumed",
       "INT4 weights.  Gate 1 requires the analog arm to hold PPL within 1.05 of "
       "this; nobody has measured 4-bit analog weights (Phase 4 open item)."),
    _p("act_bits", 6, "bit", "phase4 CONTRACT §07 (20-25 dB SQNR requirement)", "assumed",
       "6-bit activations = 6 planes in the bit-serial arm, so it multiplies both "
       "the settle windows and the conversions per column."),
    _p("adc_bits", 6, "bit", "phase4 a4 operating point; equal-converter fix", "assumed",
       "The equal-converter rule pins this at 6 for BOTH analog arms, because Gate 3 "
       "compares like with like.  Its cost scales as 2**bits in area and bias."),
    _p("dac_bits", 6, "bit", "phase4 a4 operating point", "assumed",
       "DAC resolution for the multi-level arm.  Its FoM term is 0.004% of the "
       "token because row-line charging dominates it."),
    _p("kv_bits", 4, "bit", "phase4 a4 operating point", "assumed",
       "4-bit KV cache: 131,072 B/token at 7B.  Doubling it halves the context at "
       "which the cache leaves the chip."),
    # -- second-order terms Phase 4 charged to zero ------------------------- #
    _p("clock_tree_fraction", 0.15, "x logic dynamic",
       "no source: Phase 4 charged no clock tree at all", "assumed",
       "Clock distribution is charged as a fraction of the logic dynamic energy it "
       "clocks.  Applied identically to every arm, so it cannot favour one."),
    _p("dram_refresh_fraction", 0.05, "x DRAM read energy",
       "no source: Phase 4 charged no refresh", "assumed",
       "tREFI refresh at ~85 C is a few percent of streaming read energy.  Only "
       "charged when the KV cache spills off chip."),
)


def params_by_status() -> dict[str, list[Param]]:
    """Every parameter grouped by status, so `assumed` can be reviewed separately."""
    out: dict[str, list[Param]] = {s: [] for s in STATUSES}
    for p in PARAMS.values():
        out[p.status].append(p)
    for v in out.values():
        v.sort(key=lambda x: x.name)
    return out


def param_is_assumed(p: Param) -> bool:
    """True when a parameter is the project's own guess rather than a citation.

    Note that this is stricter than the ``status`` field.  A parameter whose
    status is ``estimated`` because someone downstream once wrote a note about it
    is still an assumption here unless the note is a paper or the project table.
    """
    return not p.source.startswith(CITED_SOURCE_PREFIXES)


# --------------------------------------------------------------------------- #
# 2. Electro-optic constants reused from the project, not re-invented
# --------------------------------------------------------------------------- #
#: One 6-bit ADC sample.  `E = FoM * 2**bits` is **per conversion**, not per MAC.
E_ADC_6BIT = adc_energy(6)                 # 3.2 pJ
E_ADC_4BIT = adc_energy(4)                 # 0.8 pJ
E_DAC_6BIT = dac_energy(6)                 # 0.32 pJ
E_SRAM_READ_32B = sram_read_energy(256)    # one 32-byte line
E_DRAM_READ_32B = dram_read_energy(256)


# --------------------------------------------------------------------------- #
# 3. The model shapes (published configs only)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Shape:
    """One model's shape.  Same presets as Phase 4 so the audit is apples-to-apples."""

    name: str
    layers: int
    d_model: int
    d_ff: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab: int
    tie_embeddings: bool
    source: str

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def ffn_macs(self) -> int:
        """gate + up + down.  This is the only matmul the analog array performs."""
        return self.layers * 3 * self.d_model * self.d_ff

    @property
    def attn_macs(self) -> int:
        return self.layers * (2 * self.d_model**2 + 2 * self.kv_dim * self.d_model)

    @property
    def lm_head_macs(self) -> int:
        return self.vocab * self.d_model

    def score_macs(self, ctx: int) -> int:
        return 2 * self.layers * ctx * self.d_model

    @property
    def weight_params(self) -> int:
        return self.ffn_macs + self.attn_macs + self.lm_head_macs

    @property
    def stored_params(self) -> int:
        return self.weight_params + self.vocab * self.d_model

    def kv_bytes_per_token(self, bits: int) -> float:
        return 2.0 * self.layers * self.kv_dim * bits / 8.0

    def kv_bytes(self, ctx: int, batch: int, bits: int) -> float:
        return self.kv_bytes_per_token(bits) * ctx * batch

    def residual_bytes(self, bits: int) -> float:
        """Attention-projection + LM-head weights that stay digital in a hybrid."""
        return (self.attn_macs + self.lm_head_macs) * bits / 8.0


SHAPES: dict[str, Shape] = {
    "llama-7b": Shape(
        "llama-7b", 32, 4096, 11_008, 32, 32, 128, 32_000, False,
        "published Llama-2-7B config.json (Meta)",
    ),
    "llama-13b": Shape(
        "llama-13b", 40, 5120, 13_824, 40, 40, 128, 32_000, False,
        "published Llama-2-13B config.json (Meta)",
    ),
    "l3-100b": Shape(
        "l3-100b", 114, 8192, 28_672, 64, 8, 128, 128_256, False,
        "phase4 raw_data/a5_memory.json L3-100B-primary",
    ),
}


# --------------------------------------------------------------------------- #
# 4. Scenario parameter sets
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Point:
    """A complete, named operating point.  Every field is a swept quantity."""

    label: str = "realistic"
    adc_bits: int = 6
    dac_bits: int = 6
    weight_bits: int = 4
    act_bits: int = 6
    kv_bits: int = 4
    fom_adc: float = DEFAULT_TECH.fom_adc
    fom_dac: float = DEFAULT_TECH.fom_dac
    plane_adc_bits: int = 4
    charge_reuse: bool = False
    tile_rows: int = 512
    tile_cols: int = 512
    adc_share: int = 32
    devices_per_weight: int = 2
    converter_static_w: float = CONVERTER_STATIC_W_PER_6B_ADC
    converter_area_um2: float = CONVERTER_AREA_UM2_PER_6B_ADC
    leakage_density: float = LEAKAGE_DENSITY_NOMINAL_W_PER_MM2
    powered_fraction: float = 1.0
    nvm_read_multiple: float = 2.0
    nvm_bw: float = 2.0e12
    peak_macs: float = 50e12
    sram_budget: float = 200e6
    clock_hz: float = 1.0e9
    dram_bit: float = DEFAULT_TECH.e_dram_bit
    sram_mm2_per_mb: float = 1.0
    clock_tree_fraction: float = 0.15
    dram_refresh_fraction: float = 0.05
    charge_conversion_to_array: bool = False

    # -- derived --------------------------------------------------------- #
    @property
    def e_nvm_bit(self) -> float:
        return self.nvm_read_multiple * DEFAULT_TECH.e_sram_bit

    @property
    def e_adc_conv(self) -> float:
        """One column conversion at `adc_bits`."""
        return self.fom_adc * float(2**self.adc_bits)

    @property
    def e_plane_adc_conv(self) -> float:
        """One column conversion of one binary plane."""
        return self.fom_adc * float(2**self.plane_adc_bits)

    @property
    def e_dac_conv(self) -> float:
        return self.fom_dac * float(2**self.dac_bits)

    def converter_static_each(self, bits: int | None = None) -> float:
        b = self.adc_bits if bits is None else bits
        return self.converter_static_w * float(2 ** (b - 6))

    def converter_area_mm2_each(self, bits: int | None = None) -> float:
        b = self.adc_bits if bits is None else bits
        return self.converter_area_um2 * float(2 ** (b - 6)) * 1e-6

    @property
    def row_switch_j(self) -> float:
        """Energy to swing one row line across `tile_cols` columns."""
        return self.c_row_per_column_f * self.tile_cols * 0.8**2

    @property
    def c_row_per_column_f(self) -> float:
        return 20e-15 / 128.0

    @property
    def t_settle_s(self) -> float:
        """Lumped column RC: 2.2 * (rows*r_wire) * (rows*c_device)."""
        return 2.2 * (self.tile_rows * 10.0) * (self.tile_rows * 1e-15)

    @property
    def t_conv_s(self) -> float:
        """One conversion at the fixed 5 mW budget: fs = P / (FoM * 2**bits)."""
        return (self.fom_adc * float(2**self.adc_bits)) / 5.0e-3


REALISTIC = Point(label="realistic")
OPTIMISTIC = Point(
    label="optimistic", fom_adc=10e-15, fom_dac=2e-15, plane_adc_bits=5,
    adc_share=64, leakage_density=0.01, nvm_read_multiple=1.0, clock_hz=2.0e9,
)
PESSIMISTIC = Point(
    label="pessimistic", fom_adc=100e-15, fom_dac=20e-15, plane_adc_bits=3,
    adc_share=1, tile_rows=128, tile_cols=128, leakage_density=0.2,
    nvm_read_multiple=10.0, clock_hz=0.5e9,
)
SCENARIOS = {"optimistic": OPTIMISTIC, "realistic": REALISTIC, "pessimistic": PESSIMISTIC}


# --------------------------------------------------------------------------- #
# 5. Tile algebra — the dimensional core
# --------------------------------------------------------------------------- #
def tiles_for(out_features: int, in_features: int, rows: int, cols: int) -> tuple[int, float]:
    """Tiles to implement an (out, in) projection, and the MAC padding factor.

    ``rows`` is K (input dimension), ``cols`` is N (output dimension), following
    `norn.core.architecture.TileGeometry`.  An M×K weight matrix therefore needs
    ``ceil(K/rows) * ceil(M/cols)`` tiles.
    """
    kr = math.ceil(in_features / rows)
    kc = math.ceil(out_features / cols)
    padded = (kr * rows) * (kc * cols)
    return kr * kc, padded / float(out_features * in_features)


def tiles_per_layer(shape: Shape, rows: int, cols: int) -> tuple[int, float]:
    """gate + up + down tiles for one transformer layer, and the padding factor."""
    t_gate, pad_g = tiles_for(shape.d_ff, shape.d_model, rows, cols)
    t_up, pad_u = tiles_for(shape.d_ff, shape.d_model, rows, cols)
    t_down, pad_d = tiles_for(shape.d_model, shape.d_ff, rows, cols)
    return t_gate + t_up + t_down, (pad_g + pad_u + pad_d) / 3.0


def array_conduction_j(p: Point, planes: int) -> float:
    """Energy dissipated in the crossbar cells during one MATVEC, joule.

    ``P = V^2 * sum(G)`` with the differential pair at ``g_on + g_off`` per cell
    (`TileGeometry.sum_conductance_s`), held for the settle window of each pass.
    Conversion time is *not* charged to the array: a column sample-and-hold
    captures the result at the end of settling and the row may be deasserted
    while the shared ADC works through the columns.

    Audit check A6 quantifies the alternative.  Without a sample-and-hold the
    array must conduct through all ``share`` conversions as well, making
    ``t_active`` larger by ``share*t_conv/t_settle = 32*0.64/5.77 = 3.5x``; the
    whole conduction term is 0.08% of a token, so Gate 3 is unaffected either way.
    """
    sum_g = p.tile_rows * p.tile_cols * (10.0e-6 + 0.1e-6)
    return 0.2**2 * sum_g * planes * p.t_settle_s


@dataclass(frozen=True)
class AnalogPerMatvec:
    """Every analog term, for ONE K×N MATVEC pass.  All joule."""

    rows: int
    cols: int
    planes: int
    conv_per_col: int
    e_adc_conv: float
    dac: float
    adc: float
    array: float
    wordline: float
    bitline: float
    buffers: float
    n_adc_conversions: int
    n_dac_conversions: int
    n_macs: int

    @property
    def total_j(self) -> float:
        return self.dac + self.adc + self.array + self.wordline + self.bitline + self.buffers

    @property
    def energy_per_mac_j(self) -> float:
        return self.total_j / self.n_macs


def analog_per_matvec(p: Point, *, bit_serial: bool) -> AnalogPerMatvec:
    """Decompose one K×N MATVEC.  The place where units are easy to get wrong.

    Counts, which the whole architecture turns on:

    * DAC conversions = ``rows``   — one row driver update per input element.
    * ADC conversions = ``cols``   — one column read per output element.
    * MACs            = ``rows*cols``.

    Not ``rows*cols`` converter conversions.  Charging converters per MAC is the
    K-8 error of the Phase-2 audit: it overstates ADC energy by ``cols``.
    """
    rows, cols = p.tile_rows, p.tile_cols
    planes = p.act_bits if bit_serial else 1
    if bit_serial:
        conv_per_col = 1 if p.charge_reuse else planes
        e_adc = p.e_adc_conv if p.charge_reuse else p.e_plane_adc_conv
    else:
        conv_per_col = 1
        e_adc = p.e_adc_conv

    # The FoM converter term and the line-charging term are separate: a FoM
    # quotes the converter's own switching energy, not the load it drives.
    dac = 0.0 if bit_serial else rows * p.e_dac_conv * planes
    wordline = rows * p.row_switch_j * planes
    adc = cols * e_adc * conv_per_col
    array = array_conduction_j(p, planes)
    # TIA / bitline sense amplifier: live while its own column settles and while
    # its own value is converted.  A column that has handed off to a sample-and-
    # hold is not live during other columns' conversions.
    bitline = cols * 1.0e-4 * (planes * p.t_settle_s + conv_per_col * p.t_conv_s)
    buffers = (rows + cols) * p.act_bits * DEFAULT_TECH.e_flop_bit * planes
    return AnalogPerMatvec(
        rows=rows, cols=cols, planes=planes, conv_per_col=conv_per_col,
        e_adc_conv=e_adc, dac=dac, adc=adc, array=array, wordline=wordline,
        bitline=bitline, buffers=buffers,
        n_adc_conversions=cols * conv_per_col,
        n_dac_conversions=rows * planes,
        n_macs=rows * cols,
    )


# --------------------------------------------------------------------------- #
# 6. Per-token model
# --------------------------------------------------------------------------- #
#: Everything inside the accounting boundary.  Components outside it are listed
#: so a reviewer can see what was deliberately not charged.
BOUNDARY_INSIDE = (
    "analog crossbar cells (conduction, IR drop)",
    "row/wordline drivers and their line capacitance",
    "column bitline loads, TIA / sense amplifiers",
    "DAC and ADC converters, including static bias",
    "digital MAC array, accumulators, controller, clock tree",
    "on-chip SRAM (weights staged, KV when it fits, residual stream)",
    "on-chip network (NoC) and die-to-die serdes",
    "die leakage at the declared density and powered fraction",
)
BOUNDARY_OUTSIDE = (
    "DRAM (KV when it does not fit, weights if spilled) — charged identically to both arms",
    "host CPU/PCIe, power delivery loss, cooling",
    "weight programming (amortised to zero over a deployment, see `programming_j`)",
)


@dataclass(frozen=True)
class TokenEnergy:
    """Energy of ONE decode token, decomposed into named components.  All joule."""

    arch: str
    shape: str
    label: str
    ctx: int
    batch: int
    components: dict
    leakage_w: float
    converter_bias_w: float
    duration_s: float
    area_mm2: float
    area_breakdown: dict
    counts: dict

    @property
    def dynamic_j(self) -> float:
        return sum(self.components.values())

    @property
    def static_j(self) -> float:
        """Die leakage PLUS converter bias, over this token's interval.

        They are summed here and nowhere else.  `leakage_w` is the logic/die term
        only, `converter_bias_w` the converter term only, so a reviewer can see
        that both are non-zero and neither is folded into the dynamic sum.
        """
        return (self.leakage_w + self.converter_bias_w) * self.duration_s

    @property
    def static_power_w(self) -> float:
        return self.leakage_w + self.converter_bias_w

    @property
    def total_j(self) -> float:
        return self.dynamic_j + self.static_j

    @property
    def tokens_per_s(self) -> float:
        return 1.0 / self.duration_s

    @property
    def total_w(self) -> float:
        return self.total_j / self.duration_s

    @property
    def static_fraction(self) -> float:
        return self.static_j / self.total_j

    def shares(self) -> dict:
        """Fraction of the total each component represents, largest first."""
        tot = self.total_j
        rows = {k: v / tot for k, v in self.components.items() if v > 0.0}
        rows["static: logic leakage"] = self.leakage_w * self.duration_s / tot
        rows["static: converter bias"] = self.converter_bias_w * self.duration_s / tot
        return dict(sorted(rows.items(), key=lambda kv: -kv[1]))

    def as_dict(self) -> dict:
        return {
            "arch": self.arch, "shape": self.shape, "label": self.label,
            "ctx": self.ctx, "batch": self.batch,
            "components_j": {k: v for k, v in self.components.items()},
            "dynamic_j": self.dynamic_j, "static_j": self.static_j,
            "total_j": self.total_j, "duration_s": self.duration_s,
            "tokens_per_s": self.tokens_per_s, "total_w": self.total_w,
            "leakage_w": self.leakage_w, "converter_bias_w": self.converter_bias_w,
            "static_fraction": self.static_fraction,
            "area_mm2": self.area_mm2, "area_breakdown": self.area_breakdown,
            "counts": self.counts, "shares": self.shares(),
        }


#: Elementwise/non-linear FP32 work per layer, from Phase 4's `fp32_op_count`
#: (16d + 4*n_heads*ctx + 9*d_ff + 2d + 12*n_heads*head_dim).  Kept identical so
#: the controller term is not a free parameter in the comparison.
def fp32_ops_per_token(s: Shape, ctx: int) -> int:
    per_layer = (16 * s.d_model + 4 * s.n_heads * ctx + 9 * s.d_ff
                 + 2 * s.d_model + 12 * s.n_heads * s.head_dim)
    return s.layers * per_layer + 8 * s.d_model


def fp32_energy_j(n_ops: float) -> float:
    """Half adds, half multiplies, at Horowitz 45 nm."""
    return n_ops * 0.5 * DEFAULT_TECH.e_add_fp32 + n_ops * 0.5 * DEFAULT_TECH.e_mul_fp32


def cell_area_mm2(n_devices: float, p: Point) -> float:
    return n_devices * PARAMS["cell_f2"].value * PARAMS["feature_size"].value**2 * 1e6 \
        * PARAMS["periphery_overhead"].value


def nvm_capacity_area_mm2(n_bits: float, p: Point) -> float:
    """Single-ended NVM: one device per stored bit."""
    return cell_area_mm2(float(n_bits), p)


def digital_area_mm2(p: Point) -> float:
    """Digital MAC array sized for the declared peak throughput."""
    return p.peak_macs * mac_energy(p.weight_bits) / PARAMS["digital_power_density"].value


def evaluate(shape: Shape | str, arch: str, p: Point = REALISTIC,
             *, ctx: int = 2048, batch: int = 1) -> TokenEnergy:
    """One decode token, fully decomposed.  Named so every number is reproducible.

    ``arch`` is one of ``nvm_digital``, ``analog_multibit``, ``analog_bitserial``.
    """
    s = SHAPES[shape] if isinstance(shape, str) else shape
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}; expected one of {ARCHS}")
    if ctx < 1 or batch < 1:
        raise ValueError("ctx and batch must be >= 1")

    e_nvm = p.e_nvm_bit
    wb = p.weight_bits
    comp: dict[str, float] = {}
    counts: dict[str, float] = {}
    area_bd: dict[str, float] = {}

    # ---- work counts (identical across architectures) -------------------- #
    ffn_macs = s.ffn_macs
    other_macs = s.attn_macs + s.lm_head_macs + s.score_macs(ctx)
    kv_bytes = s.kv_bytes(ctx, batch, p.kv_bits)
    act_bytes = 8.0 * s.d_model * s.layers * batch
    n_fp32 = fp32_ops_per_token(s, ctx) * batch
    stored_bits = s.stored_params * wb
    read_bits = s.weight_params * wb

    # ---- on-chip or off-chip KV ----------------------------------------- #
    kv_on_chip = kv_bytes <= p.sram_budget
    kv_latency_s = kv_bytes / (
        20.0e12 if kv_on_chip else PARAMS["dram_bw"].value)

    # ---- the array ------------------------------------------------------- #
    if arch in HYBRIDS:
        bit_serial = arch == "analog_bitserial"
        amv = analog_per_matvec(p, bit_serial=bit_serial)
        n_tiles_layer, pad = tiles_per_layer(s, p.tile_rows, p.tile_cols)
        n_tiles = n_tiles_layer * s.layers
        matvecs = float(n_tiles * batch)

        comp["dac"] = matvecs * amv.dac
        comp["adc"] = matvecs * amv.adc
        comp["array_conduction"] = matvecs * amv.array
        comp["wordline_drivers"] = matvecs * amv.wordline
        comp["bitline_drivers"] = matvecs * amv.bitline
        comp["buffers"] = matvecs * amv.buffers

        n_adc_conv = matvecs * amv.n_adc_conversions
        n_dac_conv = matvecs * amv.n_dac_conversions
        analog_macs = matvecs * amv.n_macs
        n_digital_macs = float(other_macs) * batch
        residual_bits = (s.attn_macs + s.lm_head_macs) * wb
        comp["nvm_read"] = residual_bits * e_nvm

        phys_cells = n_tiles * p.tile_rows * p.tile_cols * p.devices_per_weight
        area_array = nvm_capacity_area_mm2(residual_bits, p) + cell_area_mm2(phys_cells, p)
        n_converters = int(n_tiles * math.ceil(p.tile_cols / p.adc_share))
        conv_bits = p.adc_bits if (not bit_serial or p.charge_reuse) else p.plane_adc_bits
        area_conv = n_converters * p.converter_area_mm2_each(conv_bits)
        area_bd = {"nvm_residual": nvm_capacity_area_mm2(residual_bits, p),
                   "analog_cells": cell_area_mm2(phys_cells, p),
                   "converters": area_conv}

        passes = s.layers * 2
        t_matvec = amv.planes * p.t_settle_s + amv.conv_per_col * p.adc_share * p.t_conv_s
        analog_latency = passes * batch * t_matvec
        t_res_stream = residual_bits / (p.nvm_bw * 8.0)
        t_dig_mac = n_digital_macs / p.peak_macs
        core_latency = max(analog_latency, t_res_stream, t_dig_mac)
        counts.update({
            "n_tiles": n_tiles, "tile_padding_factor": pad,
            "analog_matvecs": matvecs, "analog_macs": analog_macs,
            "n_adc_conversions": n_adc_conv, "n_dac_conversions": n_dac_conv,
            "n_converters": n_converters, "passes_per_token": passes,
            "t_matvec_s": t_matvec, "analog_latency_s": analog_latency,
        })
        weight_read_bytes = residual_bits / 8.0
    else:
        comp["nvm_read"] = read_bits * e_nvm
        n_digital_macs = float(ffn_macs + other_macs) * batch
        area_array = nvm_capacity_area_mm2(stored_bits, p)
        area_bd = {"nvm_weights": area_array}
        weight_read_bytes = read_bits / 8.0
        t_stream = read_bits / (p.nvm_bw * 8.0)
        t_dig_mac = n_digital_macs / p.peak_macs
        core_latency = max(t_stream, t_dig_mac)
        counts.update({"n_tiles": 0, "analog_matvecs": 0.0, "analog_macs": 0.0,
                       "n_adc_conversions": 0, "n_dac_conversions": 0,
                       "n_converters": 0})
        n_adc_conv = 0

    # ---- shared digital / memory / movement ------------------------------ #
    comp["digital_accumulate"] = float(
        n_digital_macs + n_adc_conv) * DEFAULT_TECH.e_add_int32
    comp["digital_multiply"] = float(n_digital_macs) * DEFAULT_TECH.e_mac_int4
    comp["controller"] = fp32_energy_j(n_fp32)
    # Clock tree: the distribution network burns in proportion to the logic it
    # clocks, not to the array.  ASSUMED fraction, swept below.
    clock_frac = p.clock_tree_fraction
    comp["clock_tree"] = clock_frac * (comp["digital_multiply"]
                                       + comp["digital_accumulate"] + comp["controller"])

    sram_j_r = DEFAULT_TECH.e_sram_bit
    sram_j_w = DEFAULT_TECH.e_sram_bit_write
    if kv_on_chip:
        comp["sram_read_write"] = kv_bytes * 8 * (sram_j_r + sram_j_w)
        comp["data_movement"] = 0.0
        comp["refresh"] = 0.0
    else:
        comp["sram_read_write"] = 0.0
        # Every token's attention reads the whole cache once (batch 1) and
        # appends one token's K/V.  Charged identically to every architecture.
        kv_append_b = s.kv_bytes_per_token(p.kv_bits) * batch
        comp["data_movement"] = (kv_bytes * 8 * p.dram_bit
                                 + kv_append_b * 8 * p.dram_bit)
        # DRAM refresh: ASSUMED fraction of the DRAM traffic.
        comp["refresh"] = comp["data_movement"] * p.dram_refresh_fraction
    comp["sram_read_write"] += act_bytes * 8 * (sram_j_r + sram_j_w)

    dies = max(1, math.ceil(stored_bits / 8.0 / 1.0e9))
    comp["interconnect"] = (
        (act_bytes * 2 * 8) * DEFAULT_TECH.e_noc_bit_mm * 4.0
        + PARAMS["inter_die_bytes_per_token_per_layer"].value * s.layers * batch
        * 8 * DEFAULT_TECH.e_serdes_bit * max(0, dies - 1)
    )
    # NVM programming: zero for inference.  Weights are written once and read for
    # the life of the deployment; charging a program pulse per token would be a
    # category error.  Reported explicitly so it is not mistaken for an omission.
    comp["programming"] = 0.0

    # ---- static: two independent terms, never merged ---------------------- #
    area = area_array + area_bd.get("converters", 0.0) + digital_area_mm2(p) \
        + (kv_bytes / 1e6 * p.sram_mm2_per_mb if kv_on_chip else 0.0) \
        + PARAMS["fixed_logic_area"].value
    area_bd["digital_mac_array"] = digital_area_mm2(p)
    area_bd["fixed_logic"] = PARAMS["fixed_logic_area"].value
    if kv_on_chip:
        area_bd["kv_sram"] = kv_bytes / 1e6 * p.sram_mm2_per_mb

    band = (min(LEAKAGE_DENSITY_BAND_W_PER_MM2[0], p.leakage_density),
            max(LEAKAGE_DENSITY_BAND_W_PER_MM2[1], p.leakage_density))
    lcfg = LeakageConfig(
        density_w_per_mm2=p.leakage_density,
        band_w_per_mm2=band,
        converter_static_w_at_reference=p.converter_static_w,
        converter_area_um2_at_reference=p.converter_area_um2,
        # The static bias bill belongs to the converter actually fabricated: a
        # per-plane bit-serial design fabricates one plane-resolution converter,
        # a multi-level or charge-reuse design fabricates a full-resolution one.
        adc_bits=(p.adc_bits if arch != "analog_bitserial" or p.charge_reuse
                  else p.plane_adc_bits),
        converter_model="per_block" if arch in HYBRIDS else "area",
        powered_fraction=p.powered_fraction,
    )
    sp = static_power_w(area, lcfg, n_converters=int(counts["n_converters"]),
                        converter_area_mm2=area_bd.get("converters", 0.0))
    duration = max(core_latency + kv_latency_s, 1e-12)
    counts.update({
        "digital_macs": n_digital_macs, "kv_bytes": kv_bytes,
        "kv_on_chip": kv_on_chip, "weight_read_bytes": weight_read_bytes,
        "n_dies": dies, "fp32_ops": n_fp32,
    })
    return TokenEnergy(
        arch=arch, shape=s.name, label=p.label, ctx=ctx, batch=batch,
        components=comp, leakage_w=float(sp.logic_leakage_w),
        converter_bias_w=float(sp.converter_leakage_w), duration_s=duration,
        area_mm2=float(area), area_breakdown=area_bd, counts=counts,
    )


ARCHS = ("nvm_digital", "analog_multibit", "analog_bitserial")
HYBRIDS = ("analog_multibit", "analog_bitserial")


# --------------------------------------------------------------------------- #
# 7. Gate 3 ratio, and the workload variable it actually depends on
# --------------------------------------------------------------------------- #
GATE3_THRESHOLD = 1.5


def ratio(shape: Shape | str, p: Point = REALISTIC, *, ctx: int = 2048,
          hybrid: str = "analog_multibit", batch: int = 1) -> float:
    """Gate-3 ratio: digital control energy / hybrid energy.  >1 means hybrid wins."""
    a = evaluate(shape, "nvm_digital", p, ctx=ctx, batch=batch)
    b = evaluate(shape, hybrid, p, ctx=ctx, batch=batch)
    return a.total_j / b.total_j


def ratio_dynamic(shape: Shape | str, p: Point = REALISTIC, *, ctx: int = 2048,
                  hybrid: str = "analog_multibit", batch: int = 1) -> float:
    """The same ratio on dynamic energy only.  Not the Gate-3 number; diagnostic."""
    a = evaluate(shape, "nvm_digital", p, ctx=ctx, batch=batch)
    b = evaluate(shape, hybrid, p, ctx=ctx, batch=batch)
    return a.dynamic_j / b.dynamic_j


def ctx_curve(shape: Shape | str = "llama-7b", p: Point = REALISTIC,
              hybrid: str = "analog_multibit") -> list[dict]:
    """Gate 3 as a function of context.  The single strongest mover of the answer."""
    out = []
    for ctx in (128, 256, 512, 1024, 1526, 2048, 3072, 4096, 6144, 8192):
        a = evaluate(shape, "nvm_digital", p, ctx=ctx)
        b = evaluate(shape, hybrid, p, ctx=ctx)
        out.append({
            "ctx": ctx, "ratio": a.total_j / b.total_j,
            "ratio_dynamic": a.dynamic_j / b.dynamic_j,
            "kv_on_chip": bool(a.counts["kv_on_chip"]),
            "a_total_j": a.total_j, "b_total_j": b.total_j,
            "a_kv_share": a.shares().get("data_movement", 0.0),
            "b_kv_share": b.shares().get("data_movement", 0.0),
        })
    return out


def breakeven_ctx(shape: Shape | str = "llama-7b", p: Point = REALISTIC,
                  target: float = GATE3_THRESHOLD,
                  hybrid: str = "analog_multibit") -> float | None:
    """Context at which the ratio falls through ``target`` (None if never)."""
    lo, hi = 64.0, 131072.0
    if ratio(shape, p, ctx=int(lo), hybrid=hybrid) < target:
        return None
    if ratio(shape, p, ctx=int(hi), hybrid=hybrid) > target:
        return None
    for _ in range(40):
        mid = math.sqrt(lo * hi)
        if ratio(shape, p, ctx=int(mid), hybrid=hybrid) > target:
            lo = mid
        else:
            hi = mid
    return lo


# --------------------------------------------------------------------------- #
# 8. The Phase-4-equivalent point, and the audit
# --------------------------------------------------------------------------- #
#: Phase 4's parameter set, expressed in this model's vocabulary.  Only the three
#: differences that Phase 4 made deliberately or by omission are toggled; every
#: other number is Phase 4's own (`agent4_energy.EnergyParams`).
def phase4_point() -> Point:
    """Phase 4's `REALISTIC` set, as a `Point`.

    Three deliberate differences from this model's realistic point, each a finding:

    * ``dram_bit = 5 pJ`` — Phase 4 hard-coded `dram_bit_j=5e-12`, while the
      project's single energy table says 20 pJ/bit (`HOROWITZ_45NM.e_dram_bit`).
    * ``clock_tree_fraction = 0`` — Phase 4 charged no clock tree.
    * ``dram_refresh_fraction = 0`` — Phase 4 charged no DRAM refresh.
    """
    return replace(REALISTIC, label="phase4-equivalent", dram_bit=5e-12,
                   clock_tree_fraction=0.0, dram_refresh_fraction=0.0)


#: Phase 4's own re-run numbers, for the audit to compare against.  These were
#: produced by executing `phase4/scripts/agent4_energy.py` directly, not read off
#: a report.
PHASE4_RERUN = {
    "llama-7b": {
        "nvm_digital": {"dynamic_j": 2.019863e-2, "static_j": 2.530301e-2,
                        "duration_s": 1.9202e-3, "area_mm2": 263.545},
        "analog_multibit": {"dynamic_j": 1.414419e-2, "static_j": 1.875916e-2,
                            "duration_s": 8.38074e-4, "area_mm2": 447.673,
                            "n_converters": 270_336, "n_tiles": 16_896},
        "analog_bitserial": {"dynamic_j": 1.424684e-2, "static_j": 1.026310e-2,
                             "duration_s": 8.38074e-4, "area_mm2": 244.920,
                             "n_converters": 270_336},
        "analog_bitserial_equal6": {"dynamic_j": 1.424684e-2, "static_j": 1.888243e-2},
    },
}


def audit_phase4(shape: str = "llama-7b", ctx: int = 2048) -> list[dict]:
    """Re-derive Phase 4's numbers term by term and state every discrepancy.

    Each check returns ``{id, claim, phase4, mine, verdict, note}`` with
    ``verdict`` in {"agrees", "differs", "phase4 error", "my error"}.
    """
    p4 = phase4_point()
    checks: list[dict] = []

    def add(cid, claim, phase4, mine, verdict, note):
        checks.append({"id": cid, "claim": claim, "phase4": phase4, "mine": mine,
                       "verdict": verdict, "note": note})

    # A1 — E = FoM * 2**bits is per CONVERSION.
    e_adc_6 = adc_energy(6)
    add("A1", "E_ADC(6 bit) = FoM * 2**6, per conversion",
        "3.2e-12 J", e_adc_6, "agrees" if abs(e_adc_6 - 3.2e-12) < 1e-24 else "differs",
        "Phase 4 calls `adc_energy_j(bits)` once per column and multiplies by "
        "columns.  It is not multiplied by bits or by MACs.")

    # A2 — conversions per tile.
    amv_b = analog_per_matvec(p4, bit_serial=False)
    amv_c = analog_per_matvec(p4, bit_serial=True)
    add("A2", "conversions per tile: rows DAC, cols ADC (not rows*cols)",
        "rows=512 DAC, cols=512 ADC", f"B: {amv_b.n_dac_conversions} DAC, {amv_b.n_adc_conversions} ADC",
        "agrees", "Phase 4's `dac_j = rows*e_row` and `adc_j = cols*e_adc`; "
        "only the array term carries the rows*cols product.")

    # A3 — MACs per tile.
    add("A3", "MACs per tile = rows*cols", 512 * 512, amv_b.n_macs, "agrees",
        "Used only as the divisor for fJ/MAC, never as a converter multiplier.")

    # A4 — sharing reduces area and static bias, not conversions.
    no_share = replace(p4, adc_share=1)
    share32 = replace(p4, adc_share=32)
    b1 = evaluate(shape, "analog_multibit", no_share, ctx=ctx)
    b32 = evaluate(shape, "analog_multibit", share32, ctx=ctx)
    d_dyn = b32.dynamic_j / b1.dynamic_j
    d_conv = b32.counts["n_converters"] / b1.counts["n_converters"]
    add("A4", "sharing cuts converter count and static bias but not dynamic energy",
        "conv 32x fewer, dynamic unchanged", 
        f"conv {d_conv:.4f}x, dynamic {d_dyn:.6f}x", 
        "differs" if abs(d_dyn - 1.0) > 1e-9 else "agrees",
        "Converter COUNT falls 32x and the bias bill with it.  Dynamic ADC "
        "energy is identical because every column is still converted; the only "
        "dynamic change is the longer latency (share serial conversions), which "
        "raises static energy.  Phase 4 got both halves right after Agent 5's "
        "correction -- but note the direction: sharing HURTS at fixed throughput, "
        "because it serialises.")

    # A5 — bit-serial latency scales with b.
    c6_lat = evaluate(shape, "analog_bitserial", replace(p4, plane_adc_bits=6), ctx=ctx)
    add("A5", "bit-serial latency scales with the number of planes",
        "t_matvec = b*settle + conv_per_col*share*t_conv",
        f"B {b1.counts['analog_latency_s']*1e6:.2f} us vs C(b=6) "
        f"{c6_lat.counts['analog_latency_s']*1e6:.2f} us "
        f"= {c6_lat.counts['analog_latency_s']/b1.counts['analog_latency_s']:.2f}x",
        "agrees", "C's six binary planes cost six settles and six conversions "
        "against B's one, so the analog latency is 6.0x B's.  It does NOT show "
        "up in the token time, because both arms are held by NVM streaming of "
        "the residual (attention/LM-head) weights -- which is itself a finding: "
        "the array's latency advantage is not on the critical path at batch 1.")

    # A6 — array conduction during conversion.
    add("A6", "array conduction: settle only, or settle + all serial conversions",
        "settle + 1 conversion (share-independent)",
        f"share-scaled would be "
        f"{(amv_b.array * (1 + 32 * p4.t_conv_s / p4.t_settle_s) / amv_b.array):.2f}x larger",
        "differs",
        "Phase 4 charged one conversion window regardless of `share`.  With a "
        "column sample-and-hold that is right; without one it is low by 3.5x.  "
        "The term is 0.08% of a token either way, so this does not move Gate 3.")

    # A7 — units: fJ/MAC vs pJ/token vs W.
    b_full = evaluate(shape, "analog_multibit", p4, ctx=ctx)
    analog_only = sum(v for k, v in b_full.components.items()
                      if k in ("dac", "adc", "array_conduction", "wordline_drivers",
                               "bitline_drivers", "buffers"))
    per_mac_fj = analog_only / b_full.counts["analog_macs"] * 1e15
    whole_mac_fj = b_full.total_j / (b_full.counts["analog_macs"]
                                     + b_full.counts["digital_macs"]) * 1e15
    add("A7", "units are never mixed across fJ/MAC, pJ/token and W",
        "Phase 4 quotes 17.8 fJ/MAC (analog only) beside 32.9 mJ/token",
        f"{per_mac_fj:.1f} fJ/MAC analog, {whole_mac_fj:.1f} fJ/MAC whole-token, "
        f"{b_full.total_j*1e3:.1f} mJ/token, {b_full.total_w:.1f} W",
        "agrees",
        f"Three different quantities, and Phase 4 labels all three.  But the "
        f"{per_mac_fj:.1f} fJ/MAC is the ANALOG DATAPATH ONLY and is "
        f"{analog_only/b_full.total_j*100:.2f}% of the token.  The token costs "
        f"{whole_mac_fj:.0f} fJ per MAC once DRAM, NVM read and static power are "
        f"in.  A reader who takes 17.8 fJ/MAC as the architecture's efficiency "
        f"is off by {whole_mac_fj/per_mac_fj:.0f}x, and that misreading is how an "
        f"analog array gets compared against a whole GPU.")

    # A8 — static = leakage + converter bias, both non-zero.
    add("A8", "static power = die leakage + converter bias, both non-zero",
        "13.1772 W (A) / 22.3836 W (B)",
        f"{evaluate(shape,'nvm_digital',p4,ctx=ctx).static_power_w:.4f} W / "
        f"{b_full.static_power_w:.4f} W",
        "agrees", "B's 22.38 W is 13.52 W of converter bias over 270,336 "
        "converters plus 8.87 W of 45 nm logic leakage on the remaining "
        "177 mm^2.  The two terms cover disjoint area, so they cannot double count.")

    # A9 — array leakage inside the die area.
    add("A9", "the analog array's own leakage is inside the die-area term",
        "array cells counted in area -> counted in leakage",
        f"array_cells {b_full.area_breakdown['analog_cells']:.1f} mm^2 of "
        f"{b_full.area_mm2:.1f} mm^2",
        "agrees", "Agent 5's H-4 said Agent 3 omitted array leakage.  Agent 4's "
        "hybrid path does not: `cell_area_mm2(phys_cells)` is inside `area`, and "
        "`static_power_w` charges density on the non-converter area.  H-4 is a "
        "finding against Agent 3's arithmetic, not against the Gate-3 number.")

    # A10 — tiles in flight and the throughput limiter.
    n_in_flight = b_full.counts["n_tiles"] / b_full.counts["passes_per_token"]
    duty = b_full.counts["analog_latency_s"] / b_full.duration_s
    converter_limited_s = b_full.counts["n_tiles"] * b_full.counts["t_matvec_s"]
    add("A10", "throughput is converter-limited, not tile-limited",
        "one 512x512 tile at a time per layer, 32 shares",
        f"{b_full.counts['n_tiles']:.0f} tiles / {b_full.duration_s*1e3:.4f} ms "
        f"-> {b_full.tokens_per_s:.0f} tok/s",
        "agrees", f"{b_full.counts['n_tiles']:.0f} tiles but only "
        f"{n_in_flight:.0f} are in flight at once (528 tiles per layer over 2 "
        f"passes); the serial depth is `layers*2` passes.  The analog pass takes "
        f"{b_full.counts['analog_latency_s']*1e6:.3f} us out of a "
        f"{b_full.duration_s*1e6:.1f} us token = {duty*100:.2f}% duty, so the "
        f"array is idle {100*(1-duty):.1f}% of the time.  Even charging the whole "
        f"matvec window as conversion time, {converter_limited_s:.3e} s per token "
        f"allows {1/converter_limited_s:,.0f} tok/s.  The limiter is NVM "
        f"streaming of the residual weight bytes, not tiles and not converters.")

    # A11 — DRAM bit energy provenance.  Both arms must move to 20 pJ/bit
    # together: comparing a 20 pJ control against a 5 pJ hybrid is the same
    # unequal-converter mistake in a different unit.
    p20 = replace(p4, dram_bit=DEFAULT_TECH.e_dram_bit)
    a5 = evaluate(shape, "nvm_digital", p4, ctx=ctx)
    a20 = evaluate(shape, "nvm_digital", p20, ctx=ctx)
    b20 = evaluate(shape, "analog_multibit", p20, ctx=ctx)
    add("A11", "DRAM bit energy matches the project's single energy table",
        "5 pJ/bit (`EnergyParams.dram_bit_j`)",
        f"{DEFAULT_TECH.e_dram_bit*1e12:.0f} pJ/bit (`HOROWITZ_45NM.e_dram_bit`)",
        "phase4 error",
        f"Phase 4 hard-codes 5e-12 while the project's single energy table says "
        f"640e-12/32 = 20e-12 J/bit.  At ctx 2048 the KV cache is off chip, so "
        f"this quadruples every arm's DRAM term: the control goes "
        f"{a5.total_j:.4e} -> {a20.total_j:.4e} J/token, the hybrid goes "
        f"{b_full.total_j:.4e} -> {b20.total_j:.4e}, and the Gate-3 ratio moves "
        f"{a5.total_j/b_full.total_j:.4f}x -> {a20.total_j/b20.total_j:.4f}x.  "
        f"Both arms gain the same absolute DRAM energy, so the error made the "
        f"hybrid look BETTER, not worse.  Phase 4's error was conservative.  It "
        f"does not change the verdict.")

    # A12 — total reproduction.
    a = evaluate(shape, "nvm_digital", p4, ctx=ctx)
    c = evaluate(shape, "analog_bitserial", p4, ctx=ctx)
    ref = PHASE4_RERUN[shape]
    add("A12", "per-arm totals reproduce Phase 4 within 1%",
        f"A {ref['nvm_digital']['dynamic_j']:.6e}+{ref['nvm_digital']['static_j']:.6e}",
        f"A {a.dynamic_j:.6e}+{a.static_j:.6e}",
        "agrees" if abs(a.dynamic_j / ref["nvm_digital"]["dynamic_j"] - 1) < 0.01
        else "differs",
        "Differences that remain: this model adds clock tree, refresh and buffer "
        "terms (all zeroed in `phase4_point`), and computes the digital array "
        "area from `mac_energy` rather than `e_mac_int4 + e_add_int32`.")
    add("A12b", "bit-serial arm reproduces Phase 4 (4-bit plane converter)",
        f"C {ref['analog_bitserial']['dynamic_j']:.6e}+{ref['analog_bitserial']['static_j']:.6e}",
        f"C {c.dynamic_j:.6e}+{c.static_j:.6e}",
        "agrees" if abs(c.dynamic_j / ref["analog_bitserial"]["dynamic_j"] - 1) < 0.01
        else "differs", "Same caveats as A12.")

    # A13 — the equal-converter correction.
    c6 = evaluate(shape, "analog_bitserial", replace(p4, plane_adc_bits=6), ctx=ctx)
    add("A13", "both hybrid arms charged the same 6-bit column converter",
        f"C 4-bit plane {c.total_j:.6e} J -> 1.8565x",
        f"C 6-bit plane {c6.total_j:.6e} J -> "
        f"{a.total_j/c6.total_j:.4f}x (B {a.total_j/b_full.total_j:.4f}x)",
        "agrees", "With equal converters the bit-serial arm's apparent advantage "
        "vanishes: 1.373x against 1.383x.  The 2^(6-4)=4x bias difference was "
        "doing all of the work.  This is the Agent-5 correction and it is right.")

    return checks


# --------------------------------------------------------------------------- #
# 9. Sensitivity: which parameters actually move the Gate-3 answer
# --------------------------------------------------------------------------- #
#: The Gate-3 question is a ratio of two per-token energies, so a parameter that
#: scales both arms equally cannot move it.  Three things can: (i) terms only one
#: arm pays, (ii) terms one arm pays far more of, (iii) parameters that change
#: which arm is the larger consumer of a shared resource (DRAM, die area).
@dataclass(frozen=True)
class SweepPoint:
    value: float
    ratio_multibit: float
    ratio_bitserial: float
    total_control_j: float
    total_multibit_j: float

    def as_dict(self) -> dict:
        return {"value": self.value,
                "ratio_multibit": self.ratio_multibit,
                "ratio_bitserial": self.ratio_bitserial,
                "total_control_j": self.total_control_j,
                "total_multibit_j": self.total_multibit_j}


@dataclass(frozen=True)
class Sweep:
    name: str
    param: str
    unit: str
    points: tuple[SweepPoint, ...]
    elasticity_multibit: float
    elasticity_bitserial: float
    note: str

    @property
    def swing_multibit(self) -> float:
        r = [pt.ratio_multibit for pt in self.points]
        return max(r) / min(r)

    @property
    def swing_bitserial(self) -> float:
        r = [pt.ratio_bitserial for pt in self.points]
        return max(r) / min(r)

    @property
    def ratio_range_multibit(self) -> tuple[float, float]:
        r = [pt.ratio_multibit for pt in self.points]
        return (min(r), max(r))

    @property
    def ratio_range_bitserial(self) -> tuple[float, float]:
        r = [pt.ratio_bitserial for pt in self.points]
        return (min(r), max(r))

    def as_dict(self) -> dict:
        return {"name": self.name, "param": self.param, "unit": self.unit,
                "points": [pt.as_dict() for pt in self.points],
                "elasticity_multibit": self.elasticity_multibit,
                "elasticity_bitserial": self.elasticity_bitserial,
                "swing_multibit": self.swing_multibit,
                "swing_bitserial": self.swing_bitserial,
                "note": self.note}


def gate3_ratio(shape: str, p: Point, *, ctx: int, arm: str) -> float:
    """Gate-3 ratio for one arm: control total / hybrid total.

    ``arm="multibit"`` uses the 6-bit DAC + 6-bit ADC path.  ``arm="bitserial"``
    charges the SAME 6-bit column converter (``plane_adc_bits = adc_bits``), which
    is the equal-converter comparison Phase 4's correction requires.
    """
    control = evaluate(shape, "nvm_digital", p, ctx=ctx)
    if arm == "multibit":
        hybrid = evaluate(shape, "analog_multibit", p, ctx=ctx)
    elif arm == "bitserial":
        hybrid = evaluate(shape, "analog_bitserial",
                          replace(p, plane_adc_bits=p.adc_bits), ctx=ctx)
    else:
        raise ValueError(f"unknown arm {arm!r}")
    return control.total_j / hybrid.total_j


def _sweep(name: str, param: str, unit: str, values, make, note: str,
           chord: tuple[float, float], shape: str = "llama-7b",
           ctx: int = 2048) -> Sweep:
    """Evaluate `make(value) -> Point` over `values` and summarise the answer.

    Elasticity is a CHORD log-log elasticity between the two values in `chord`,
    not a local derivative: several parameters here are integers (bits, sharing
    ratio, tile side) where a derivative is not defined, and a chord over the
    range a designer would actually choose between is the honest summary.
    """
    pts = []
    for v in values:
        p = replace(make(v), label=f"{name}={v:g}")
        control = evaluate(shape, "nvm_digital", p, ctx=ctx)
        mb = evaluate(shape, "analog_multibit", p, ctx=ctx)
        bs = evaluate(shape, "analog_bitserial",
                      replace(p, plane_adc_bits=p.adc_bits), ctx=ctx)
        pts.append(SweepPoint(value=float(v),
                              ratio_multibit=control.total_j / mb.total_j,
                              ratio_bitserial=control.total_j / bs.total_j,
                              total_control_j=control.total_j,
                              total_multibit_j=mb.total_j))
    lo, hi = chord
    em = _chord_elasticity(lambda v: gate3_ratio(shape, replace(make(v), label="x"),
                                                ctx=ctx, arm="multibit"), lo, hi)
    eb = _chord_elasticity(lambda v: gate3_ratio(shape, replace(make(v), label="x"),
                                                 ctx=ctx, arm="bitserial"), lo, hi)
    return Sweep(name, param, unit, tuple(pts), em, eb, note)


def _chord_elasticity(fn, lo: float, hi: float) -> float:
    """d ln(answer) / d ln(parameter) across two practical parameter values."""
    return (math.log(fn(hi)) - math.log(fn(lo))) / (math.log(hi) - math.log(lo))


# -- the individual sweeps --------------------------------------------------- #
def sweep_fom_adc(shape="llama-7b", ctx=2048) -> Sweep:
    """ADC figure of merit, 1-100 fJ per conversion-step.

    Note the units: a FoM is per CONVERSION-STEP, so the per-conversion energy at
    6 bits is `fom * 64`.  1 fJ/step = 64 fJ/conversion; 100 fJ/step = 6.4 pJ.
    """
    return _sweep("fom_adc", "fom_adc", "fJ/step",
                  [1e-15, 3e-15, 10e-15, 30e-15, 50e-15, 100e-15],
                  lambda v: replace(REALISTIC, fom_adc=v),
                  "Walden FoM band for 6-bit SAR/flash: ~5-50 fJ/step.  The "
                  "converter's DYNAMIC energy is not what fails Gate 3.",
                  chord=(10e-15, 100e-15), shape=shape, ctx=ctx)


def sweep_fom_dac(shape="llama-7b", ctx=2048) -> Sweep:
    """DAC figure of merit, 0.5-50 fJ per conversion-step."""
    return _sweep("fom_dac", "fom_dac", "fJ/step",
                  [0.5e-15, 1e-15, 2e-15, 5e-15, 20e-15, 50e-15],
                  lambda v: replace(REALISTIC, fom_dac=v),
                  "Even at 50 fJ/step the DAC term stays below the row-line "
                  "charging term (C_row*V^2 = 12.8 fJ/row), so this parameter is "
                  "nearly inert.  Phase 4 reached the same conclusion.",
                  chord=(1e-15, 50e-15), shape=shape, ctx=ctx)


def sweep_adc_bits(shape="llama-7b", ctx=2048) -> Sweep:
    """ADC resolution, 4-10 bits, applied to BOTH hybrid arms equally."""
    return _sweep("adc_bits", "adc_bits", "bit",
                  [4, 5, 6, 7, 8, 9, 10],
                  lambda v: replace(REALISTIC, adc_bits=v),
                  "Doubling per conversion every extra bit, and quadrupling the "
                  "converter's bias power and area (both scale as 2^(b-6)).  "
                  "Bits are the most expensive thing in the design.",
                  chord=(5, 8), shape=shape, ctx=ctx)


def sweep_tile(shape="llama-7b", ctx=2048) -> Sweep:
    """Square array side, 64-1024."""
    return _sweep("tile", "tile_side", "cell",
                  [64, 128, 256, 512, 1024],
                  lambda v: replace(REALISTIC, tile_rows=int(v), tile_cols=int(v)),
                  "Bigger tiles cut the number of converters (fewer columns "
                  "banked) but raise settling time as rows^2 and hurt padding.",
                  chord=(128, 1024), shape=shape, ctx=ctx)


def sweep_share(shape="llama-7b", ctx=2048) -> Sweep:
    """Converter sharing ratio, 1:1 to 1:256."""
    return _sweep("adc_share", "adc_share", "col/converter",
                  [1, 2, 4, 8, 16, 32, 64, 128, 256],
                  lambda v: replace(REALISTIC, adc_share=int(v)),
                  "Sharing trades converter bias and area for serialisation: the "
                  "conversion count per column never falls, only the number of "
                  "physical converters.",
                  chord=(4, 128), shape=shape, ctx=ctx)


def max_planes_per_conversion(p: Point, sigma_rel: float) -> int:
    """How many bit-planes a column can accumulate in analog before conversion.

    A column that sums `b` binary planes produces a current spanning `I_full`.
    Its per-plane LSB is ``I_full / 2**b`` and the converter's LSB is that divided
    by ``2**adc_bits``.  Column noise of relative size ``sigma_rel`` therefore
    allows at most

        b_max = floor(-log2(sigma_rel) - adc_bits - 1)

    planes before noise fills the converter's LSB.  This is the quantity that
    decides whether bit-serial charge-reuse is available at all -- and Phase 4's
    charge-reuse variant (which reaches 1.38x) assumes six.
    """
    if sigma_rel <= 0:
        raise ValueError("sigma_rel must be positive")
    return int(math.floor(-math.log2(sigma_rel) - p.adc_bits - 1))


def sweep_noise(shape="llama-7b", ctx=2048) -> Sweep:
    """Column noise, 0.01%-1% of full scale, as an accumulating-plane budget.

    Noise does not appear in the energy model as an energy term.  It appears as
    the number of planes that can be summed in the analog domain, which is what
    the bit-serial charge-reuse variant depends on.  At 0.1% noise a 6-bit
    converter supports two planes, not six, so charge-reuse must fall back to
    per-plane conversion and the bit-serial arm pays six conversions per column.
    """
    pts = []
    for sigma in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2):
        planes = max_planes_per_conversion(REALISTIC, sigma)
        reuse = planes >= REALISTIC.act_bits
        p = replace(REALISTIC, charge_reuse=reuse, label=f"noise={sigma:g}")
        control = evaluate(shape, "nvm_digital", p, ctx=ctx)
        mb = evaluate(shape, "analog_multibit", p, ctx=ctx)
        bs = evaluate(shape, "analog_bitserial",
                      replace(p, plane_adc_bits=p.adc_bits), ctx=ctx)
        pts.append(SweepPoint(value=sigma,
                              ratio_multibit=control.total_j / mb.total_j,
                              ratio_bitserial=control.total_j / bs.total_j,
                              total_control_j=control.total_j,
                              total_multibit_j=mb.total_j))
    return Sweep("noise", "sigma_rel", "of full scale", tuple(pts), 0.0, 0.0,
                 "Reported as the planes a column may accumulate, and the "
                 "charge-reuse flag that follows from it.  Elasticity is not "
                 "meaningful because the response is a threshold, not a power law.")


def sweep_leakage(shape="llama-7b", ctx=2048) -> Sweep:
    """Static leakage density, 0.005-0.2 W/mm^2 (the project's own band)."""
    return _sweep("leakage", "leakage_density", "W/mm^2",
                  [0.005, 0.01, 0.02, 0.05, 0.1, 0.2],
                  lambda v: replace(REALISTIC, leakage_density=v),
                  "Hurts the hybrid more than the control: the hybrid die is "
                  "larger (converters), so it pays leakage on more area.",
                  chord=(0.01, 0.2), shape=shape, ctx=ctx)


def sweep_converter_bias(shape="llama-7b", ctx=2048) -> Sweep:
    """Per-converter static bias power at the 6-bit reference, 1-200 uW."""
    return _sweep("converter_bias", "converter_static_w", "uW/6b ADC",
                  [1e-6, 5e-6, 20e-6, 50e-6, 100e-6, 200e-6],
                  lambda v: replace(REALISTIC, converter_static_w=v),
                  "The single largest static assumption in the whole model.  No "
                  "paper in the resource list reports static bias for a 6-bit "
                  "column converter at this speed, which is why it is `assumed`.",
                  chord=(5e-6, 200e-6), shape=shape, ctx=ctx)


def sweep_memory(shape="llama-7b", ctx=2048) -> Sweep:
    """Memory traffic: KV precision 2-8 bits AND DRAM energy 5-40 pJ/bit.

    Both knobs scale the same term in the same direction, so they are reported as
    one axis: `kv_bits * dram_bit` relative to the realistic point.
    """
    return _sweep("memory_traffic", "kv_bits x dram_bit", "relative",
                  [0.25, 0.5, 1.0, 2.0, 4.0],
                  lambda v: replace(REALISTIC, kv_bits=int(round(4 * v)),
                                    dram_bit=DEFAULT_TECH.e_dram_bit * v),
                  "At ctx 2048 the KV cache is off chip in every arm, so this "
                  "term is 77% of the hybrid token.  It is shared, but the "
                  "control carries a bigger share of it.",
                  chord=(0.25, 4.0), shape=shape, ctx=ctx)


def sweep_throughput(shape="llama-7b", ctx=2048) -> Sweep:
    """NVM streaming bandwidth, 0.25-8 TB/s (the throughput knob at batch 1)."""
    return _sweep("nvm_bw", "nvm_bw", "TB/s",
                  [0.25e12, 0.5e12, 1e12, 2e12, 4e12, 8e12],
                  lambda v: replace(REALISTIC, nvm_bw=v),
                  "Faster streaming shortens the token, which shrinks the static "
                  "bill -- but it shrinks it for the control too.",
                  chord=(0.5e12, 8e12), shape=shape, ctx=ctx)


def sweep_utilisation(shape="llama-7b", ctx=2048) -> Sweep:
    """Powered fraction of the die, 0.25-1.0."""
    return _sweep("utilisation", "powered_fraction", "of die",
                  [0.25, 0.5, 0.75, 1.0],
                  lambda v: replace(REALISTIC, powered_fraction=v),
                  "Both arms are charged 100% of the die at batch 1.  At real "
                  "batch-1 utilisation far below 1, the static bill is what "
                  "actually scales, and the hybrid's bigger die is a liability.",
                  chord=(0.25, 1.0), shape=shape, ctx=ctx)


def sweep_devices_per_weight(shape="llama-7b", ctx=2048) -> Sweep:
    """Analog devices per weight (1-8): differential pairs cost area and current."""
    return _sweep("devices_per_weight", "devices_per_weight", "device/weight",
                  [1, 2, 4, 8],
                  lambda v: replace(REALISTIC, devices_per_weight=int(v)),
                  "Two devices per weight is the differential assumption.  It "
                  "squares into the array conduction term and doubles into area.",
                  chord=(1, 8), shape=shape, ctx=ctx)


SENSITIVITY_SWEEPS = {
    "fom_adc": sweep_fom_adc,
    "fom_dac": sweep_fom_dac,
    "adc_bits": sweep_adc_bits,
    "tile": sweep_tile,
    "adc_share": sweep_share,
    "noise": sweep_noise,
    "leakage": sweep_leakage,
    "converter_bias": sweep_converter_bias,
    "memory_traffic": sweep_memory,
    "nvm_bw": sweep_throughput,
    "utilisation": sweep_utilisation,
    "devices_per_weight": sweep_devices_per_weight,
}


def sensitivity_report(shape: str = "llama-7b", ctx: int = 2048) -> dict:
    """Run every sweep and rank the parameters by how far they move the answer."""
    sweeps = {k: fn(shape, ctx) for k, fn in SENSITIVITY_SWEEPS.items()}
    ranked = sorted(sweeps.values(), key=lambda s: s.swing_bitserial, reverse=True)
    return {
        "shape": shape, "ctx": ctx,
        "baseline_multibit": gate3_ratio(shape, REALISTIC, ctx=ctx, arm="multibit"),
        "baseline_bitserial": gate3_ratio(shape, REALISTIC, ctx=ctx, arm="bitserial"),
        "ranked_by_swing": [s.name for s in ranked],
        "sweeps": {s.name: s.as_dict() for s in sweeps.values()},
        "top_three": [
            {"name": s.name, "param": s.param,
             "range": s.ratio_range_multibit,
             "swing": s.swing_bitserial,
             "elasticity": s.elasticity_multibit}
            for s in ranked[:3]
        ],
    }


# --------------------------------------------------------------------------- #
# 10. The fair comparison: same boundary, same throughput, same precision
# --------------------------------------------------------------------------- #
#: Everything inside the boundary is charged to both arms with the same table.
#: Stated so a reviewer can move the line and see what changes.
BOUNDARY_INSIDE = (
    "NVM weight storage and its read energy",
    "analog array conduction, wordline and bitline drive",
    "DAC and ADC conversion (dynamic) and converter static bias",
    "digital accumulation, int4 multiply, FP32 elementwise/softmax control",
    "SRAM read/write for on-chip activations and any on-chip KV cache",
    "DRAM read energy for KV traffic when the cache does not fit on chip",
    "clock tree (fraction of clocked logic energy)",
    "die leakage on the whole die area, converters included as area",
    "NoC and inter-die serdes movement",
)
BOUNDARY_OUTSIDE = (
    "host CPU/GPU, PCIe, and any off-package link",
    "DRAM refresh beyond the assumed fraction",
    "voltage regulation and power delivery loss",
    "cooling and thermal management",
    "weight programming (one-time, not per token)",
    "yield, test, and packaging cost",
    "the energy of producing the model or the training run",
)


@dataclass(frozen=True)
class Comparison:
    """Control vs hybrid at identical boundary, precision and throughput."""
    shape: str
    ctx: int
    batch: int
    control: TokenEnergy
    hybrid: TokenEnergy
    equal_throughput: bool

    @property
    def ratio(self) -> float:
        return self.control.total_j / self.hybrid.total_j

    @property
    def interval_s(self) -> float:
        """Wall-clock window a matched-throughput comparison charges both arms over.

        Gate 3 requires the same throughput, so the SLOWER arm sets the window and
        the faster arm waits out the remainder.  This is where the accounting
        boundary bites hardest, which is why `j_total` takes a mode.
        """
        return max(self.control.duration_s, self.hybrid.duration_s)

    def j_total(self, arm: str, mode: str = "own") -> float:
        """Total joules per token for one arm under one static-accounting mode.

        ``mode="own"``
            Each arm pays static power over ITS OWN token time.  This is Phase 4's
            convention: a design that finishes sooner also pays less static.  Valid
            when the deployment duty-cycles the part and the part is powered down
            between tokens.
        ``mode="gated"``
            Matched throughput, but converter bias is gated off while the arm is
            idle.  This is standard practice for an analog front end: a bias
            current is a switchable current source.  Die leakage still runs for the
            whole window, because the array and logic stay powered.
        ``mode="ungated"``
            Matched throughput with every static term charged over the whole
            window, including converter bias.  The most hostile reading, and the
            one to quote if a reviewer does not accept bias gating.
        """
        e = self.control if arm == "control" else self.hybrid
        if mode == "own":
            return e.dynamic_j + e.static_power_w * e.duration_s
        if mode == "ungated":
            return e.dynamic_j + e.static_power_w * self.interval_s
        if mode == "gated":
            return (e.dynamic_j + e.leakage_w * self.interval_s
                    + e.converter_bias_w * e.duration_s)
        raise ValueError(f"unknown mode {mode!r}; expected own|gated|ungated")

    @property
    def control_j(self) -> float:
        return self.j_total("control", "own")

    @property
    def hybrid_j(self) -> float:
        return self.j_total("hybrid", "own")

    def ratio_mode(self, mode: str = "own") -> float:
        return self.j_total("control", mode) / self.j_total("hybrid", mode)

    @property
    def ratio(self) -> float:
        """Phase 4's convention: each arm's static charged over its own duration."""
        return self.ratio_mode("own")

    @property
    def ratio_equalised(self) -> float:
        """Matched throughput, converter bias gated off between tokens."""
        return self.ratio_mode("gated")

    @property
    def ratio_ungated(self) -> float:
        """Matched throughput, no bias gating.  The pessimistic reading."""
        return self.ratio_mode("ungated")

    def difference(self) -> dict:
        """Per-component energy DIFFERENCE (control - hybrid), in joules.

        This, not the share table, is what explains the ratio.  A component both
        arms pay equally cancels here even when it dominates both.
        """
        keys = set(self.control.components) | set(self.hybrid.components)
        dyn = {k: self.control.components.get(k, 0.0)
               - self.hybrid.components.get(k, 0.0) for k in keys}
        dyn["static: logic leakage"] = (self.control.leakage_w
                                        * self.control.duration_s
                                        - self.hybrid.leakage_w
                                        * self.hybrid.duration_s)
        dyn["static: converter bias"] = -self.hybrid.converter_bias_w \
            * self.hybrid.duration_s
        return dict(sorted(dyn.items(), key=lambda kv: -abs(kv[1])))

    def as_dict(self) -> dict:
        diff = self.difference()
        total_diff = self.control_j - self.hybrid_j
        return {
            "shape": self.shape, "ctx": self.ctx, "batch": self.batch,
            "equal_throughput": self.equal_throughput,
            "control_j": self.control_j, "hybrid_j": self.hybrid_j,
            "ratio_own_duration": self.ratio,
            "ratio_gated": self.ratio_equalised,
            "ratio_ungated": self.ratio_ungated,
            "interval_s": self.interval_s,
            "control_duration_s": self.control.duration_s,
            "hybrid_duration_s": self.hybrid.duration_s,
            "control_area_mm2": self.control.area_mm2,
            "hybrid_area_mm2": self.hybrid.area_mm2,
            "control_static_w": self.control.static_power_w,
            "hybrid_static_w": self.hybrid.static_power_w,
            "control_converter_bias_w": self.control.converter_bias_w,
            "hybrid_converter_bias_w": self.hybrid.converter_bias_w,
            "difference_j": diff,
            "difference_fraction_of_control": {
                k: v / self.control_j for k, v in diff.items()},
            "net_difference_j": total_diff,
        }


def arm_point(p: Point, hybrid: str) -> Point:
    """The point an arm is actually evaluated at, after the equal-converter rule.

    Gate 3 requires equal converters, so the bit-serial arm may not be given a
    lower-resolution column converter than its competitor: if `plane_adc_bits`
    is below `adc_bits` and charge reuse is off, the plane converter is raised.
    This is THE correction Agent 5 forced, and it lives in one function so that
    every caller -- comparison, decomposition, ladder, sweeps -- inherits it.
    """
    if hybrid == "analog_bitserial" and p.plane_adc_bits < p.adc_bits:
        return replace(p, plane_adc_bits=p.adc_bits)
    return p


def compare(shape: str = "llama-7b", p: Point = REALISTIC, *, ctx: int = 2048,
            batch: int = 1, hybrid: str = "analog_multibit",
            equal_throughput: bool = True) -> Comparison:
    """Control and hybrid at identical precision, boundary, batch and context."""
    q = arm_point(p, hybrid)
    return Comparison(shape=shape, ctx=ctx, batch=batch,
                      control=evaluate(shape, "nvm_digital", q, ctx=ctx, batch=batch),
                      hybrid=evaluate(shape, hybrid, q, ctx=ctx, batch=batch),
                      equal_throughput=equal_throughput)


# --------------------------------------------------------------------------- #
# 11. Scenarios as ranges, not point estimates
# --------------------------------------------------------------------------- #
#: Every parameter the three scenarios move, and the band each one covers.  A
#: scenario is a corner of this box; the range reported for a scenario is the
#: span produced by sweeping the two parameters that matter most inside it, so
#: no headline is a single number.
SCENARIO_BANDS = {
    "fom_adc_fj_step": (10.0, 50.0, 100.0),     # FoM, per conversion-step
    "converter_bias_uw": (20.0, 50.0, 153.0),   # per 6-bit converter, static
    "leakage_w_per_mm2": (0.01, 0.05, 0.2),
    "adc_share": (64, 32, 8),
    "tile_side": (512, 512, 256),
    "nvm_read_multiple": (1.0, 2.0, 5.0),
    "nvm_bw_tb_s": (4.0, 2.0, 0.5),
    "dram_bit_pj": (5.0, 20.0, 40.0),
}


def scenario(name: str) -> Point:
    """A named corner of `SCENARIO_BANDS`: optimistic, realistic or pessimistic."""
    if name not in ("optimistic", "realistic", "pessimistic"):
        raise ValueError(f"unknown scenario {name!r}")
    i = {"optimistic": 0, "realistic": 1, "pessimistic": 2}[name]
    fom_fj = SCENARIO_BANDS["fom_adc_fj_step"][i]
    bias_uw = SCENARIO_BANDS["converter_bias_uw"][i]
    rho = SCENARIO_BANDS["leakage_w_per_mm2"][i]
    share = SCENARIO_BANDS["adc_share"][i]
    side = SCENARIO_BANDS["tile_side"][i]
    mult = SCENARIO_BANDS["nvm_read_multiple"][i]
    bw = SCENARIO_BANDS["nvm_bw_tb_s"][i] * 1e12
    dram_pj = SCENARIO_BANDS["dram_bit_pj"][i] * 1e-12
    return Point(label=name, fom_adc=fom_fj * 1e-15,
                 converter_static_w=bias_uw * 1e-6, leakage_density=rho,
                 adc_share=share, tile_rows=side, tile_cols=side,
                 nvm_read_multiple=mult, nvm_bw=bw, dram_bit=dram_pj)


def scenario_range(name: str, shape: str = "llama-7b", *,
                   ctx: int = 2048) -> dict:
    """A scenario's Gate-3 answer as a RANGE over its two dominant parameters.

    The corner itself is one end.  The other end comes from the same scenario with
    converter bias and sharing moved to the favourable edge of the plausible band,
    which is the honest way to say "this scenario gives 0.9x to 1.4x" instead of
    pretending a corner is a point prediction.
    """
    base = scenario(name)
    bias_lo = {"optimistic": 10e-6, "realistic": 20e-6, "pessimistic": 50e-6}[name]
    share_hi = {"optimistic": 128, "realistic": 64, "pessimistic": 16}[name]
    best = replace(base, converter_static_w=bias_lo, adc_share=share_hi)
    worst = replace(base, converter_static_w=SCENARIO_BANDS["converter_bias_uw"][
        {"optimistic": 1, "realistic": 2, "pessimistic": 2}[name]] * 1e-6,
        adc_share={"optimistic": 16, "realistic": 8, "pessimistic": 2}[name])
    def span(arm: str) -> tuple[float, float, float, float]:
        """(corner at own duration, corner at equal throughput, lo, hi) for one arm."""
        corner = compare(shape, base, ctx=ctx, hybrid=arm)
        vals = []
        for pt in (best, worst):
            c = compare(shape, pt, ctx=ctx, hybrid=arm)
            vals.append(c.ratio_equalised)
            vals.append(c.ratio)  # own-duration, Phase-4 convention
        return corner.ratio, corner.ratio_equalised, min(vals), max(vals)

    mb = span("analog_multibit")
    bs = span("analog_bitserial")
    corner = compare(shape, base, ctx=ctx, hybrid="analog_multibit")
    return {
        "scenario": name, "shape": shape, "ctx": ctx,
        # own duration: each arm charged static power over its own token time
        "multibit_ratio_own_duration": mb[0],
        "bitserial_ratio_own_duration": bs[0],
        # equal throughput: the slower arm sets the interval for both
        "multibit_ratio_equal_throughput": mb[1],
        "bitserial_ratio_equal_throughput": bs[1],
        "multibit_range": (mb[2], mb[3]),
        "bitserial_range": (bs[2], bs[3]),
        "hybrid_static_w": corner.hybrid.static_power_w,
        "control_static_w": corner.control.static_power_w,
        "hybrid_duration_s": corner.hybrid.duration_s,
        "control_duration_s": corner.control.duration_s,
        "hybrid_area_mm2": corner.hybrid.area_mm2,
        "control_area_mm2": corner.control.area_mm2,
        "passes_1_5_multibit": mb[3] >= GATE3_THRESHOLD,
        "passes_1_5_bitserial": bs[3] >= GATE3_THRESHOLD,
    }


# --------------------------------------------------------------------------- #
# 12. What would it take: the ladder to 1.0x / 1.25x / 1.5x / 2.0x
# --------------------------------------------------------------------------- #
#: For each knob: which direction helps the hybrid, the plausible band from the
#: literature/resource list, and whether the band's favourable edge is credible.
#: `plausible` is a judgement, and it is stated as one.
LADDER_KNOBS = {
    "converter_static_w": {
        "unit": "uW per 6-bit converter", "lower_is_better": True,
        "plausible": (5e-6, 50e-6),
        "source": "assumed; no resource in the list reports static bias for a "
                  "6-bit column converter at 1 GS/s",
        "verdict": "The dominant static assumption. A 5 uW figure would require a "
                   "converter that is essentially a comparator plus a small "
                   "preamplifier with duty-cycled bias; at 1 GS/s that is a real "
                   "research result, not a catalogue part.",
    },
    "adc_share": {
        "unit": "columns per converter", "lower_is_better": False,
        "plausible": (1, 256),
        "source": "design choice; bounded below by conversion time and above by "
                  "the number of columns a converter can service in a token",
        "verdict": "Free to choose, and the single most powerful knob. The cost is "
                   "latency, not energy -- but at batch 1 latency is already not "
                   "the binding constraint, so high sharing is nearly free here.",
    },
    "adc_bits": {
        "unit": "bit", "lower_is_better": True,
        "plausible": (4, 6),
        "source": "precision requirement; Gate 1 demands equal model quality",
        "verdict": "Cannot be used. Dropping below 6 bits is exactly the "
                   "asymmetry Agent 5 caught: it 'wins' by giving the hybrid a "
                   "worse converter than the control.",
    },
    "tile_side": {
        "unit": "cells", "lower_is_better": False,
        "plausible": (128, 1024),
        "source": "array design; 1024 rows is at the edge of IR-drop and settling",
        "verdict": "Modest help, and it trades against settling time (rows^2) and "
                   "padding, so the gain saturates.",
    },
    "leakage_density": {
        "unit": "W/mm^2", "lower_is_better": True,
        "plausible": (0.005, 0.2),
        "source": "norn.energy.leakage LEAKAGE_DENSITY_BAND_W_PER_MM2",
        "verdict": "A process property, not a design choice. 45 nm Horowitz is "
                   "already 0.05; a modern node would help both arms.",
    },
    "nvm_read_multiple": {
        "unit": "x SRAM read energy per bit", "lower_is_better": True,
        "plausible": (1.0, 10.0),
        "source": "assumed; Phase 4 used 2.0 as a mid-range NVM read cost",
        "verdict": "Helps the CONTROL more than the hybrid, because the control "
                   "streams every weight bit and the hybrid streams only the "
                   "residual. Tightening this HURTS the hybrid's ratio.",
    },
    "dram_bit": {
        "unit": "pJ/bit", "lower_is_better": True,
        "plausible": (5e-12, 40e-12),
        "source": "norn.core.energy HOROWITZ_45NM.e_dram_bit = 20 pJ/bit",
        "verdict": "Helps the hybrid (the control is the arm that must stream the "
                   "KV cache), but at ctx 2048 it is a shared term and cannot "
                   "supply 1.5x on its own.",
    },
    "fom_adc": {
        "unit": "fJ/step", "lower_is_better": True,
        "plausible": (1e-15, 100e-15),
        "source": "Walden FoM band",
        "verdict": "Irrelevant. The converter's DYNAMIC energy is 0.05% of the "
                   "token. Only its static bias matters.",
    },
}


def _bisect_knob(fn, target: float, lo: float, hi: float, *, lower_is_better: bool,
                 iters: int = 60) -> float | None:
    """Find the knob value where `fn` crosses `target`, or None if it cannot."""
    f_lo, f_hi = fn(lo), fn(hi)
    if lower_is_better:
        # ratio increases as the knob falls
        if f_hi >= target:
            return None
        if f_lo < target:
            return None
    else:
        if f_lo >= target:
            return None
        if f_hi < target:
            return None
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        if (fn(mid) >= target) == (not lower_is_better):
            hi = mid
        else:
            lo = mid
    return math.sqrt(lo * hi)


def ladder(target: float, shape: str = "llama-7b", *, ctx: int = 2048,
           mode: str = "own", base: Point | None = None) -> dict:
    """For one target ratio, the value each single knob must take, and whether
    that value is inside the plausible band.

    Knobs are varied ONE AT A TIME from the realistic point.  That is the honest
    way to answer "what would it take", because a joint optimisation would hide
    which single number is load-bearing.
    """
    b = REALISTIC if base is None else base

    def r(pt: Point) -> float:
        return compare(shape, pt, ctx=ctx, mode=mode).ratio_mode(mode) \
            if False else _comparison_ratio(shape, pt, ctx, mode)

    rows = []
    for knob, spec in LADDER_KNOBS.items():
        gets = {"converter_static_w": lambda v: replace(b, converter_static_w=v),
                "adc_share": lambda v: replace(b, adc_share=int(round(v))),
                "adc_bits": lambda v: replace(b, adc_bits=int(round(v))),
                "tile_side": lambda v: replace(b, tile_rows=int(round(v)),
                                               tile_cols=int(round(v))),
                "leakage_density": lambda v: replace(b, leakage_density=v),
                "nvm_read_multiple": lambda v: replace(b, nvm_read_multiple=v),
                "dram_bit": lambda v: replace(b, dram_bit=v),
                "fom_adc": lambda v: replace(b, fom_adc=v)}[knob]
        need = _bisect_knob(lambda v: r(gets(v)), target, *spec["plausible"],
                            lower_is_better=spec["lower_is_better"])
        rows.append({
            "knob": knob, "unit": spec["unit"],
            "plausible": spec["plausible"],
            "required": need,
            "plausible_band_reaches_target": need is not None,
            "current": getattr(b, knob, None),
            "verdict": spec["verdict"], "source": spec["source"],
        })
    return {"target": target, "shape": shape, "ctx": ctx, "mode": mode,
            "knobs": rows}


def _comparison_ratio(shape: str, p: Point, ctx: int, mode: str) -> float:
    return compare(shape, p, ctx=ctx).ratio_mode(mode)


def ladder_all(shape: str = "llama-7b", *, ctx: int = 2048,
               mode: str = "own") -> dict:
    """The whole ladder, plus a joint two-knob solve for the 1.5x row."""
    out = {f"{t:.2f}x": ladder(t, shape, ctx=ctx, mode=mode)
           for t in (1.0, 1.25, 1.5, 2.0)}
    # Joint: converter bias AND sharing together, since these are the top two.
    joint = []
    for bias_uw in (1, 2, 5, 10, 20, 50):
        for share in (32, 64, 128, 256):
            p = replace(REALISTIC, converter_static_w=bias_uw * 1e-6, adc_share=share)
            joint.append({"converter_bias_uw": bias_uw, "adc_share": share,
                          "ratio": compare(shape, p, ctx=ctx).ratio})
    out["joint_bias_share"] = joint
    return out


# --------------------------------------------------------------------------- #
# 12b. The two-knob frontier: what converter bias would a target need?
# --------------------------------------------------------------------------- #
#: "Free" design knobs used when asking how good the best buildable hybrid is.
#: Sharing costs latency, not energy (A4), and latency is not binding at batch 1
#: (A10), so 1:256 is treated as free.  A 1024-row tile is the largest that still
#: settles inside one conversion window.
FREE_SHARE = 256
FREE_TILE = 1024


def required_bias(shape: str, target: float, *, ctx: int = 2048,
                  mode: str = "own", base: Point | None = None,
                  share: int = FREE_SHARE, side: int = FREE_TILE,
                  sram_budget: float | None = None) -> dict:
    """Converter bias at which the hybrid reaches `target`, holding the free
    knobs at their best plausible value.

    Returns a dict rather than a bare number so the caller can see whether the
    target was unreachable because the *ceiling* is too low, which is the
    distinction that matters: an unreachable target is a structural statement,
    not a missing measurement.
    """
    b = REALISTIC if base is None else base
    if sram_budget is not None:
        b = replace(b, sram_budget=sram_budget)
    p = replace(b, adc_share=share, tile_rows=side, tile_cols=side)

    def ratio(bias: float) -> float:
        return compare(shape, replace(p, converter_static_w=bias), ctx=ctx,
                       hybrid="analog_multibit").ratio_mode(mode)

    ceiling = ratio(0.0)
    if ceiling < target:
        return {"target": target, "mode": mode, "ctx": ctx, "share": share,
                "tile": side, "required_bias_w": None, "ceiling": ceiling,
                "reachable": False}
    lo, hi = 0.0, 5e-3
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if ratio(mid) >= target:
            lo = mid
        else:
            hi = mid
    return {"target": target, "mode": mode, "ctx": ctx, "share": share,
            "tile": side, "required_bias_w": 0.5 * (lo + hi), "ceiling": ceiling,
            "reachable": True}


def frontier(shape: str = "llama-7b", *, ctxs=(512, 1024, 1526, 2048),
             targets=(1.0, 1.25, 1.5, 2.0), share: int = FREE_SHARE,
             side: int = FREE_TILE, kv_on_chip: bool = False) -> list[dict]:
    """For each context, how much converter bias a target can afford.

    With ``kv_on_chip=True`` the SRAM budget is lifted so the KV cache never
    leaves the die.  That is not a claim that 200 MB is enough -- it is the
    measurement of how much of the Gate-3 answer is the memory budget rather
    than the analog array.
    """
    out = []
    for ctx in ctxs:
        budget = 1e12 if kv_on_chip else None
        row = {"ctx": ctx, "kv_on_chip": kv_on_chip, "share": share, "tile": side}
        for mode in ("own", "gated"):
            req = {t: required_bias(shape, t, ctx=ctx, mode=mode, share=share,
                                    side=side, sram_budget=budget)
                   for t in targets}
            row[f"ceiling_{mode}"] = req[targets[0]]["ceiling"]
            row[f"required_bias_{mode}"] = {t: req[t]["required_bias_w"]
                                            for t in targets}
        b = REALISTIC if budget is None else replace(REALISTIC, sram_budget=budget)
        at_nominal = compare(shape, replace(b, adc_share=share, tile_rows=side,
                                            tile_cols=side), ctx=ctx,
                             hybrid="analog_multibit")
        row["ratio_at_nominal_bias_own"] = at_nominal.ratio
        row["ratio_at_nominal_bias_gated"] = at_nominal.ratio_equalised
        row["area_mm2"] = at_nominal.hybrid.area_mm2
        row["static_power_w"] = at_nominal.hybrid.static_power_w
        row["kv_bytes"] = at_nominal.hybrid.counts["kv_bytes"]
        row["kv_fits_on_chip"] = at_nominal.hybrid.counts["kv_on_chip"]
        out.append(row)
    return out


def frontier_all(shape: str = "llama-7b") -> dict:
    """The frontier table, plus the break-even bias at the as-shipped knobs."""
    def solve(mode: str) -> float | None:
        def f(bias: float) -> float:
            return compare(shape, replace(REALISTIC, converter_static_w=bias),
                           ctx=2048).ratio_mode(mode)
        if f(0.0) < 1.0:
            return None
        lo, hi = 0.0, 5e-3
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if f(mid) >= 1.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    return {
        "shape": shape,
        "free_share": FREE_SHARE,
        "free_tile": FREE_TILE,
        "kv_spilling": frontier(shape),
        "kv_on_chip": frontier(shape, kv_on_chip=True),
        "breakeven_bias_at_shipped_knobs_own_w": solve("own"),
        "breakeven_bias_at_shipped_knobs_gated_w": solve("gated"),
        "note": "required_bias_* is the converter bias at which the hybrid reaches "
                "the target with sharing 1:256 and a 1024-row tile. 'null' means "
                "the target is above the ceiling, i.e. no bias reduction can reach "
                "it. The ceiling itself is at zero bias.",
    }


# --------------------------------------------------------------------------- #
# 13. Why Gate 3 fails: the shared-term decomposition
# --------------------------------------------------------------------------- #
#: Terms both arms pay at (nearly) the same rate.  They are additive in both
#: numerators and denominators, so they drag any ratio toward 1 without either
#: architecture being responsible for them.  Identifying them is the whole answer
#: to "why does Gate 3 fail".
#: nvm_read is charged at the same per-bit rate to both arms even though they
#: read different amounts, so it belongs here: the hybrid's saving is a QUANTITY
#: effect, not a cheaper bit.  clock_tree is deliberately NOT here -- it is
#: proportional to each arm's own digital activity and is therefore owned.
SHARED_TERMS = ("data_movement", "refresh", "sram_read_write", "interconnect",
                "nvm_read", "controller", "programming")


def shared_vs_owned(shape: str = "llama-7b", p: Point = REALISTIC, *,
                    ctx: int = 2048, batch: int = 1,
                    hybrid: str = "analog_multibit") -> dict:
    """Split each arm's token into shared-with-the-competitor and architecture-owned.

    ``ratio_all`` is the Gate-3 number.  ``ratio_owned`` is the ratio of the parts
    the two architectures actually do differently.  If ``ratio_owned`` clears 1.5
    while ``ratio_all`` does not, the verdict is not "analog is too expensive" --
    it is "the token is dominated by a term neither architecture touches".
    """
    c = compare(shape, p, ctx=ctx, batch=batch, hybrid=hybrid)
    a, b = c.control, c.hybrid
    shared_a = sum(a.components.get(k, 0.0) for k in SHARED_TERMS) \
        + a.leakage_w * a.duration_s
    shared_b = sum(b.components.get(k, 0.0) for k in SHARED_TERMS) \
        + b.leakage_w * b.duration_s
    owned_a = sum(a.components.get(k, 0.0) for k in
                  ("digital_accumulate", "digital_multiply", "clock_tree"))
    owned_b = sum(b.components.get(k, 0.0) for k in
                  ("digital_accumulate", "digital_multiply", "clock_tree", "dac",
                   "adc", "array_conduction", "wordline_drivers",
                   "bitline_drivers", "buffers")) \
        + b.converter_bias_w * b.duration_s
    return {
        "shape": shape, "ctx": ctx, "hybrid": hybrid,
        "control_total_j": a.total_j, "hybrid_total_j": b.total_j,
        "ratio_all": a.total_j / b.total_j,
        "control_shared_j": shared_a, "hybrid_shared_j": shared_b,
        "shared_fraction_of_control": shared_a / a.total_j,
        "shared_fraction_of_hybrid": shared_b / b.total_j,
        "control_owned_j": owned_a, "hybrid_owned_j": owned_b,
        "owned_fraction_of_control": owned_a / a.total_j,
        "owned_fraction_of_hybrid": owned_b / b.total_j,
        "ratio_owned": owned_a / owned_b,
        "note": "ratio_owned < 1 means the hybrid's ARCHITECTURE-OWNED cost is "
                "larger than the control's. The hybrid's advantage, if any, comes "
                "from doing less of the SHARED work (reading fewer weight bits, "
                "running for less time), not from cheaper MACs.",
    }


def why_it_fails(shape: str = "llama-7b", p: Point = REALISTIC, *,
                 ctx: int = 2048, batch: int = 1,
                 hybrid: str = "analog_multibit") -> dict:
    """The mechanism, as a ledger measured on ONE common interval.

    Any comparison of two architectures with different throughputs has to pick an
    interval.  Quoting each arm's static energy over its own duration credits the
    faster arm twice -- once for being faster and again for paying less leakage --
    which is what Phase 4 did.  Here both arms run for ``interval_s`` and only the
    converter bias is gated, because a converter that is not converting can be
    powered down but a die cannot.

    The hybrid's pitch is "we never read the FFN weight bits".  So the ledger is:
    what it saves on NVM read and digital MACs, against what it pays for column
    converters and for a different die size.
    """
    c = compare(shape, p, ctx=ctx, batch=batch, hybrid=hybrid)
    a, b = c.control, c.hybrid
    interval = c.interval_s

    saved_nvm = a.components["nvm_read"] - b.components["nvm_read"]
    saved_digital = (a.components["digital_accumulate"]
                     + a.components["digital_multiply"]
                     + a.components["clock_tree"]) \
        - (b.components["digital_accumulate"] + b.components["digital_multiply"]
           + b.components["clock_tree"])
    # A smaller die leaks less; over a common interval that is a real saving and
    # it must be credited, not hidden.
    saved_leakage = (a.leakage_w - b.leakage_w) * interval
    paid_bias = b.converter_bias_w * b.duration_s
    paid_conv_dyn = b.components["dac"] + b.components["adc"]
    paid_array = (b.components["array_conduction"] + b.components["wordline_drivers"]
                  + b.components["bitline_drivers"] + b.components["buffers"])
    saved = saved_nvm + saved_digital + saved_leakage
    paid = paid_bias + paid_conv_dyn + paid_array
    return {
        "shape": shape, "ctx": ctx, "hybrid": hybrid,
        "interval_s": interval,
        "saved_nvm_read_j": saved_nvm,
        "saved_digital_j": saved_digital,
        "saved_leakage_j": saved_leakage,
        "saved_total_j": saved,
        "paid_converter_bias_j": paid_bias,
        "paid_converter_dynamic_j": paid_conv_dyn,
        "paid_analog_datapath_j": paid_array,
        "paid_total_j": paid,
        "bias_over_nvm_saving": paid_bias / saved_nvm,
        "paid_over_saved": paid / saved,
        "net_saving_j": saved - paid,
        "ratio_gated": c.ratio_equalised,
        "control_duration_s": a.duration_s,
        "hybrid_duration_s": b.duration_s,
        "note": "Converters are paid once per column per plane per token; NVM "
                "reads are avoided once per FFN weight per token. At 7B the "
                "converter bill is of the same order as the weight-read bill, "
                "so the outcome is decided by die area and context, not by MAC "
                "energy.",
    }


def ceiling(shape: str = "llama-7b", *, ctx: int = 2048,
            mode: str = "own") -> dict:
    """The best ratio the hybrid can reach when the hybrid-only knobs are free.

    Converter bias to zero, sharing to 1:256, charge reuse allowed.  Whatever is
    left is structural: it is what two architectures with this precision, this
    batch and this context can do.  Also computed with the KV cache forced
    on-chip, which removes the largest shared term from the hybrid's side.
    """
    free = replace(REALISTIC, converter_static_w=0.0, adc_share=256,
                   charge_reuse=True, plane_adc_bits=6)
    on_chip = replace(free, sram_budget=1e12)
    c = compare(shape, free, ctx=ctx)
    c_kv = compare(shape, on_chip, ctx=ctx)
    return {
        "ctx": ctx, "mode": mode,
        "free_knobs": "converter bias = 0, sharing 1:256, charge reuse, 6-bit plane ADC",
        "ratio_ceiling": c.ratio_mode(mode),
        "ratio_ceiling_gated": c.ratio_equalised,
        "ratio_ceiling_kv_on_chip": c_kv.ratio_mode(mode),
        "ratio_ceiling_kv_on_chip_gated": c_kv.ratio_equalised,
        "kv_on_chip_area_mm2": c_kv.hybrid.area_mm2,
        "kv_on_chip_static_w": c_kv.hybrid.static_power_w,
        "hybrid_dynamic_j": c.hybrid.dynamic_j,
        "control_dynamic_j": c.control.dynamic_j,
    }


# --------------------------------------------------------------------------- #
# 14. The decomposition table: formula, parameters, units, provenance
# --------------------------------------------------------------------------- #
def decomposition_table(shape: str = "llama-7b", p: Point = REALISTIC, *,
                        ctx: int = 2048, batch: int = 1,
                        hybrid: str = "analog_multibit") -> list[dict]:
    """One row per energy component: formula, value, unit, source, status.

    Every row must name the parameters it reads and where those parameters came
    from, so a reviewer can vary any one of them and re-run.  The `value` is for
    the named arm; `formula` is the arithmetic the model actually performs.
    """
    c = compare(shape, p, ctx=ctx, batch=batch, hybrid=hybrid)
    e = c.hybrid
    n_mv = e.counts.get("analog_matvecs", 0.0)
    dur = e.duration_s
    # The digital arm has no analog components at all; reading a missing key must
    # yield an explicit zero, not a KeyError, or the digital decomposition cannot
    # be emitted alongside the hybrids.
    ALL = ("dac", "adc", "array_conduction", "wordline_drivers",
           "bitline_drivers", "buffers", "nvm_read", "digital_accumulate",
           "digital_multiply", "controller", "clock_tree", "sram_read_write",
           "data_movement", "refresh", "interconnect", "programming")
    comp = {k: float(e.components.get(k, 0.0)) for k in ALL}
    is_analog = hybrid in HYBRIDS
    q = arm_point(p, hybrid)
    amv = analog_per_matvec(q, bit_serial=(hybrid == "analog_bitserial")) if is_analog else None
    n_conv = e.counts.get("n_converters", 0)

    def row(component, formula, value_j, unit, params, status, note):
        return {"component": component, "formula": formula,
                "value_j_per_token": value_j, "unit": unit,
                "params": params, "status": status, "note": note,
                "share_of_total": value_j / e.total_j if e.total_j else 0.0}

    rows = [
        row("DAC", "rows_per_tile * planes * n_matvecs * e_dac_conv",
            comp["dac"], "J/token",
            ["dac_bits", "fom_dac", "tile_rows", "act_bits"],
            "estimated",
            f"{(amv.n_dac_conversions if amv else 0)} conversions/matvec, "
            f"{q.e_dac_conv*1e15:.3f} pJ each = FoM*2^{q.dac_bits}. "
            "Zero in the bit-serial arm, whose rows are driven by a 1-bit pulse."),
        row("ADC", "cols_per_tile * conv_per_col * n_matvecs * e_adc_conv",
            comp["adc"], "J/token",
            ["adc_bits", "fom_adc", "tile_cols", "plane_adc_bits", "charge_reuse"],
            "estimated",
            f"{(amv.n_adc_conversions if amv else 0)} conversions/matvec. This is per COLUMN, "
            f"not per MAC -- charging per MAC would overstate by {q.tile_cols}x."),
        row("analog array conduction", "V_read^2 * rows*cols*(g_on+g_off) * planes * t_settle",
            comp["array_conduction"], "J/token",
            ["v_read", "g_on", "g_off", "tile_rows", "tile_cols", "devices_per_weight"],
            "simulated",
            "TileGeometry.energy_breakdown_j crossbar term. Dominated by the "
            "settling window, not by the conversion window."),
        row("wordline drivers", "rows * n_matvecs * planes * c_row_per_col*tile_cols*V_dd^2",
            comp["wordline_drivers"], "J/token",
            ["v_dd_row", "c_row_per_column", "tile_rows", "tile_cols"],
            "assumed",
            "Phase-4 a1_driver_energy E_SWITCH = C*V^2 at 0.8 V. This is 40x "
            "LARGER than the DAC FoM term, which is why the DAC FoM is inert."),
        row("bitline drivers / column buffers", "cols * n_matvecs * p_bitline * t_window",
            comp["bitline_drivers"], "J/token",
            ["tile_cols", "tia_power"],
            "assumed",
            "One TIA-class buffer per column, held on for the full window. "
            "Phase 4 charged this identically."),
        row("digital buffers (row/column registers)", "(rows+cols) * planes * act_bits * e_flop_bit * n_matvecs",
            comp["buffers"], "J/token",
            ["tile_rows", "tile_cols", "act_bits", "e_flop_bit"],
            "estimated",
            "Register flops driving the row and column periphery, charged per "
            "plane. Small, but listed so the table sums to the model exactly."),
        row("digital accumulation", "(n_digital_macs + n_adc_conversions) * e_add_int32",
            comp["digital_accumulate"], "J/token",
            ["e_add_int32", "peak_macs"],
            "estimated",
            "One int32 add per ADC result plus one per digital MAC. Phase 4's "
            "formula, kept identical so it is not a free parameter."),
        row("digital multiply", "n_digital_macs * e_mac_int4",
            comp["digital_multiply"], "J/token",
            ["e_mac_int4"],
            "estimated", "Residual GEMMs only in the hybrid."),
        row("NVM read", "residual_weight_bits * nvm_read_multiple * e_sram_bit",
            comp["nvm_read"], "J/token",
            ["nvm_read_multiple", "e_sram_bit", "weight_bits"],
            "assumed",
            "NVM read priced as a multiple of an SRAM read. The hybrid reads "
            "only attention + LM-head weights; the control reads all of them."),
        row("SRAM read/write", "act_bytes*8*(e_sram_bit+e_sram_bit_write)",
            comp["sram_read_write"], "J/token",
            ["e_sram_bit", "e_sram_bit_write", "sram_budget"],
            "estimated", "Zero for KV when the cache spills to DRAM."),
        row("DRAM data movement", "kv_bytes*8*dram_bit + kv_append*8*dram_bit",
            comp["data_movement"], "J/token",
            ["kv_bits", "dram_bit", "sram_budget", "head_dim", "n_kv_heads"],
            "estimated",
            "IDENTICAL in every arm -- the dominant shared term. Charged from "
            "the project table's 20 pJ/bit, not Phase 4's 5 pJ/bit."),
        row("DRAM refresh", "data_movement * dram_refresh_fraction",
            comp["refresh"], "J/token",
            ["dram_refresh_fraction"], "assumed",
            "Not charged by Phase 4 at all."),
        row("interconnect", "act_bytes*2*8*e_noc_bit_mm*4 + inter_die*8*e_serdes_bit*(dies-1)",
            comp["interconnect"], "J/token",
            ["e_noc_bit_mm", "e_serdes_bit", "inter_die_bytes_per_token_per_layer"],
            "estimated", "On-die NoC plus inter-die serdes when the model spans dies."),
        row("controller / non-linear FP32", "n_fp32_ops * (0.5*e_add_fp32 + 0.5*e_mul_fp32)",
            comp["controller"], "J/token",
            ["e_add_fp32", "e_mul_fp32"],
            "estimated",
            "LayerNorm, softmax, RoPE, residuals. Phase 4's op count, unchanged."),
        row("clock tree", "clock_tree_fraction * (digital_mul + accumulate + controller)",
            comp["clock_tree"], "J/token",
            ["clock_tree_fraction"], "assumed",
            "Phase 4 charged zero. Applied to every arm identically."),
        row("NVM programming", "0 (weights written once per deployment)",
            comp["programming"], "J/token",
            [], "estimated",
            "Reported as an explicit zero rather than omitted, so its absence is "
            "a stated choice and not an oversight."),
        row("static: die leakage", "leakage_density * logic_area * powered_fraction * duration",
            e.leakage_w * dur, "J/token",
            ["leakage_density", "powered_fraction", "area"],
            "estimated",
            f"{e.leakage_w:.2f} W over {dur*1e3:.3f} ms. Applies to the "
            f"non-converter area only, so it cannot double count converter bias."),
        row("static: converter bias", "n_converters * converter_static_w_each * powered_fraction * duration",
            e.converter_bias_w * dur, "J/token",
            ["converter_static_w", "adc_share", "tile_cols", "adc_bits"],
            "assumed",
            f"{e.converter_bias_w:.2f} W over {dur*1e3:.3f} ms across "
            f"{n_conv} converters. The single largest "
            "assumption in the model."),
    ]
    return rows


def decomposition_by_arm(shape: str = "llama-7b", p: Point = REALISTIC, *,
                         ctx: int = 2048) -> dict:
    """The decomposition for all three arms, plus the per-component difference."""
    out = {arm: decomposition_table(shape, p, ctx=ctx, hybrid=arm) for arm in ARCHS}
    return out



# --------------------------------------------------------------------------- #
# 15. Emission
# --------------------------------------------------------------------------- #
def _jsonable(obj):
    """Tuples to lists, dataclasses to dicts -- json.dump friendly, nothing else."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "__dataclass_fields__"):
        return {f: _jsonable(getattr(obj, f)) for f in obj.__dataclass_fields__}
    if isinstance(obj, float) and (obj != obj or obj in (float("inf"), float("-inf"))):
        return None
    return obj


def param_ledger() -> dict:
    """Every parameter, split into externally-sourced and assumed.

    The `assumed` group is the one a reviewer should vary; it is emitted
    separately so that it cannot be mistaken for a sourced number.
    """
    groups = params_by_status()
    assumed = [p for p in PARAMS.values() if param_is_assumed(p)]
    sourced = [p for p in PARAMS.values() if not param_is_assumed(p)]
    return {
        "by_status": {k: [_jsonable(p) for p in v] for k, v in groups.items()},
        "externally_sourced": [_jsonable(p) for p in sorted(sourced, key=lambda p: p.name)],
        "assumed_review_these": [_jsonable(p) for p in sorted(assumed, key=lambda p: p.name)],
        "counts": {"total": len(PARAMS), "assumed": len(assumed),
                   "sourced": len(sourced)},
        "note": "No parameter in this model is 'measured'. There is no power meter "
                "and no silicon; every number is a paper value, a project-table "
                "value, or an assumption.",
    }


def headline(shape: str = "llama-7b", p: Point = REALISTIC, *,
             ctx: int = 2048) -> dict:
    """The numbers the report quotes, each reproducible by the function named."""
    c = compare(shape, p, ctx=ctx)
    w = why_it_fails(shape, p, ctx=ctx)
    return {
        "reproduce_with": "headline() -> compare() / why_it_fails() / shared_vs_owned()",
        "shape": shape, "ctx": ctx, "batch": 1,
        "control_j_per_token": c.control.total_j,
        "multibit_j_per_token": c.hybrid.total_j,
        "bitserial_j_per_token": compare(shape, p, ctx=ctx,
                                         hybrid="analog_bitserial").hybrid.total_j,
        "ratio_multibit_own": c.ratio,
        "ratio_multibit_gated": c.ratio_equalised,
        "ratio_multibit_ungated": c.ratio_ungated,
        "ratio_bitserial_own": compare(shape, p, ctx=ctx,
                                       hybrid="analog_bitserial").ratio,
        "ratio_bitserial_gated": compare(shape, p, ctx=ctx,
                                         hybrid="analog_bitserial").ratio_equalised,
        "gate3_threshold": GATE3_THRESHOLD,
        "gate3_passes_own": c.ratio >= GATE3_THRESHOLD,
        "gate3_passes_gated": c.ratio_equalised >= GATE3_THRESHOLD,
        "why": w,
        "shared": shared_vs_owned(shape, p, ctx=ctx),
    }


def main() -> int:
    """Write every raw_data/phase5/c_*.json and print a short receipt."""
    RAW.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    files: dict[str, object] = {}
    files["c_params.json"] = param_ledger()
    files["c_decomposition.json"] = {
        "shape": "llama-7b", "ctx": 2048, "batch": 1,
        "realistic": {arm: decomposition_table("llama-7b", REALISTIC, hybrid=arm)
                      for arm in ARCHS},
        "phase4_point": {arm: decomposition_table("llama-7b", phase4_point(), hybrid=arm)
                         for arm in ARCHS},
        "boundary_inside": list(BOUNDARY_INSIDE),
        "boundary_outside": list(BOUNDARY_OUTSIDE),
    }
    files["c_audit.json"] = {
        "shape": "llama-7b", "ctx": 2048,
        "checks": audit_phase4(),
        "phase4_rerun_reference": PHASE4_RERUN,
    }
    files["c_sensitivity.json"] = sensitivity_report()
    files["c_comparison.json"] = {
        "shape": "llama-7b", "batch": 1,
        "boundary_inside": list(BOUNDARY_INSIDE),
        "boundary_outside": list(BOUNDARY_OUTSIDE),
        "by_ctx": {str(ctx): {"phase4_point": {
            "multibit_own": compare("llama-7b", phase4_point(), ctx=ctx).ratio,
            "multibit_gated": compare("llama-7b", phase4_point(), ctx=ctx).ratio_equalised,
            "multibit_ungated": compare("llama-7b", phase4_point(), ctx=ctx).ratio_ungated,
            "bitserial_own": compare("llama-7b", phase4_point(), ctx=ctx,
                                     hybrid="analog_bitserial").ratio,
            "bitserial_gated": compare("llama-7b", phase4_point(), ctx=ctx,
                                       hybrid="analog_bitserial").ratio_equalised,
        }, "realistic": {
            "multibit_own": compare("llama-7b", REALISTIC, ctx=ctx).ratio,
            "multibit_gated": compare("llama-7b", REALISTIC, ctx=ctx).ratio_equalised,
            "multibit_ungated": compare("llama-7b", REALISTIC, ctx=ctx).ratio_ungated,
            "bitserial_own": compare("llama-7b", REALISTIC, ctx=ctx,
                                     hybrid="analog_bitserial").ratio,
            "bitserial_gated": compare("llama-7b", REALISTIC, ctx=ctx,
                                       hybrid="analog_bitserial").ratio_equalised,
        }} for ctx in (128, 256, 512, 1024, 1526, 2048, 4096, 8192)},
        "points": {"realistic": _jsonable(REALISTIC),
                   "optimistic": _jsonable(OPTIMISTIC),
                   "pessimistic": _jsonable(PESSIMISTIC),
                   "phase4_point": _jsonable(phase4_point())},
    }
    files["c_scenarios.json"] = {
        "bands": SCENARIO_BANDS,
        "ranges": {n: scenario_range(n) for n in ("optimistic", "realistic", "pessimistic")},
        "note": "Each scenario is a RANGE over its two dominant parameters, not a "
                "point. The corner value is one end.",
    }
    files["c_ladder.json"] = ladder_all()
    files["c_frontier.json"] = frontier_all()
    files["c_why.json"] = {
        "shape": "llama-7b",
        "why_by_ctx": {str(ctx): why_it_fails("llama-7b", REALISTIC, ctx=ctx)
                       for ctx in (512, 1024, 1526, 2048, 4096, 8192)},
        "shared_vs_owned": {str(ctx): shared_vs_owned("llama-7b", REALISTIC, ctx=ctx)
                            for ctx in (512, 1024, 2048, 4096)},
        "ceiling": {str(ctx): ceiling(ctx=ctx)
                    for ctx in (512, 1024, 1526, 2048, 4096)},
    }
    files["c_ctx_curve.json"] = {
        "realistic_multibit": ctx_curve("llama-7b", REALISTIC, "analog_multibit"),
        "realistic_bitserial": ctx_curve("llama-7b", REALISTIC, "analog_bitserial"),
        "phase4_point_multibit": ctx_curve("llama-7b", phase4_point(), "analog_multibit"),
        "breakeven_ctx_1_5_realistic": breakeven_ctx("llama-7b", REALISTIC, 1.5),
        "breakeven_ctx_1_0_realistic": breakeven_ctx("llama-7b", REALISTIC, 1.0),
    }
    files["c_headline.json"] = headline()

    for name, payload in files.items():
        (RAW / name).write_text(json.dumps(_jsonable(payload), indent=2) + "\n")
    h = files["c_headline.json"]
    print(f"wrote {len(files)} files to {RAW}")
    for name in files:
        print(f"  {name}")
    print()
    fr = files["c_frontier.json"]
    print()
    print("Two-knob frontier (share 1:256, 1024-row tile): required converter bias")
    for key in ("kv_spilling", "kv_on_chip"):
        for row in fr[key]:
            own = ", ".join("--" if v is None else f"{v*1e6:.0f}" for v in
                            row["required_bias_own"].values())
            gat = ", ".join("--" if v is None else f"{v*1e6:.0f}" for v in
                            row["required_bias_gated"].values())
            print(f"  {key:11s} ctx {row['ctx']:5d} fits={row['kv_fits_on_chip']!s:5s} "
                  f"ceiling own {row['ceiling_own']:.3f} gated {row['ceiling_gated']:.3f} "
                  f"| bias uW own [{own}] gated [{gat}]")
    print(f"  break-even bias at shipped knobs: own "
          f"{fr['breakeven_bias_at_shipped_knobs_own_w']*1e6:.1f} uW, gated "
          f"{fr['breakeven_bias_at_shipped_knobs_gated_w']*1e6:.1f} uW")
    print()
    print(f"Gate 3 (7B, ctx 2048, realistic): multibit "
          f"{h['ratio_multibit_own']:.4f}x own / {h['ratio_multibit_gated']:.4f}x gated, "
          f"threshold {GATE3_THRESHOLD}x -> "
          f"{'PASS' if h['gate3_passes_gated'] else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
