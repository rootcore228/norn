"""Phase-2 energy model D: an independent re-derivation of the A1 roofline baselines.

Why this file exists
--------------------
`experiments/a1/run_roofline.py` produced the numbers every Norn claim rests on.
This module recomputes the *same* three architectures from the same published
constants, with three deliberate differences, and every difference is a
documented correction rather than a preference:

1. **Identical MAC counts.**  In A1 the hybrid's attention projections are
   charged for one layer instead of ``layers`` (``digital_weight_macs`` multiplies
   the per-layer shape sum by ``batch`` but never by ``preset.layers``).  For
   llama-1.3b that omits 5.69x the attention-projection MACs and 5.69x their NVM
   read; for llama-7b, 8.52x.  Here every architecture does the same
   ``(weight_macs + score_macs) * batch`` MACs for a given (model, batch), which
   is what "same MAC count" in the comparison protocol means.

2. **NVM reads once per decode step, not once per token in the batch.**  A1
   multiplies the hybrid's non-analog weight read by ``batch`` but the digital
   control's by 1.  Weights are broadcast across the batch in both machines, so
   both are charged once per step.  That asymmetry is what makes A1's crossbar
   lose at high batch; it is an accounting artefact, not a physical effect.

3. **The embedding table is a lookup, not a matmul.**  A1 charges the DRAM-fed
   and NVM-resident baselines for streaming the whole ``vocab * d_model``
   embedding matrix every token and for doing ``vocab * d_model`` MACs on it.
   A real system reads ``d_model`` values for the token id.  The LM head *is* a
   real matmul and is kept.  This correction makes the baselines cheaper, i.e. it
   works against Norn.

Everything else is A1's convention, including the ones that flatter Norn: the
digital control pays no chip-to-chip interconnect, DRAM bandwidth and INT4 MAC
energy come from the same Horowitz table, and all three machines run the same
fp32 non-linear path.

What "energy per token" means here
----------------------------------
A batch of ``B`` tokens is one decode *step*.  The interval that a static power
is paid over is the **step**.  So:

* ``energy_j_per_step`` -- the physically meaningful interval energy, what a
  ``P_static * T`` term multiplies;
* ``energy_j_per_token = step / B`` -- the amortised figure.

A1 labels the step energy ``energy_j_per_token``; at ``B=1`` the two coincide,
which is why the batch-1 conclusions are unaffected by the label, and at ``B>1``
they differ by exactly ``B``.  Both are reported, in separately named fields.

All energies are ESTIMATED or (for the crossbar conduction term) SIMULATED from
Norn's own cost model.  Nothing here is measured: there is no power meter and no
silicon.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from norn.core.architecture import (
    DEFAULT_SYSTEM,
    MODEL_PRESETS,
    REFERENCE_ACCELERATOR,
    ModelPreset,
    estimate_kv_cache_bytes,
    estimate_weight_bytes,
)

__all__ = [
    "ACC",
    "SEQ_LEN",
    "WEIGHT_BITS",
    "KV_BITS",
    "NVM_MULTIPLES",
    "ARCHS",
    "DRAM_J_PER_BIT_CONSERVATIVE",
    "DRAM_J_PER_BIT_HBM3",
    "Work",
    "StepEnergy",
    "decompose",
    "fp32_op_count",
    "fp32_energy_j",
    "chips_needed",
    "analog_tiles_per_layer",
    "evaluate",
    "provenance_block",
]

ACC = REFERENCE_ACCELERATOR

#: Context length.  Same value as A1 so the numbers are comparable.
SEQ_LEN: int = 2048
WEIGHT_BITS: int = 4
KV_BITS: int = 4

#: NVM read-cost multiples swept by `run_nvm_sensitivity.py`, in units of the
#: SRAM bit energy.  A1's baseline is 2x (its ASSUMPTION-11).
NVM_MULTIPLES: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0, 10.0, 20.0)

ARCHS: tuple[str, ...] = (
    "dram-fed-digital",
    "dram-fed-digital-hbm3",
    "nvm-resident-digital",
    "norn-hybrid",
)

#: DRAM read energy per bit.  ASSUMPTION: 20 pJ/bit is Horowitz 45 nm (640 pJ per
#: 32-bit word).  5 pJ/bit is the aggressive HBM3-with-good-PHY end.
DRAM_J_PER_BIT_CONSERVATIVE: float = ACC["dram_energy_j_per_bit"]
DRAM_J_PER_BIT_HBM3: float = 5.0e-12


# --------------------------------------------------------------------------- #
# Work decomposition
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Work:
    """Per-token work for one model, as exact integer counts."""

    model: str
    layers: int
    d_model: int
    d_ff: int
    n_heads: int
    head_dim: int
    params: int
    embedding_params: int
    weight_macs: int          # layers*(attn_proj+ffn) + lm_head, no embedding lookup
    ffn_macs: int             # what the crossbar does
    attn_proj_macs: int       # what stays digital in the hybrid
    lm_head_macs: int
    score_macs: int           # Q.K + A.V against the KV cache
    kv_bytes: float
    #: Bytes of weights actually read per step: every weight except the
    #: embedding matrix (read as a lookup, not streamed).
    read_bytes: float
    #: Bytes of weights that must be *stored* in NVM (includes the embedding
    #: matrix even when it is only looked up).
    stored_bytes: float

    @property
    def digital_weight_macs(self) -> int:
        """Weights the hybrid leaves digital: attention projections + LM head."""
        return self.attn_proj_macs + self.lm_head_macs

    @property
    def total_macs_per_token(self) -> int:
        return self.weight_macs + self.score_macs


def decompose(preset: ModelPreset, seq_len: int = SEQ_LEN) -> Work:
    """Exact per-token counts.  All integer arithmetic, no floats until bytes."""
    s = preset.layer_shapes()
    ffn = sum(s[k][0] * s[k][1] for k in ("gate_proj", "up_proj", "down_proj"))
    attn = sum(s[k][0] * s[k][1] for k in ("q_proj", "k_proj", "v_proj", "o_proj"))
    lm = s["lm_head"][0] * s["lm_head"][1]
    score = 2 * seq_len * preset.n_heads * preset.head_dim * preset.layers

    weight_macs = preset.layers * (ffn + attn) + lm
    read_bytes = weight_macs * WEIGHT_BITS / 8.0
    stored_bytes = float(estimate_weight_bytes(preset.total_params, WEIGHT_BITS))
    return Work(
        model=preset.name,
        layers=preset.layers,
        d_model=preset.d_model,
        d_ff=preset.d_ff,
        n_heads=preset.n_heads,
        head_dim=preset.head_dim,
        params=preset.total_params,
        embedding_params=preset.embedding_params,
        weight_macs=weight_macs,
        ffn_macs=ffn * preset.layers,
        attn_proj_macs=attn * preset.layers,
        lm_head_macs=lm,
        score_macs=score,
        kv_bytes=float(estimate_kv_cache_bytes(preset, seq_len, 1, KV_BITS)),
        read_bytes=read_bytes,
        stored_bytes=stored_bytes,
    )


def fp32_op_count(preset: ModelPreset, seq_len: int = SEQ_LEN) -> int:
    """fp32 non-linear ops per token.  Identical to A1's count, by design.

    Keeping A1's own coefficients (rather than re-deriving them) is deliberate:
    the audit is about the terms that decide the verdict, and the fp32 path is
    the same for all three architectures so it cannot bias a comparison.
    """
    d, f, h, hd, L = preset.d_model, preset.d_ff, preset.n_heads, preset.head_dim, preset.layers
    per_layer = 16 * d + 4 * h * seq_len + 9 * f + 2 * d + 12 * h * hd
    return int(L * per_layer + 8 * d)


def fp32_energy_j(n_ops: int) -> float:
    """Half adds, half multiplies; ``exp`` charged as a multiply (A1 convention)."""
    return n_ops * 0.5 * ACC["fp32_add_j"] + n_ops * 0.5 * ACC["fp32_mul_j"]


def chips_needed(stored_bytes: float) -> int:
    per_chip = DEFAULT_SYSTEM.chips[0].weight_capacity_bytes
    return max(1, int(math.ceil(stored_bytes / per_chip)))


def analog_tiles_per_layer(preset: ModelPreset) -> int:
    """Crossbar tiles touched per layer (excluding batch), for FFN projects."""
    tile = DEFAULT_SYSTEM.chips[0].tile
    s = preset.layer_shapes()
    n = 0
    for name in ("gate_proj", "up_proj", "down_proj"):
        out_f, in_f = s[name]
        n += math.ceil(in_f / tile.rows) * math.ceil(out_f / tile.cols)
    return n


# --------------------------------------------------------------------------- #
# Per-step energy of one architecture
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class StepEnergy:
    """Dynamic energy of one decode step, decomposed, with duration and geometry.

    Field names carry their unit.  This dataclass holds **no static energy** --
    that is `norn.energy.leakage.WorkloadEnergy`'s job, because it needs a
    duration and this dataclass only *provides* one.
    """

    model: str
    batch: int
    arch: str
    nvm_multiple: float
    duration_s: float
    macs_per_step: float
    weight_read_bytes: float
    # dynamic components, joules
    conversion_j: float = 0.0
    digital_mac_j: float = 0.0
    memory_read_j: float = 0.0
    memory_write_j: float = 0.0
    interconnect_j: float = 0.0
    other_logic_j: float = 0.0
    # geometry, for the leakage model
    area_mm2: float = 0.0
    converter_area_mm2: float = 0.0
    n_converters: int = 0
    #: Bytes read out of NVM per step at the NVM bit cost, including the token
    #: embedding lookup.  Exposed so the NVM term can be checked without
    #: re-deriving it from the energy total.
    nvm_bytes: float = 0.0
    chips: int = 1
    # bookkeeping
    feasible: bool = True
    infeasible_reason: str = ""
    detail: dict[str, float] = field(default_factory=dict)

    @property
    def dynamic_j(self) -> float:
        return (
            self.conversion_j
            + self.digital_mac_j
            + self.memory_read_j
            + self.memory_write_j
            + self.interconnect_j
            + self.other_logic_j
        )

    @property
    def energy_j_per_step(self) -> float:
        return self.dynamic_j

    @property
    def energy_j_per_token(self) -> float:
        return self.dynamic_j / self.batch

    def component_dict(self) -> dict[str, float]:
        return {
            "conversion_j": self.conversion_j,
            "digital_mac_j": self.digital_mac_j,
            "memory_read_j": self.memory_read_j,
            "memory_write_j": self.memory_write_j,
            "interconnect_j": self.interconnect_j,
            "other_logic_j": self.other_logic_j,
            "dynamic_j": self.dynamic_j,
            "energy_j_per_step": self.energy_j_per_step,
            "energy_j_per_token": self.energy_j_per_token,
        }


def _nvm_j_per_bit(multiple: float) -> float:
    return multiple * ACC["sram_energy_j_per_bit"]


#: How an NVM weight read is charged across a batch of ``B`` tokens.
#:
#: ``per_step``   one read of each weight per decode step, result reused for all
#:                ``B`` tokens.  This is what a weight-stationary array does and
#:                is the default here.
#: ``per_token``  the read is repeated ``B`` times; applied to *both* NVM
#:                architectures.  A read-out-per-row dataflow, or a pessimistic
#:                bound on halide-style reuse.
#: ``a1_mixed``   A1's actual accounting: the hybrid re-reads per token, the
#:                digital control reads per step.  Included only so the artefact
#:                can be reproduced and quantified side by side with the other
#:                two; it is not a defensible comparison.
CONVENTIONS: tuple[str, ...] = ("per_step", "per_token", "a1_mixed")


def evaluate(
    preset: ModelPreset,
    batch: int,
    arch: str,
    nvm_multiple: float,
    seq_len: int = SEQ_LEN,
    convention: str = "per_step",
) -> StepEnergy:
    """Dynamic energy of one decode step for one architecture.

    ``nvm_multiple`` is the NVM sense-amp read cost in units of the SRAM bit
    energy.  It applies to *every* architecture that reads weights out of NVM:
    the hybrid's residual digital projections and the NVM-resident digital
    control alike, with the same value.  DRAM-fed architectures ignore it, since
    their bit cost is set by the DRAM constant instead.

    ``convention`` decides whether an NVM weight read is paid once per step or
    once per token.  In ``per_step`` and ``per_token`` it is applied identically
    to both NVM architectures, which is the whole point: the comparison must not
    use two dataflows at once.  ``a1_mixed`` deliberately breaks that rule to
    reproduce the prior study's mismatch.
    """
    if batch < 1:
        raise ValueError(f"batch must be >= 1, got {batch}")
    if nvm_multiple <= 0:
        raise ValueError(f"nvm_multiple must be positive, got {nvm_multiple}")
    if arch not in ARCHS:
        raise ValueError(f"unknown architecture {arch!r}")
    if convention not in CONVENTIONS:
        raise ValueError(f"unknown convention {convention!r}")
    hybrid_reps = 1 if convention == "per_step" else batch
    control_reps = 1 if convention in ("per_step", "a1_mixed") else batch

    w = decompose(preset, seq_len)
    tile = DEFAULT_SYSTEM.chips[0].tile
    n_chips = chips_needed(w.stored_bytes)
    chip = DEFAULT_SYSTEM.chips[0]
    n_tiles = n_chips * chip.n_tiles

    nvm_b = _nvm_j_per_bit(nvm_multiple)
    sram_b = ACC["sram_energy_j_per_bit"]
    e_mac = ACC["mac_energy_j"]

    macs_digital_all = (w.weight_macs + w.score_macs) * batch
    kv_j = w.kv_bytes * batch * 8 * sram_b
    act_bytes = 8.0 * w.d_model * w.layers * batch
    act_j = act_bytes * 8 * sram_b
    ctrl_j = fp32_energy_j(fp32_op_count(preset, seq_len) * batch)
    lookup_bytes = float(batch * w.d_model * WEIGHT_BITS / 8.0)

    if arch in ("dram-fed-digital", "dram-fed-digital-hbm3"):
        e_dram_b = (
            DRAM_J_PER_BIT_HBM3 if arch == "dram-fed-digital-hbm3"
            else DRAM_J_PER_BIT_CONSERVATIVE
        )
        weight_read = w.read_bytes
        total_bytes = weight_read + lookup_bytes + w.kv_bytes * batch + act_bytes
        latency = max(
            total_bytes / ACC["dram_bw_bytes_per_s"],
            macs_digital_all / ACC["peak_macs_per_s"],
        )
        ev = StepEnergy(
            model=preset.name, batch=batch, arch=arch, nvm_multiple=nvm_multiple,
            duration_s=latency, macs_per_step=float(macs_digital_all),
            weight_read_bytes=weight_read,
            digital_mac_j=macs_digital_all * e_mac,
            memory_read_j=(weight_read + lookup_bytes + w.kv_bytes * batch) * 8 * e_dram_b,
            memory_write_j=0.0,
            interconnect_j=0.0,
            other_logic_j=ctrl_j + act_j,
            area_mm2=0.0, converter_area_mm2=0.0, n_converters=0, chips=0,
            detail={"dram_j_per_bit": e_dram_b, "total_bytes_per_step": total_bytes},
        )
        return ev

    if arch == "nvm-resident-digital":
        weight_read = w.read_bytes * control_reps
        total_bytes = weight_read + lookup_bytes + w.kv_bytes * batch + act_bytes
        per_layer_bytes = (weight_read + lookup_bytes) / w.layers
        per_layer_macs = macs_digital_all / w.layers
        latency = w.layers * max(
            per_layer_bytes / ACC["sram_bw_bytes_per_s"],
            per_layer_macs / ACC["peak_macs_per_s"],
        )
        return StepEnergy(
            model=preset.name, batch=batch, arch=arch, nvm_multiple=nvm_multiple,
            duration_s=latency, macs_per_step=float(macs_digital_all),
            weight_read_bytes=weight_read,
            nvm_bytes=weight_read + lookup_bytes,
            digital_mac_j=macs_digital_all * e_mac,
            memory_read_j=(weight_read + lookup_bytes) * 8 * nvm_b
            + (w.kv_bytes * batch + act_bytes) * 8 * sram_b,
            memory_write_j=0.0,
            interconnect_j=0.0,
            other_logic_j=ctrl_j,
            # Same NVM capacity as the hybrid, so the same die area: the digital
            # control replaces the converter bank with MAC arrays of comparable
            # area.  Anything else would make the leakage comparison a floorplan
            # argument rather than an architecture argument.
            area_mm2=n_chips * chip.total_area_mm2,
            converter_area_mm2=0.0,
            n_converters=0,
            chips=n_chips,
            detail={"total_bytes_per_step": total_bytes},
        )

    # --- norn-hybrid ------------------------------------------------------- #
    tiles_per_layer = analog_tiles_per_layer(preset)
    analog_matvecs = tiles_per_layer * w.layers * batch
    parts = tile.energy_breakdown_j()
    conversion_j = analog_matvecs * (parts["dac"] + parts["adc"])
    conduction_j = analog_matvecs * parts["crossbar"]
    tia_j = analog_matvecs * parts["tia"]

    digital_weight_macs = w.digital_weight_macs * batch
    score_macs = w.score_macs * batch
    digital_mac_j = (digital_weight_macs + score_macs) * e_mac
    # Residual digital weights are read out of NVM under the same convention as
    # the digital control, so the comparison never charges one machine for a
    # weight read the other gets for free.  The token-embedding lookup is also an
    # NVM read, and it scales with the batch because every token has its own id.
    nvm_bytes = w.digital_weight_macs * WEIGHT_BITS / 8.0 * hybrid_reps
    nvm_j = (nvm_bytes + lookup_bytes) * 8 * nvm_b

    noc_bytes = batch * 8.0 * w.d_model * w.layers * 2
    noc_j = noc_bytes * 8 * DEFAULT_SYSTEM.link_energy_j_per_bit

    passes_per_layer = math.ceil(tiles_per_layer * batch / max(1, n_tiles))
    analog_latency = w.layers * passes_per_layer * tile.read_latency_s()
    digital_macs_per_layer = (digital_weight_macs + score_macs) / w.layers
    digital_bytes_per_layer = (nvm_bytes + lookup_bytes) / w.layers
    digital_latency = w.layers * max(
        digital_macs_per_layer / ACC["peak_macs_per_s"],
        digital_bytes_per_layer / ACC["sram_bw_bytes_per_s"],
    )

    return StepEnergy(
        model=preset.name, batch=batch, arch=arch, nvm_multiple=nvm_multiple,
        duration_s=analog_latency + digital_latency,
        # Real arithmetic, not padded tile capacity: the crossbar does one MAC
        # per FFN weight per token, which is what the digital baseline does too.
        macs_per_step=float(w.ffn_macs * batch + digital_weight_macs + score_macs),
        # exact: what the reader sees
        weight_read_bytes=nvm_bytes,
        # the bytes actually paid at the NVM bit cost (includes the lookup)
        nvm_bytes=nvm_bytes + lookup_bytes,
        conversion_j=conversion_j,
        digital_mac_j=digital_mac_j,
        memory_read_j=nvm_j + kv_j + act_j,
        memory_write_j=0.0,
        interconnect_j=noc_j,
        other_logic_j=ctrl_j + conduction_j + tia_j,
        area_mm2=n_chips * chip.total_area_mm2,
        converter_area_mm2=n_chips * chip.adc_area_mm2,
        n_converters=n_chips * chip.n_adcs,
        chips=n_chips,
        detail={
            "analog_matvecs": float(analog_matvecs),
            "analog_tiles_per_layer": float(tiles_per_layer),
            "analog_passes_per_layer": float(passes_per_layer),
            "analog_latency_s": analog_latency,
            "digital_latency_s": digital_latency,
            "conduction_j": conduction_j,
            "tia_j": tia_j,
            "nvm_bytes_per_step": nvm_bytes,
            "noc_bytes_per_step": noc_bytes,
            "analog_conversion_j": conversion_j,
            "analog_conduction_j": conduction_j + tia_j,
        },
    )


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
def provenance_block() -> dict[str, object]:
    """The provenance stamp every output file carries."""
    return {
        "provenance": "estimated",
        "measured_energy_j": 0.0,
        "note": (
            "No power meter and no silicon: every joule in this directory is "
            "ESTIMATED from published per-operation energies (Horowitz ISSCC 2014, "
            "Walden/Murmann ADC FoM) and Norn's own tile cost model; crossbar "
            "conduction is SIMULATED by that model, never measured. Leakage is "
            "estimated from a declared power-density band. Latency is a cycle-level "
            "roofline lower bound on an ideal machine, not host wall-clock."
        ),
        "constants": {
            "seq_len": SEQ_LEN,
            "weight_bits": WEIGHT_BITS,
            "kv_bits": KV_BITS,
            "e_sram_j_per_bit": ACC["sram_energy_j_per_bit"],
            "e_dram_j_per_bit": DRAM_J_PER_BIT_CONSERVATIVE,
            "e_dram_hbm3_j_per_bit": DRAM_J_PER_BIT_HBM3,
            "e_mac_int4_j": ACC["mac_energy_j"],
            "peak_macs_per_s": ACC["peak_macs_per_s"],
            "dram_bw_bytes_per_s": ACC["dram_bw_bytes_per_s"],
            "sram_bw_bytes_per_s": ACC["sram_bw_bytes_per_s"],
            "tile_rows": DEFAULT_SYSTEM.chips[0].tile.rows,
            "tile_cols": DEFAULT_SYSTEM.chips[0].tile.cols,
            "tile_read_latency_s": DEFAULT_SYSTEM.chips[0].tile.read_latency_s(),
            "tile_energy_per_matvec_j": DEFAULT_SYSTEM.chips[0].tile.energy_per_matvec_j(),
        },
        "model_presets": {
            k: {"params": v.total_params, "layers": v.layers, "d_model": v.d_model,
                "d_ff": v.d_ff, "n_heads": v.n_heads, "n_kv_heads": v.n_kv_heads,
                "head_dim": v.head_dim, "tie_embeddings": v.tie_embeddings}
            for k, v in MODEL_PRESETS.items()
        },
    }
