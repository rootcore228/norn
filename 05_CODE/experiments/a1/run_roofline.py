#!/usr/bin/env python3
"""A1 roofline study: is analog CIM cheaper *system-wide* for LLM decode?

Three architectures, four model sizes, four batch sizes.  Every number written
to `raw_data/roofline.json` comes from this script; nothing in the docs is
transcribed by hand.

The three candidates
--------------------
(a) ``dram-fed-digital``
    A conventional accelerator.  Weights are streamed from off-chip DRAM for
    every token, every layer.  This is the machine the memory wall is about.

(b) ``sram-resident-digital``
    The same MAC array with the whole weight set resident in on-chip SRAM.
    Feasible only while the weights fit a fixed 200 MB budget; the row is marked
    infeasible (and no energy is reported) otherwise.  This is the honest
    competitor for small models.

(c) ``norn-hybrid``
    FFN matrices (gate/up/down) live in ReRAM crossbars and are never re-read
    from memory: the MATVEC happens in the array.  Attention projections and the
    LM head are digital.  Softmax, LayerNorm, RoPE, residual adds, SiLU and
    sampling are digital fp32.  The KV cache lives in SRAM.

What is *not* modelled
----------------------
No transistor-level simulation, no thermal model, no process corners, no
measured silicon.  Every joule here is an **estimate** built from `norn.core.energy`
(Horowitz ISSCC 2014 tables, Walden/Murmann ADC FoM) and the tile cost model in
`norn.core.architecture`.  Host wall-clock is not reported at all: latency is a
cycle-level model at a stated clock.

Run:  cd /home/meth/norn && ./py experiments/a1/run_roofline.py
"""

from __future__ import annotations

import csv
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict
from typing import Any

import numpy as np

# Make the repo importable when run as a script (./py experiments/a1/...).
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from norn.core.architecture import (  # noqa: E402
    DEFAULT_SYSTEM,
    MODEL_PRESETS,
    REFERENCE_ACCELERATOR,
    ModelPreset,
    TileGeometry,
    estimate_kv_cache_bytes,
    estimate_weight_bytes,
)
from norn.core.energy import (  # noqa: E402
    EnergyLedger,
    adc_energy,
    dac_energy,
    mac_energy,
    sram_read_energy,
)

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw_data")
BATCHES: tuple[int, ...] = (1, 8, 32, 128)
ARCHS: tuple[str, ...] = ("dram-fed-digital", "sram-resident-digital", "norn-hybrid")
#: `norn-hybrid-full-analog` is an extra sensitivity row, not one of the three
#: architectures the brief requires.  It answers "how much does keeping attention
#: digital cost?" by moving every projection into the array.
ALL_ARCHS: tuple[str, ...] = ARCHS + (
    "norn-hybrid-full-analog",
    "dram-fed-digital-hbm3",
    # The control that isolates the crossbar from weight residency.
    "nvm-resident-digital",
)

#: Context length used for the attention/KV term.  Decode sees the whole cache,
#: so sequence length is a first-class parameter, not a detail.
SEQ_LEN: int = 2048
WEIGHT_BITS: int = 4
KV_BITS: int = 4

#: Precision used for the digital reference MAC energy.
DIGITAL_MAC_BITS: int = 4


ACC = REFERENCE_ACCELERATOR

#: Energy to read one bit out of a *digital* readout of the NVM array, J/bit.
#: ASSUMPTION-11: an NVM array read through a sense amplifier is charged at
#: twice the SRAM bit energy -- more than SRAM (the array has wire and sense-amp
#: overhead) but far less than DRAM (no off-chip signalling).  This is
#: deliberately *generous to the digital competitor*: it makes the hybrid look
#: worse, not better.  It is the single most load-bearing assumption in the
#: attention-is-digital branch, and it is swept in the sensitivity rows.
NVM_READ_J_PER_BIT: float = 2.0 * ACC["sram_energy_j_per_bit"]


# --------------------------------------------------------------------------- #
# Work decomposition
# --------------------------------------------------------------------------- #
def decompose(preset: ModelPreset) -> dict[str, float]:
    """Per-token work for one model, as exact integer counts.

    * ``weight_macs``  -- one multiply-accumulate per weight per token.  In decode
      every weight in the model is touched exactly once per token, which is why
      the MAC count equals the parameter count.
    * ``attn_score_macs`` -- Q.K and A.V against the KV cache.  Per layer, one
      query token meets ``SEQ_LEN`` cached keys of width ``head_dim`` for
      ``n_heads`` heads, twice (scores and values):
      ``2 * seq * n_heads * head_dim``.  This is *not* part of the parameter
      count, but for long contexts it is a real term.
    * ``ffn_weight_macs`` / ``attn_proj_macs`` -- the same weight MACs split by
      where the hybrid architecture puts them.
    """
    s = preset.layer_shapes()
    per_layer_ffn = sum(s[k][0] * s[k][1] for k in ("gate_proj", "up_proj", "down_proj"))
    per_layer_attn = sum(s[k][0] * s[k][1] for k in ("q_proj", "k_proj", "v_proj", "o_proj"))
    lm = s["lm_head"][0] * s["lm_head"][1]
    weight_macs = preset.total_params
    attn_score_macs = 2 * SEQ_LEN * preset.n_heads * preset.head_dim * preset.layers
    return {
        "weight_macs": float(weight_macs),
        "ffn_weight_macs": float(per_layer_ffn * preset.layers),
        "attn_proj_macs": float(per_layer_attn * preset.layers),
        "lm_head_macs": float(lm),
        "attn_score_macs": float(attn_score_macs),
        "weight_bytes": float(estimate_weight_bytes(preset.total_params, WEIGHT_BITS)),
        "kv_bytes": float(estimate_kv_cache_bytes(preset, SEQ_LEN, 1, KV_BITS)),
        "layers": float(preset.layers),
        "d_model": float(preset.d_model),
        "d_ff": float(preset.d_ff),
        "n_heads": float(preset.n_heads),
        "head_dim": float(preset.head_dim),
    }


def fp32_op_count(preset: ModelPreset) -> int:
    """Non-linear / precision-sensitive fp32 ops for one token, one pass.

    Counted per layer and then summed.  The coefficients are *engineering
    estimates of the arithmetic*, not measurements:

    * LayerNorm x2: mean + variance + normalise + affine = ~8 ops per element
      over ``d_model`` -> ``16*d``.
    * Softmax over the cached keys: subtract max, exp, sum, divide = ~4 ops over
      ``n_heads * SEQ_LEN`` -> ``4*n_heads*SEQ_LEN``.
    * SiLU on the gate branch: ``exp`` counted as ~8 fp32 ops, plus a multiply:
      ``9 * d_ff``.
    * Residual adds x2 and the final norm: ``2*d`` plus ``8*d``.
    * RoPE: 6 ops per (head, head_dim) for Q and K -> ``12*n_heads*head_dim``.

    These are small next to the MAC counts but they are the part analog CIM
    cannot do, so they are carried explicitly rather than folded into a fudge
    factor.
    """
    d, f, h, hd, L = preset.d_model, preset.d_ff, preset.n_heads, preset.head_dim, preset.layers
    per_layer = 16 * d + 4 * h * SEQ_LEN + 9 * f + 2 * d + 12 * h * hd
    return int(L * per_layer + 8 * d)


def digital_energy_of_fp32_ops(n_ops: int) -> float:
    """Energy of the fp32 non-linear path, J.

    Split half adds, half multiplies.  ``exp`` is charged as one multiply for
    this purpose; that understates it, deliberately, to stay conservative
    *against* the hybrid (i.e. we do not win by assuming cheap SFU work).
    """
    return n_ops * 0.5 * ACC["fp32_add_j"] + n_ops * 0.5 * ACC["fp32_mul_j"]


# --------------------------------------------------------------------------- #
# (a) DRAM-fed digital
# --------------------------------------------------------------------------- #
#: DRAM energy per bit, J.  ASSUMPTION-12.  The Horowitz 45 nm figure of
#: 20 pJ/bit is a *conservative* 2007-era number.  A modern HBM3 stack with a
#: well-designed PHY is usually quoted at 3-7 pJ/bit at the link, and 5 pJ/bit is
#: the aggressive end.  Because this single constant sets the DRAM-fed baseline,
#: the study reports both: `dram-fed-digital` at 20 pJ/bit (conservative, and
#: flattering to Norn) and `dram-fed-digital-hbm3` at 5 pJ/bit (aggressive).
DRAM_J_PER_BIT_CONSERVATIVE: float = ACC["dram_energy_j_per_bit"]
DRAM_J_PER_BIT_HBM3: float = 5.0e-12


def dram_fed_digital(preset: ModelPreset, work: dict[str, float], batch: int,
                     dram_j_per_bit: float = DRAM_J_PER_BIT_CONSERVATIVE,
                     arch: str = "dram-fed-digital") -> dict[str, Any]:
    """Weights from DRAM every token; fp32 non-linear path; KV read from DRAM."""
    macs = (work["weight_macs"] + work["attn_score_macs"]) * batch
    weight_bytes = work["weight_bytes"]
    kv_bytes = work["kv_bytes"] * batch
    # Activations: assume each layer round-trips its activations through SRAM
    # once; charge 8x d_model bytes per layer per token.
    act_bytes = 8 * work["d_model"] * work["layers"] * batch

    ledger = EnergyLedger()
    ledger.add("dram", "weight_stream", weight_bytes * 8 * dram_j_per_bit,
               "estimated",
               note=f"ASSUMPTION-12: {dram_j_per_bit*1e12:.0f} pJ/bit DRAM; "
                    f"every weight read exactly once per token")
    ledger.add("dram", "kv_stream", kv_bytes * 8 * dram_j_per_bit,
               "estimated", note="KV cache read from DRAM per decode step")
    ledger.add("digital_mac", f"int{DIGITAL_MAC_BITS}_mac", macs * ACC["mac_energy_j"],
               "estimated", note="Horowitz 2014 INT4 MAC")
    ledger.add("digital_sram", "activation_traffic",
               act_bytes * 8 * ACC["sram_energy_j_per_bit"],
               "estimated", note="activation round-trip through SRAM")
    ledger.add("controller", "nonlinear_fp32",
               digital_energy_of_fp32_ops(fp32_op_count(preset) * batch),
               "estimated", note="softmax/LayerNorm/SiLU/RoPE in fp32")

    total_bytes = weight_bytes + kv_bytes + act_bytes
    latency = max(total_bytes / ACC["dram_bw_bytes_per_s"],
                  macs / ACC["peak_macs_per_s"])
    ai = float(2 * macs / total_bytes) if total_bytes else float("inf")
    return _row(preset, batch, arch, ledger, latency, ai,
                moved_bytes=total_bytes, macs=macs, feasible=True,
                infeasible_reason="", extra={"dram_j_per_bit": dram_j_per_bit})


# --------------------------------------------------------------------------- #
# (b) SRAM-resident digital
# --------------------------------------------------------------------------- #
def sram_resident_digital(preset: ModelPreset, work: dict[str, float], batch: int) -> dict[str, Any]:
    """All weights in on-chip SRAM; no DRAM traffic at all."""
    macs = (work["weight_macs"] + work["attn_score_macs"]) * batch
    weight_bytes = work["weight_bytes"]
    kv_bytes = work["kv_bytes"] * batch
    budget = ACC["sram_budget_bytes"]
    if weight_bytes > budget:
        return _infeasible(preset, batch, "sram-resident-digital",
                           f"weights {weight_bytes/2**20:.0f} MiB > SRAM budget "
                           f"{budget/2**20:.0f} MiB")

    act_bytes = 8 * work["d_model"] * work["layers"] * batch
    ledger = EnergyLedger()
    # Weights are re-read from SRAM for every token: cheap versus DRAM, but not
    # free, and this is the term analog CIM removes entirely.
    ledger.add("digital_sram", "weight_read", weight_bytes * 8 * ACC["sram_energy_j_per_bit"],
               "estimated", note="Horowitz 2014: 0.156 pJ/bit SRAM; read once per token")
    ledger.add("digital_mac", f"int{DIGITAL_MAC_BITS}_mac", macs * ACC["mac_energy_j"],
               "estimated", note="Horowitz 2014 INT4 MAC")
    ledger.add("digital_sram", "kv_read", kv_bytes * 8 * ACC["sram_energy_j_per_bit"],
               "estimated", note="KV cache resident in SRAM")
    ledger.add("digital_sram", "activation_traffic",
               act_bytes * 8 * ACC["sram_energy_j_per_bit"], "estimated")
    ledger.add("controller", "nonlinear_fp32",
               digital_energy_of_fp32_ops(fp32_op_count(preset) * batch),
               "estimated", note="softmax/LayerNorm/SiLU/RoPE in fp32")

    total_bytes = weight_bytes + kv_bytes + act_bytes
    latency = max(total_bytes / ACC["sram_bw_bytes_per_s"],
                  macs / ACC["peak_macs_per_s"])
    ai = float(2 * macs / total_bytes) if total_bytes else float("inf")
    return _row(preset, batch, "sram-resident-digital", ledger, latency, ai,
                moved_bytes=total_bytes, macs=macs, feasible=True,
                infeasible_reason="", extra={"sram_used_bytes": weight_bytes + kv_bytes})


# --------------------------------------------------------------------------- #
# (c) Norn hybrid
# --------------------------------------------------------------------------- #
def chips_needed(weight_bytes: float) -> int:
    """How many `DEFAULT_SYSTEM` chips the weight set occupies."""
    per_chip = DEFAULT_SYSTEM.chips[0].weight_capacity_bytes
    return max(1, int(math.ceil(weight_bytes / per_chip)))


#: Which projections run on the crossbar in each variant.  The first entry is the
#: Norn baseline required by the brief ("FFN analog, attention digital"); the
#: second is a sensitivity that moves the attention projections and LM head into
#: the array as well, to measure how much the digital branch costs.
ANALOG_SETS: dict[str, tuple[str, ...]] = {
    "norn-hybrid": ("gate_proj", "up_proj", "down_proj"),
    "norn-hybrid-full-analog": ("q_proj", "k_proj", "v_proj", "o_proj",
                                "gate_proj", "up_proj", "down_proj", "lm_head"),
}


def norn_hybrid(preset: ModelPreset, work: dict[str, float], batch: int,
                arch: str = "norn-hybrid") -> dict[str, Any]:
    """Weights resident in NVM; a chosen subset of projections uses the crossbar.

    Analog accounting, per layer:
      ``matvecs = batch * ceil(out/cols) * ceil(in/rows)``
      ``energy  = matvecs * tile.energy_per_matvec_j()``
    The tile cost includes DAC, ADC, ideal-conduction crossbar and TIA.  It is an
    estimate: the real crossbar term comes from the nodal solve.

    Latency is **serialised over layers**, because layer L+1 consumes layer L's
    output.  Within a layer the projections that have resident tiles run in one
    array pass, so the analog term is ``layers * passes_per_layer * t_read``.
    The digital term is ``max(macs/peak, bytes/sram_bw)`` per layer.  This is a
    roofline bound on an ideal machine with no stalls, not a prediction.

    Everything that is not on the crossbar is read from NVM digitally at
    `NVM_READ_J_PER_BIT` -- the weights still never touch DRAM, which is the
    point, but a digital readout is not free.
    """
    tile = DEFAULT_SYSTEM.chips[0].tile
    n_chips = chips_needed(work["weight_bytes"])
    chip = DEFAULT_SYSTEM.chips[0]
    n_tiles = n_chips * chip.n_tiles
    analog_names = ANALOG_SETS[arch]

    s = preset.layer_shapes()
    per_layer_analog_macs = 0
    per_layer_analog_tiles = 0
    for name in analog_names:
        if name == "lm_head":
            continue  # applied once, after the last layer
        out_f, in_f = s[name]
        tiles_k = math.ceil(in_f / tile.rows)
        tiles_n = math.ceil(out_f / tile.cols)
        per_layer_analog_macs += out_f * in_f * batch
        # One MATVEC per input vector: a batch of B tokens needs B passes over
        # the same tile, because the DAC holds one input vector at a time.
        # (Weight-stationary reuse across the batch is already free in the sense
        # that the weights are not re-read -- but the conversion energy is paid
        # per pass, and that is the honest accounting.)
        per_layer_analog_tiles += tiles_k * tiles_n * batch
    lm_on_analog = "lm_head" in analog_names
    lm_tiles = (math.ceil(s["lm_head"][1] / tile.rows)
                * math.ceil(s["lm_head"][0] / tile.cols) * batch) if lm_on_analog else 0

    analog_matvecs = preset.layers * per_layer_analog_tiles + lm_tiles

    # Energy split of one analog MATVEC at the default operating point.
    per_matvec = tile.energy_per_matvec_j()
    parts = tile.energy_breakdown_j()
    analog_j = analog_matvecs * per_matvec
    analog_weight_macs = per_layer_analog_macs * preset.layers
    if lm_on_analog:
        analog_weight_macs += s["lm_head"][0] * s["lm_head"][1] * batch

    # Digital side: whatever is not on the crossbar, plus attention scores and
    # the fp32 non-linear path, which no variant moves into the array.
    all_proj_names = ("q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj", "lm_head")
    digital_shapes = [s[n] for n in all_proj_names if n not in analog_names]
    digital_weight_macs = sum(o * i for o, i in digital_shapes) * batch
    digital_bytes = sum(o * i for o, i in digital_shapes) * WEIGHT_BITS / 8.0 * batch
    score_macs = work["attn_score_macs"] * batch
    digital_macs = digital_weight_macs + score_macs

    ledger = EnergyLedger()
    ledger.add("dac", "row_drive", analog_matvecs * parts["dac"], "estimated",
               note=f"Walden FoM DAC, {tile.dac_bits} bit, {analog_matvecs} MATVECs")
    ledger.add("adc", "column_convert", analog_matvecs * parts["adc"], "estimated",
               note=f"Walden FoM ADC, {tile.adc_bits} bit, one per column per MATVEC")
    ledger.add("crossbar", "ideal_conduction", analog_matvecs * parts["crossbar"],
               "estimated", note="V^2*sum(G)*t_read; ideal lower bound, real value from nodal solve")
    ledger.add("tia", "column_amp", analog_matvecs * parts["tia"], "estimated")
    ledger.add("digital_mac", "off_crossbar_macs",
               digital_weight_macs * ACC["mac_energy_j"], "estimated",
               note="projections left digital + LM head when not in the array")
    ledger.add("digital_mac", "attention_scores", score_macs * ACC["mac_energy_j"],
               "estimated", note=f"Q.K and A.V over a {SEQ_LEN}-token cache")
    ledger.add("digital_sram", "nvm_digital_read",
               digital_bytes * 8 * NVM_READ_J_PER_BIT, "estimated",
               note="ASSUMPTION-11: sense-amp readout at 2x SRAM bit energy")
    ledger.add("digital_sram", "kv_read",
               work["kv_bytes"] * batch * 8 * ACC["sram_energy_j_per_bit"], "estimated",
               note="KV cache in SRAM")
    ledger.add("controller", "nonlinear_fp32",
               digital_energy_of_fp32_ops(fp32_op_count(preset) * batch), "estimated")

    # -- latency ---------------------------------------------------------- #
    passes_per_layer = math.ceil(per_layer_analog_tiles / max(1, n_tiles))
    analog_latency = preset.layers * passes_per_layer * tile.read_latency_s()
    digital_macs_per_layer = (digital_weight_macs + score_macs) / max(1, preset.layers)
    digital_bytes_per_layer = digital_bytes / max(1, preset.layers)
    digital_latency = preset.layers * max(
        digital_macs_per_layer / ACC["peak_macs_per_s"],
        digital_bytes_per_layer / ACC["sram_bw_bytes_per_s"],
    )
    noc_bytes = batch * 8 * work["d_model"] * work["layers"] * 2
    ledger.add("serdes", "activation_hop",
               noc_bytes * 8 * DEFAULT_SYSTEM.link_energy_j_per_bit, "estimated",
               note="per-layer activation broadcast across the mesh")
    latency = analog_latency + digital_latency

    moved_bytes = float(digital_bytes + work["kv_bytes"] * batch + noc_bytes)
    macs = analog_weight_macs + digital_macs
    ai = float(2 * macs / moved_bytes) if moved_bytes else float("inf")
    return _row(preset, batch, arch, ledger, latency, ai,
                moved_bytes=moved_bytes, macs=macs, feasible=True, infeasible_reason="",
                extra={
                    "chips": n_chips,
                    "tiles": n_tiles,
                    "analog_matvecs": analog_matvecs,
                    "analog_j": analog_j,
                    "analog_pj_per_mac": (analog_j / analog_weight_macs * 1e12
                                          if analog_weight_macs else 0.0),
                    "digital_j": ledger.total_j - analog_j,
                    "analog_frac": analog_j / ledger.total_j if ledger.total_j else 0.0,
                    "analog_passes_per_layer": passes_per_layer,
                    "total_area_mm2": n_chips * chip.total_area_mm2,
                    "adc_area_mm2": n_chips * chip.adc_area_mm2,
                })


# --------------------------------------------------------------------------- #
# (c-control) NVM-resident digital -- the control that isolates the crossbar
# --------------------------------------------------------------------------- #
def nvm_resident_digital(preset: ModelPreset, work: dict[str, float],
                         batch: int) -> dict[str, Any]:
    """All weights in NVM, but read out **digitally** and multiplied in logic.

    This is the control experiment the hybrid needs.  It has the same weight
    residency benefit as Norn (weights never touch DRAM) and none of the analog
    machinery (no DAC, no ADC, no TIA, no RC settling, no IR drop, no accuracy
    tax).  The difference between this row and `norn-hybrid` is therefore the
    *entire* value of doing the MATVEC in the analog domain.

    If this row is cheaper than `norn-hybrid`, analog CIM buys nothing on energy
    and the project's premise fails on energy grounds -- only an area, latency or
    precision argument could save it.
    """
    macs = (work["weight_macs"] + work["attn_score_macs"]) * batch
    weight_bytes = work["weight_bytes"]
    kv_bytes = work["kv_bytes"] * batch
    act_bytes = 8 * work["d_model"] * work["layers"] * batch

    ledger = EnergyLedger()
    ledger.add("lora_memory", "nvm_digital_weight_read",
               weight_bytes * 8 * NVM_READ_J_PER_BIT, "estimated",
               note="ASSUMPTION-11: NVM sense-amp readout at 2x SRAM bit energy")
    ledger.add("digital_mac", f"int{DIGITAL_MAC_BITS}_mac", macs * ACC["mac_energy_j"],
               "estimated", note="Horowitz 2014 INT4 MAC, all in logic")
    ledger.add("digital_sram", "kv_read", kv_bytes * 8 * ACC["sram_energy_j_per_bit"],
               "estimated")
    ledger.add("digital_sram", "activation_traffic",
               act_bytes * 8 * ACC["sram_energy_j_per_bit"], "estimated")
    ledger.add("controller", "nonlinear_fp32",
               digital_energy_of_fp32_ops(fp32_op_count(preset) * batch),
               "estimated")

    total_bytes = weight_bytes + kv_bytes + act_bytes
    # Per layer: the weight read and the MAC array both have to complete.
    per_layer_bytes = weight_bytes / preset.layers
    per_layer_macs = macs / preset.layers
    latency = preset.layers * max(
        per_layer_bytes / ACC["sram_bw_bytes_per_s"],
        per_layer_macs / ACC["peak_macs_per_s"],
    )
    ai = float(2 * macs / total_bytes) if total_bytes else float("inf")
    return _row(preset, batch, "nvm-resident-digital", ledger, latency, ai,
                moved_bytes=total_bytes, macs=macs, feasible=True, infeasible_reason="")


# --------------------------------------------------------------------------- #
# Row assembly
# --------------------------------------------------------------------------- #
def _row(preset: ModelPreset, batch: int, arch: str, ledger: EnergyLedger,
         latency_s: float, ai: float, *, moved_bytes: float, macs: float,
         feasible: bool, infeasible_reason: str,
         extra: dict[str, Any] | None = None) -> dict[str, Any]:
    rep = ledger.report()
    row: dict[str, Any] = {
        "model": preset.name,
        "params_b": preset.total_params_b,
        "params": preset.total_params,
        "batch": batch,
        "arch": arch,
        "seq_len": SEQ_LEN,
        "weight_bits": WEIGHT_BITS,
        "kv_bits": KV_BITS,
        "feasible": feasible,
        "infeasible_reason": infeasible_reason,
        "macs_per_token_workload": macs,
        "bytes_moved_per_token": moved_bytes,
        "arithmetic_intensity_flop_per_byte": ai,
        "energy_j_per_token": rep["total_j"],
        "energy_pj_per_mac": (rep["total_j"] / macs * 1e12) if macs else 0.0,
        "latency_s_per_token": latency_s,
        "tokens_per_s": (1.0 / latency_s) if latency_s > 0 else 0.0,
        # Every latency here is a roofline lower bound on an ideal machine with
        # no stalls, no queueing and no kernel launch.  It is NOT an attainable
        # number and must never be quoted as an expectation.
        "latency_is_lower_bound": True,
        "by_component_j": rep["by_component_j"],
        "by_provenance_j": rep["by_provenance_j"],
        "provenance": "estimated",
    }
    if extra:
        row.update(extra)
    return row


def _infeasible(preset: ModelPreset, batch: int, arch: str, reason: str) -> dict[str, Any]:
    return {
        "model": preset.name,
        "params_b": preset.total_params_b,
        "params": preset.total_params,
        "batch": batch,
        "arch": arch,
        "seq_len": SEQ_LEN,
        "weight_bits": WEIGHT_BITS,
        "kv_bits": KV_BITS,
        "feasible": False,
        "infeasible_reason": reason,
        "energy_j_per_token": None,
        "latency_s_per_token": None,
        "tokens_per_s": None,
        "energy_pj_per_mac": None,
        "arithmetic_intensity_flop_per_byte": None,
        "by_component_j": {},
        "by_provenance_j": {},
        "provenance": "estimated",
    }


# --------------------------------------------------------------------------- #
# Roofline helpers
# --------------------------------------------------------------------------- #
def roofline_knee() -> dict[str, float]:
    """The reference machine's roofline knee, FLOP/byte.

    ``knee = peak_flops / dram_bandwidth``.  Below the knee a kernel is
    memory-bound; above it, compute-bound.  For decode this is the number that
    says "you cannot fix this with a faster ALU".
    """
    peak_flops = 2.0 * ACC["peak_macs_per_s"]
    knee = peak_flops / ACC["dram_bw_bytes_per_s"]
    return {
        "peak_flops_per_s": peak_flops,
        "peak_macs_per_s": ACC["peak_macs_per_s"],
        "dram_bw_bytes_per_s": ACC["dram_bw_bytes_per_s"],
        "knee_flop_per_byte": knee,
    }


def classify(ai: float, knee: float) -> str:
    if ai is None:
        return "n/a"
    if ai < knee / 4:
        return "deeply memory-bound"
    if ai < knee:
        return "memory-bound"
    return "compute-bound"


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def make_figures(rows: list[dict[str, Any]], outdir: str) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written: list[str] = []

    ok = [r for r in rows if r.get("feasible") and r.get("energy_j_per_token")]
    models = sorted({r["model"] for r in ok},
                    key=lambda m: next(r["params_b"] for r in ok if r["model"] == m))

    # Fig 1: energy per token vs model size, one panel per batch size.
    fig, axes = plt.subplots(1, len(BATCHES), figsize=(4.0 * len(BATCHES), 4.0),
                             sharey=True)
    styles = {
        "dram-fed-digital": dict(marker="o", ls="-"),
        "sram-resident-digital": dict(marker="s", ls="--"),
        "norn-hybrid": dict(marker="^", ls="-"),
        "norn-hybrid-full-analog": dict(marker="v", ls=":"),
        "dram-fed-digital-hbm3": dict(marker="D", ls="--"),
        "nvm-resident-digital": dict(marker="x", ls="-"),
    }
    for ax, b in zip(np.atleast_1d(axes), BATCHES):
        for arch in ALL_ARCHS:
            sel = [r for r in ok if r["arch"] == arch and r["batch"] == b]
            if not sel:
                continue
            sel.sort(key=lambda r: r["params_b"])
            ax.plot([r["params_b"] for r in sel],
                    [r["energy_j_per_token"] for r in sel],
                    label=arch, **styles[arch])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"batch = {b}")
        ax.set_xlabel("model parameters (B)")
        ax.grid(True, which="both", alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("estimated energy per token (J)")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle("Norn A1 roofline: estimated decode energy per token "
                 "(4-bit weights, seq=2048)")
    fig.tight_layout()
    p1 = os.path.join(outdir, "fig_energy_vs_size.png")
    fig.savefig(p1, dpi=130)
    plt.close(fig)
    written.append(p1)

    # Fig 2: analog/digital split for the Norn case, batch 1.
    norn = [r for r in ok if r["arch"] == "norn-hybrid" and r["batch"] == 1]
    norn.sort(key=lambda r: r["params_b"])
    if norn:
        analog = [r.get("analog_j", 0.0) for r in norn]
        digital = [r.get("digital_j", 0.0) for r in norn]
        x = np.arange(len(norn))
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(x, analog, label="analog (FFN crossbar: DAC+ADC+crossbar+TIA)")
        ax.bar(x, digital, bottom=analog, label="digital (attention, LM head, fp32 ops)")
        ax.set_xticks(x)
        ax.set_xticklabels([r["model"] for r in norn], rotation=15)
        ax.set_ylabel("estimated energy per token (J)")
        ax.set_yscale("log")
        ax.set_title("Norn hybrid: analog vs digital energy share, batch = 1")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_ylim(top=max(analog[i] + digital[i] for i in range(len(norn))) * 3.0)
        for xi, r in zip(x, norn):
            ax.annotate(f"{100*r.get('analog_frac',0):.1f}% analog",
                        (xi, r["energy_j_per_token"]), ha="center", va="bottom",
                        fontsize=8, fontweight="bold")
        fig.tight_layout()
        p2 = os.path.join(outdir, "fig_analog_digital_split.png")
        fig.savefig(p2, dpi=130)
        plt.close(fig)
        written.append(p2)

    # Fig 3: the tile-size tradeoff (ADR-007).  The quantified design decision.
    rows_list = [16, 32, 64, 128, 256, 512, 1024, 2048]
    tiles = [TileGeometry(rows=r, cols=128, adc_bits=6, dac_bits=4)
             for r in rows_list]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4))
    ax1.plot(rows_list, [t.energy_breakdown_j()["adc"] / t.devices * 1e15 for t in tiles],
             "o-", label="ADC (falls as 1/rows)")
    ax1.plot(rows_list,
             [(t.energy_breakdown_j()["crossbar"] + t.energy_breakdown_j()["tia"])
              / t.devices * 1e15 for t in tiles],
             "s-", label="crossbar + TIA (rises as RC grows)")
    ax1.plot(rows_list, [t.energy_per_mac_j() * 1e15 for t in tiles],
             "^-", color="black", lw=2, label="total")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xlabel("tile rows (cols fixed at 128)")
    ax1.set_ylabel("estimated energy per MAC (fJ)")
    ax1.set_title("Energy: ADC count falls, wire cost rises")
    ax1.axvline(526.3, ls=":", color="red", label="analytic minimum (526 rows)")
    ax1.legend(fontsize=7)
    ax1.grid(True, which="both", alpha=0.3)

    ax2.plot(rows_list, [t.read_latency_s() * 1e9 for t in tiles], "o-",
             label="read latency (RC + ADC)")
    ax2.plot(rows_list, [t.rc_settling_s * 1e9 for t in tiles], "s--",
             label="RC settling only (2.2RC)")
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xlabel("tile rows (cols fixed at 128)")
    ax2.set_ylabel("time (ns)")
    ax2.set_title("Latency: RC grows as rows^2")
    ax2.legend(fontsize=8)
    ax2.grid(True, which="both", alpha=0.3)
    fig.suptitle("Why 512 rows: converter energy falls with height, RC settling grows "
                 "as height^2")
    fig.tight_layout()
    p3 = os.path.join(outdir, "fig_tile_tradeoff.png")
    fig.savefig(p3, dpi=130)
    plt.close(fig)
    written.append(p3)

    return written


# --------------------------------------------------------------------------- #
# Sensitivity: the two knobs that decide the answer
# --------------------------------------------------------------------------- #
def sensitivity(preset_name: str = "llama-1.3b", batch: int = 1) -> dict[str, Any]:
    """Sweep the assumptions that actually move the verdict.

    ``nvm_read_factor`` -- NVM digital-read energy as a multiple of the SRAM bit
    energy.  This decides how expensive it is to keep attention digital.
    ``adc_bits``        -- converter resolution, which the Walden FoM makes
    exponential.  This decides whether the analog MATVEC is cheap at all.

    Everything else is held at the baseline configuration.  The output is a small
    grid so a reader can see how close the verdict is to flipping.
    """
    global NVM_READ_J_PER_BIT
    preset = MODEL_PRESETS[preset_name]
    work = decompose(preset)
    base_nvm = NVM_READ_J_PER_BIT
    rows: list[dict[str, Any]] = []

    # --- sweep 1: NVM read cost, at the baseline ADC resolution ------------ #
    for factor in (0.25, 0.5, 1.0, 2.0, 4.0):
        NVM_READ_J_PER_BIT = factor * ACC["sram_energy_j_per_bit"]
        n = norn_hybrid(preset, work, batch)
        c = nvm_resident_digital(preset, work, batch)
        rows.append({
            "sweep": "nvm_read_factor",
            "value": factor,
            "unit": "x SRAM bit energy",
            "norn_j": n["energy_j_per_token"],
            "nvm_digital_j": c["energy_j_per_token"],
            "crossbar_gain": c["energy_j_per_token"] / n["energy_j_per_token"],
        })
    NVM_READ_J_PER_BIT = base_nvm

    # --- sweep 2: ADC resolution, at the baseline NVM cost ----------------- #
    import norn.core.architecture as arch_mod
    orig_tile = DEFAULT_SYSTEM.chips[0].tile
    for bits in (3, 4, 5, 6, 7, 8):
        tile = TileGeometry(
            rows=orig_tile.rows, cols=orig_tile.cols,
            weight_bits=orig_tile.weight_bits, act_bits=orig_tile.act_bits,
            adc_bits=bits, dac_bits=orig_tile.dac_bits,
        )
        per_matvec = tile.energy_per_matvec_j()
        base_tile = orig_tile
        # Scale the analog energy by the ratio of MATVEC costs, holding the count
        # fixed (the map from layer to tiles does not depend on ADC bits).
        n = norn_hybrid(preset, work, batch)
        analog_base = n["analog_j"]
        analog_new = analog_base * (per_matvec / base_tile.energy_per_matvec_j())
        rows.append({
            "sweep": "adc_bits",
            "value": bits,
            "unit": "bits",
            "norn_j": n["energy_j_per_token"] - analog_base + analog_new,
            "nvm_digital_j": nvm_resident_digital(preset, work, batch)["energy_j_per_token"],
            "analog_pj_per_mac": analog_new / (n["analog_matvecs"] * (orig_tile.devices)) * 1e12,
        })
    return {
        "preset": preset_name,
        "batch": batch,
        "seq_len": SEQ_LEN,
        "note": ("cost-model sensitivity only; no new physics is solved here. "
                 "Sweep 2 rescales the analog term by the ratio of per-MATVEC "
                 "costs rather than re-tiling, so it isolates the converter "
                 "energy from the tiling decision."),
        "rows": rows,
    }


# --------------------------------------------------------------------------- #
# Sequence-length sweep
# --------------------------------------------------------------------------- #
#: Context lengths for the sweep.  `SEQ_LEN` above is the baseline; this explores
#: what happens when context grows, which is the one axis the main grid holds fixed.
SEQ_SWEEP: tuple[int, ...] = (256, 512, 1024, 2048, 4096, 8192, 16384)


def seq_sweep(preset_name: str, batch: int = 1) -> list[dict[str, Any]]:
    """Energy per token versus context length, for one preset.

    The KV cache read is linear in ``seq_len`` while every weight term is constant.
    At long enough context the decode loop becomes KV-bound rather than
    weight-bound, at which point weight residency stops helping and the project's
    premise stops applying.  This sweep finds that crossover.
    """
    global SEQ_LEN
    preset = MODEL_PRESETS[preset_name]
    base = SEQ_LEN
    out: list[dict[str, Any]] = []
    for seq in SEQ_SWEEP:
        SEQ_LEN = seq
        work = decompose(preset)
        hybrid = norn_hybrid(preset, work, batch)
        control = nvm_resident_digital(preset, work, batch)
        kv_bytes = work["kv_bytes"]
        kv_read_j = kv_bytes * 8 * ACC["sram_energy_j_per_bit"]
        total = hybrid["energy_j_per_token"]
        weight_read_j = work["weight_bytes"] * 8 * NVM_READ_J_PER_BIT
        out.append({
            "model": preset_name,
            "batch": batch,
            "seq_len": seq,
            "kv_bytes": kv_bytes,
            "kv_read_j_estimated": kv_read_j,
            "weight_read_j_estimated": weight_read_j,
            "norn_total_j_estimated": total,
            "kv_share_of_norn": kv_read_j / total if total else 0.0,
            "kv_over_weight_read": kv_read_j / weight_read_j if weight_read_j else 0.0,
            "nvm_digital_j": control["energy_j_per_token"],
            "crossbar_gain": control["energy_j_per_token"] / total if total else 0.0,
            "kv_fits_one_chip_sram": kv_bytes <= 32 * 1024 * 1024,
            "provenance": "estimated",
        })
    SEQ_LEN = base
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    os.makedirs(RAW, exist_ok=True)
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []

    for name, preset in MODEL_PRESETS.items():
        work = decompose(preset)
        for batch in BATCHES:
            rows.append(dram_fed_digital(preset, work, batch))
            rows.append(sram_resident_digital(preset, work, batch))
            rows.append(norn_hybrid(preset, work, batch))
            rows.append(norn_hybrid(preset, work, batch, arch="norn-hybrid-full-analog"))
            rows.append(dram_fed_digital(preset, work, batch,
                                         dram_j_per_bit=DRAM_J_PER_BIT_HBM3,
                                         arch="dram-fed-digital-hbm3"))
            rows.append(nvm_resident_digital(preset, work, batch))

    knee = roofline_knee()
    for r in rows:
        r["offset_vs_roofline_knee"] = (
            classify(r["arithmetic_intensity_flop_per_byte"], knee["knee_flop_per_byte"])
            if r.get("feasible") else "n/a"
        )

    payload = {
        "experiment": "a1-roofline",
        "provenance": "estimated",
        "note": ("All energies are ESTIMATES from published component figures "
                 "(Horowitz ISSCC 2014, Walden/Murmann ADC FoM) and the Norn tile "
                 "cost model. There is no power meter in this environment and no "
                 "measured silicon. Latency is a cycle-level model, not host "
                 "wall-clock."),
        "config": {
            "model_presets": {
                k: {
                    "layers": v.layers, "d_model": v.d_model, "d_ff": v.d_ff,
                    "n_heads": v.n_heads, "n_kv_heads": v.n_kv_heads,
                    "head_dim": v.head_dim, "vocab": v.vocab,
                    "tie_embeddings": v.tie_embeddings,
                    "total_params": v.total_params,
                } for k, v in MODEL_PRESETS.items()
            },
            "batches": list(BATCHES),
            "seq_len": SEQ_LEN,
            "weight_bits": WEIGHT_BITS,
            "kv_bits": KV_BITS,
            "reference_accelerator": ACC,
            "roofline_knee": knee,
            "norn_system": DEFAULT_SYSTEM.describe(),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "numpy": np.__version__,
            "host_wall_clock_s": None,  # filled below; never used as latency
        },
        "sensitivity": sensitivity("llama-1.3b", 1),
        "seq_sweep": [row for name in ("gpt2-125m", "llama-1.3b", "llama-7b")
                      for row in seq_sweep(name, 1)],
        "rows": rows,
    }

    jpath = os.path.join(RAW, "roofline.json")
    with open(jpath, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
    payload["environment"]["host_wall_clock_s"] = time.perf_counter() - t0
    with open(jpath, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=False)

    # CSV: flat, one row per (model, batch, arch).
    cpath = os.path.join(RAW, "roofline.csv")
    flat_keys = [
        "model", "params_b", "batch", "arch", "feasible", "infeasible_reason",
        "macs_per_token_workload", "bytes_moved_per_token",
        "arithmetic_intensity_flop_per_byte", "offset_vs_roofline_knee",
        "energy_j_per_token", "energy_pj_per_mac", "latency_s_per_token",
        "tokens_per_s", "analog_j", "digital_j", "analog_frac", "chips",
    ]
    with open(cpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=flat_keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in flat_keys})
    spath = os.path.join(RAW, "seq_sweep.csv")
    skeys = ["model", "batch", "seq_len", "kv_bytes", "kv_read_j_estimated",
             "norn_total_j_estimated", "kv_share_of_norn", "crossbar_gain",
             "kv_over_weight_read", "kv_fits_one_chip_sram"]
    with open(spath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=skeys, extrasaction="ignore")
        w.writeheader()
        for r in payload["seq_sweep"]:
            w.writerow(r)
    figs = make_figures(rows, RAW)

    # -- stdout summary ----------------------------------------------------- #
    print("=" * 100)
    print("NORN A1 ROOFLINE  (all energies ESTIMATED; no measured silicon)")
    print("=" * 100)
    print(f"reference accelerator: {ACC['peak_macs_per_s']/1e12:.0f} TMAC/s, "
          f"{ACC['dram_bw_bytes_per_s']/1e12:.0f} TB/s DRAM, "
          f"roofline knee {knee['knee_flop_per_byte']:.0f} FLOP/byte")
    print()
    hdr = (f"{'model':<12}{'batch':>6}{'arch':<24}{'J/token':>12}"
           f"{'pJ/MAC':>10}{'lat ms':>10}{'tok/s':>10}{'AI':>8}  {'regime'}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if not r.get("feasible"):
            print(f"{r['model']:<12}{r['batch']:>6}{r['arch']:<24}"
                  f"{'INFEASIBLE':>12}  {r['infeasible_reason']}")
            continue
        print(f"{r['model']:<12}{r['batch']:>6}{r['arch']:<24}"
              f"{r['energy_j_per_token']:>12.4e}"
              f"{r['energy_pj_per_mac']:>10.1f}"
              f"{r['latency_s_per_token']*1e3:>10.2f}"
              f"{r['tokens_per_s']:>10.1f}"
              f"{r['arithmetic_intensity_flop_per_byte']:>8.1f}  "
              f"{r['offset_vs_roofline_knee']}")
    print()

    # Headline comparisons.
    print("HEADLINE: norn-hybrid vs dram-fed-digital, energy per token")
    print(f"{'model':<12}{'batch':>6}{'dram-fed J':>14}{'norn J':>14}{'speedup':>10}")
    for name in MODEL_PRESETS:
        for batch in BATCHES:
            d = next((r for r in rows if r["model"] == name and r["batch"] == batch
                      and r["arch"] == "dram-fed-digital"), None)
            n = next((r for r in rows if r["model"] == name and r["batch"] == batch
                      and r["arch"] == "norn-hybrid"), None)
            if d and n and d["energy_j_per_token"] and n["energy_j_per_token"]:
                sp = d["energy_j_per_token"] / n["energy_j_per_token"]
                print(f"{name:<12}{batch:>6}{d['energy_j_per_token']:>14.4e}"
                      f"{n['energy_j_per_token']:>14.4e}{sp:>9.2f}x")
    print()
    print("CONTROL: does the analog crossbar itself buy anything?")
    print("  (nvm-resident-digital = same NVM residency, all-digital arithmetic)")
    print(f"{'model':<12}{'batch':>6}{'nvm-digital J':>15}{'norn-hybrid J':>15}"
          f"{'crossbar gain':>15}")
    for name in MODEL_PRESETS:
        for batch in BATCHES:
            c = next((r for r in rows if r["model"] == name and r["batch"] == batch
                      and r["arch"] == "nvm-resident-digital"), None)
            n = next((r for r in rows if r["model"] == name and r["batch"] == batch
                      and r["arch"] == "norn-hybrid"), None)
            if c and n and c.get("energy_j_per_token") and n.get("energy_j_per_token"):
                g = c["energy_j_per_token"] / n["energy_j_per_token"]
                print(f"{name:<12}{batch:>6}{c['energy_j_per_token']:>15.4e}"
                      f"{n['energy_j_per_token']:>15.4e}{g:>14.2f}x")
    print()
    print("Norn analog/digital split and machine size (batch 1)")
    for r in rows:
        if r["arch"] == "norn-hybrid" and r["batch"] == 1 and r.get("feasible"):
            print(f"  {r['model']:<12} analog {r['analog_j']:.3e} J "
                  f"({100*r['analog_frac']:.1f}%)  digital {r['digital_j']:.3e} J  "
                  f"chips={r['chips']:>3}  area={r['total_area_mm2']:.0f} mm^2 "
                  f"(ADC {r['adc_area_mm2']:.0f} mm^2)")
    print()
    print("SENSITIVITY (llama-1.3b, batch 1) -- how close is the verdict to flipping?")
    for sr in payload["sensitivity"]["rows"]:
        if sr["sweep"] == "nvm_read_factor":
            print(f"  NVM read = {sr['value']:>5}x SRAM bit: norn {sr['norn_j']:.3e} J, "
                  f"nvm-digital {sr['nvm_digital_j']:.3e} J, "
                  f"crossbar gain {sr['crossbar_gain']:.2f}x")
        else:
            print(f"  ADC {sr['value']} bits:              norn {sr['norn_j']:.3e} J, "
                  f"analog {sr['analog_pj_per_mac']:.3f} pJ/MAC")
    print()
    print("SEQUENCE-LENGTH SWEEP (batch 1) -- where decode becomes KV-bound, not"
          " weight-bound")
    print(f"  {'model':<12}{'seq':>7}{'KV MB':>9}{'KV share':>10}{'crossbar gain':>15}")
    for r in payload["seq_sweep"]:
        print(f"  {r['model']:<12}{r['seq_len']:>7}{r['kv_bytes']/1e6:>9.2f}"
              f"{100*r['kv_share_of_norn']:>9.1f}%{r['crossbar_gain']:>14.2f}x")
    print()
    print("wrote:")
    for p in [jpath, cpath, spath, *figs]:
        print(f"  {p}  ({os.path.getsize(p)} bytes)")
    print(f"script wall-clock (simulation time, NOT hardware latency): "
          f"{payload['environment']['host_wall_clock_s']:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
