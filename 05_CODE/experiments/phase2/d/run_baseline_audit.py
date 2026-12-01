#!/usr/bin/env python3
"""Phase 2 / D -- fair-baseline audit of the A1 roofline baselines.

What this does
--------------
Reproduces A1's accounting **exactly** (verified against
`experiments/a1/raw_data/roofline.json`, not against a description of it), then
applies four corrections one at a time so the effect of each is a number rather
than an opinion.  The question is not "is A1's model wrong" but "is the
*comparison* fair" -- same model, same batch, same MAC count, same residency
assumption, same NVM read cost -- and where it is not, by how much the verdict
moves.

The four corrections
--------------------
D1 ``attention_layers``
    A1's hybrid charges the digital attention projections for **one layer**, not
    ``layers``: `digital_weight_macs = sum(o*i for digital shapes) * batch`
    never multiplies by ``preset.layers``, while the MAC it *reports* and the
    tiles it *counts* both do.  For llama-1.3b this omits 5.69x of the
    attention-projection MACs; for llama-7b, 8.52x.  Correction: charge all
    layers.  Makes the hybrid cost more.

D2 ``embedding_is_lookup``
    A1 streams the whole ``vocab x d_model`` token-embedding matrix from DRAM /
    NVM every token and multiplies it, for the non-tied presets.  A real system
    reads ``d_model`` values for the token id.  The LM head is a real matmul and
    is kept.  Correction: drop the embedding matrix from streamed bytes and
    MACs.  Makes the two baselines cheaper, i.e. works against Norn.

D3 ``weight_read_per_step``
    A1 charges the hybrid's residual NVM weight read once per **token in the
    batch** (`* batch`) but the NVM-resident digital control once per **step**.
    Two different dataflows in one comparison.  Correction: one read per step for
    both, because both machines are weight-stationary.  This is the correction
    that removes A1's high-batch inversion.

D4 ``reported_macs``
    A1 reports ``macs_per_token_workload`` that is not the MAC count it charged
    (the hybrid's report includes padded-tile capacity in one version and
    excludes whole layers of attention in another).  Correction: report the real
    arithmetic, identical across architectures for the same (model, batch).

Each variant is written to the JSON with its own MAC count and per-component
energy, so a reader can check any single number against either A1 or this file.

Everything is ESTIMATED.  Nothing is measured.

Run:  cd /home/meth/norn && ./py experiments/phase2/d/run_baseline_audit.py
"""

from __future__ import annotations

import json
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
for _p in (_REPO, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import model as M  # noqa: E402
from norn.core.architecture import (  # noqa: E402
    DEFAULT_SYSTEM,
    MODEL_PRESETS,
    estimate_weight_bytes,
)

RAW = os.path.join(_HERE, "raw_data")
A1_JSON = os.path.join(_REPO, "experiments", "a1", "raw_data", "roofline.json")

MODELS: tuple[str, ...] = ("gpt2-125m", "llama-1.3b", "llama-7b")
BATCHES: tuple[int, ...] = (1, 8, 32, 128)

#: A1's ASSUMPTION-11: NVM sense-amp read at 2x the SRAM bit energy.
NVM_BIT_A1 = 2.0 * M.ACC["sram_energy_j_per_bit"]


# --------------------------------------------------------------------------- #
# A1's accounting, reproduced and parameterised
# --------------------------------------------------------------------------- #
def a1_variant(
    preset,
    batch: int,
    *,
    attention_layers: bool,
    embedding_is_lookup: bool,
    weight_read_per_step: bool,
) -> dict[str, dict]:
    """A1's three architectures, with each correction switchable.

    Returns ``{arch: {component: joules, "_dynamic_j": total, "_macs": n,
    "_latency_s": t, "_weight_bytes_read": b}}``.

    With all switches off this reproduces `run_roofline.py` to the last bit;
    ``verify_against_a1`` asserts that.
    """
    tile = DEFAULT_SYSTEM.chips[0].tile
    chip = DEFAULT_SYSTEM.chips[0]
    s = preset.layer_shapes()
    layers = preset.layers
    e_mac = M.ACC["mac_energy_j"]
    sram_b = M.ACC["sram_energy_j_per_bit"]

    ffn_macs = sum(s[k][0] * s[k][1] for k in ("gate_proj", "up_proj", "down_proj")) * layers
    attn_macs = sum(s[k][0] * s[k][1] for k in ("q_proj", "k_proj", "v_proj", "o_proj")) * layers
    lm_macs = s["lm_head"][0] * s["lm_head"][1]
    score = 2 * M.SEQ_LEN * preset.n_heads * preset.head_dim * layers

    # The matrices that are actually multiplied per token: every layer plus the
    # LM head.  For a tied-embedding model the LM head *is* the embedding matrix,
    # so it is streamed and multiplied once -- adding `embedding_params` on top
    # would double-count it.  For an untied model the embedding table is read as
    # a lookup (corrected) or streamed as a matmul (A1's convention).
    matmul_params = ffn_macs + attn_macs + lm_macs
    if embedding_is_lookup:
        macs_per_token_all = matmul_params + score
        streamed_params = matmul_params
    else:
        extra = 0 if preset.tie_embeddings else preset.embedding_params
        macs_per_token_all = matmul_params + extra + score
        streamed_params = preset.total_params
    weight_bytes_all = estimate_weight_bytes(streamed_params, M.WEIGHT_BITS)
    del matmul_params, streamed_params
    from norn.core.architecture import estimate_kv_cache_bytes
    kv_bytes = float(estimate_kv_cache_bytes(preset, M.SEQ_LEN, 1, M.KV_BITS))

    act_bytes = 8.0 * preset.d_model * layers * batch
    ctrl = M.fp32_energy_j(M.fp32_op_count(preset) * batch)

    # --- DRAM-fed ---------------------------------------------------------- #
    dram_variants = {}
    for arch, e_bit in (
        ("dram-fed-digital", M.DRAM_J_PER_BIT_CONSERVATIVE),
        ("dram-fed-digital-hbm3", M.DRAM_J_PER_BIT_HBM3),
    ):
        macs = macs_per_token_all * batch
        total_bytes = weight_bytes_all + kv_bytes * batch + act_bytes
        dram_variants[arch] = {
            "dram_weight_stream": weight_bytes_all * 8 * e_bit,
            "dram_kv_stream": kv_bytes * batch * 8 * e_bit,
            "digital_mac": macs * e_mac,
            "digital_sram_activation": act_bytes * 8 * sram_b,
            "controller": ctrl,
            "_dynamic_j": (
                weight_bytes_all * 8 * e_bit
                + kv_bytes * batch * 8 * e_bit
                + macs * e_mac
                + act_bytes * 8 * sram_b
                + ctrl
            ),
            "_macs": macs,
            "_latency_s": max(total_bytes / M.ACC["dram_bw_bytes_per_s"],
                              macs / M.ACC["peak_macs_per_s"]),
            "_weight_bytes_read": weight_bytes_all,
        }

    # --- NVM-resident digital --------------------------------------------- #
    macs = macs_per_token_all * batch
    reps = 1 if weight_read_per_step else 1  # A1 charges the control once
    nvm_j = weight_bytes_all * 8 * NVM_BIT_A1
    nvm_variant = {
        "lora_memory_nvm_read": nvm_j,
        "digital_mac": macs * e_mac,
        "digital_sram_kv": kv_bytes * batch * 8 * sram_b,
        "digital_sram_activation": act_bytes * 8 * sram_b,
        "controller": ctrl,
        "_dynamic_j": (nvm_j + macs * e_mac + kv_bytes * batch * 8 * sram_b
                       + act_bytes * 8 * sram_b + ctrl),
        "_macs": macs,
        "_latency_s": layers * max(
            (weight_bytes_all / layers) / M.ACC["sram_bw_bytes_per_s"],
            (macs / layers) / M.ACC["peak_macs_per_s"],
        ),
        "_weight_bytes_read": weight_bytes_all,
        "_reps": reps,
    }

    # --- Norn hybrid ------------------------------------------------------- #
    analog_names = ("gate_proj", "up_proj", "down_proj")
    per_layer_tiles = 0
    per_layer_analog_macs = 0
    for name in analog_names:
        out_f, in_f = s[name]
        per_layer_tiles += (math.ceil(in_f / tile.rows) * math.ceil(out_f / tile.cols))
        per_layer_analog_macs += out_f * in_f * batch
    analog_matvecs = layers * per_layer_tiles * batch
    parts = tile.energy_breakdown_j()
    analog_j = analog_matvecs * sum(parts.values())

    digital_shapes = [s[n] for n in
                      ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                       "up_proj", "down_proj", "lm_head")
                      if n not in analog_names]
    # A1: sum of one layer's projections, times batch.  Corrected: times layers.
    layer_mult = layers if attention_layers else 1
    digital_layer_macs = sum(o * i for o, i in digital_shapes if
                             (o, i) not in [s["lm_head"]])
    digital_weight_macs = digital_layer_macs * layer_mult * batch + s["lm_head"][0] * s["lm_head"][1] * batch
    digital_bytes = (digital_layer_macs * layer_mult + s["lm_head"][0] * s["lm_head"][1]) \
        * M.WEIGHT_BITS / 8.0
    if not weight_read_per_step:
        digital_bytes *= batch
    score_macs = score * batch
    n_chips = max(1, int(math.ceil(
        estimate_weight_bytes(preset.total_params, M.WEIGHT_BITS)
        / chip.weight_capacity_bytes)))
    noc_bytes = batch * 8.0 * preset.d_model * layers * 2
    hybrid_components = {
        "dac": analog_matvecs * parts["dac"],
        "adc": analog_matvecs * parts["adc"],
        "crossbar": analog_matvecs * parts["crossbar"],
        "tia": analog_matvecs * parts["tia"],
        "digital_mac_offcrossbar": digital_weight_macs * e_mac,
        "digital_mac_attention_scores": score_macs * e_mac,
        "digital_sram_nvm_read": digital_bytes * 8 * NVM_BIT_A1,
        "digital_sram_kv": kv_bytes * batch * 8 * sram_b,
        "controller": ctrl,
        "serdes": noc_bytes * 8 * DEFAULT_SYSTEM.link_energy_j_per_bit,
    }
    passes = math.ceil(per_layer_tiles * batch / max(1, n_chips * chip.n_tiles))
    analog_latency = layers * passes * tile.read_latency_s()
    dig_macs_per_layer = (digital_weight_macs + score_macs) / layers
    dig_bytes_per_layer = digital_bytes / layers
    digital_latency = layers * max(dig_macs_per_layer / M.ACC["peak_macs_per_s"],
                                   dig_bytes_per_layer / M.ACC["sram_bw_bytes_per_s"])
    hybrid_variant = {
        **hybrid_components,
        "_dynamic_j": sum(hybrid_components.values()),
        "_macs": ffn_macs * batch + digital_weight_macs + score_macs,
        "_latency_s": analog_latency + digital_latency,
        "_weight_bytes_read": digital_bytes,
        "_analog_j": analog_j,
        "_chips": n_chips,
        "_digital_weight_macs_charged": digital_weight_macs,
        "_digital_weight_macs_owed": (attn_macs + s["lm_head"][0] * s["lm_head"][1]) * batch,
    }
    out = {**dram_variants, "nvm-resident-digital": nvm_variant, "norn-hybrid": hybrid_variant}
    out["_meta"] = {
        "macs_per_token_true": float(ffn_macs + attn_macs + lm_macs + score),
        "ffn_macs_per_token": float(ffn_macs),
        "attn_proj_macs_per_token": float(attn_macs),
        "lm_head_macs_per_token": float(lm_macs),
        "score_macs_per_token": float(score),
        "embedding_params": float(preset.embedding_params),
        "embedding_in_streamed_bytes": not embedding_is_lookup,
        "weight_bytes_streamed_per_token": weight_bytes_all,
    }
    return out


def verify_against_a1(a1_rows: list[dict]) -> dict:
    """Assert this file reproduces A1 when all correction switches are off."""
    checks = []
    worst = 0.0
    for name in MODELS:
        preset = MODEL_PRESETS[name]
        for batch in BATCHES:
            got = a1_variant(preset, batch, attention_layers=False,
                             embedding_is_lookup=False, weight_read_per_step=False)
            for arch in ("dram-fed-digital", "dram-fed-digital-hbm3",
                         "nvm-resident-digital", "norn-hybrid"):
                ref = next(r for r in a1_rows
                           if r["model"] == name and r["batch"] == batch
                           and r["arch"] == arch)
                rel = abs(got[arch]["_dynamic_j"] - ref["energy_j_per_token"]) / ref["energy_j_per_token"]
                rel_t = abs(got[arch]["_latency_s"] - ref["latency_s_per_token"]) / ref["latency_s_per_token"]
                worst = max(worst, rel, rel_t)
                checks.append({
                    "model": name, "batch": batch, "arch": arch,
                    "a1_energy_j": ref["energy_j_per_token"],
                    "reproduced_energy_j": got[arch]["_dynamic_j"],
                    "rel_error": rel,
                    "a1_latency_s": ref["latency_s_per_token"],
                    "reproduced_latency_s": got[arch]["_latency_s"],
                    "latency_rel_error": rel_t,
                })
    return {
        "n_checks": len(checks),
        "max_relative_error_energy": worst,
        "reproduces_a1": worst < 1e-12,
        "checks": checks,
    }


# --------------------------------------------------------------------------- #
# Correction ablation
# --------------------------------------------------------------------------- #
VARIANTS: tuple[dict, ...] = (
    {"id": "a1_as_published", "attention_layers": False,
     "embedding_is_lookup": False, "weight_read_per_step": False,
     "description": "A1 exactly: attention charged for one layer, embedding streamed, "
                    "hybrid NVM read repeated per token."},
    {"id": "D1_attention_layers", "attention_layers": True,
     "embedding_is_lookup": False, "weight_read_per_step": False,
     "description": "charge the attention projections for all layers."},
    {"id": "D1+D2", "attention_layers": True,
     "embedding_is_lookup": True, "weight_read_per_step": False,
     "description": "plus the embedding matrix is a lookup, not a streamed matmul."},
    {"id": "D1+D2+D3", "attention_layers": True,
     "embedding_is_lookup": True, "weight_read_per_step": True,
     "description": "plus one NVM weight read per decode step for both machines "
                    "(equal dataflow). This is this audit's fair baseline."},
)


def run_ablation() -> list[dict]:
    rows: list[dict] = []
    for v in VARIANTS:
        for name in MODELS:
            preset = MODEL_PRESETS[name]
            for batch in BATCHES:
                got = a1_variant(
                    preset, batch,
                    attention_layers=v["attention_layers"],
                    embedding_is_lookup=v["embedding_is_lookup"],
                    weight_read_per_step=v["weight_read_per_step"],
                )
                e = {a: got[a]["_dynamic_j"] for a in M.ARCHS}
                rows.append({
                    "variant": v["id"],
                    "variant_description": v["description"],
                    "model": name,
                    "batch": batch,
                    "dram_fed_j_per_step": e["dram-fed-digital"],
                    "dram_fed_hbm3_j_per_step": e["dram-fed-digital-hbm3"],
                    "nvm_resident_j_per_step": e["nvm-resident-digital"],
                    "norn_hybrid_j_per_step": e["norn-hybrid"],
                    "norn_vs_dram": e["dram-fed-digital"] / e["norn-hybrid"],
                    "norn_vs_dram_hbm3": e["dram-fed-digital-hbm3"] / e["norn-hybrid"],
                    "norn_vs_nvm_digital": e["nvm-resident-digital"] / e["norn-hybrid"],
                    "nvm_vs_dram": e["dram-fed-digital"] / e["nvm-resident-digital"],
                    "macs_charged": {
                        "dram_fed": got["dram-fed-digital"]["_macs"],
                        "nvm_resident": got["nvm-resident-digital"]["_macs"],
                        "norn_hybrid": got["norn-hybrid"]["_macs"],
                    },
                    "macs_identical_across_archs": len({
                        round(got[a]["_macs"], 6) for a in M.ARCHS
                    }) == 1,
                    "hybrid_digital_weight_macs_charged":
                        got["norn-hybrid"]["_digital_weight_macs_charged"],
                    "hybrid_digital_weight_macs_owed":
                        got["norn-hybrid"]["_digital_weight_macs_owed"],
                    "components_j": {
                        a: {k: v2 for k, v2 in got[a].items() if not k.startswith("_")}
                        for a in M.ARCHS
                    },
                    "latency_s_per_step": {a: got[a]["_latency_s"] for a in M.ARCHS},
                    "provenance": "estimated",
                })
    return rows


# --------------------------------------------------------------------------- #
# MAC-count arithmetic audit
# --------------------------------------------------------------------------- #
def mac_arithmetic() -> list[dict]:
    """Independently add up the MACs each architecture must perform."""
    out: list[dict] = []
    for name in MODELS:
        preset = MODEL_PRESETS[name]
        s = preset.layer_shapes()
        ffn = sum(s[k][0] * s[k][1] for k in ("gate_proj", "up_proj", "down_proj")) * preset.layers
        attn = sum(s[k][0] * s[k][1] for k in ("q_proj", "k_proj", "v_proj", "o_proj")) * preset.layers
        lm = s["lm_head"][0] * s["lm_head"][1]
        emb = preset.embedding_params
        score = 2 * M.SEQ_LEN * preset.n_heads * preset.head_dim * preset.layers
        out.append({
            "model": name,
            "layers": preset.layers,
            "total_params": preset.total_params,
            "embedding_params": emb,
            "lm_head_params": lm,
            "tie_embeddings": preset.tie_embeddings,
            "ffn_macs_per_token": ffn,
            "attention_projection_macs_per_token": attn,
            "lm_head_macs_per_token": lm,
            "attention_score_macs_per_token": score,
            "linear_layer_macs_per_token": ffn + attn + lm,
            "sum_check_layers_x_layers_plus_head":
                preset.layers * (
                    sum(s[k][0] * s[k][1] for k in
                        ("q_proj", "k_proj", "v_proj", "o_proj",
                         "gate_proj", "up_proj", "down_proj"))
                ) + lm,
            "embedding_is_a_lookup": True,
            "embedding_share_of_streamed_bytes_if_naive":
                emb / (preset.layers * (
                    sum(s[k][0] * s[k][1] for k in
                        ("q_proj", "k_proj", "v_proj", "o_proj",
                         "gate_proj", "up_proj", "down_proj")))) if not preset.tie_embeddings else 0.0,
        })
    return out


def main() -> int:
    os.makedirs(RAW, exist_ok=True)
    a1 = json.load(open(A1_JSON))
    a1_rows = a1["rows"]

    repro = verify_against_a1(a1_rows)
    ablation = run_ablation()
    macs = mac_arithmetic()

    # -- the verdict table at the fair baseline ------------------------------ #
    fair = [r for r in ablation if r["variant"] == "D1+D2+D3"]
    published = [r for r in ablation if r["variant"] == "a1_as_published"]

    def _find(rows, model, batch):
        return next(r for r in rows if r["model"] == model and r["batch"] == batch)

    flip_table = []
    for name in MODELS:
        for batch in BATCHES:
            a = _find(published, name, batch)
            b = _find(fair, name, batch)
            flip_table.append({
                "model": name,
                "batch": batch,
                "norn_vs_nvm_digital_a1": a["norn_vs_nvm_digital"],
                "norn_vs_nvm_digital_fair": b["norn_vs_nvm_digital"],
                "change_factor": b["norn_vs_nvm_digital"] / a["norn_vs_nvm_digital"],
                "a1_says_crossbar_loses": a["norn_vs_nvm_digital"] < 1.0,
                "fair_says_crossbar_loses": b["norn_vs_nvm_digital"] < 1.0,
                "verdict_changed": (a["norn_vs_nvm_digital"] < 1.0)
                                   != (b["norn_vs_nvm_digital"] < 1.0),
            })

    payload = {
        "experiment": "phase2-d-baseline-audit",
        "provenance": M.provenance_block(),
        "schema": {
            "j_per_step": "J per decode step; at batch=1 this equals J per token",
            "fair_baseline_variant": "D1+D2+D3",
            "macs_identical_across_archs": "true when the three architectures are "
                                           "charged the same integer MAC count for a "
                                           "(model, batch)",
        },
        "reproduction_of_a1": repro,
        "variants": VARIANTS,
        "ablation": ablation,
        "verdict_change_table": flip_table,
        "mac_arithmetic": macs,
        "findings": [],
    }

    # -- findings, each a number -------------------------------------------- #
    f = payload["findings"]
    f.append({
        "id": "B1",
        "severity": "HIGH",
        "finding": "A1's hybrid charges the digital attention projections for one "
                   "layer instead of all layers.",
        "evidence": [
            {
                "model": name,
                "layers": MODEL_PRESETS[name].layers,
                "charged": _find(published, name, 1)["hybrid_digital_weight_macs_charged"],
                "owed": _find(published, name, 1)["hybrid_digital_weight_macs_owed"],
                "undercount_factor":
                    _find(published, name, 1)["hybrid_digital_weight_macs_owed"]
                    / _find(published, name, 1)["hybrid_digital_weight_macs_charged"],
            }
            for name in MODELS
        ],
        "effect": "understates the hybrid's digital MAC and NVM-read energy; flatters Norn",
    })
    f.append({
        "id": "B2",
        "severity": "MEDIUM",
        "finding": "A1 streams the token-embedding matrix and charges a matmul on it "
                   "for the untied presets. It is a lookup, not a matmul.",
        "evidence": [
            {
                "model": m["model"],
                "tie_embeddings": m["tie_embeddings"],
                "embedding_params": m["embedding_params"],
                "embedding_as_share_of_streamed_weights":
                    m["embedding_share_of_streamed_bytes_if_naive"],
            }
            for m in macs
        ],
        "effect": "overstates both digital baselines; flatters Norn, most at 125M",
    })
    f.append({
        "id": "B3",
        "severity": "HIGH",
        "finding": "A1 applies two different dataflow conventions to the two NVM "
                   "machines: the hybrid re-reads its residual weights once per "
                   "token in the batch, the digital control reads once per step.",
        "evidence": [
            {
                "model": name,
                "batch": batch,
                "a1_hybrid_vs_control": _find(published, name, batch)["norn_vs_nvm_digital"],
                "equal_dataflow_hybrid_vs_control": _find(fair, name, batch)["norn_vs_nvm_digital"],
            }
            for name in MODELS for batch in BATCHES
        ],
        "effect": "creates the 'crossbar loses at high batch' result; removing the "
                  "mismatch removes the inversion",
    })
    f.append({
        "id": "B4",
        "severity": "INFO",
        "finding": "MAC counts are NOT identical across architectures in A1: the "
                   "hybrid omits attention projections for layers 2..L and reports a "
                   "padded-tile-derived figure in some rows.",
        "evidence": [
            {
                "model": name, "batch": batch,
                "identical_in_fair_variant":
                    _find(fair, name, batch)["macs_identical_across_archs"],
                "macs_fair": _find(fair, name, batch)["macs_charged"],
            }
            for name in MODELS for batch in BATCHES
        ],
        "effect": "the comparison protocol requires equal MACs; the fair variant "
                  "enforces it by construction",
    })
    f.append({
        "id": "B5",
        "severity": "INFO",
        "finding": "DRAM-fed baseline is given both a 20 pJ/bit and a 5 pJ/bit "
                   "(HBM3-class) variant, so the DRAM constant is bracketed rather "
                   "than assumed.",
        "evidence": [
            {
                "model": name, "batch": batch,
                "dram_20pj_j_per_step": _find(fair, name, batch)["dram_fed_j_per_step"],
                "dram_5pj_j_per_step": _find(fair, name, batch)["dram_fed_hbm3_j_per_step"],
                "ratio": _find(fair, name, batch)["dram_fed_j_per_step"]
                         / _find(fair, name, batch)["dram_fed_hbm3_j_per_step"],
            }
            for name in MODELS for batch in (1, 128)
        ],
        "effect": "fair: the conservative 20 pJ/bit flatters Norn by ~4x, and the "
                  "HBM3 variant is reported so the reader sees both",
    })
    f.append({
        "id": "B6",
        "severity": "HIGH",
        "finding": "The NVM-resident digital control is given the SAME NVM read "
                   "energy as the hybrid's residual digital weights, but applied "
                   "under a different dataflow (see B3). After correction the "
                   "constant is genuinely shared.",
        "evidence": {
            "nvm_bit_energy_j": NVM_BIT_A1,
            "multiple_of_sram": NVM_BIT_A1 / M.ACC["sram_energy_j_per_bit"],
            "shared_by_both_nvm_architectures": True,
        },
        "effect": "fair after D3; this is the constant swept in run_nvm_sensitivity.py",
    })

    out = os.path.join(RAW, "baseline_audit.json")
    with open(out, "w") as fp:
        json.dump(payload, fp, indent=2)

    # -- stdout -------------------------------------------------------------- #
    print("=" * 104)
    print("PHASE 2 / D  --  FAIR-BASELINE AUDIT OF THE A1 ROOFLINE   (all energies ESTIMATED)")
    print("=" * 104)
    print()
    print(f"A1 reproduction: {repro['n_checks']} (model, batch, arch) triples, "
          f"max relative error {repro['max_relative_error_energy']:.3e} -> "
          f"{'REPRODUCED' if repro['reproduces_a1'] else 'MISMATCH'}")
    print()
    print("Effect of each correction on the crossbar-vs-NVM-digital ratio (>1 = crossbar wins)")
    print(f"{'model':<12}{'batch':>6}{'A1':>10}{'+D1':>10}{'+D1+D2':>10}"
          f"{'+D1+D2+D3':>12}{'change':>10}")
    for name in MODELS:
        for batch in BATCHES:
            vals = [_find([r for r in ablation if r["variant"] == v["id"]], name, batch)
                    ["norn_vs_nvm_digital"] for v in VARIANTS]
            print(f"{name:<12}{batch:>6}" + "".join(f"{v:>10.2f}" for v in vals[:3])
                  + f"{vals[3]:>12.2f}{vals[3]/vals[0]:>9.2f}x")
    print()
    changed = [r for r in flip_table if r["verdict_changed"]]
    print(f"Verdicts that change sign between A1 and the fair baseline: {len(changed)}"
          f" of {len(flip_table)}")
    for r in changed:
        print(f"    {r['model']:<12} batch {r['batch']:>3}: "
              f"{r['norn_vs_nvm_digital_a1']:.2f}x -> "
              f"{r['norn_vs_nvm_digital_fair']:.2f}x")
    print()
    print("MAC counts, fair variant (must be identical across architectures):")
    for r in fair:
        print(f"    {r['model']:<12} batch {r['batch']:>3}: "
              f"dram={r['macs_charged']['dram_fed']:.4g} "
              f"nvm={r['macs_charged']['nvm_resident']:.4g} "
              f"hybrid={r['macs_charged']['norn_hybrid']:.4g} "
              f"identical={r['macs_identical_across_archs']}")
    print()
    print(f"wrote {out}  ({os.path.getsize(out)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
