#!/usr/bin/env python3
"""Agent 3 — GATE 2: can a shared ADC bank deliver >=10 tokens/s at 7B, batch 1?

Pure python/numpy discrete-event model of the column readout pipeline.
NO torch, NO model loading, NO scripts/common.py. Peak RSS < 100 MB.

--------------------------------------------------------------------------
THE QUESTION, STATED CORRECTLY
--------------------------------------------------------------------------
Phase 2 showed 1 ADC per 64 columns cuts converter area and static bias 64x
"for 64x read latency" at identical dynamic energy per MAC. Gate 2 asks
whether that latency is affordable at 10 tokens/s on 7B batch 1.

The "x64 latency" framing is wrong in one specific, decisive way: it prices
sharing per-TILE, but a token requires ~66,000 independent tile matvecs.
Those tiles are not serialised with each other; they are parallel hardware.
What matters is whether the *token* critical path exceeds 100 ms.

MODEL
-----
One tile (tile_rows x tile_cols cells) has a bank of
    A = ceil(tile_cols / R)                      converters
so a matvec needs G = ceil(tile_cols/A) readout groups.

Per group the array must settle (t_settle) and the bank must convert+mux
(t_conv + t_mux). These are different resources, so a 3-stage pipeline

        settle(g) | convert(g-1) | mux(g-2)

gives period p = max(t_settle, t_conv+t_mux) and makespan
        cycles = t_settle + (t_conv+t_mux) + (G-1)*p + accum
vs the naive no-overlap
        naive  = G*(t_settle + t_conv + t_mux) + accum

CONSERVATION LAW (holds by construction, checked in tests)
----------------------------------------------------------
    total conversions per token = (weight cells read per token / tile_rows)
    total converter-seconds     = conversions * t_conv        <-- independent of R

Sharing R can only change *how many converters run in parallel*, never the
total converter work. Therefore the minimum converter count for a token rate
is a conservation bound, not an R argument:

    N_adc_min = (cells/token / tile_rows) * t_conv * target_tok_s

The sweep shows where the pipeline achieves that bound and where it does not.

PROVENANCE: all timing/power constants are ASSUMED (no silicon exists for
this design). Everything derived from them is SIMULATED.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

# --------------------------------------------------------------------------
# reference chip geometry, anchored to 08_ENERGY_AUDIT.md §5
# --------------------------------------------------------------------------
ARRAY_ROWS_MAX = 512                    # rows driven in one analog pass
TILES_PER_CHIP = 400                    # 512x512 subarray-tiles per die
TILE_SIDE = 512
CELLS_PER_TILE = TILE_SIDE * TILE_SIDE
CELLS_PER_CHIP = TILES_PER_CHIP * CELLS_PER_TILE      # 1.049e8 weight cells
COLUMNS_PER_CHIP = TILES_PER_CHIP * TILE_SIDE         # 204,800 converters at R=1

ADC_STATIC_W = 50e-6                    # 50 uW/converter
ADC_AREA_MM2 = 0.0015                   # ~1500 um^2 per 8-bit SAR
DIE_AREA_MM2 = 800.0                    # reticle-limit die

GATE_TARGET_TOK_S = 10.0
GATE_BUDGET_MS = 1000.0 / GATE_TARGET_TOK_S

# A column-mux tree that selects 1 of R columns into one converter is a real
# circuit, not a free parameter. A single-stage switched mux tops out around
# 256:1 before switch resistance and parasitic capacitance make the settling
# time in t_settle unachievable. Beyond that a hierarchical (tree) mux is
# required, which adds its own settling per level -- not modeled here.
MUX_PRACTICAL_MAX = 256

CONFIG_PROVENANCE = {
    "t_settle_ns": "ASSUMED - column-line settling after row drive on a 512-row "
                   "crossbar. Base 200 ns; swept 50/200/500/2000 ns.",
    "t_conv_ns": "ASSUMED - 8-bit SAR conversion. Base 20 ns (~50 MS/s); "
                 "swept 2/5/10/20 ns as instructed (FoM 10-50 fJ/conv-step, "
                 "12_REPRODUCIBILITY E2/E3). t_conv=2 ns is a 500 MS/s SAR, "
                 "optimistic; it is included because the task specifies it.",
    "t_mux_ns": "ASSUMED - group mux/select + handshake, 5 ns",
    "clock_ghz": "ASSUMED - swept 0.5/1/2 GHz. Note: settle and conversion are "
                 "analog times in ns; the clock only scales the digital accum term, "
                 "so cycles/op is a digital-control count.",
    "adc_static_w": "ASSUMED - 50 uW/converter (12_REPRODUCIBILITY E7, "
                    "08_ENERGY_AUDIT §5)",
    "adc_area_mm2": "ASSUMED - 1500 um^2 per 8-bit SAR",
    "cells_per_chip": "ESTIMATED - 400 tiles x 512x512 (08_ENERGY_AUDIT §5)",
    "die_area_mm2": "ASSUMED - 800 mm^2 for the area-share comparison",
    "cycles_accum": "ASSUMED - post-pass sample/accumulate handshake, 4 digital cycles/row-pass",
    "N_TILES": "design parameter - concurrent tile matvecs (clamped to physical tiles "
               "and to the largest barrier stage)",
    "mux_fanin_max": "ASSUMED - 256:1 single-stage column mux; larger R needs a "
                     "hierarchical mux tree whose extra settling is NOT modeled",
    "digital_macs_per_cycle_per_chip": "ASSUMED - 2048 INT8 MAC/cycle/die, "
                                       "digital-fallback comparison only",
}

MODELS = {
    "Qwen2.5-0.5B": {"d_model": 896, "d_ff": 4864, "layers": 24},
    "Llama-2-7B": {"d_model": 4096, "d_ff": 11008, "layers": 32},
    "Llama-2-13B": {"d_model": 5120, "d_ff": 13824, "layers": 40},
    "100B-class": {"d_model": 8192, "d_ff": 28672, "layers": 80},
}


def ffn_params(cfg):
    """INT4 weight cells in the FFN = layers*3*d*d_ff."""
    return cfg["layers"] * 3 * cfg["d_model"] * cfg["d_ff"]


def chips_for(cfg):
    return int(math.ceil(ffn_params(cfg) / float(CELLS_PER_CHIP)))


def ffn_ops(cfg):
    """(in_dim, out_dim) per FFN matmul for one token: gate, up, down x layers."""
    d, dff, L = cfg["d_model"], cfg["d_ff"], cfg["layers"]
    ops = []
    for _ in range(L):
        ops.append((d, dff))
        ops.append((d, dff))
        ops.append((dff, d))
    return ops


def tiles_per_op(in_dim, out_dim, tile_rows, tile_cols):
    return int(math.ceil(in_dim / tile_rows)) * int(math.ceil(out_dim / tile_cols))


def ffn_stage_tiles(cfg, tile_rows, tile_cols):
    """[(n_tiles, label), ...] for one token, with gate||up fused.

    Within a layer gate and up take the SAME input x, so their tiles are
    mutually independent and run concurrently. `down` needs silu(gate)*up, so
    it is a hard barrier after them; the next layer follows `down`.
    => 2 barriers per layer, not 3. Treating the three ops as three separate
    barriers overstates the token critical path by 3/2.

    Returns (stages, total_tiles).
    """
    d, dff, L = cfg["d_model"], cfg["d_ff"], cfg["layers"]
    gate_up = 2 * tiles_per_op(d, dff, tile_rows, tile_cols)
    down = tiles_per_op(dff, d, tile_rows, tile_cols)
    stages = []
    for _ in range(L):
        stages.append((gate_up, "gate+up"))
        stages.append((down, "down"))
    # total tiles includes EVERY layer; gate_up+down is only one layer
    return stages, L * (gate_up + down)


def adc_per_tile(tile_cols, R):
    return max(1, int(math.ceil(tile_cols / R)))


def tiles_per_chip(tile_rows, tile_cols):
    return CELLS_PER_CHIP / float(tile_rows * tile_cols)


# --------------------------------------------------------------------------
# TASK 1 — the scheduler
# --------------------------------------------------------------------------
def tile_makespan(n_rows, n_cols, n_adc, t_settle, t_conv, t_mux, cycles_accum,
                  settle_mode="per_group"):
    """Cycles to complete one tile matvec with a 3-stage pipeline.

        settle(g) | convert(g-1) | mux(g-2),   n_groups = ceil(n_cols/n_adc)

    Returns (cycles, naive_cycles, stall_cycles, adc_busy_cycles).

    settle_mode="per_group"  (CONTRACT §8 reading, the CONSERVATIVE one)
        The mux decides which column group is driven, so each group pays its
        own column-line settling. The bank converts group g-1 while group g
        settles, so the period is p = max(t_settle, t_conv+t_mux):
            cycles = t_settle + (t_conv+t_mux) + (G-1)*p + accum
            naive  = G*(t_settle + t_conv + t_mux) + accum

    settle_mode="per_activation"  (a real column-mux crossbar, the OPTIMISTIC one)
        All n_cols columns are driven by the same row activation and therefore
        settle in PARALLEL, once. Only the ADC bank is shared, so the mux
        sweep alone is serial:
            cycles = t_settle + G*(t_conv + t_mux) + accum
            naive  = t_settle + G*(t_conv + t_mux) + accum   (== cycles)

        With this topology there is nothing to pipeline: settling is not
        repeated per group, so pipelining buys exactly 1.0x. That is a result,
        not a modelling gap.

    adc_busy = G*(t_conv+t_mux) in both modes: the converter-seconds actually
    consumed. It is INDEPENDENT of the settle model, which is the point --
    sharing cannot change total converter work, only its parallelism.
    stall = cycles - adc_busy.

    G == 1 (no sharing pressure) gives t_settle + t_conv + t_mux + accum in
    both modes, identical to naive: pipelining has nothing to overlap.
    """
    n_adc = max(1, int(n_adc))
    n_cols = max(1, int(n_cols))
    n_groups = int(math.ceil(n_cols / n_adc))

    row_passes = max(1, int(math.ceil(n_rows / float(ARRAY_ROWS_MAX))))
    accum = cycles_accum * row_passes

    bank_stage = t_conv + t_mux
    adc_busy = n_groups * bank_stage

    if settle_mode == "per_activation":
        cycles = t_settle + adc_busy + accum
        naive = cycles
    elif settle_mode == "per_group":
        period = max(t_settle, bank_stage)
        cycles = t_settle + bank_stage + (n_groups - 1) * period + accum
        naive = n_groups * (t_settle + t_conv + t_mux) + accum
    else:
        raise ValueError("settle_mode must be 'per_group' or 'per_activation'")

    stall = cycles - adc_busy
    return float(cycles), float(naive), float(stall), float(adc_busy)


def contract_formula_cycles(n_cols, n_adc, t_settle, t_conv, t_mux, cycles_accum):
    """Literal CONTRACT §8 expression, kept for reconciliation only:
       t_settle + G*max(t_conv,t_mux) + 2*max(t_conv,t_mux) + cycles_accum
    Differs from tile_makespan by at most one period."""
    G = int(math.ceil(max(1, n_cols) / max(1, int(n_adc))))
    p = max(t_conv, t_mux)
    return float(t_settle + G * p + 2 * p + cycles_accum)


def min_converters_analytic(cfg, tile_rows, t_conv_ns, target_tok_s):
    """Conservation-law lower bound on converter count (never starved bank):
       conversions = cells/token / tile_rows ;  N_min = conversions*t_conv*target
    """
    conversions = ffn_params(cfg) / float(tile_rows)
    return conversions * (t_conv_ns * 1e-9) * target_tok_s


def min_tiles_analytic(cycles_per_tile, n_clocks_per_token_budget, tiles_per_token):
    """Concurrent tiles needed to fit `tiles_per_token` readouts in the budget."""
    if cycles_per_tile <= 0:
        return tiles_per_token
    return tiles_per_token * cycles_per_tile / float(n_clocks_per_token_budget)


# --------------------------------------------------------------------------
# TASK 3 — token-level model
# --------------------------------------------------------------------------
def evaluate(model_name, cfg, R, batch, tile_rows, tile_cols,
             t_conv_ns, clock_ghz, n_tiles, t_settle_ns=200.0, t_mux_ns=5.0,
             cycles_accum=4, settle_mode="per_group", powered_tiles=None):
    """Per-token evaluation for one configuration point.

    batch: B activations are applied to the same tile in B successive passes.
           That multiplies cycle count by B and tokens produced by B, so
           tok/s is batch-invariant. Utilisation and energy/MAC are not.
           Reported, not assumed away.

    settle_mode: "per_group" (conservative, CONTRACT §8) or "per_activation"
                 (real column mux). See tile_makespan.

    powered_tiles: how many physical tile banks are biased. Defaults to every
                   resident tile (a static ROM+converter array cannot be
                   power-gated per tile without losing residency). Pass a
                   smaller number to price an aggressive power-gating scheme;
                   throughput is unaffected because only `n_tiles` are used.
    """
    n_chips = chips_for(cfg)
    phys_tiles = n_chips * tiles_per_chip(tile_rows, tile_cols)

    per_tile = adc_per_tile(tile_cols, R)
    accum = cycles_accum * max(1, int(math.ceil(tile_rows / float(ARRAY_ROWS_MAX))))

    # analog times are ns; only the digital accumulate term uses the clock
    t_clk_ns = 1.0 / clock_ghz
    t_settle = t_settle_ns / t_clk_ns
    t_conv = t_conv_ns / t_clk_ns
    t_mux = t_mux_ns / t_clk_ns
    accum_cyc = accum

    cyc1, naive1, stall1, busy1 = tile_makespan(
        tile_rows, tile_cols, per_tile, t_settle, t_conv, t_mux, accum_cyc,
        settle_mode=settle_mode)
    cyc = cyc1 * batch
    naive = naive1 * batch
    busy = busy1 * batch
    stall = stall1 * batch

    stages, tiles_token = ffn_stage_tiles(cfg, tile_rows, tile_cols)
    max_stage = max(n for (n, _l) in stages)
    # you cannot keep more tile matvecs in flight than one stage contains
    tin = max(1, min(int(n_tiles), int(phys_tiles), int(max_stage)))

    # Barrier model: stages are sequential; tiles inside a stage are parallel.
    # Each stage costs ceil(tiles_in_stage / tiles_in_flight) rounds of `cyc`.
    total_cycles = 0.0
    for (n_stage, _label) in stages:
        total_cycles += int(math.ceil(n_stage / float(tin))) * cyc

    seconds_per_token = total_cycles * t_clk_ns * 1e-9
    tok_s = batch / seconds_per_token

    # converters physically present: every resident tile needs a readout path
    adc_per_chip = per_tile * int(round(tiles_per_chip(tile_rows, tile_cols)))
    adc_total = adc_per_chip * n_chips
    static_w = adc_total * ADC_STATIC_W
    area_share = adc_total * ADC_AREA_MM2 / (n_chips * DIE_AREA_MM2)

    # power-gated variant: only the banks actually in use are biased
    pt = int(phys_tiles) if powered_tiles is None else min(int(powered_tiles),
                                                           int(phys_tiles))
    pt = max(pt, tin)
    adc_powered = per_tile * pt
    static_powered = adc_powered * ADC_STATIC_W

    adc_util = min(1.0, busy / cyc) if cyc > 0 else 0.0
    stage_mean = tiles_token / float(len(stages))
    tile_util = min(1.0, stage_mean / (math.ceil(stage_mean / tin) * tin))

    n_clocks_budget = GATE_BUDGET_MS * 1e-3 * clock_ghz * 1e9
    min_tiles = min_tiles_analytic(cyc, n_clocks_budget, tiles_token)

    return {
        "model": model_name, "R": R, "batch": batch,
        "tile_rows": tile_rows, "tile_cols": tile_cols,
        "t_conv_ns": t_conv_ns, "t_settle_ns": t_settle_ns, "clock_ghz": clock_ghz,
        "settle_mode": settle_mode,
        "N_TILES": int(n_tiles), "tiles_in_flight": tin,
        "tiles_physical": int(phys_tiles),
        "tiles_powered": pt,
        "n_adc_per_tile": per_tile,
        "tiles_per_ffn_op": tiles_per_op(cfg["d_model"], cfg["d_ff"],
                                         tile_rows, tile_cols),
        "tiles_per_token": tiles_token,
        "cycles_per_tile": round(cyc, 3),
        "naive_cycles_per_tile": round(naive, 3),
        "pipelining_gain": round(naive / cyc, 4) if cyc > 0 else 1.0,
        "stall_cycles_per_tile": round(stall, 3),
        "adc_busy_cycles_per_tile": round(busy, 3),
        "adc_utilisation": round(adc_util, 6),
        "tile_utilisation": round(tile_util, 6),
        "cycles_per_token": round(total_cycles, 3),
        "ms_per_token": round(seconds_per_token * 1e3, 5),
        "tokens_per_s": round(tok_s, 5),
        "min_tiles_for_gate": round(min_tiles, 2),
        "adc_per_chip": int(adc_per_chip),
        "adc_total": int(adc_total),
        "chips": n_chips,
        "ffn_params": ffn_params(cfg),
        "static_power_w": round(static_w, 4),
        "static_power_w_powered": round(static_powered, 4),
        "adc_area_share": round(area_share, 6),
        "mux_single_stage_ok": bool(R <= MUX_PRACTICAL_MAX),
        "gate2_pass": bool(tok_s >= GATE_TARGET_TOK_S),
    }


def sweep(models, Rs, batches, tiles, t_convs, clocks, n_tiles_list,
          t_settle_ns=200.0, t_mux_ns=5.0, settle_mode="per_group"):
    rows = []
    for mn in models:
        cfg = MODELS[mn]
        for R in Rs:
            for batch in batches:
                for (tr, tc) in tiles:
                    for tconv in t_convs:
                        for clk in clocks:
                            for nt in n_tiles_list:
                                rows.append(evaluate(
                                    mn, cfg, R, batch, tr, tc, tconv, clk, nt,
                                    t_settle_ns=t_settle_ns, t_mux_ns=t_mux_ns,
                                    settle_mode=settle_mode))
    return rows



def pooled_bank_eval(model_name, cfg, R, batch, tile_rows, tile_cols,
                     t_conv_ns, clock_ghz, n_tiles, t_settle_ns=200.0,
                     t_mux_ns=5.0, cycles_accum=4,
                     settle_mode="per_activation"):
    """Alternative topology: ONE bank per chip, shared by every tile on the die.

    With a per-tile bank, each tile owns ceil(tile_cols/R) converters that sit
    idle while that tile settles and while other tiles wait. A chip-wide bank
    is fed by all `tin` tiles in flight, so converters are shared in TIME as
    well as space: the chip needs only

        A_chip = ceil(tiles_per_chip * tile_cols / R_total)

    converters total (not per tile), and it stays busy because there are always
    more column groups queued.

    This is the fair "1:R sharing" the architecture document actually means.
    Per round of `tin` tile matvecs, the bank must convert tin*tile_cols
    columns:

        sweeps       = ceil(tin * tile_cols / A_chip)
        cycles_round = t_settle + sweeps*(t_conv+t_mux) + accum

    (per_activation: all columns settle in parallel once per tile activation;
     per_group: each sweep re-pays t_settle instead of pipelining over it.)
    """
    n_chips = chips_for(cfg)
    tpc = tiles_per_chip(tile_rows, tile_cols)
    phys_tiles = n_chips * tpc

    t_clk_ns = 1.0 / clock_ghz
    t_settle = t_settle_ns / t_clk_ns
    t_conv = t_conv_ns / t_clk_ns
    t_mux = t_mux_ns / t_clk_ns
    accum = cycles_accum * max(1, int(math.ceil(tile_rows / float(ARRAY_ROWS_MAX))))

    stages, tiles_token = ffn_stage_tiles(cfg, tile_rows, tile_cols)
    # global N_TILES, capped by physical tiles AND by the largest stage: you
    # cannot have more tile matvecs in flight than a single stage contains.
    max_stage = max(n for (n, _l) in stages)
    tin_total = max(1, min(int(n_tiles), int(phys_tiles), int(max_stage)))
    tin_chip = max(1, int(math.ceil(tin_total / float(n_chips))))

    # chip-wide bank sized from ALL resident columns divided by R
    a_chip = max(1, int(math.ceil(tpc * tile_cols / float(R))))
    a_total = a_chip * n_chips

    sweeps = int(math.ceil(tin_chip * tile_cols / float(a_chip)))
    bank_stage = t_conv + t_mux
    if settle_mode == "per_activation":
        cycles_round = t_settle + sweeps * bank_stage + accum
    else:
        cycles_round = t_settle + bank_stage + (sweeps - 1) * max(t_settle, bank_stage) + accum

    tiles_round = tin_total
    total_cycles = 0.0
    for (n_stage, _label) in stages:
        total_cycles += int(math.ceil(n_stage / float(tiles_round))) * cycles_round * batch

    seconds_per_token = total_cycles * t_clk_ns * 1e-9
    tok_s = batch / seconds_per_token

    adc_busy = sweeps * bank_stage
    static_w = a_total * ADC_STATIC_W
    return {
        "mode": "pooled_bank", "model": model_name, "R": R, "batch": batch,
        "tile_rows": tile_rows, "tile_cols": tile_cols,
        "t_conv_ns": t_conv_ns, "t_settle_ns": t_settle_ns,
        "clock_ghz": clock_ghz, "settle_mode": settle_mode,
        "N_TILES": int(n_tiles), "tiles_in_flight": tin_total,
        "tiles_physical": int(phys_tiles),
        "adc_per_tile": adc_per_tile(tile_cols, R),
        "adc_per_chip": a_chip, "adc_total": a_total,
        "chips": n_chips,
        "bank_sweeps_per_round": sweeps,
        "cycles_per_round": round(cycles_round, 3),
        "ms_per_token": round(seconds_per_token * 1e3, 5),
        "tokens_per_s": round(tok_s, 5),
        "static_power_w": round(static_w, 4),
        "adc_area_share": round(a_total * ADC_AREA_MM2 / (n_chips * DIE_AREA_MM2), 6),
        "adc_utilisation": round(min(1.0, adc_busy / cycles_round), 6),
        "mux_single_stage_ok": bool(R <= MUX_PRACTICAL_MAX),
        "gate2_pass": bool(tok_s >= GATE_TARGET_TOK_S),
    }


def _summ(rows, key="tokens_per_s"):
    return [round(r[key], 4) for r in rows]


def main():
    here = Path(__file__).resolve().parent.parent
    out = here / "raw_data"
    out.mkdir(exist_ok=True)

    FINE = [1, 4, 8, 16, 32, 64]
    TILES = [(128, 128), (256, 256)]
    TCONV = [2, 5, 10, 20]
    CLOCKS = [0.5, 1.0, 2.0]
    NT_GATE = [1, 64, 256, 1024]
    NT_FULL = [1, 64, 256, 1024, 4096]

    # -----------------------------------------------------------------
    # TASK 3 sweep: per-tile banks (the architecture as specified)
    # -----------------------------------------------------------------
    rows = []
    for sm in ("per_group", "per_activation"):
        print(f"sweeping Llama-2-7B [{sm}] ...", flush=True)
        r7 = sweep(["Llama-2-7B"], FINE, [1, 8, 32], TILES, TCONV, CLOCKS,
                   NT_GATE, settle_mode=sm)
        r7 += sweep(["Llama-2-7B"], FINE, [1], TILES, TCONV, CLOCKS,
                    NT_FULL, settle_mode=sm)
        print(f"sweeping 0.5B/13B/100B [{sm}] ...", flush=True)
        ro = sweep(["Qwen2.5-0.5B", "Llama-2-13B", "100B-class"], FINE, [1],
                   TILES, TCONV, CLOCKS, NT_FULL, settle_mode=sm)
        rows.extend(r7 + ro)

    # -----------------------------------------------------------------
    # Alternative topology: pooled chip-wide bank
    # -----------------------------------------------------------------
    cfg7 = MODELS["Llama-2-7B"]
    pooled = []
    POOL_R = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096,
              8192, 16384, 32768, 65536, 131072, 262144, 524288]
    for sm in ("per_group", "per_activation"):
        for tc in TCONV:
            for nt in [64, 256, 1024, 4096]:
                for R in POOL_R:
                    pooled.append(pooled_bank_eval(
                        "Llama-2-7B", cfg7, R, 1, 256, 256, tc, 1.0, nt,
                        settle_mode=sm))
    print(f"pooled rows: {len(pooled)}", flush=True)

    sched = {
        "experiment": "agent3_adc_scheduling",
        "provenance": "SIMULATED",
        "model_class": "discrete-event pipeline model of crossbar column readout",
        "config_provenance": CONFIG_PROVENANCE,
        "gate2_definition": ">=10 tokens/s, Llama-2-7B, batch 1 (CONTRACT §8)",
        "hardware_basis": {
            "tile": "512x512", "tiles_per_chip": TILES_PER_CHIP,
            "cells_per_chip": CELLS_PER_CHIP,
            "columns_per_chip_R1": COLUMNS_PER_CHIP,
            "adc_static_uW": ADC_STATIC_W * 1e6,
            "die_area_mm2": DIE_AREA_MM2,
            "mux_fanin_max": MUX_PRACTICAL_MAX,
        },
        "two_settle_models": (
            "per_group = CONTRACT §8 reading: each column group re-pays settling "
            "(conservative; pipelining gains max(t_settle,t_conv+t_mux)/(sum)). "
            "per_activation = real column-mux crossbar: all columns settle in "
            "parallel once, only the bank is shared (optimistic; pipelining gain 1.0, "
            "because there is nothing left to overlap). Both are swept; the verdict "
            "reports both bounds."
        ),
        "layer_structure": (
            "gate and up share the same input, so their tiles run concurrently; down "
            "is a barrier after them. 2 barriers/layer, not 3. Treating the three ops "
            "as independent sequential barriers overstates the token path by 1.5x."
        ),
        "known_contradiction": (
            "08_ENERGY_AUDIT §5 states 7B INT4 needs 16 dies at 204,800 converters each "
            "= 3.28M converters and 164 W. The stated chip geometry (400 tiles x 512x512 "
            "= 1.049e8 cells/die) gives 16 dies = 1.68e9 cells = 6.7 Gbit, but 7B INT4 = "
            "28 Gbit. The tile grid is 4.2x short of the 16-die claim. This model uses the "
            "tile grid, so 7B FFN -> 42 dies. CONTRADICTION flagged, not resolved."
        ),
        "sampling_note": (
            "Downsampled deliberately. Per settle model: 7B = 6 R x 3 batch x 2 tile x "
            "4 t_conv x 3 clock x 4 N_TILES (1728 rows) + 6 R x 2 tile x 4 t_conv x 3 "
            "clock x 5 N_TILES at batch 1 (720 rows); each other model = 6 R x 2 tile x 4 "
            "t_conv x 3 clock x 5 N_TILES (720 rows). Pooled-bank alternative: 2 settle "
            "models x 4 t_conv x 4 N_TILES x 20 R = 640 rows. Full Cartesian grid would be "
            ">500k rows; every swept axis is monotone and carried by the 7B block."
        ),
        "row_count": len(rows),
        "pooled_row_count": len(pooled),
        "rows": rows,
    }
    (out / "a3_scheduling.json").write_text(json.dumps(sched, separators=(",", ":")))
    print(f"wrote scheduling ({len(rows)} + {len(pooled)} pooled rows)", flush=True)

    # =================================================================
    # sensitivity / verdict
    # =================================================================
    sens = {"experiment": "agent3_adc_sensitivity", "provenance": "SIMULATED",
            "config_provenance": CONFIG_PROVENANCE}
    sens["pooled_rows"] = pooled

    verdict = {}
    for sm in ("per_group", "per_activation"):
        cand = [r for r in rows if r["model"] == "Llama-2-7B"
                and r["batch"] == 1 and r["settle_mode"] == sm]
        passing = sorted([r for r in cand if r["gate2_pass"]
                          and r["mux_single_stage_ok"]],
                         key=lambda r: (r["adc_total"], -r["tokens_per_s"]))
        failing = sorted([r for r in cand if not r["gate2_pass"]],
                         key=lambda r: -r["tokens_per_s"])

        print(f"\n=== 7B batch-1 tok/s by R  [{sm}]  per-tile banks ===")
        print("    t_conv 20 ns, settle 200 ns, 1 GHz, 256 tile, N_TILES=4096")
        by_R = {}
        for R in FINE:
            sel = [r for r in cand if r["R"] == R and r["t_conv_ns"] == 20.0
                   and r["clock_ghz"] == 1.0 and r["tile_cols"] == 256
                   and r["N_TILES"] == 4096]
            if sel:
                r = sel[0]
                by_R[R] = {k: r[k] for k in
                           ("tokens_per_s", "adc_per_chip", "adc_total",
                            "static_power_w", "adc_area_share", "adc_utilisation",
                            "tiles_in_flight", "cycles_per_tile")}
                print(f"  R={R:3d} {r['tokens_per_s']:9.1f} tok/s  "
                      f"adc/chip={r['adc_per_chip']:7d} "
                      f"static={r['static_power_w']:8.2f} W "
                      f"area={100*r['adc_area_share']:5.1f}% "
                      f"util={r['adc_utilisation']:.3f}")

        verdict[sm] = {
            "by_sharing_ratio": by_R,
            "n_candidates": len(cand),
            "n_passing_10toks": len(passing),
            "cheapest_passing": ({k: passing[0][k] for k in
                                  ("R", "tile_cols", "t_conv_ns", "clock_ghz",
                                   "N_TILES", "tiles_in_flight", "n_adc_per_tile",
                                   "adc_per_chip", "adc_total", "static_power_w",
                                   "adc_area_share", "tokens_per_s")}
                                 if passing else None),
            "best_failing_tok_s": failing[0]["tokens_per_s"] if failing else None,
            "best_failing_config": ({k: failing[0][k] for k in
                                     ("R", "tile_cols", "t_conv_ns", "clock_ghz",
                                      "N_TILES")} if failing else None),
        }
        print(f"  passing={len(passing)}/{len(cand)}")

    # pooled verdict
    best_pooled = {}
    for sm in ("per_group", "per_activation"):
        cand = [r for r in pooled if r["settle_mode"] == sm]
        ok = sorted([r for r in cand if r["gate2_pass"] and r["mux_single_stage_ok"]],
                    key=lambda r: (r["adc_total"], -r["tokens_per_s"]))
        best_pooled[sm] = ({k: ok[0][k] for k in
                            ("R", "N_TILES", "tiles_in_flight", "adc_per_chip",
                             "adc_total", "static_power_w", "adc_area_share",
                             "tokens_per_s", "t_conv_ns")} if ok else None)
        print(f"\n=== pooled bank, minimum passing [{sm}] ===")
        if ok:
            b = ok[0]
            print(f"  R={b['R']} N_TILES={b['N_TILES']} adc/chip={b['adc_per_chip']} "
                  f"adc_total={b['adc_total']} static={b['static_power_w']:.3f} W "
                  f"tok/s={b['tokens_per_s']:.1f}")
        else:
            print("  none")
    verdict["pooled_min_passing"] = best_pooled

    # (a) settle sensitivity
    sens["settle_sensitivity"] = [
        evaluate("Llama-2-7B", cfg7, R, 1, 256, 256, 20.0, 1.0, 4096,
                 t_settle_ns=ts, settle_mode=sm)
        for sm in ("per_group", "per_activation")
        for ts in [50.0, 200.0, 500.0, 2000.0] for R in FINE]

    # (b) depth sweep
    b = []
    for sm in ("per_group", "per_activation"):
        for nt in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1376, 4096]:
            for R in [8, 32, 64]:
                b.append(evaluate("Llama-2-7B", cfg7, R, 1, 256, 256, 20.0,
                                  1.0, nt, settle_mode=sm))
    sens["depth_sweep"] = b
    for sm in ("per_group", "per_activation"):
        print(f"\n  depth R=64 [{sm}]:",
              [(r["tiles_in_flight"], round(r["tokens_per_s"], 1)) for r in b
               if r["R"] == 64 and r["settle_mode"] == sm], flush=True)

    sens["analytic_bound"] = {
        "formula": "N_adc_min = (ffn_cells/tile_rows) * t_conv * target_tok_s",
        "note": "conservation-law LOWER bound for 10 tok/s; assumes a never-starved "
                "bank. Real designs need more because banks idle during barriers "
                "and at stage edges.",
        "points": [{"tile_rows": tr, "t_conv_ns": tc,
                    "N_adc_min": round(min_converters_analytic(cfg7, tr, tc, 10.0), 4)}
                   for tr in (128, 256, 512) for tc in (2, 5, 10, 20)],
    }

    # (c) 6-bit ADC
    sens["adc_resolution"] = []
    for bits, scale in [(8, 1.0), (6, 0.5)]:
        for sm in ("per_group", "per_activation"):
            for R in FINE:
                row = evaluate("Llama-2-7B", cfg7, R, 1, 256, 256,
                               20.0 * scale, 1.0, 4096, settle_mode=sm)
                row["adc_bits"] = bits
                row["t_conv_used_ns"] = 20.0 * scale
                sens["adc_resolution"].append(row)
    # 6-bit ADC on the pooled bank: the interesting combination
    sens["adc_resolution_pooled"] = [
        dict(pooled_bank_eval("Llama-2-7B", cfg7, R, 1, 256, 256, 10.0, 1.0, 4096,
                              settle_mode="per_activation"),
             adc_bits=6, t_conv_used_ns=10.0)
        for R in [64, 128, 256, 512]]

    # (d) selective digital fallback
    dig_macs_per_cycle = 2048
    n_chips7 = chips_for(cfg7)
    dig_s = (ffn_params(cfg7) / float(dig_macs_per_cycle * n_chips7)) / 1e9
    d = []
    for sm in ("per_group", "per_activation"):
        for f in [0.0, 0.05, 0.1, 0.25, 0.5, 1.0]:
            for R in [1, 8, 32, 64]:
                row = evaluate("Llama-2-7B", cfg7, R, 1, 256, 256, 20.0, 1.0,
                               4096, settle_mode=sm)
                t_an = row["ms_per_token"] * 1e-3 * (1.0 - f)
                t_dg = dig_s * f
                row["digital_fraction"] = f
                row["ms_per_token_mixed"] = round((t_an + t_dg) * 1e3, 5)
                row["tokens_per_s_mixed"] = round(1.0 / (t_an + t_dg), 4)
                d.append(row)
    sens["digital_fallback"] = {
        "assumption": "2048 INT8 MAC/cycle/die x %d dies -> %.2f TMAC/s aggregate. "
                      "ASSUMED; not derived from a real digital accelerator."
                      % (n_chips7, dig_macs_per_cycle * n_chips7 * 1e9 / 1e12),
        "digital_only_ms_per_token": round(dig_s * 1e3, 5),
        "digital_only_tokens_per_s": round(1.0 / dig_s, 4),
        "rows": d,
    }
    print(f"\n  digital-only: {1.0/dig_s:.2f} tok/s ({dig_s*1e3:.3f} ms/token)")

    # (e) 100B curve
    cfg100 = MODELS["100B-class"]
    ch100 = chips_for(cfg100)
    e = []
    for sm in ("per_group", "per_activation"):
        for nt in [1, 64, 256, 1024, 4096]:
            for R in [64, 128, 256]:
                row = evaluate("100B-class", cfg100, R, 1, 256, 256, 20.0,
                               1.0, nt, settle_mode=sm)
                per_chip_bytes = sum(i for (i, o) in ffn_ops(cfg100))
                sec = row["ms_per_token"] * 1e-3
                row["per_chip_link_gbps"] = round(per_chip_bytes / sec / 1e9, 4)
                row["aggregate_bcast_gbps"] = round(
                    per_chip_bytes * ch100 / sec / 1e9, 3)
                row["weight_bw_gbps_if_digital"] = round(
                    ffn_params(cfg100) / 2.0 / sec / 1e9, 2)
                e.append(row)
    sens["hundred_b"] = {"chips": ch100, "ffn_params": ffn_params(cfg100),
                         "rows": e}

    # (f) 100B pooled curve: tokens/s vs ADC count vs static power
    e2 = []
    for nt in [256, 1024, 4096]:
        for R in [64, 128, 256, 512, 1024, 2048, 4096, 8192]:
            row = pooled_bank_eval("100B-class", cfg100, R, 1, 256, 256,
                                   20.0, 1.0, nt, settle_mode="per_activation")
            per_chip_bytes = sum(i for (i, o) in ffn_ops(cfg100))
            sec = row["ms_per_token"] * 1e-3
            row["per_chip_link_gbps"] = round(per_chip_bytes / sec / 1e9, 4)
            e2.append(row)
    sens["hundred_b_pooled"] = e2

    sens["gate2_verdict"] = verdict
    (out / "a3_sensitivity.json").write_text(json.dumps(sens, separators=(",", ":")))
    print("\nwrote sensitivity", flush=True)

    print("\n=== conservation lower bound, 10 tok/s (7B) ===")
    for q in sens["analytic_bound"]["points"]:
        print(f"  tile_rows={q['tile_rows']:4d} t_conv={q['t_conv_ns']:4.0f}ns "
              f"-> N_adc_min={q['N_adc_min']:.3f}")

    print("\n=== 100B pooled, R=256 (per_activation) ===")
    for r in e2:
        if r["R"] == 256:
            print(f"  NT={r['tiles_in_flight']:6d} adc_tot={r['adc_total']:9d} "
                  f"static={r['static_power_w']:9.2f}W {r['tokens_per_s']:9.2f} tok/s "
                  f"link={r['per_chip_link_gbps']:7.2f} Gb/s/die")

    return sched, sens


if __name__ == "__main__":
    main()
