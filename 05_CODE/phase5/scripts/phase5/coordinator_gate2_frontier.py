"""Gate 2, solved properly: does the hybrid deliver >= 10 tok/s at 7B, batch 1?

WHY THIS SCRIPT EXISTS
----------------------
Phase 4 answered Gate 2 with `a3_scheduling.json`, which chose a die geometry of
400 tiles x 512x512 = 1.049e8 cells and reported 7B -> 42 dies at 1,720 W of ADC
bias. That file carries its own `known_contradiction`:

    "08_ENERGY_AUDIT §5 states 7B INT4 needs 16 dies at 204,800 converters each
     = 3.28M converters and 164 W. The stated chip geometry (400 tiles x 512x512
     = 1.049e8 cells/die) gives 16 dies = 1.68e9 cells = 6.7 Gbit, but 7B INT4
     = 28 Gbit. This model uses the tile grid, so 7B FFN -> 42 dies."

Nobody resolved it. Phase 5 has no owner for Gate 2, so this script does.

THE ACTUAL COUPLING — AND WHY IT IS NOT WHAT PHASE 4 ASSUMED
------------------------------------------------------------
Two area terms compete inside an array:

    a cell        0.0047 um^2   (6F^2 at F = 0.028 um)
    an 8-bit SAR  1500   um^2   -> 320,000 cells' worth of silicon

An array's cells are `rows x cols`; its converters are `cols / R`. So one column of
512 cells costs 512 * cell_um2 of cells but 1500/R um^2 of converter. The ratio
converter/cell per column is 1500 / (R * 512 * 0.0047) = 623 / R. Hence:

  * R = 1    -> converters are 623x the cell area of a column: the array IS the
                converters, and a 7B model needs 15 dies.
  * R = 64   -> converters are 9.7x the cell area: one die still holds the model.
  * R = 1024 -> converters are 0.61x: converters stop mattering.

So chip count is set by the ADC sharing ratio, which was never a stated design
parameter in Phase 4. That is the resolution of the contradiction: there is no
single "chip count" — there is a frontier.

SHARING BUYS AREA AND STATIC BIAS, AND COSTS LATENCY
----------------------------------------------------
A MATVEC drives all 512 rows SIMULTANEOUSLY — that is the whole point of the
crossbar. A tile therefore costs

    t_tile = t_settle + R * (t_conv + t_mux)

and a token costs `layers * t_tile` at batch 1, because with the weights resident
every tile of the executing layer runs in parallel. Die count does NOT enter the
latency at batch 1: more dies means fewer layers per die, but a layer's tiles were
already all running.

Gate 2 (>=10 tok/s at 7B, batch 1) is therefore a per-tile latency budget:
`t_tile <= 100 ms / layers`. For a 32-layer model that is 3,125 us — very loose.

Run:
    /home/meth/norn/py scripts/phase5/coordinator_gate2_frontier.py
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "raw_data" / "phase5" / "coord_gate2_frontier.json"

# ---- stated constants ------------------------------------------------------ #
CELL_UM2 = 0.004704           # 6F^2 at F = 0.028 um          ASSUMED (literature)
PERIPH_UM2_PER_CELL = 0.0085  # wiring + decoders, per cell     ASSUMED
ADC_UM2 = 1500.0              # 8-bit SAR                       ASSUMED (Phase-4 E7)
ADC_STATIC_UW = 50.0          # bias per converter              ASSUMED (Phase-4 E7)
ADC_FOM_FJ_PER_STEP = 20.0    # Walden FoM, mid of 5-50         ASSUMED (literature)
ADC_BITS = 8
DIE_MM2 = 858.0               # 26 x 33 mm reticle              FACT
TILE_ROWS = 512               # array height                    ASSUMED
T_SETTLE_NS = 200.0           # column settle, 512 rows         ASSUMED
T_CONV_NS = 20.0              # 8-bit SAR at ~50 MS/s           ASSUMED
T_MUX_NS = 5.0                # group select + handshake        ASSUMED
ARRAY_PARAMS_PER_TILE = TILE_ROWS * TILE_ROWS

MODELS = {
    # total params, sequential layers, params NOT in a crossbar (embeddings, norms)
    "Qwen2.5-0.5B": dict(total=494_032_768, layers=24, nonarray=136_178_560),
    "Llama-2-7B": dict(total=7_000_000_000, layers=32, nonarray=131_072_000),
    "Llama-2-13B": dict(total=13_000_000_000, layers=40, nonarray=262_144_000),
    "100B-class": dict(total=100_000_000_000, layers=114, nonarray=1_200_000_000),
}
SHARING = [1, 4, 16, 64, 256, 1024]
PRECISIONS = {"INT4": 4, "INT8": 8}


def cells_that_fit(die_um2: float, rows: int, R: int) -> int:
    """Cells a die holds when converters are shared R ways.

        C*(cell + periph) + (C/rows/R)*adc <= die_um2
    """
    per_cell = CELL_UM2 + PERIPH_UM2_PER_CELL + ADC_UM2 / (rows * R)
    return int(die_um2 / per_cell)


def plan(model: dict, bits: int, cells_per_weight: int, R: int) -> dict:
    die_um2 = DIE_MM2 * 1e6
    cap_cells = cells_that_fit(die_um2, TILE_ROWS, R)

    array_params = model["total"] - model["nonarray"]
    need_cells = array_params * cells_per_weight
    dies_needed = need_cells / cap_cells
    dies = max(1, int(-(-dies_needed // 1)))

    # Converters are physical: one per column of cells ACTUALLY BUILT. Sizing them
    # by the die's cell CAPACITY would charge for empty silicon, which is what made
    # the first version of this script report 443,945 converters at R=1 where the
    # array only has 8,461 columns.
    columns_total = need_cells / TILE_ROWS
    converters_per_die = columns_total / dies / R
    total_converters = columns_total / R
    adc_area_mm2 = total_converters * ADC_UM2 / 1e6

    e_conv_fj = ADC_FOM_FJ_PER_STEP * (2 ** ADC_BITS)

    # MATVEC: all rows driven at once; R sequential conversion rounds.
    t_tile_ns = T_SETTLE_NS + R * (T_CONV_NS + T_MUX_NS)
    t_tile_us = t_tile_ns / 1000.0

    tile_cols = array_params / model["layers"] / TILE_ROWS
    tiles_per_layer = tile_cols / TILE_ROWS

    t_tile_budget_us = 100_000.0 / model["layers"]     # 10 tok/s
    latency_ms = model["layers"] * t_tile_us / 1000.0
    tok_s = 1000.0 / latency_ms if latency_ms > 0 else float("inf")

    static_w = total_converters * ADC_STATIC_UW * 1e-6
    n_conv_per_token = columns_total                 # one conversion per column
    dynamic_j = n_conv_per_token * e_conv_fj * 1e-15
    dynamic_w = dynamic_j * tok_s
    j_per_token = (static_w + dynamic_w) / tok_s if tok_s > 0 else float("inf")

    return {
        "bits": bits,
        "sharing_R": R,
        "cells_per_die_capacity": int(cap_cells),
        "array_params": int(array_params),
        "cells_needed": int(need_cells),
        "die_utilisation": round(need_cells / (cap_cells * dies), 3),
        "dies_exact": round(dies_needed, 2),
        "dies": dies,
        "layers": model["layers"],
        "layers_per_die": round(model["layers"] / dies, 2),
        "columns_total": int(columns_total),
        "tiles_per_layer": round(tiles_per_layer, 1),
        "converters_per_die": int(converters_per_die),
        "converters_total": int(total_converters),
        "adc_area_mm2_total": round(adc_area_mm2, 0),
        "adc_area_x_silicon": round(adc_area_mm2 / (DIE_MM2 * dies), 2),
        "t_tile_us": round(t_tile_us, 2),
        "t_tile_budget_us": round(t_tile_budget_us, 1),
        "latency_ms_per_token": round(latency_ms, 3),
        "tokens_per_s": round(tok_s, 2),
        "adc_static_w": round(static_w, 1),
        "adc_dynamic_w": round(dynamic_w, 1),
        "j_per_token_adc_only": round(j_per_token, 4),
        "gate2_pass": tok_s >= 10.0,
    }


def main() -> int:
    rows = []
    for mname, model in MODELS.items():
        for pname, pbits in PRECISIONS.items():
            cpw = 1 if pbits == 4 else 2      # INT4 one cell; INT8 a differential pair
            for R in SHARING:
                r = plan(model, pbits, cpw, R)
                r.update(model=mname, precision=pname, cells_per_weight=cpw)
                rows.append(r)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "experiment": "gate2_sharing_frontier",
        "provenance": "SIMULATED (analytic area + latency; no model run, no chip)",
        "supersedes": "phase4/raw_data/a3_scheduling.json chip-count geometry, which "
                      "sized the die by a tile-count choice and left it 99.94% empty",
        "assumptions": {
            "cell_um2_6F2_28nm": CELL_UM2,
            "periphery_um2_per_cell": PERIPH_UM2_PER_CELL,
            "adc_um2": ADC_UM2, "adc_static_uW": ADC_STATIC_UW,
            "adc_fom_fj_per_step": ADC_FOM_FJ_PER_STEP, "adc_bits": ADC_BITS,
            "die_mm2": DIE_MM2, "tile_rows": TILE_ROWS,
            "t_settle_ns": T_SETTLE_NS, "t_conv_ns": T_CONV_NS,
            "t_mux_ns": T_MUX_NS,
        },
        "caveat": (
            "Tokens/s is an UPPER BOUND. It charges analog readout only: no digital "
            "accumulation, no requantisation, no KV-cache traffic, no controller, no "
            "memory read of activations. Real latency will be higher. It also assumes "
            "all weights resident and perfect tile-level parallelism."
        ),
        "rows": rows,
    }, indent=2))

    for mname in ("Llama-2-7B", "100B-class"):
        print(f"\n{mname} — area, converters and latency vs ADC sharing ratio R")
        print("-" * 122)
        print(f"{'prec':6s} {'R':>5s} {'dies':>5s} {'util':>6s} {'cols':>11s} "
              f"{'conv/die':>10s} {'ADC W':>7s} {'ADC xSi':>8s} {'tile us':>8s} "
              f"{'ms/tok':>8s} {'tok/s':>10s} {'J/tok':>8s} {'Gate2':>6s}")
        for r in rows:
            if r["model"] != mname:
                continue
            print(f"{r['precision']:6s} {r['sharing_R']:5d} {r['dies']:5d} "
                  f"{r['die_utilisation']:6.2f} {r['columns_total']:11,d} "
                  f"{r['converters_per_die']:10,d} {r['adc_static_w']:7.1f} "
                  f"{r['adc_area_x_silicon']:8.2f} {r['t_tile_us']:8.1f} "
                  f"{r['latency_ms_per_token']:8.3f} {r['tokens_per_s']:10.1f} "
                  f"{r['j_per_token_adc_only']:8.3f} "
                  f"{'PASS' if r['gate2_pass'] else 'FAIL':>6s}")

    print("\n7B INT4 — the trade in one line per R:")
    for r in rows:
        if r["model"] == "Llama-2-7B" and r["precision"] == "INT4":
            print(f"  R={r['sharing_R']:5d}: {r['dies']:2d} die(s), "
                  f"{r['adc_static_w']:7.1f} W static bias, "
                  f"{r['latency_ms_per_token']:7.3f} ms/token, "
                  f"ADC occupies {r['adc_area_x_silicon']:.2f}x the silicon")

    print("\nGate 2 verdict (>=10 tok/s at batch 1):")
    for mname in MODELS:
        for pname in PRECISIONS:
            ok = [r for r in rows if r["model"] == mname and r["precision"] == pname]
            passing = [r for r in ok if r["gate2_pass"]]
            if not passing:
                print(f"  {mname:14s} {pname}: FAIL at every sharing ratio")
                continue
            best = min(passing, key=lambda r: (r["dies"], r["adc_static_w"]))
            print(f"  {mname:14s} {pname}: PASS from R={best['sharing_R']:4d} "
                  f"({best['dies']} die(s), {best['tokens_per_s']:.0f} tok/s, "
                  f"{best['adc_static_w']:.1f} W bias) ... "
                  f"FAIL at R={max(r['sharing_R'] for r in ok if not r['gate2_pass'])}"
                  if any(not r["gate2_pass"] for r in ok) else
                  f"  {mname:14s} {pname}: PASS at every R")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
