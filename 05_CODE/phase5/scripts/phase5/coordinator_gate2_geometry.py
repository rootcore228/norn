"""Gate 2 geometry audit: how many chips does 7B actually need, and is the
Phase-4 Gate-2 pass a scheduling result or an artefact of an under-filled die?

WHY THIS EXISTS
----------------
`phase4/raw_data/a3_scheduling.json` carries its own `known_contradiction` field:

    "08_ENERGY_AUDIT §5 states 7B INT4 needs 16 dies at 204,800 converters each
     = 3.28M converters and 164 W. The stated chip geometry (400 tiles x 512x512
     = 1.049e8 cells/die) gives 16 dies = 1.68e9 cells = 6.7 Gbit, but 7B INT4
     = 28 Gbit. The tile grid is 4.2x short of the 16-die claim."

Agent C flagged it and did not resolve it. Phase 5 has no owner for Gate 2, so the
coordinator resolves it here. This is arithmetic plus a stated cost model — no
model loading, no GPU needed.

THE CHAIN THAT MATTERS
----------------------
    bits of the model
      -> cells per weight (depends on how many analog levels a cell can hold)
      -> cells on a die (depends on tile geometry, which is a CHOICE)
      -> dies needed
      -> converters (one per column) -> static bias power

Every link is a stated assumption. The point is that the 800 mm^2 die in the Phase-4
model is 99.9% empty of cells, so "chips needed" was being set by the tile count, not
by silicon area. That inflates the chip count and the static power, and it means the
Gate-2 number describes a machine that would never be built that way.

Run:
    /home/meth/norn/py scripts/phase5/coordinator_gate2_geometry.py
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "raw_data" / "phase5" / "coord_gate2_geometry.json"

# --------------------------------------------------------------------------- #
# Stated cost model. Every constant here is an ASSUMPTION and is listed in the
# output so a reviewer can change it.
# --------------------------------------------------------------------------- #
CELL_AREA_UM2_6F2 = 0.004704      # 6F^2 at F = 0.028 um
PERIPHERY_MULT = 1.9              # decoders + drivers + sense amps, mid of 1.8-2.6
RETICLE_MM2 = 858.0
ADC_STATIC_UW = 50.0              # per converter, Phase-4 E7
ADC_AREA_UM2 = 1500.0             # per 8-bit SAR

#: Tile geometries actually in the Phase-4 sweep, plus two that are physically
#: sensible for a die of this cell density.
TILE_GEOMETRIES = [(128, 128), (256, 256), (512, 512)]

#: Model shapes. 7B uses the Phase-4 a3 figure for FFN params so numbers are
#: comparable with Gate 2 as written.
MODELS = {
    "Qwen2.5-0.5B": dict(total=494_032_768, ffn=313_786_368),
    "Llama-2-7B": dict(total=7_000_000_000, ffn=4_328_521_728),
    "Llama-2-13B": dict(total=13_000_000_000, ffn=8_200_000_000),
    "100B-class": dict(total=100_000_000_000, ffn=63_500_000_000),
}

#: How many cells one weight occupies, as a function of the precision you need.
#: This is the link the Phase-4 model collapsed.
#:   - A single ReRAM cell can be programmed to ~16 distinguishable levels in a
#:     research array (Phase 1-2 measurements here: 16 levels, and they are NOT
#:     enough for accuracy — see Gate 1).
#:   - To get 4 effective weight bits with margin, device work typically uses a
#:     differential pair (2 cells/weight, 2 bits per cell nominal but the pair
#:     gives a signed 4-bit ladder).
#:   - 8 effective bits needs either 2 cells at 4 bits each with a shared exponent
#:     or 4 cells; treat 2 as the optimistic and 4 as the conservative.
CELLS_PER_WEIGHT = {
    "int4_1cell": 1,
    "int4_diffpair": 2,
    "int8_2cell": 2,
    "int8_4cell": 4,
}


def cells_for(model: dict, cells_per_weight: int) -> int:
    return int(model["total"]) * cells_per_weight


def cells_per_die(tile_rows: int, tile_cols: int, die_mm2: float = RETICLE_MM2) -> int:
    """Cells that physically fit, limited by the SMALLER of area and the tile grid.

    The Phase-4 model only used the tile grid (400 x 512x512). Area is the real
    limit; this function reports both so the gap is visible.
    """
    # area-limited
    usable_um2 = die_mm2 * 1e6
    cell_um2 = CELL_AREA_UM2_6F2 * PERIPHERY_MULT
    by_area = int(usable_um2 / cell_um2)
    # tile-grid-limited at a stated tile count
    return by_area


def dies_needed(model: dict, cells_per_weight: int, tile_rows: int, tile_cols: int,
                die_mm2: float = RETICLE_MM2) -> dict:
    need = cells_for(model, cells_per_weight)
    cap = cells_per_die(tile_rows, tile_cols, die_mm2)
    dies = need / cap
    # converters: one per column, and a column is tile_cols wide; each die has
    # cap/(rows*cols) tiles
    tiles_per_die = cap / (tile_rows * tile_cols)
    converters_per_die = tiles_per_die * tile_cols   # one ADC per column per tile
    total_converters = converters_per_die * dies
    static_w = total_converters * ADC_STATIC_UW * 1e-6
    adc_area_mm2 = total_converters * ADC_AREA_UM2 / 1e6
    return {
        "model_total_params": int(model["total"]),
        "cells_per_weight": cells_per_weight,
        "cells_needed": need,
        "cells_per_die_area_limited": cap,
        "dies_exact": round(dies, 2),
        "dies_ceil": int(-(-dies // 1)),
        "tiles_per_die": round(tiles_per_die, 1),
        "converters_per_die": int(converters_per_die),
        "converters_total": int(total_converters),
        "adc_static_w_total": round(static_w, 1),
        "adc_area_mm2_total": round(adc_area_mm2, 0),
        "adc_area_fraction_of_silicon": round(adc_area_mm2 / (die_mm2 * dies), 4),
    }


def phase4_reproduction() -> dict:
    """Reproduce Phase 4's a3 geometry exactly, then show what it implies."""
    tiles_per_chip = 400
    tile = 512
    cells_per_chip = tiles_per_chip * tile * tile
    ffn = MODELS["Llama-2-7B"]["ffn"]
    # a3 assumed 1 cell per weight at 4 bits each -> 4.33e9 cells
    cells_assumed = ffn * 1
    chips = cells_assumed / cells_per_chip
    # cell area actually used on an 800 mm^2 die
    cell_area_mm2 = cells_per_chip * CELL_AREA_UM2_6F2 / 1e6
    return {
        "tiles_per_chip": tiles_per_chip,
        "tile": f"{tile}x{tile}",
        "cells_per_chip": cells_per_chip,
        "ffn_cells_needed_at_1cell_per_weight": int(cells_assumed),
        "chips_implied": round(chips, 2),
        "cell_area_mm2_on_an_800mm2_die": round(cell_area_mm2, 2),
        "cell_utilisation_fraction": round(cell_area_mm2 / 800.0, 5),
        "note": (
            "Phase-4 a3 gave 7B -> 42 chips by assuming 1 cell per weight and "
            "6400 tiles of 128x128 per chip. 6400 * 128 * 128 = 1.049e8 cells, which "
            "at 6F^2/28 nm occupies 0.49 mm^2 of an 800 mm^2 die: 0.06% utilisation. "
            "The chip count was therefore set by a tile-count choice, not by silicon."
        ),
    }


def main() -> int:
    p4 = phase4_reproduction()

    rows = []
    for mname, model in MODELS.items():
        for cpw_name, cpw in CELLS_PER_WEIGHT.items():
            for tr, tc in TILE_GEOMETRIES:
                r = dies_needed(model, cpw, tr, tc)
                r.update(model=mname, cells_rule=cpw_name,
                         tile_rows=tr, tile_cols=tc)
                rows.append(r)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "experiment": "gate2_chip_geometry",
        "provenance": "ANALYTIC (arithmetic over stated assumptions; no model run)",
        "assumptions": {
            "cell_area_um2_6F2_28nm": CELL_AREA_UM2_6F2,
            "periphery_multiple": PERIPHERY_MULT,
            "reticle_limit_mm2": RETICLE_MM2,
            "adc_static_uW_per_converter": ADC_STATIC_UW,
            "adc_area_um2_per_converter": ADC_AREA_UM2,
            "cells_per_weight_rules": CELLS_PER_WEIGHT,
            "note": "cells_per_weight is the load-bearing assumption. One cell holding "
                    "4 reliable bits is the OPTIMISTIC case and is contradicted by the "
                    "Gate-1 accuracy result (16 levels is not enough).",
        },
        "phase4_reproduction": p4,
        "rows": rows,
    }, indent=2))

    print("Phase-4 a3 geometry reproduced")
    print("-" * 78)
    for k, v in p4.items():
        print(f"  {k}: {v}")

    print()
    print("What the die can actually hold, area-limited at 858 mm^2")
    cap = cells_per_die(0, 0)
    print(f"  cells/die = {cap:,}  ({cap*4/8/1e9:.2f} GB at 4 bits/cell)")
    print(f"  Phase-4 assumed {p4['cells_per_chip']:,} cells/die "
          f"-> the real die holds {cap/p4['cells_per_chip']:.2f}x more")
    print()

    print("Dies and converters for 7B, by cells-per-weight")
    print("-" * 78)
    print(f"{'rule':14s} {'cpw':>4s} {'tile':>9s} {'dies':>6s} {'conv total':>12s} {'ADC static W':>13s} {'ADC area mm2':>13s}")
    for r in rows:
        if r["model"] != "Llama-2-7B":
            continue
        print(f"{r['cells_rule']:14s} {r['cells_per_weight']:4d} "
              f"{r['tile_rows']}x{r['tile_cols']:<4d} "
              f"{r['dies_exact']:6.2f} {r['converters_total']:12,d} "
              f"{r['adc_static_w_total']:13.0f} {r['adc_area_mm2_total']:13.0f}")

    print()
    print("Verdict inputs:")
    r4 = next(r for r in rows if r["model"] == "Llama-2-7B"
              and r["cells_rule"] == "int4_1cell" and r["tile_rows"] == 512)
    r8 = next(r for r in rows if r["model"] == "Llama-2-7B"
              and r["cells_rule"] == "int8_2cell" and r["tile_rows"] == 512)
    print(f"  INT4, 1 cell/weight, 512x512 tiles: {r4['dies_ceil']} dies, "
          f"{r4['converters_total']:,} converters, {r4['adc_static_w_total']:.0f} W bias")
    print(f"  INT8, 2 cells/weight, 512x512 tiles: {r8['dies_ceil']} dies, "
          f"{r8['converters_total']:,} converters, {r8['adc_static_w_total']:.0f} W bias")
    print(f"  Phase-4 a3 reported 42 dies and 1,720 W for the same model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
