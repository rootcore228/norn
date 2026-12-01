"""Agent C part 5 — the KV-placement decision, priced.

Part 3 found a cliff: Gate 3 at 7B moves 2.098 (ctx 1024) -> 1.383 (ctx 2048).
The cause is one line in the Phase-4 preset: `sram_budget_bytes = 200e6`, and
`kv_placement="auto"` evicts the KV cache to DRAM once it exceeds that.

At ctx 2048 the 7B KV cache is 131,072 B/token x 2048 = 268.4 MB. It does not
fit 200 MB. Everything downstream -- the 1.383, the "Gate 3 FAILS at 7B"
verdict, the architectural conclusion -- follows from 68 MB.

This script prices the alternative honestly: keep the KV cache on chip, pay for
it in SILICON AREA not in DRAM energy, and see what the totals become. Then it
checks whether the resulting die still fits a reticle. Both the energy win and
the area cost are reported, because a ratio that assumes free SRAM is exactly
the kind of unearned number this project exists to avoid.

Provenance: SIMULATED from ESTIMATED/ASSUMED constants. No measured energy.

Run:  /home/meth/norn/py scripts/phase5/coordinator_kv_placement.py
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

PHASE5 = Path(__file__).resolve().parents[2]
PHASE4 = PHASE5.parent / "phase4"
sys.path.insert(0, str(PHASE4 / "scripts"))

import agent4_energy as a4  # noqa: E402

OUT = PHASE5 / "raw_data" / "phase5" / "coord_kv_placement.json"

DIE_MM2 = 858.0
CTXS = [512, 1024, 2048, 4096, 8192, 16384]
SHARES = [32, 64, 128]


def run(preset, ctx: int, *, share: int, budget: float) -> dict:
    p = dataclasses.replace(a4.REALISTIC, adc_share=share, sram_budget_bytes=budget)
    r = a4.compare(preset, 1, p, ctx)
    h = r["steps"]["analog_multibit"]
    b = r["steps"]["nvm_digital"]
    return {
        "ctx": ctx,
        "share": share,
        "kv_on_chip": h["detail"]["kv_on_chip"],
        "ratio": r["gate3"]["analog_multibit"]["total_ratio"],
        "hybrid_area_mm2": h["area_mm2"],
        "base_area_mm2": b["area_mm2"],
        "hybrid_fits_die": h["area_mm2"] <= DIE_MM2,
        "base_fits_die": b["area_mm2"] <= DIE_MM2,
        "hybrid_total_mj": (h["dynamic_j_per_step"] + h["static_j_per_step"]) * 1e3,
        "base_total_mj": (b["dynamic_j_per_step"] + b["static_j_per_step"]) * 1e3,
        "hybrid_tokens_per_s": h["tokens_per_s"],
        "kv_read_uj": h["dynamic_components_j_per_step"]["kv_read_j"] * 1e6,
    }


def main() -> int:
    p7 = a4.PRESETS["llama-7b"]
    kvpt = p7.kv_bytes_per_token(4)
    out = {
        "experiment": "phase5_kv_placement_cost",
        "provenance": "SIMULATED from ESTIMATED/ASSUMED constants; no measured energy",
        "kv_bytes_per_token_int4": kvpt,
        "phase4_sram_budget_bytes": 200e6,
        "die_mm2": DIE_MM2,
        "rows": [],
        "cliff": {},
    }

    for share in SHARES:
        for ctx in CTXS:
            kv_mb = kvpt * ctx / 1e6
            # Arm 1: Phase-4 default -- 200 MB budget, KV spills past it.
            spill = run(p7, ctx, share=share, budget=200e6)
            spill["arm"] = "spill_at_200MB"
            spill["kv_cache_mb"] = kv_mb
            # Arm 2: size SRAM to hold this context, 1% slack for growth.
            hold = run(p7, ctx, share=share, budget=kv_mb * 1e6 * 1.01)
            hold["arm"] = "hold_on_chip"
            hold["kv_cache_mb"] = kv_mb
            out["rows"].extend([spill, hold])

    # The specific cliff Phase 4 hit: 1024 -> 2048 at the shipped R=32.
    def at(share, ctx, arm):
        return next(r for r in out["rows"]
                    if r["share"] == share and r["ctx"] == ctx and r["arm"] == arm)

    out["cliff"] = {
        "1024_spill": at(32, 1024, "spill_at_200MB"),
        "1024_hold": at(32, 1024, "hold_on_chip"),
        "2048_spill": at(32, 2048, "spill_at_200MB"),
        "2048_hold": at(32, 2048, "hold_on_chip"),
        "explanation": (
            "At ctx 1024 the 7B KV cache is 134.2 MB, inside the 200 MB budget, "
            "so both arms are identical. At ctx 2048 it is 268.4 MB, so the "
            "Phase-4 arm evicts to DRAM and the other does not. The whole "
            "'Gate 3 fails at 7B' conclusion is downstream of that one constant."
        ),
    }

    # Feasible frontier: on-chip KV, passes 1.5x, fits one die.
    feas = [r for r in out["rows"]
            if r["arm"] == "hold_on_chip" and r["ratio"] >= 1.5 and r["hybrid_fits_die"]]
    out["feasible"] = {
        "count": len(feas),
        "min_share": min((r["share"] for r in feas), default=None),
        "max_ctx": max((r["ctx"] for r in feas), default=None),
        "points": [
            {"share": r["share"], "ctx": r["ctx"], "ratio": round(r["ratio"], 3),
             "area_mm2": round(r["hybrid_area_mm2"]), "kv_mb": round(r["kv_cache_mb"])}
            for r in sorted(feas, key=lambda r: (r["share"], r["ctx"]))
        ],
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))

    # ---- report ---------------------------------------------------------- #
    print("=" * 84)
    print("THE CLIFF — llama-7b, R=32 as shipped")
    print("=" * 84)
    c = out["cliff"]
    for k in ("1024_spill", "1024_hold", "2048_spill", "2048_hold"):
        r = c[k]
        print(f"  ctx {r['ctx']:5d}  {r['arm']:14s}  KV {r['kv_cache_mb']:6.1f} MB  "
              f"on-chip={str(r['kv_on_chip']):5s}  ratio {r['ratio']:6.3f}  "
              f"area {r['hybrid_area_mm2']:5.0f} mm2")
    print("\n" + c["explanation"])

    print("\n" + "=" * 84)
    print("FULL GRID — ratio (hybrid area mm2); '!' = does not fit 858 mm2")
    print("=" * 84)
    for share in SHARES:
        print(f"\nR={share}  (Phase-4 default R=32 was never justified)")
        print(f"{'ctx':>6s} {'KV MB':>7s} {'spill':>16s} {'hold on chip':>18s}")
        for ctx in CTXS:
            s = at(share, ctx, "spill_at_200MB")
            h = at(share, ctx, "hold_on_chip")
            sflag = "!" if not s["hybrid_fits_die"] else " "
            hflag = "!" if not h["hybrid_fits_die"] else " "
            print(f"{ctx:6d} {s['kv_cache_mb']:7.0f} "
                  f"{s['ratio']:8.3f}/{s['hybrid_area_mm2']:4.0f}{sflag} "
                  f"{h['ratio']:10.3f}/{h['hybrid_area_mm2']:4.0f}{hflag}")

    print("\n" + "=" * 84)
    print("FEASIBLE: on-chip KV + >=1.5x + one die")
    print("=" * 84)
    print(f"  {out['feasible']['count']} of {len(SHARES)*len(CTXS)} points; "
          f"min share {out['feasible']['min_share']}, max ctx {out['feasible']['max_ctx']}")
    for p in out["feasible"]["points"]:
        print(f"    R={p['share']:3d} ctx={p['ctx']:5d}  KV {p['kv_mb']:5d} MB  "
              f"ratio {p['ratio']:.2f}  die {p['area_mm2']} mm2")

    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
