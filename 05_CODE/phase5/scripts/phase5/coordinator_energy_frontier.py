"""Agent C part 4 — the 2-D frontier: Gate 3 as a function of (sharing R, cost).

Part 3 found that Gate 3 at 7B crosses 1.5x at R=45. That is suspiciously close
to R=64, which an INDEPENDENT analysis (coordinator_gate2_frontier.py, area
sizing) identified as the point where the whole 7B INT4 array fits on ONE
858 mm2 die. If those two land on the same number, the sharing ratio is not a
free knob to be tuned for energy -- it is the design's central parameter, and
Phase 4's choice of R=32 was never justified.

This script tests whether that convergence is real or coincidence, by mapping
Gate 3 over a grid of (R, converter static bias) and (R, context), and reporting
the region where the ratio clears 1.5x while the design still fits one die.

Every cell is SIMULATED from ESTIMATED/ASSUMED constants. No measured energy
exists anywhere in this project.

Run:  /home/meth/norn/py scripts/phase5/coordinator_energy_frontier.py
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

OUT = PHASE5 / "raw_data" / "phase5" / "coord_energy_frontier.json"

DIE_MM2 = 858.0          # reticle limit, 26 x 33 mm
GATE3 = 1.5

SHARES = [8, 16, 32, 45, 64, 96, 128, 256]
STATICS = [10e-6, 20e-6, 50e-6, 100e-6, 200e-6]
CTXS = [512, 1024, 2048, 4096]


def one(preset, *, share: int, static_w: float, ctx: int) -> dict:
    p = dataclasses.replace(
        a4.REALISTIC, adc_share=share, converter_static_w_per_6b=static_w)
    r = a4.compare(preset, 1, p, ctx)
    st = r["steps"]["analog_multibit"]
    return {
        "share": share,
        "static_w_per_6b": static_w,
        "ctx": ctx,
        "ratio": r["gate3"]["analog_multibit"]["total_ratio"],
        "area_mm2": st["area_mm2"],
        "fits_one_die": st["area_mm2"] <= DIE_MM2,
        "conv_static_w": st["detail"]["converter_static_w"],
        "static_fraction": st["static_fraction"],
        "tokens_per_s": st["tokens_per_s"],
    }


def main() -> int:
    out = {
        "experiment": "phase5_energy_frontier_2d",
        "provenance": "SIMULATED from ESTIMATED/ASSUMED constants; no measured energy",
        "gate3_threshold": GATE3,
        "die_mm2": DIE_MM2,
        "grid_static": [],
        "grid_ctx": [],
    }

    p7 = a4.PRESETS["llama-7b"]
    p05 = a4.PRESETS["qwen-0.5b"]

    # ---- 1. (R, converter static) at ctx 2048 ---------------------------- #
    for name, preset in (("llama-7b", p7), ("qwen-0.5b", p05)):
        for s in SHARES:
            for w in STATICS:
                row = one(preset, share=s, static_w=w, ctx=2048)
                row["model"] = name
                out["grid_static"].append(row)

    # ---- 2. (R, ctx) at the realistic static bias ------------------------ #
    for name, preset in (("llama-7b", p7), ("qwen-0.5b", p05)):
        for s in SHARES:
            for c in CTXS:
                row = one(preset, share=s, static_w=50e-6, ctx=c)
                row["model"] = name
                out["grid_ctx"].append(row)

    # ---- 3. where BOTH conditions hold ----------------------------------- #
    feasible = [
        r for r in out["grid_static"]
        if r["model"] == "llama-7b" and r["ratio"] >= GATE3 and r["fits_one_die"]
    ]
    out["feasible_7b_ctx2048"] = {
        "count": len(feasible),
        "min_share": min((r["share"] for r in feasible), default=None),
        "max_static_w_per_6b": max((r["static_w_per_6b"] for r in feasible), default=None),
        "points": feasible,
    }

    # At the realistic 50 uW bias, what is the smallest R that both fits and passes?
    pass_fit = [
        r for r in out["grid_static"]
        if r["model"] == "llama-7b" and r["static_w_per_6b"] == 50e-6
        and r["ratio"] >= GATE3 and r["fits_one_die"]
    ]
    out["min_R_pass_and_fit_7b"] = min((r["share"] for r in pass_fit), default=None)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))

    # ---- report ---------------------------------------------------------- #
    print("=" * 78)
    print("GATE 3 x SHARING RATIO x CONVERTER STATIC BIAS   (llama-7b, ctx 2048)")
    print("=" * 78)
    print("cell = ratio (area mm2). '#' = passes 1.5x, '.' = fails, "
          "' ' = does not fit one die")
    hdr = "  R  " + "".join(f"{w*1e6:>9.0f}uW" for w in STATICS)
    print(hdr)
    for s in SHARES:
        line = f"{s:5d}"
        for w in STATICS:
            r = next(x for x in out["grid_static"]
                     if x["model"] == "llama-7b" and x["share"] == s
                     and x["static_w_per_6b"] == w)
            mark = "#" if (r["ratio"] >= GATE3 and r["fits_one_die"]) else (
                "." if r["fits_one_die"] else " ")
            line += f"  {mark}{r['ratio']:5.2f}/{r['area_mm2']:4.0f}"
        print(line)

    print(f"\nsmallest R that BOTH passes 1.5x AND fits one die at 50 uW/6b: "
          f"{out['min_R_pass_and_fit_7b']}")

    print("\n" + "=" * 78)
    print("GATE 3 x SHARING RATIO x CONTEXT   (llama-7b, 50 uW/6b)")
    print("=" * 78)
    print("  R  " + "".join(f"{c:>9d}" for c in CTXS))
    for s in SHARES:
        line = f"{s:5d}"
        for c in CTXS:
            r = next(x for x in out["grid_ctx"]
                     if x["model"] == "llama-7b" and x["share"] == s
                     and x["ctx"] == c)
            mark = "#" if r["ratio"] >= GATE3 else "."
            line += f"  {mark}{r['ratio']:6.2f}"
        print(line)

    print("\n" + "=" * 78)
    print("THE CONVERGENCE CHECK")
    print("=" * 78)
    print("area-optimal R from coordinator_gate2_frontier.py : 64")
    print(f"smallest R passing Gate 3 at 50 uW/6b            : "
          f"{out['min_R_pass_and_fit_7b']}")
    print(f"feasible (R, static) cells for 7B at ctx 2048     : "
          f"{out['feasible_7b_ctx2048']['count']} of "
          f"{len(SHARES)*len(STATICS)}")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
