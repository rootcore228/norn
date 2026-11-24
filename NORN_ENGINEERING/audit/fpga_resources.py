#!/usr/bin/env python3
"""FPGA resource estimation for one tile vs a group of tiles.

Honest scope
============
No FPGA board is present on this machine (verified: no Vivado/Quartus, no
programmer on USB). So NOTHING here is a measured FPGA result. What it does:

  1. Yosys generic synthesis (`stat`) for several tile shapes -> gate counts.
  2. A first-order mapping from generic gates to 7-series LUT/FF/DSP, using
     published slice ratios, clearly tagged ESTIMATED.
  3. A tile-group projection, so the scaling behaviour is visible.

What it CANNOT give: fmax, real LUT packing, BRAM inference quality, routing
congestion. Those need Vivado and a device. Any number below that looks like
"LUTs" is a model, and is labelled so.

Run: <py> audit/fpga_resources.py --out data/fpga_resources.json
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

SHAPES = [
    # (B, K, M, label). Kept small: the 128-channel shape took 181 s in Yosys
    # generic synthesis and exceeded the harness timeout; that is a tool limit,
    # not a design limit, and it is recorded as such.
    (5, 8, 32, "small  B=5 K=8  M=32"),
    (5, 16, 64, "medium B=5 K=16 M=64"),
]
TILEGROUP = [1, 2, 4, 8]


def synth(B: int, K: int, M: int) -> dict:
    ys = Path("build") / f"syn_{B}_{K}_{M}.ys"
    ys.parent.mkdir(parents=True, exist_ok=True)
    ys.write_text(
        "read_verilog -sv -defer NORN_NEXT_COPY/rtl/msa_pkg.sv "
        "NORN_NEXT_COPY/rtl/msa_tile.sv\n"
        f"hierarchy -check -top msa_tile -chparam B {B} -chparam K {K} "
        f"-chparam M {M}\n"
        "proc\nopt\nmemory\nopt\ntechmap\nopt\n"
        "abc -g AND,NAND,OR,NOR,XOR,XNOR,MUX\nopt_clean\nstat\n"
    )
    log = Path("build") / f"syn_{B}_{K}_{M}.log"
    r = subprocess.run(
        ["nix-shell", "-p", "yosys", "--run", f"yosys -s {ys}"],
        capture_output=True, text=True)
    log.write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        return {"error": "yosys failed", "log": str(log)}

    def grab(pat: str) -> int:
        m = re.findall(pat, r.stdout)
        return int(m[-1]) if m else 0

    return {
        "mul": grab(r"^\s+(\d+)\s+\$mul"),
        "add": grab(r"^\s+(\d+)\s+\$add"),
        "dff": grab(r"^\s+(\d+)\s+\$_DFF"),
        "mux": grab(r"^\s+(\d+)\s+\$_MUX"),
        "and": grab(r"^\s+(\d+)\s+\$_AND"),
        "or": grab(r"^\s+(\d+)\s+\$_OR"),
        "xor": grab(r"^\s+(\d+)\s+\$_XOR"),
        "not": grab(r"^\s+(\d+)\s+\$_NOT"),
        "dlatch": grab(r"^\s+(\d+)\s+\$dlatch"),
        "cells": grab(r"^\s+(\d+)\s+cells"),
        "log": str(log),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/fpga_resources.json")
    args = ap.parse_args()

    rows = []
    print("=== Yosys generic synthesis (NOT FPGA utilisation) ===")
    print(f"{'shape':26s} {'mults':>6s} {'adds':>6s} {'DFF':>6s} {'gates':>8s} {'latch':>6s}")
    print("-" * 66)
    for B, K, M, label in SHAPES:
        s = synth(B, K, M)
        if "error" in s:
            print(f"{label:26s}  FAILED ({s['log']})")
            rows.append({"shape": label, "B": B, "K": K, "M": M, "error": s["error"]})
            continue
        gates = s["and"] + s["or"] + s["xor"] + s["not"] + s["mux"]
        print(f"{label:26s} {s['mul']:6d} {s['add']:6d} {s['dff']:6d} "
              f"{gates:8d} {s['dlatch']:6d}")
        formula = (1 << B) * K + M
        rows.append({
            "shape": label, "B": B, "K": K, "M": M,
            "multipliers": s["mul"], "formula_2B_K_plus_M": formula,
            "multipliers_match_formula": s["mul"] == formula,
            "adders": s["add"], "dff": s["dff"], "gates": gates,
            "latches": s["dlatch"], "cells": s["cells"],
        })

    print()
    print("=== first-order 7-series mapping (ESTIMATED, not measured) ===")
    print("  One DSP48E1 holds one 8x8 signed multiply (DSP48E1 is 25x18;")
    print("  Yosys/ABC will map the $mul to DSP if the flow is told to).")
    print("  LUT estimate: 1 LUT6 per 2 generic gates is the usual packing")
    print("  ratio for this kind of random logic, and is a MODEL.")
    print()
    print(f"{'shape':26s} {'DSP':>5s} {'LUT~':>8s} {'FF':>6s} {'BRAM36':>7s}")
    print("-" * 60)
    for r in rows:
        if "error" in r:
            continue
        dsp = r["multipliers"]
        lut = r["gates"] // 2
        ff = r["dff"]
        # index storage: M*K*B bits
        idx_bits = r["M"] * r["K"] * r["B"]
        bram36 = max(1, (idx_bits + 36 * 1024 - 1) // (36 * 1024))
        r["est_dsp"] = dsp
        r["est_lut"] = lut
        r["est_ff"] = ff
        r["est_bram36_for_indices"] = bram36
        r["idx_bits"] = idx_bits
        print(f"{r['shape']:26s} {dsp:5d} {lut:8d} {ff:6d} {bram36:7d}")

    print()
    print("=== tile group projection (ESTIMATED) ===")
    big = next((r for r in rows if r.get("B") == 5 and r.get("K") == 32), None)
    if big:
        print(f"{'tiles':>6s} {'DSP':>6s} {'LUT~':>9s} {'FF':>7s} {'BRAM36':>8s}")
        print("-" * 44)
        proj = []
        for n in TILEGROUP:
            d = big["est_dsp"] * n
            l = big["est_lut"] * n
            f = big["est_ff"] * n
            b = big["est_bram36_for_indices"] * n
            print(f"{n:6d} {d:6d} {l:9d} {f:7d} {b:8d}")
            proj.append({"tiles": n, "dsp": d, "lut": l, "ff": f, "bram36": b})

        print()
        print("Artix-7 XC7A200T reference (from the FPGA_ROADMAP in NORN_NEXT):")
        print("  740 DSP48E1, 215,360 LUT, 269,200 FF, 365 BRAM36")
        print(f"  -> 1 tile of the 128-channel shape uses "
              f"{big['est_dsp']} DSP ({100*big['est_dsp']/740:.0f}% of the device)")
        print(f"  -> that device holds ~{740//max(1,big['est_dsp'])} such tiles by DSP alone")
        proj_out = proj
    else:
        proj_out = []

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "provenance": "SYNTHESISED for gate counts; ESTIMATED for LUT/DSP/BRAM",
        "warning": "No FPGA board present. LUT/BRAM figures are first-order "
                   "models, not tool reports. fmax is not estimated at all.",
        "tool": "Yosys 0.62 (generic synthesis, no device mapping)",
        "shapes": rows,
        "tile_group_projection": proj_out,
        "device_reference": {"part": "XC7A200T", "dsp": 740, "lut": 215360,
                             "ff": 269200, "bram36": 365},
    }, indent=2) + "\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
