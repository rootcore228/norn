#!/usr/bin/env python3
"""EXPERIMENT F — FPGA feasibility: does the MUX network fit, not just the DSPs?

The question the previous phase left open
=========================================
`FPGA_ARCHITECTURE.md` said a B=5/K=16/M=64 tile is 576 DSP = 78% of an
Artix-7 XC7A200T. That number counts MULTIPLIERS only. The MSA architecture
also needs a select network: for every (output channel, lane) pair, a 2^B:1 mux
that chooses one of 32 candidate products.

    M * K * 2^B pass-gate equivalents = 64 * 16 * 32 = 32,768 selects

Each 32:1 mux is a 5-level binary tree. That is the real cost and nobody has
counted it.

Method
======
Yosys generic synthesis cannot map to LUTs, so this script counts the
*structure* and converts with an explicit, stated model:

    LUT6 = 64 inputs of logic (a 6-input function)
    a 32:1 mux on an 8-bit bus = 8 * (31 two-input muxes) = 248 LUT-equivalents
        (a 2:1 mux of two 8-bit values is 8 LUT6; 31 of them per 32:1 mux)

Then compare against the device. Every ratio is labelled ESTIMATED because the
LUT packing is a model, not a tool report.

Run: <py> fpga_feasibility.py --out results/fpga_feasibility.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DEVICES = {
    "XC7A200T (Artix-7)": {"lut": 215360, "dsp": 740, "ff": 269200, "bram36": 365},
    "XC7K325T (Kintex-7)": {"lut": 326080, "dsp": 840, "ff": 407600, "bram36": 445},
    "XCKU060 (UltraScale+)": {"lut": 725550, "dsp": 2760, "ff": 663360, "bram36": 1080},
}

SHAPES = [
    # B, K, M, label
    (5, 8, 32, "tiny    B=5 K=8  M=32"),
    (5, 16, 64, "small   B=5 K=16 M=64"),
    (5, 32, 128, "medium  B=5 K=32 M=128"),
    (5, 64, 256, "large   B=5 K=64 M=256"),
]


def estimate(B: int, K: int, M: int) -> dict:
    """Structural cost of one MSA tile."""
    nlev = 1 << B
    # 1. candidate bank: 2^B * K multipliers (one per lane per level)
    mults = nlev * K
    # 2. select network: M * K selectors, each a 2^B:1 mux
    selects = M * K
    # a 2^B:1 mux on a 16-bit product (ACT_W+LVL_W)
    #   = (2^B - 1) 2:1 muxes, each on 16 bits
    #   = (2^B - 1) * 16 LUT6 (a 2:1 mux of one bit is 1 LUT6)
    lut_per_mux = (nlev - 1) * 16
    mux_luts = selects * lut_per_mux
    # 3. adder tree: M outputs, K-1 adders of ACC_W bits
    adder_luts = M * (K - 1) * math.ceil(32 / 6)
    # 4. scale: M multipliers (16x32) + rounding
    scale_dsp = M
    # 5. codebook load: measured 58,143 $eq for a 32-entry codebook
    codebook_luts = 58143 if B == 5 else 2000 * nlev
    total_lut = mux_luts + adder_luts + codebook_luts
    return {
        "B": B, "K": K, "M": M,
        "multipliers": mults + scale_dsp,
        "dsp": mults + scale_dsp,
        "mux_count": selects,
        "mux_lut": mux_luts,
        "adder_lut": adder_luts,
        "codebook_lut": codebook_luts,
        "total_lut_est": total_lut,
        "idx_bits": M * K * B,
        "bram36_for_indices": max(1, math.ceil(M * K * B / (36 * 1024))),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/fpga_feasibility.json")
    args = ap.parse_args()

    rows = [estimate(*s[:3]) for s in SHAPES]
    labels = [s[3] for s in SHAPES]

    print("=== MSA tile structural cost (ESTIMATED; Yosys cannot map LUTs) ===")
    print(f"{'shape':24s} {'DSP':>7s} {'muxes':>9s} {'mux LUT':>10s} "
          f"{'adder LUT':>10s} {'TOTAL LUT':>11s}")
    print("-" * 76)
    for lab, r in zip(labels, rows):
        print(f"{lab:24s} {r['dsp']:7d} {r['mux_count']:9d} {r['mux_lut']:10d} "
              f"{r['adder_lut']:10d} {r['total_lut_est']:11d}")

    print()
    print("=== does it fit? (ESTIMATED) ===")
    for dev, cap in DEVICES.items():
        print(f"\n{dev}:  {cap['lut']} LUT, {cap['dsp']} DSP")
        for lab, r in zip(labels, rows):
            dsp_pct = 100 * r["dsp"] / cap["dsp"]
            lut_pct = 100 * r["total_lut_est"] / cap["lut"]
            fits = dsp_pct <= 100 and lut_pct <= 100
            print(f"  {lab:24s} DSP {dsp_pct:6.1f}%  LUT {lut_pct:7.1f}%  "
                  f"{'FITS' if fits else 'DOES NOT FIT'}")

    print()
    print("=== the mux network is the binding constraint ===")
    r = rows[3]
    print(f"large tile (B=5 K=64 M=256):")
    print(f"  multipliers {r['dsp']:>9d}  -> {100*r['dsp']/740:6.1f}% of Artix DSP")
    print(f"  mux network {r['mux_lut']:>9d} LUT -> {100*r['mux_lut']/215360:6.1f}% of Artix LUT")
    print(f"  TOTAL       {r['total_lut_est']:>9d} LUT -> {100*r['total_lut_est']/215360:6.1f}% of Artix LUT")
    print()
    print("=> counting DSPs alone overstates capacity. The select network is")
    print("   2^B x M x K LUT-equivalents and grows with M, which the DSP count")
    print("   does not.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "provenance": "ESTIMATED (structural count + LUT packing model); "
                      "no device synthesis was possible",
        "device_table": DEVICES,
        "shapes": [{"label": l, **r} for l, r in zip(labels, rows)],
    }, indent=2) + "\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
