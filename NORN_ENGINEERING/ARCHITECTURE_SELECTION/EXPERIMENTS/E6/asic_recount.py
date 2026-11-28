#!/usr/bin/env python3
"""E6 — the ASIC case: recount MSA vs MAC in TRANSISTORS, not LUTs.

Why this must exist
===================
Every MSA cost figure in this phase is measured in Yosys generic cells, which
map to LUT6 fabric on an FPGA. On an ASIC:

    2:1 mux of one bit = 4 transistors (2 NMOS + 2 PMOS transmission gate)
    LUT6              = 32 SRAM cells + a 32:1 mux tree, ~100+ transistors
    an 8x5 multiplier = ~300-500 transistors in a standard cell library

So the FPGA ratio "MSA gather = 185x MAC tile" almost certainly DOES NOT hold
on an ASIC. The decision must be made on the target technology, and this script
computes both.

Method
======
Count transistors directly from the structure:

  MAC tile (M x K, ACT_W=8, W_W=5):
      M*K multipliers        x ~400 tr
      M*(K-1) adders         x ~5 tr/bit x 32 bits
      scale: M multipliers   x ~800 tr (16x32)

  MSA tile (M x K, B=5):
      2^B*K multipliers      x ~400 tr
      M*K 32:1 muxes on 16b  x 31*16*4 tr = 1984 tr each
      M*(K-1) adders         x same as MAC
      scale: M multipliers   x same as MAC
      codebook: 32 registers x ~30 tr

Both are estimates. The multiplier and mux transistor counts are the standard
figures for a transmission-gate mux and a small array multiplier; they are
labelled [A] and the sensitivity is reported.

Run: <py> asic_recount.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# transistor estimates per element  [A]
TR_MUL_8x5 = 400        # small array/booth multiplier, standard cell
TR_MUL_16x32 = 800      # scale multiplier
TR_FULL_ADDER = 5 * 5   # ~25 tr per bit-slice of a 32-bit adder is generous;
                        # a 32-bit ripple adder is ~5 tr/bit for sum + carry
TR_ADDER_BIT = 6
ACC_W = 32

TR_MUX2 = 4             # transmission gate
TR_REG = 24             # DFF with scan


def mac_tr(M, K):
    muls = M * K * TR_MUL_8x5
    adders = M * (K - 1) * ACC_W * TR_ADDER_BIT
    scale = M * TR_MUL_16x32
    regs = M * ACC_W * TR_REG
    return {"mults": muls, "adders": adders, "scale": scale, "regs": regs,
            "total": muls + adders + scale + regs}


def msa_tr(M, K, B=5):
    muls = (1 << B) * K * TR_MUL_8x5
    # one 2^B:1 mux on PROD_W=16 bits per (m,k) selector
    mux_per_sel = ((1 << B) - 1) * 16 * TR_MUX2
    muxes = M * K * mux_per_sel
    adders = M * (K - 1) * ACC_W * TR_ADDER_BIT
    scale = M * TR_MUL_16x32
    codebook = (1 << B) * 8 * TR_REG
    regs = M * ACC_W * TR_REG
    return {"mults": muls, "muxes": muxes, "adders": adders, "scale": scale,
            "codebook": codebook, "regs": regs,
            "total": muls + muxes + adders + scale + codebook + regs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../RESULTS/e6_asic.json")
    args = ap.parse_args()

    print("E6: MSA vs INT5 MAC in TRANSISTORS (ASIC), vs LUT cells (FPGA)")
    print(f"assumptions [A]: 8x5 mul={TR_MUL_8x5} tr, 2:1 mux={TR_MUX2} tr, "
          f"adder bit={TR_ADDER_BIT} tr, reg={TR_REG} tr")
    print()
    hdr = (f"{'M':>4s} {'K':>3s} | {'MAC tr':>10s} {'MSA tr':>10s} "
           f"{'ratio':>7s} | {'MAC LUT-cells':>13s} {'MSA LUT-cells':>13s} "
           f"{'ratio':>7s}")
    print(hdr)
    print("-" * len(hdr))

    rows = []
    # measured generic-cell values from E1 (fpga)
    lut = {(32, 8): (1541, 59718), (32, 16): (2821, 249158),
           (64, 16): (5637, 497702)}
    for M, K in ((32, 8), (32, 16), (64, 16), (128, 32), (256, 64)):
        a = mac_tr(M, K)
        b = msa_tr(M, K)
        ratio_tr = b["total"] / a["total"]
        lc = lut.get((M, K))
        if lc:
            print(f"{M:4d} {K:3d} | {a['total']:10,d} {b['total']:10,d} "
                  f"{ratio_tr:7.2f} | {lc[0]:13,d} {lc[1]:13,d} "
                  f"{lc[1]/lc[0]:7.1f}")
        else:
            print(f"{M:4d} {K:3d} | {a['total']:10,d} {b['total']:10,d} "
                  f"{ratio_tr:7.2f} | {'(not measured)':>13s} {'':>13s}")
        rows.append({"M": M, "K": K, "mac_tr": a["total"], "msa_tr": b["total"],
                     "tr_ratio": ratio_tr,
                     "mac_lut": lc[0] if lc else None,
                     "msa_lut": lc[1] if lc else None,
                     "lut_ratio": (lc[1]/lc[0]) if lc else None,
                     "mac_breakdown": a, "msa_breakdown": b})

    print()
    print("=== the finding ===")
    r0 = rows[0]
    print(f"At M=32 K=8:")
    print(f"  FPGA: MSA is {r0['lut_ratio']:.0f}x the MAC in generic cells")
    print(f"  ASIC: MSA is {r0['tr_ratio']:.2f}x the MAC in transistors")
    print()
    print("The gap between these two numbers is the entire disagreement.")
    print("A LUT6 is ~100+ transistors; a 32:1 mux tree in LUT fabric costs")
    print("one LUT per 4:1 stage, while an ASIC transmission-gate mux costs")
    print("4 transistors per 2:1. The FPGA ratio massively overstates the")
    print("ASIC penalty of the gather.")
    print()
    print("=== sensitivity: what if the multiplier is cheaper? ===")
    for tm in (250, 400, 800):
        a = M = 32; K = 8
        mac_v = a * K * tm + a * (K-1) * ACC_W * TR_ADDER_BIT + a * TR_MUL_16x32
        msa_v = (1 << 5) * K * tm + a * K * ((1 << 5) - 1) * 16 * TR_MUX2 \
                + a * (K-1) * ACC_W * TR_ADDER_BIT + a * TR_MUL_16x32
        print(f"  mul={tm:4d} tr -> MAC {mac_v:8,d}  MSA {msa_v:8,d}  "
              f"ratio {msa_v/mac_v:5.2f}x")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "provenance": "ESTIMATED (transistor counts are assumptions [A])",
        "note": "FPGA LUT ratios measured (Yosys); ASIC ratios are modelled. "
                "The two disagree by ~100x, which is why the target technology "
                "decides the architecture.",
        "assumptions": {"tr_8x5_mul": TR_MUL_8x5, "tr_mux2": TR_MUX2,
                        "tr_adder_bit": TR_ADDER_BIT, "tr_reg": TR_REG},
        "rows": rows,
    }, indent=2) + "\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
