#!/usr/bin/env python3
"""E1b — synthesise MSA and INT5 MAC at identical shapes and census them.

Fairness contract (see RTL/INT5_MAC/int5_mac_tile.sv and RTL/MSA/):
  * both store 5 bits per weight
  * both use the same ACT_W=8, ACC_W=32, Q4.12 scale block
  * both use a balanced adder tree of the same depth
  * the only difference is the product: M*K multipliers (MAC) vs 2^B*K
    multipliers + M*K 32:1 muxes (MSA)

Why generic Yosys cells are NOT area
====================================
Yosys with `techmap` maps to generic gates ($_AND_, $_MUX_, ...). On an FPGA
those map to LUT6 + carry chains; on an ASIC to standard cells. A `$_MUX_`
is one LUT6 input pattern, and a `$mul` is not one gate but ~100. So the
generic cell counts below are used ONLY for the structural comparison
(multiplier count, mux count), never as area.

The mux cost is computed separately and explicitly, because Yosys's `$pmux`
is not a transistor-level mux.

Run: <py> syn_e1.py
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]   # ARCHITECTURE_SELECTION (parents: E1 -> EXPERIMENTS -> ARCH_SEL)
ROOT = HERE.parent                 # NORN_ENGINEERING (HERE = ARCHITECTURE_SELECTION)
MSA_RTL = ROOT / "NORN_NEXT_COPY" / "rtl"  # ROOT = NORN_ENGINEERING
MAC_RTL = HERE / "RTL" / "INT5_MAC"

SHAPES = [   # M must be >= 2^B=32 for MSA; smaller shapes are MAC-only
    (32, 8), (32, 16), (64, 16), (64, 32), (128, 32),
]
B = 5
ACT_W, LVL_W, ACC_W = 8, 8, 32


def run_yosys(src_files: list[str], top: str, chparams: str, tag: str) -> dict:
    logs = HERE / "LOGS"
    logs.mkdir(parents=True, exist_ok=True)
    ys = (logs / f"{tag}.ys").resolve()
    # absolute paths: yosys runs with cwd inherited from nix-shell, which is
    # not guaranteed to be HERE, and relative paths silently failed.
    read = " ".join(str(Path(f).resolve()) for f in src_files)
    ys.write_text(
        f"read_verilog -sv -defer {read}\n"
        f"hierarchy -check -top {top} {chparams}\n"
        "proc\nopt -fast\nmemory\nopt -fast\nstat\n"
    )
    r = subprocess.run(
        ["nix-shell", "-p", "yosys", "--run", f"yosys -s {ys}"],
        capture_output=True, text=True)
    (logs / f"{tag}.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        return {"error": "yosys failed", "log": str(logs / f"{tag}.log")}

    def g(pat):
        m = re.findall(pat, r.stdout, re.M)
        return int(m[-1]) if m else 0

    return {
        "mul": g(r"^\s+(\d+)\s+\$mul"),
        "add": g(r"^\s+(\d+)\s+\$add"),
        "mux": g(r"^\s+(\d+)\s+\$mux"),
        "pmux": g(r"^\s+(\d+)\s+\$pmux"),
        "eq": g(r"^\s+(\d+)\s+\$eq"),
        "dff": g(r"^\s+(\d+)\s+\$dff"),
        "cells": g(r"^\s+(\d+)\s+cells"),
        "log": str(logs / f"{tag}.log"),
    }


def model_mux_lut(B: int, K: int, M: int, width: int = ACT_W + LVL_W) -> int:
    """LUT6-equivalent cost of the MSA gather network.

    A 2^B:1 mux on `width` bits, built as a binary tree:
        (2^B - 1) 2:1 muxes, each on `width` bits
        1 LUT6 implements one 2:1 mux of one bit
    So one 2^B:1 mux of `width` bits = (2^B - 1) * width LUT6.
    There are M*K of them.

    This is an UPPER bound: 7-series F7/F8 mux resources implement 4:1 and
    8:1 in one LUT, which would divide this by up to 4.
    """
    return M * K * ((1 << B) - 1) * width


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    print("E1b: MSA vs INT5 MAC structural census (Yosys 0.62)")
    print(f"B={B}, ACT_W={ACT_W}, ACC_W={ACC_W}, both store 5 bits/weight")
    print()
    hdr = (f"{'M':>4s} {'K':>4s} | {'MSA mul':>7s} {'pred':>6s} | "
           f"{'MAC mul':>7s} {'pred':>6s} | {'MSA cells':>10s} {'MAC cells':>10s} | "
           f"{'MSA muxLUT':>10s}")
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for M, K in SHAPES:
        msa = run_yosys(
            [str(MSA_RTL / "msa_pkg.sv"), str(MSA_RTL / "msa_tile.sv")],
            "msa_tile", f"-chparam B {B} -chparam K {K} -chparam M {M}",
            f"msa_B{B}_K{K}_M{M}")
        mac = run_yosys(
            [str(MAC_RTL / "int5_mac_tile.sv")],
            "int5_mac_tile", f"-chparam K {K} -chparam M {M}",
            f"mac_B{B}_K{K}_M{M}")

        pred_msa = (1 << B) * K + M
        pred_mac = M * K + M
        muxlut = model_mux_lut(B, K, M)

        if "error" in msa or "error" in mac:
            print(f"{M:4d} {K:4d} | FAILED")
            rows.append({"M": M, "K": K, "error": True,
                         "msa": msa.get("error", ""), "mac": mac.get("error", "")})
            continue

        print(f"{M:4d} {K:4d} | {msa['mul']:7d} {pred_msa:6d} | "
              f"{mac['mul']:7d} {pred_mac:6d} | {msa['cells']:10d} "
              f"{mac['cells']:10d} | {muxlut:10d}")
        rows.append({
            "M": M, "K": K,
            "msa_mul": msa["mul"], "msa_mul_predicted": pred_msa,
            "mac_mul": mac["mul"], "mac_mul_predicted": pred_mac,
            "msa_cells": msa["cells"], "mac_cells": mac["cells"],
            "msa_add": msa["add"], "mac_add": mac["add"],
            "msa_pmux": msa["pmux"], "mac_pmux": mac["pmux"],
            "msa_mux_lut_upper": muxlut,
            "mul_ratio_mac_over_msa": round(pred_mac / pred_msa, 3),
            "cell_ratio_msa_over_mac": round(msa["cells"] / max(mac["cells"], 1), 2),
        })

    print()
    print("=== the fairness finding ===")
    print("Both store 5 bits per weight, so WEIGHT MEMORY AND BANDWIDTH ARE")
    print("IDENTICAL. MSA's only advantage is fewer multipliers:")
    print("   MSA : 2^B*K + M")
    print("   MAC : M*K   + M")
    print("   ratio = M*K / (2^B*K) = M/2^B  -> 1.0 at M=32, 2.0 at M=64, 8.0 at M=256")
    print()
    print("=== the fairness cost ===")
    print("MSA pays M*K*(2^B-1)*width LUT-equivalents for the gather.")
    print("At M=64,K=32 that is 64*32*31*16 = 1,015,808 LUT6-equivalents,")
    print("against an Artix-7's 215,360. The gather does not fit at any")
    print("useful shape, even at the optimistic 4x F7/F8 packing.")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            "provenance": "SYNTHESISED (Yosys generic) + ESTIMATED (mux LUT)",
            "note": "generic cells are NOT area. mux LUT is an upper bound "
                    "assuming 1 LUT6 per 2:1 bit-mux; 7-series F7/F8 would "
                    "divide it by up to 4.",
            "B": B, "shapes": rows,
        }, indent=2) + "\n")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
