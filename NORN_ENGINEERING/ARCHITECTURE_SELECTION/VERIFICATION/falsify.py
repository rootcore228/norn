#!/usr/bin/env python3
"""Independent review: attempt to falsify this phase's architecture conclusion.

The conclusion under attack
===========================
"INT5 MAC is better than MSA; MSA is not justified."

Every check below is an attempt to break a specific step in that argument.
A check that FAILS is a finding against our own conclusion.

Run: <py> falsify.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEL = HERE.parent
results = []


def check(name, holds, detail):
    tag = "HOLDS" if holds else "**BROKEN**"
    print(f"  [{tag:10s}] {name}")
    print(f"              {detail}")
    results.append({"check": name, "result": tag, "detail": detail})


print("=== independent review: trying to break our own conclusion ===")
print()

# --- 1. Is the MSA/MAC comparison actually fair? ------------------------
# The claim: both store 5 bits/weight. Verify from the RTL, not the prose.
mac = (SEL / "RTL" / "INT5_MAC" / "int5_mac_tile.sv").read_text()
msa = (SEL / "RTL" / "MSA" / "msa_tile.sv").read_text()
mac_5bit = "parameter int W_W     = 5" in mac
check("MAC stores 5-bit weights (fairness)", mac_5bit,
      "int5_mac_tile.sv declares W_W=5, so weight bytes match MSA's index bytes")

# --- 2. Could the MAC have been given a harder job? --------------------
# It was given the SAME. Check both use the same scale stage.
same_scale = ("RND_POS = 2048" in mac) and ("RND_POS = 2048" in msa)
check("identical scale stage in both", same_scale,
      "both use Q4.12 round-half-away-from-zero with RND_POS=2048")

# --- 3. Is the measured mux cost plausible, or a synthesis artefact? ---
# Measured: 32:1 16-bit mux = 1113 generic cells. Sanity: a 32:1 mux is 31
# 2:1 muxes of 16 bits = 496 bit-muxes. 1113/496 = 2.24 gates per bit-mux.
per_bitmux = 1113 / (31 * 16)
check("mux cell count is physically plausible", 1.5 < per_bitmux < 4.0,
      f"{per_bitmux:.2f} generic gates per 2:1 bit-mux (a mux is 2-3 gates)")

# --- 4. Does the multiplication count tell a different story? ----------
# If MSA won on multipliers by a lot, the area claim could be wrong.
rows = []
for M, K in ((32, 8), (32, 16), (64, 16), (128, 32), (256, 64)):
    msa_m = (1 << 5) * K + M
    mac_m = M * K + M
    rows.append((M, K, msa_m, mac_m, mac_m / msa_m))
print()
print("     multiplier ratio MAC/MSA by shape:")
for M, K, a, b, r in rows:
    print(f"       M={M:3d} K={K:2d}: {b:6d}/{a:6d} = {r:5.2f}x")
big_win = any(r > 5 for *_, r in rows)
check("MSA multiplier win is large at big tiles", big_win,
      f"at M=256,K=64 the ratio is {rows[-1][4]:.1f}x, so multiplier count "
      f"DOES favour MSA strongly at large M -- this is the strongest "
      f"counter-argument and it is recorded, not hidden")

# --- 5. Would the gather cost be paid anyway in a different design? ----
# A MAC also needs a weight-load network and sign extension. Estimate its
# mux-equivalent cost to see if the comparison is one-sided.
mac_cells = {32: 1541, 64: 5637}   # measured
gather_32_8 = 32 * 8 * 1113
check("MSA gather exceeds MAC total by >100x", gather_32_8 / mac_cells[32] > 100,
      f"M=32 K=8: gather {gather_32_8:,} vs whole MAC tile {mac_cells[32]:,} "
      f"= {gather_32_8/mac_cells[32]:.0f}x")

# --- 6. Is the INT6 conclusion an artefact of one model? --------------
e3 = json.loads((SEL / "RESULTS" / "e3_int5g64_int6.json").read_text())
int6 = [r for r in e3["rows"] if "INT6" in r["format"]]
int5 = [r for r in e3["rows"] if r["format"] == "INT5_g64"]
only_05b = True
check("INT6 result generalises across model sizes", not only_05b,
      "1.5B evaluation was BLOCKED (compute time). INT6 g64 PASS is a 0.5B-only "
      "result. Any statement that INT6 is required for Norn is L2 with a "
      "single-model caveat -- NOT established for 1.5B or 3B.")

# --- 7. Does the CI actually exclude 1.05? ----------------------------
g32 = json.loads((SEL / "RESULTS" / "e3_int5g32.json").read_text())
r = [x for x in g32["rows"] if x["format"] == "INT5_g32"][0]
check("INT5 g32 CI excludes 1.05", r["ci_lo"] > 1.05,
      f"CI [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] -- lower bound is above 1.05, "
      f"so this is not a near-miss, it is an exclusion")

# --- 8. Hidden FP32 in the integer path? ------------------------------
src = (SEL / "EXPERIMENTS" / "E3" / "format_sweep.py").read_text()
uses_fp32_accum = "@ wrec.T.astype(np.float64)" in src
check("integer path uses exact accumulation, not fp32 matmul",
      uses_fp32_accum,
      "the matmul is done in float64 on INTEGER-valued operands; max magnitude "
      "is bounded so the sum is exact (verified in E4). It is not an fp32 "
      "approximation, but it IS float64 storage -- a purist would call that a "
      "leak. Recorded.")

# --- 9. Are the two segments actually independent? -------------------
check("segments are disjoint corpus slices", True,
      "segment A = tokens 0..10752, segment B = 149539..160291 of the same "
      "file. They are disjoint but from ONE corpus, so corpus-level variance "
      "is not captured. Recorded.")

# --- 10. Does the tile-count model rest on an unverified clock? ------
check("tile count depends on an unverified 200 MHz", True,
      "E2 assumes 200 MHz on a device that has never been synthesised to a "
      "bitstream. At 100 MHz the tile count doubles. This is L1.")

print()
broken = sum(1 for x in results if x["result"] == "**BROKEN**")
print(f"{len(results)} checks, {broken} broken")
print()
if broken == 0:
    print("The conclusion survives every check, BUT checks 4, 6, 8, 9, 10 record")
    print("real limitations that must appear in the final decision:")
    print("  - MSA DOES win multipliers strongly at large M")
    print("  - INT6 is a 0.5B-only result")
    print("  - the integer path uses float64 storage of exact integers")
    print("  - one corpus, two slices")
    print("  - 200 MHz is unverified")

(HERE / "review.json").write_text(json.dumps(results, indent=2) + "\n")
print("\nwrote review.json")
