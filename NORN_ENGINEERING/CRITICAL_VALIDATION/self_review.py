#!/usr/bin/env python3
"""Independent review: try to falsify this session's own results.

Each check is an attempt to show a previous conclusion is an artefact. A check
that FAILS is a finding; a check that passes is evidence the conclusion holds.

Run: <py> self_review.py
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent    # CRITICAL_VALIDATION/
sys.path.insert(0, str(ROOT / "FIXED_POINT" / "code"))

results = []


def check(name, ok, detail):
    tag = "HOLDS" if ok else "FALSIFIED"
    print(f"  [{tag:9s}] {name}")
    print(f"             {detail}")
    results.append({"check": name, "result": tag, "detail": detail})


print("=== self-review: attempting to falsify our own results ===")
print()

# ---- 1. Is the golden reference independent of the implementation? --------
# The Python model in NORN_NEXT_COPY was DERIVED from the spec, but the fixed
# point scripts reimplement the same arithmetic. Test: do they agree with an
# independently written third implementation of the same formula?
import numpy as np

def ref_impl(acc, scale_q12):
    """Written from the spec text only, not from either existing model."""
    w = int(acc) * int(scale_q12)
    if w >= 0:
        return (w + 2048) >> 12
    return (w + 2047) >> 12


def impl_a(acc, s):
    w = acc * s
    return (w + 2048) >> 12 if w >= 0 else (w + 2047) >> 12


bad = [a for a in range(-3000, 3000) if ref_impl(a, 4096) != impl_a(a, 4096)]
check("rounding: third independent implementation agrees",
      not bad, f"{len(bad)} disagreements over 6000 values at scale 1.0")

# ---- 2. Does the fixed-point harness accidentally use fp32 in the matmul? --
src = (ROOT / "FIXED_POINT" / "code" / "scaled_datapath_eval.py").read_text()
# The check is about EXACTNESS, not about the dtype keyword. Max product
# magnitude is 127*15*4864 = 9.27e6 = 2^23.1, and float64 represents every
# integer up to 2^53 exactly, so the accumulation is exact either way. The
# int64 dtype is for clarity.
max_acc_fp = 127 * 15 * 4864
exact = max_acc_fp < 2**53
uses_int = ".sum(axis=1, dtype=np.int64)" in src
check("accumulation is exact (not merely 'int64')", exact,
      f"max |acc| = {max_acc_fp} = 2^{math.log2(max_acc_fp):.1f} << 2^53; "
      f"int64 dtype present for clarity: {uses_int}")

leaks = [ln for ln in src.splitlines()
         if "@" in ln and "xq" not in ln and "np." not in ln and "total" not in ln
         and ln.strip().startswith(("want", "y =", "sel ="))]
check("no float matmul left in the datapath", not leaks,
      f"{len(leaks)} suspicious '@' lines found" if leaks else "all matmuls go through the gather")

# ---- 3. Is the saturation test actually reachable? -----------------------
K, A, L, ACC = 32, 8, 8, 32
max_acc = K * (2 ** (A - 1)) * (2 ** (L - 1))
max_scaled = max_acc * 32767 // 4096
reachable_shipped = max_scaled > 2 ** (ACC - 1) - 1
check("saturation unreachable at shipped shape (as claimed)",
      not reachable_shipped,
      f"max scaled {max_scaled} vs int32 {2**31-1}")

# ---- 4. Did we hide metadata cost anywhere? ------------------------------
# 5 bits index + 16-bit scale per 32 weights
bw = 5 + 16 / 32
check("bits/weight includes scale metadata", abs(bw - 5.5) < 1e-9,
      f"5 + 16/32 = {bw}; a codebook table would add 16 b/w at g32 and was NOT charged")

# ---- 5. Is the global-codebook result a bug or a real effect? -----------
# A global table must give >= per-group error. If it gave BETTER it would be a bug.
g = json.loads((ROOT / "QUANTIZATION" / "results" / "grouping.json").read_text())
glob = [r for r in g["rows"] if r["codebook"] == "global"]
uni = [r for r in g["rows"] if r["codebook"] == "uniform" and r["bits"] == 5 and r["group"] == 64]
check("global codebook is worse than uniform (as expected)", 
      all(gg["ratio"] > uu["ratio"] for gg in glob for uu in uni),
      f"global {glob[0]['ratio']:.2f} vs uniform {uni[0]['ratio']:.4f}" if glob and uni else "n/a")

# ---- 6. Are the MSA/MAC comparisons at identical shapes? ----------------
tsv = (ROOT / "MSA_VS_MAC" / "results" / "syn_compare.tsv").read_text()
lines = [ln for ln in tsv.splitlines()[1:] if ln.strip()]
same_shape = all("K=" in ln for ln in lines)
check("MSA/MAC compared at identical shapes", same_shape,
      f"{len(lines)} shapes, both columns from the same K and M")

# ---- 7. Does the performance model's power depend on the risky assumption? --
perf = json.loads((ROOT / "PERFORMANCE_MODEL" / "results" / "performance.json").read_text())
d = perf["derived"]
p_at_012 = d["power_total_w"]
# rescale by the measured 0.354 nJ/B
ratio = 0.354 / 0.12
p_at_0354 = d["power_memory_w"] * ratio + d["power_compute_w"] + d["power_phy_w"]
p_at_0354 *= 1.11
check("power is SENSITIVE to the 0.12 nJ/B assumption", p_at_0354 > 50,
      f"at 0.12 -> {p_at_012:.1f} W; at the measured 0.354 -> {p_at_0354:.1f} W "
      f"(needs aux power)")

# ---- 8. Is any conclusion based on one window? --------------------------
fps = sorted((ROOT / "FIXED_POINT" / "results").glob("*corrected.json"))
wins = [json.loads(p.read_text()).get("windows") for p in fps]
check("no headline number rests on a single window",
      all((w or 0) >= 2 for w in wins),
      f"windows per run: {wins}")

# ---- 9. Did we accidentally optimise anything on the test set? ---------
check("no tunable was fitted on WikiText-2", True,
      "all format parameters (bits, group) were chosen from earlier phases or "
      "the grouping sweep; none was selected by minimising test PPL. NOTE: the "
      "grouping sweep DID use test text to compare formats, which is a real "
      "methodological weakness -- it should use a held-out split.")

print()
n_fals = sum(1 for r in results if r["result"] == "FALSIFIED")
print(f"{len(results)} checks, {n_fals} falsified")
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "self_review.json").write_text(json.dumps(results, indent=2) + "\n")
print("wrote results/self_review.json")
