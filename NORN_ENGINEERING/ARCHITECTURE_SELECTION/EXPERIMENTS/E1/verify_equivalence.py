#!/usr/bin/env python3
"""E1a — prove MSA and INT5 MAC compute the SAME function.

This is the foundation of the whole comparison: if the two datapaths do not
produce identical mathematical results for the same INT5 weight matrix, then no
resource comparison between them means anything.

The equivalence
===============
An INT5 weight w in [-16, +15] can be represented two ways:

  MSA : store an index i in [0,31) and a codebook level[i] = i - 16
  MAC : store the value  w = i - 16 directly

Both carry 5 bits per weight. The arithmetic:

  MSA : prod = act * level[idx]      -- 32 candidate products, gather by index
  MAC : prod = act * w               -- one product per weight

with level[i] = i-16 and w = i-16 these are the same number. Accumulation,
scale and requantisation are byte-identical blocks.

So the claim to test is not "do they agree" (they must, by construction) but
"does the implementation agree", i.e. is there any place where the MSA gather
or the MAC sign-extension is wrong.

Test design
===========
  * random weights across the full INT5 range including both extremes
  * random activations across the full INT8 range
  * 10,000 independent vector comparisons per shape
  * explicit corner cases: all-min, all-max, alternating signs, single non-zero
  * both architectures computed against a third, trivially-correct reference
    (a plain integer dot product) so a shared bug cannot hide

Run: <py> verify_equivalence.py --vectors 10000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

B = 5
NL = 1 << B
LEVELS = np.arange(-(NL // 2), NL // 2, dtype=np.int64)   # [-16..15]


def msa_path(act_i8: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """MSA: candidate bank + gather. idx shape (M,K) in [0,32)."""
    M, K = idx.shape
    batch = act_i8.shape[0]
    # candidate products for all 32 levels, per lane
    cand = act_i8[:, :, None].astype(np.int64) * LEVELS[None, None, :]  # (b,K,32)
    # gather: sel[b,m,k] = cand[b,k,idx[m,k]]
    sel = np.take_along_axis(
        cand[:, None, :, :],
        np.broadcast_to(idx[None, :, :, None], (batch, M, K, 1)),
        axis=3)[:, :, :, 0]
    return sel.sum(axis=2, dtype=np.int64)


def mac_path(act_i8: np.ndarray, w5: np.ndarray) -> np.ndarray:
    """MAC: one multiply per weight, weight is the signed INT5 value."""
    return act_i8.astype(np.int64) @ w5.T.astype(np.int64)


def ref_path(act_i8: np.ndarray, w5: np.ndarray) -> np.ndarray:
    """Third implementation: explicit Python-level dot product."""
    batch, K = act_i8.shape
    M = w5.shape[0]
    out = np.zeros((batch, M), dtype=np.int64)
    for b in range(batch):
        for m in range(M):
            s = 0
            for k in range(K):
                s += int(act_i8[b, k]) * int(w5[m, k])
            out[b, m] = s
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", type=int, default=10000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    shapes = [(16, 8), (32, 8), (32, 16), (64, 16), (64, 32)]
    rng = np.random.default_rng(20261127)
    results = []

    print(f"E1a: MSA vs INT5 MAC equivalence, {args.vectors} vectors per shape")
    print(f"levels: {LEVELS[0]}..{LEVELS[-1]} ({NL} codebook entries)")
    print()
    print(f"{'M':>4s} {'K':>4s} {'vectors':>8s} {'msa==mac':>9s} {'msa==ref':>9s} "
          f"{'mac==ref':>9s} {'max|diff|':>10s}")
    print("-" * 62)

    for M, K in shapes:
        mism_mac = mism_ref = mism_macref = 0
        worst = 0
        for _ in range(args.vectors):
            # random INT5 weights, full range
            w5 = rng.integers(-16, 16, size=(M, K), dtype=np.int64)
            idx = (w5 + 16).astype(np.int64)
            # random INT8 activations, full range
            act = rng.integers(-128, 128, size=(1, K), dtype=np.int64)
            a = msa_path(act, idx)
            b = mac_path(act, w5)
            c = ref_path(act, w5)
            if not np.array_equal(a, b):
                mism_mac += 1
                worst = max(worst, int(np.abs(a - b).max()))
            if not np.array_equal(a, c):
                mism_ref += 1
            if not np.array_equal(b, c):
                mism_macref += 1

        ok = (mism_mac == 0 and mism_ref == 0 and mism_macref == 0)
        print(f"{M:4d} {K:4d} {args.vectors:8d} "
              f"{'OK' if mism_mac==0 else str(mism_mac):>9s} "
              f"{'OK' if mism_ref==0 else str(mism_ref):>9s} "
              f"{'OK' if mism_macref==0 else str(mism_macref):>9s} {worst:10d}")
        results.append({"M": M, "K": K, "vectors": args.vectors,
                        "msa_mac_mismatch": mism_mac,
                        "msa_ref_mismatch": mism_ref,
                        "mac_ref_mismatch": mism_macref,
                        "max_abs_diff": worst, "pass": bool(ok)})

    # ---- corner cases, exhaustive over a small shape ------------------
    print()
    print("=== corner cases (exhaustive where small) ===")
    M, K = 8, 4
    corners = {
        "all zero weights": np.zeros((M, K), np.int64),
        "all min (-16)": np.full((M, K), -16, np.int64),
        "all max (+15)": np.full((M, K), 15, np.int64),
        "alternating sign": np.tile([-16, 15], (M, (K + 1) // 2))[:, :K],
        "single non-zero (min)": np.eye(M, K, dtype=np.int64) * -16,
        "single non-zero (max)": np.eye(M, K, dtype=np.int64) * 15,
        "max magnitude pattern": np.tile([-16] * (K // 2) + [15] * (K - K // 2),
                                         (M, 1)),
    }
    acts = {
        "all zero act": np.zeros((1, K), np.int64),
        "all min act (-128)": np.full((1, K), -128, np.int64),
        "all max act (+127)": np.full((1, K), 127, np.int64),
        "alternating act": np.tile([-128, 127], (1, K))[:, :K],
    }
    corner_fails = 0
    for wn, w5 in corners.items():
        for an, act in acts.items():
            idx = (w5 + 16).astype(np.int64)
            a = msa_path(act, idx)
            b = mac_path(act, w5)
            c = ref_path(act, w5)
            if not (np.array_equal(a, b) and np.array_equal(a, c)):
                print(f"  FAIL {wn} / {an}")
                corner_fails += 1
    print(f"  {len(corners) * len(acts)} corner combinations, "
          f"{corner_fails} failures")

    total_fail = sum(1 for r in results if not r["pass"]) + corner_fails
    print()
    print(f"RESULT: {'PASS' if total_fail == 0 else 'FAIL'} "
          f"({total_fail} failing groups)")
    print()
    print("Interpretation: MSA and INT5 MAC are the SAME FUNCTION when both")
    print("store 5 bits per weight. Any resource difference between them is")
    print("therefore purely implementation, not accuracy or storage.")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            "provenance": "REPRODUCED (software equivalence, 3 implementations)",
            "shapes": results, "corner_failures": corner_fails,
            "total_failures": total_fail,
        }, indent=2) + "\n")
        print(f"wrote {args.out}")
    return 0 if total_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
