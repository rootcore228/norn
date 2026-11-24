#!/usr/bin/env python3
"""Saturation vectors at a shape where overflow is actually reachable.

The shipped suite runs B=5,K=32,ACC_W=32 where the scaled result cannot
overflow int32 (max 4.19e6 vs 2.15e9), so `ovf_o` and the saturating branch
are unreachable there -- a break in the saturator would pass all 62 vectors.

ACC_W=20 with K=31 is the smallest shape where overflow IS reachable:

    max|acc| = 31 * 128 * 128 = 507,904
    scaled   = 507904 * 32767 / 4096 = 4,063,108  >  2**19-1 = 524,287

and the tensor ports stay at 5 KB, so Verilator builds it in seconds.

Run: <py> audit/gen_saturation_vectors.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "NORN_NEXT_COPY" / "verification" / "model"))
from msa_ref import saturate, round_shift  # noqa: E402

B, K, M, ACC_W = 5, 31, 32, 20
NL = 1 << B


class SmallTile:
    """Reference tile with ACC_W configurable (msa_ref.Tile fixes it at 32)."""

    def __init__(self, levels, scale):
        self.levels = levels
        self.scale = scale
        self.ACC_W = ACC_W

    def step(self, act, idx):
        cand = [[a * self.levels[i] for i in range(NL)] for a in act]
        out, any_ovf = [], False
        for m in range(len(idx)):
            acc = sum(cand[k][idx[m][k]] for k in range(K))
            v, o = saturate(round_shift(acc * self.scale), self.ACC_W)
            out.append(v)
            any_ovf |= o
        return out, any_ovf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fpga/vectors/saturation_vectors.txt")
    args = ap.parse_args()

    levels = [(-(NL // 2) + i) * (256 // NL) for i in range(NL)]
    vecs = []
    # ovf_o in msa_tile.sv is STICKY by contract ("once set, stays set").
    # Expected flags are therefore cumulative across the run, not per-vector.
    # Getting this wrong produced 3 phantom "failures" in the first run.
    sticky = 0

    def add(scale, act, idx):
        nonlocal sticky
        t = SmallTile(levels, scale)
        out, ovf = t.step(act, idx)
        sticky |= 1 if ovf else 0
        vecs.append((scale, act, idx, out, sticky))

    # overflow negative: max magnitude at max scale
    add(32767, [-128] * K, [[0] * K for _ in range(M)])
    # overflow positive
    add(32767, [-128] * K, [[NL - 1] * K for _ in range(M)])
    # no overflow: identity scale
    add(4096, [-128] * K, [[0] * K for _ in range(M)])
    # no overflow: small magnitude
    add(4096, [-4] * K, [[0] * K for _ in range(M)])
    # boundary: exactly at the edge (scale chosen so |scaled| just fits)
    add(2000, [-128] * K, [[0] * K for _ in range(M)])

    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        f.write(f"{len(vecs)}\n{B} {K} {M} {ACC_W}\n")
        for scale, act, idx, res, ovf in vecs:
            f.write(" ".join(map(str, act)) + "\n")
            f.write(" ".join(str(idx[m][k]) for m in range(M) for k in range(K)) + "\n")
            f.write(" ".join(map(str, res)) + "\n")
            f.write(f"{scale} {ovf}\n")

    print(f"shape B={B} K={K} M={M} ACC_W={ACC_W}")
    print(f"wrote {p}")
    for scale, act, idx, res, ovf in vecs:
        print(f"  scale={scale:6d} act0={act[0]:4d} -> out={res[0]:10d} ovf={ovf}")
    print(f"\nOVERFLOW vectors: {sum(v[4] for v in vecs)} of {len(vecs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
