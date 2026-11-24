#!/usr/bin/env python3
"""Generate test vectors for tb_msa_tile_grouped.cpp.

Same philosophy as gen_vectors.py: adversarial by construction, every expected
value produced by the independent reference model, and the scales deliberately
include unequal, zero and negative values so that a tile which ignored the
per-group scales would fail.

The point of these vectors is to prove the one thing that distinguishes this
tile from msa_tile.sv: that *different scales per reduction group* produce the
arithmetic the model predicts.  A vector set with a single shared scale would
pass on both designs and prove nothing.

Usage
=====
    <py> verification/tb/gen_vectors_grouped.py --out verification/tb/vectors/msa_tile_grouped_vectors.txt
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

from msa_ref import GroupedTile  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=5)
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--NG", type=int, default=4)
    ap.add_argument("--n-random", type=int, default=36)
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--out", default="verification/tb/vectors/msa_tile_grouped_vectors.txt")
    args = ap.parse_args()

    B, K, M, NG = args.B, args.K, args.M, args.NG
    NL = 1 << B
    levels = [(-(NL // 2) + i) * (256 // NL) for i in range(NL)]

    rng = random.Random(args.seed)
    vectors: list[tuple[list[int], list[int], list[list[int]], list[int], int]] = []

    def add(scales: list[int], act: list[int], idx: list[list[int]]) -> None:
        t = GroupedTile(B=B, K=K, M=M, NG=NG)
        t.set_levels(levels)
        t.set_scales(scales)
        out, ovf = t.step(act, idx)
        vectors.append((scales, act, idx, out, 1 if ovf else 0))

    z_act = [0] * K
    z_idx = [[0] * K for _ in range(M)]
    ones = [1] * K
    max_idx = [[NL - 1] * K for _ in range(M)]
    zero_idx = [[0] * K for _ in range(M)]

    # 1. all zeros
    add([4096] * NG, z_act, z_idx)

    # 2. uniform scales, extremes
    add([4096] * NG, [-128] * K, zero_idx)
    add([4096] * NG, ones, max_idx)

    # 3. UNEQUAL scales -- the whole point of this module.
    #    With K=32, NG=4, KG=8: groups contribute 8*level each.
    #    scales 1.0, 0.5, 0.25, 2.0 must produce a weighted sum, not 4x one term.
    unequal = [4096, 2048, 1024, 8192][:NG]
    add(unequal, ones, zero_idx)                    # all groups, level[0]=-128
    add(unequal, ones, max_idx)                     # all groups, level[-1]=+120

    # 4. one group scaled to zero: its contribution must vanish
    for gzero in range(NG):
        s = [4096] * NG
        s[gzero] = 0
        add(s, ones, zero_idx)

    # 5. negative scales flip sign per group
    add([-4096] * NG, ones, max_idx)

    # 6. differing scales per group AND per-channel index patterns
    idx_pat = [[(m + 2 * k) % NL for k in range(K)] for m in range(M)]
    add([4096, 3000, 2048, 1024][:NG], [3] * K, idx_pat)

    # 7. random
    for _ in range(args.n_random):
        a = [max(-128, min(127, int(rng.gauss(0, 26)))) for _ in range(K)]
        ix = [[rng.randrange(NL) for _ in range(K)] for _ in range(M)]
        sc = [rng.choice([4096, 2048, 1024, 3000, 5000, 8192, -2048]) for _ in range(NG)]
        add(sc, a, ix)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        f.write(f"{len(vectors)}\n")
        f.write(f"{B} {K} {M} {NG}\n")
        for scales, act, idx, res, ovf in vectors:
            f.write(" ".join(str(x) for x in act) + "\n")
            f.write(" ".join(str(idx[m][k]) for m in range(M) for k in range(K)) + "\n")
            f.write(" ".join(str(x) for x in scales) + "\n")
            f.write(" ".join(str(x) for x in res) + "\n")
            f.write(f"{ovf}\n")

    print(f"wrote {out_path}")
    print(f"  B={B} K={K} M={M} NG={NG}  KG={K//NG}")
    print(f"  vectors={len(vectors)}  "
          f"distinct-scale-sets={len({tuple(v[0]) for v in vectors})}  "
          f"overflow-expected={sum(v[4] for v in vectors)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
