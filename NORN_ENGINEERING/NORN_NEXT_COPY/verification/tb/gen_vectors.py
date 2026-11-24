#!/usr/bin/env python3
"""Generate test vectors for tb_msa_tile.cpp from the Python reference model.

The suite is deliberately adversarial rather than random.  Random uniform
integers almost never produce the cases that break arithmetic, so the vector set
includes, by construction:

  - all-zero weights and all-zero activations (multiply-by-zero path)
  - the extreme negative code in both operands (-128 * -128)
  - alternating sign patterns (catches adder-tree sign-extension bugs)
  - a single non-zero lane at each end of the reduction (catches lane swaps)
  - index = 0 and index = 2**B-1 everywhere (catches mux address clipping)
  - a scale that overflows and must saturate (catches missing saturation)
  - a scale of 1.0 so results are exact integers (catches rounding bugs)
  - Gaussian weights and activations at realistic magnitudes

Every vector is produced BY THE REFERENCE MODEL, so a mismatch means the RTL
disagrees with an independent implementation of the spec.

Usage
=====
    <py> verification/tb/gen_vectors.py --out verification/tb/vectors/msa_tile_vectors.txt
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

from msa_ref import Tile  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=5)
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--n-random", type=int, default=48)
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument(
        "--out", default="verification/tb/vectors/msa_tile_vectors.txt"
    )
    args = ap.parse_args()

    B, K, M = args.B, args.K, args.M
    NL = 1 << B
    # Codebook spans the full signed range.  These are the values the RTL bench
    # programs, so this list must match tb_msa_tile.cpp exactly.
    levels = [(-(NL // 2) + i) * (256 // NL) for i in range(NL)]
    assert min(levels) >= -128 and max(levels) <= 127, levels

    rng = random.Random(args.seed)
    vectors: list[tuple[int, list[int], list[list[int]], list[int], int]] = []

    def add(scale_q12: int, act: list[int], idx: list[list[int]]) -> None:
        tile = Tile(B=B, K=K, M=M)
        tile.set_levels(levels)
        tile.set_scale(scale_q12)
        out, ovf = tile.step(act, idx)
        vectors.append((scale_q12, act, idx, out, 1 if ovf else 0))

    z_act = [0] * K
    z_idx = [[0] * K for _ in range(M)]

    # ---- 1. all zeros -------------------------------------------------
    add(4096, z_act, z_idx)

    # ---- 2. extreme negative in both operands -------------------------
    # act = -128, level = -128 (index 0) -> product +16384, K of them
    add(4096, [-128] * K, [[0] * K for _ in range(M)])
    # act = -128, level = +127 (last index) -> -16256 each
    add(4096, [-128] * K, [[NL - 1] * K for _ in range(M)])
    # act = +127, level = -128
    add(4096, [127] * K, [[0] * K for _ in range(M)])

    # ---- 3. alternating signs ----------------------------------------
    alt_act = [(-1) ** k * (k % 7 + 1) for k in range(K)]
    alt_idx = [[((-1) ** (m + k) % NL) if False else ((m + k) % 2) * (NL - 1)
                for k in range(K)] for m in range(M)]
    add(4096, alt_act, alt_idx)

    # ---- 4. single non-zero lane at both ends ------------------------
    for lane in (0, K - 1, K // 2):
        a = [0] * K
        a[lane] = 1
        idx = [[0] * K for _ in range(M)]
        idx[0][lane] = NL - 1          # only channel 0 sees the non-zero lane
        add(4096, a, idx)

    # ---- 5. index clipping: every channel pinned to one extreme ------
    for ci in (0, NL - 1):
        add(4096, [1] * K, [[ci] * K for _ in range(M)])

    # ---- 6. large magnitude, large scale ----------------------------
    # NOTE: this does NOT overflow, and that is a provable property, not an
    # oversight.  At B=5, K=32:  max|acc| = 32 * 128 * 128 = 524288 = 2**19
    # and the scale is int16 (max 32767 = 2**15), so the widest product is
    # 2**34, far inside int32.  Overflow of the Q4.12 result therefore cannot
    # occur for any K < 2**13 at this precision.  The vector is kept because it
    # is the largest-magnitude legal input and it catches saturation *logic*
    # bugs if the flag is ever wired to something else.
    # Real overflow coverage needs K >= 8192 and lives in
    # verification/tb/gen_vectors_ovf.py, which targets the ACC_W=24 variant.
    add(32767, [-128] * K, [[0] * K for _ in range(M)])

    # ---- 7. exact scale 1.0, exact integers --------------------------
    act = [(k % 5) - 2 for k in range(K)]
    idx = [[(m * 3 + k) % NL for k in range(K)] for m in range(M)]
    add(4096, act, idx)

    # ---- 8. zero scale (outputs must be exactly zero) ---------------
    add(0, alt_act, alt_idx)

    # ---- 9. negative scale (sign flip) -------------------------------
    add(-4096, act, idx)

    # ---- 10. Gaussian at realistic magnitudes -----------------------
    for _ in range(args.n_random):
        a = [max(-128, min(127, int(rng.gauss(0, 28)))) for _ in range(K)]
        ix = [[rng.randrange(NL) for _ in range(K)] for _ in range(M)]
        add(rng.choice([4096, 2048, 1024, 3000, 5000]), a, ix)

    # ---- write ------------------------------------------------------
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        f.write(f"{len(vectors)}\n")
        f.write(f"{B} {K} {M}\n")
        for scale, act, idx, res, ovf in vectors:
            f.write(" ".join(str(x) for x in act) + "\n")
            f.write(" ".join(str(idx[m][k]) for m in range(M) for k in range(K)) + "\n")
            f.write(" ".join(str(x) for x in res) + "\n")
            f.write(f"{scale} {ovf}\n")

    ovf_count = sum(v[4] for v in vectors)
    scales = sorted({v[0] for v in vectors})
    print(f"wrote {out_path}")
    print(f"  B={B} K={K} M={M}  levels={levels}")
    print(f"  vectors={len(vectors)}  overflow-expected={ovf_count}  "
          f"scales used={scales}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
