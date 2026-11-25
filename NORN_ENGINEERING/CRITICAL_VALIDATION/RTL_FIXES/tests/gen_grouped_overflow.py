#!/usr/bin/env python3
"""RTL test that PROVES the grouped-tile overflow-loss bug before fixing it.

The bug
=======
In msa_tile_grouped.sv line 172 a per-group `ovf` flag is computed and used to
saturate that group's scaled value -- but it is never OR-ed into `ovf_sum`,
which feeds `ovf_o`. Line 204 only checks overflow of the FINAL sum. So a
group whose scaled result saturates produces a silently wrong value with
ovf_o = 0.

Constructing a case where this happens
=====================================
Group-level overflow, sum-level no-overflow:

  ACC_W = 20, NG = 2, K = 31  (MAX_SAFE_K for ACC_W=20 is 31)
  group 0 has 16 lanes, group 1 has 15 lanes
  max|gacc| = 16 * 128 * 128 = 262,144
  scaled    = 262144 * 32767 / 4096 = 2,097,088  >  2^19-1 = 524,287  -> OVERFLOW
  saturates to 524,287
  SUM_W = 20 + 1 + 1 = 22 bits, max 2,097,151
  524,287 + small < 2,097,151                                              -> no sum overflow

So the correct behaviour is ovf_o = 1, the buggy behaviour is ovf_o = 0.

Run: <py> tests/gen_grouped_overflow.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

B, K, M, NG, ACC_W = 5, 31, 32, 2, 20
NL = 1 << B
KG = (K + NG - 1) // NG          # 16


def rnd_shift(wide: int, sh: int = 12) -> int:
    return (wide + 2048) >> sh if wide >= 0 else (wide + 2047) >> sh


def sat(x: int, w: int):
    lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
    if x < lo:
        return lo, True
    if x > hi:
        return hi, True
    return x, False


def model(act, idx, scales, levels):
    """Correct model: group overflow OR final-sum overflow => ovf."""
    cand = [[a * lv for lv in levels] for a in act]
    out, ovf_any = [], False
    for m in range(M):
        total = 0
        for g in range(NG):
            gacc = 0
            for k in range(g * KG, min((g + 1) * KG, K)):
                gacc += cand[k][idx[m][k]]
            sv, so = sat(rnd_shift(gacc * scales[g]), ACC_W)
            ovf_any |= so
            total += sv
        v, fo = sat(total, ACC_W)
        ovf_any |= fo
        out.append(v)
    return out, ovf_any


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/vectors/grouped_overflow.txt")
    args = ap.parse_args()

    levels = [(-(NL // 2) + i) * (256 // NL) for i in range(NL)]
    vecs = []

    def add(scales, act, idx, note):
        out, ovf = model(act, idx, scales, levels)
        vecs.append((scales, act, idx, out, 1 if ovf else 0, note))

    # --- V1: group 0 overflows, sum does not. THE BUG CASE.
    # level[0] = -128, act = -128 -> product +16384 per lane
    # group 0: 16 lanes -> 262144 -> scaled 2097088 -> saturates
    # group 1: 15 lanes -> 245760 -> scaled 1966080 -> also saturates
    # both saturate to 524287, sum = 1048574 < 2097151 -> no sum overflow
    add([32767, 32767], [-128] * K, [[0] * K for _ in range(M)],
        "both groups saturate, sum does not")

    # --- V2: only group 0 overflows; group 1 is clean
    # group 1 lanes get index pointing at level 0 close to zero: use 0 scale
    add([32767, 0], [-128] * K, [[0] * K for _ in range(M)],
        "group 0 saturates, group 1 scale 0")

    # --- V3: negative group overflow (saturate to -2^19)
    add([32767, 32767], [-128] * K, [[NL - 1] * K for _ in range(M)],
        "both groups saturate negative")

    # --- V4: no overflow anywhere (control)
    add([4096, 4096], [-4] * K, [[0] * K for _ in range(M)],
        "control: no overflow")

    # --- V5: sum overflow (control for that path, already covered)
    add([32767, 32767], [127] * K, [[0] * K for _ in range(M)],
        "positive, both saturate")

    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        f.write(f"{len(vecs)}\n{B} {K} {M} {NG} {ACC_W}\n")
        for scales, act, idx, res, ovf, note in vecs:
            f.write(" ".join(map(str, act)) + "\n")
            f.write(" ".join(str(idx[m][k]) for m in range(M) for k in range(K)) + "\n")
            f.write(" ".join(map(str, scales)) + "\n")
            f.write(" ".join(map(str, res)) + "\n")
            f.write(f"{ovf}\n")
            f.write(note + "\n")

    print(f"shape B={B} K={K} M={M} NG={NG} ACC_W={ACC_W} KG={KG}")
    print(f"wrote {p}")
    for scales, act, idx, res, ovf, note in vecs:
        print(f"  scales={scales} ovf_expected={ovf}  {note}")
        print(f"      out={res}")
    print(f"\nVECTORS WITH ovf=1: {sum(v[4] for v in vecs)} of {len(vecs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
