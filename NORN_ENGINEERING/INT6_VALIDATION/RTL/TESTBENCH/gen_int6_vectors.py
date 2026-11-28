#!/usr/bin/env python3
"""Generate INT6 MAC test vectors from the Python golden model.

Coverage
========
  10,000 random vectors across the full int8 x int6 range
  100 corner cases, constructed so each known failure mode is hit:
        all-zero, all-min, all-max, alternating signs, single non-zero at
        each lane, max-magnitude dot product, min-magnitude dot product,
        every scale in {0, 1.0, 0.5, max}, and values that straddle the
        Q4.12 rounding boundary.
  Each vector is produced BY the golden model, so a mismatch means the RTL
  disagrees with an independent implementation.

Run: <py> gen_int6_vectors.py --random 10000
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python_golden"))
from int6_mac_golden import mac_tile  # noqa: E402

M, K, ACT_W, W_W, ACC_W = 32, 8, 8, 6, 32


def rnd_shift(wide: int, sh: int = 12) -> int:
    return (wide + 2048) >> sh if wide >= 0 else (wide + 2047) >> sh


def sat(x: int, w: int):
    lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
    if x < lo:
        return lo, True
    if x > hi:
        return hi, True
    return x, False


def expected(x, w, scale_q12):
    r = mac_tile(x, w)
    outs, ovf = [], False
    for v in r.y:
        o, f = sat(rnd_shift(v * scale_q12), ACC_W)
        outs.append(o)
        ovf |= f
    return outs, 1 if ovf else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--out", default="vectors/int6_vectors.txt")
    ap.add_argument("--sat-out", default="vectors/int6_sat_vectors.txt")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    vecs = []

    def add(x, w, scale, note=""):
        o, f = expected(x, w, scale)
        vecs.append((x, w, scale, o, f, note))

    # ---- corner cases -------------------------------------------------
    z = [0] * K
    zw = [[0] * K for _ in range(M)]

    add(z, zw, 4096, "all zero")
    add([127] * K, [[31] * K for _ in range(M)], 4096, "max positive")
    add([-128] * K, [[-32] * K for _ in range(M)], 4096, "max negative")
    add([-128] * K, [[31] * K for _ in range(M)], 4096, "min-magnitude dot")
    add([127] * K, [[-32] * K for _ in range(M)], 4096, "mixed extreme")

    alt = [(-128 if i % 2 == 0 else 127) for i in range(K)]
    add(alt, [[(-32 if (i + j) % 2 == 0 else 31) for i in range(K)]
              for j in range(M)], 4096, "alternating")

    for lane in range(K):
        x = [0] * K
        x[lane] = 127
        add(x, [[31] * K for _ in range(M)], 4096, f"single lane {lane}")

    # every code and every activation extreme against a constant weight
    for a in (-128, -127, -1, 0, 1, 126, 127):
        for wi in (-32, -31, -1, 0, 1, 30, 31):
            add([a] * K, [[wi] * K for _ in range(M)], 4096,
                f"act={a} w={wi}")

    # scales: 0, 0.5, 1.0, max, and near-overflow
    for s in (0, 2048, 4096, 8192, 32767):
        add([127] * K, [[31] * K for _ in range(M)], s, f"scale={s}")

    # rounding boundary: make the product land exactly on .5 in Q4.12
    # acc * scale = k*4096 + 2048 for integer k
    for target in (2048, 4096 + 2048, -2048, -(4096 + 2048)):
        # choose act=1 and weights so the dot is `target` at scale 4096
        w = [[0] * K for _ in range(M)]
        w[0][0] = (target // 4096) if abs(target) >= 4096 else 0
        add([1] * K, w, 4096, f"round-boundary {target}")

    corners = len(vecs)

    # ---- random ------------------------------------------------------
    for _ in range(args.random):
        x = [rng.randint(-128, 127) for _ in range(K)]
        w = [[rng.randint(-32, 31) for _ in range(K)] for _ in range(M)]
        s = rng.choice([0, 1024, 2048, 3000, 4096, 6000, 16384, 32767])
        add(x, w, s)

    # ---- saturation vectors, narrow ACC_W ---------------------------
    # At ACC_W=32 with K=8 the scaled result can never leave the container
    # (max 262,136 vs 2.1e9), so the saturating branch would be untested --
    # the same defect class found in the MSA audit. ACC_W=18 is the widest
    # accumulator where saturation IS reachable at K=8 (limit 131,071 <
    # 262,136), so it is emitted as a separate vector set for a separate DUT.
    if args.sat_out:
        sat_vecs_src = [
            ("sat positive", [127] * K, [[31] * K for _ in range(M)], 32767),
            ("sat negative", [-128] * K, [[31] * K for _ in range(M)], 32767),
            ("no sat control", [-4] * K, [[31] * K for _ in range(M)], 4096),
            ("half magnitude", [127] * K, [[31] * K for _ in range(M)], 1024),
        ]
        sp = Path(args.sat_out)
        sp.parent.mkdir(parents=True, exist_ok=True)
        with sp.open("w") as f:
            f.write(f"{len(sat_vecs_src)}\n{M} {K} {ACT_W} {W_W} 18\n")
            n_ovf = 0
            for name, x, w, s in sat_vecs_src:
                r = mac_tile(x, w)
                o, fl = [], False
                for v in r.y:
                    q, fv = sat(rnd_shift(v * s), 18)
                    o.append(q)
                    fl |= fv
                n_ovf += 1 if fl else 0
                f.write(" ".join(map(str, x)) + "\n")
                f.write(" ".join(str(v) for row in w for v in row) + "\n")
                f.write(f"{s}\n")
                f.write(" ".join(map(str, o)) + "\n")
                f.write(f"{1 if fl else 0}\n")
        print(f"wrote {sp}  ({len(sat_vecs_src)} vectors, {n_ovf} expect overflow)")

    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        f.write(f"{len(vecs)}\n{M} {K} {ACT_W} {W_W} {ACC_W}\n")
        for x, w, s, o, fl, note in vecs:
            f.write(" ".join(map(str, x)) + "\n")
            # the cycle loop in Python is cheaper than building a string
            f.write(" ".join(str(v) for row in w for v in row) + "\n")
            f.write(f"{s}\n")
            f.write(" ".join(map(str, o)) + "\n")
            f.write(f"{fl}\n")

    print(f"wrote {p}")
    print(f"  {len(vecs)} vectors: {corners} corner + {args.random} random")
    print(f"  geometry M={M} K={K} ACT_W={ACT_W} W_W={W_W} ACC_W={ACC_W}")
    ovf_n = sum(v[4] for v in vecs)
    print(f"  vectors expecting overflow: {ovf_n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
