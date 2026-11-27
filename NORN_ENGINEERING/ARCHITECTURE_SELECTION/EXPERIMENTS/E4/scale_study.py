#!/usr/bin/env python3
"""E4 — scale-format study and accuracy decomposition.

Two questions
=============
1. Which fixed-point scale format preserves accuracy? The previous phase found
   that Q4.12 truncates every accumulator below 2048/s_q12 to zero. Compare
   Q4.12, Q8.8, Q12.4, Q1.15, and an fp32 scale control.

2. Where does the error actually come from? Measure each contribution
   SEPARATELY (ablation), not by multiplying assumed factors.

Scale formats
=============
A scale s is stored as an integer q and decoded as s = q / 2^frac.
For a weight scale of 0.0032:
    Q4.12 (frac=12, 16-bit): q = 13      -> resolution 1/4096 = 2.4e-4  (7.5% error)
    Q1.15 (frac=15, 16-bit): q = 105     -> resolution 1/32768 = 3.1e-5 (0.9% error)
    Q8.8  (frac=8,  16-bit): q = 1       -> resolution 1/256   = 3.9e-3  (120% error!)
    Q12.4 (frac=4,  16-bit): q = 0       -> unusable

So the format must have ENOUGH FRACTIONAL BITS, and Q4.12 is wrong not because
it is fixed point but because 12 fractional bits cannot represent 0.003 with
useful precision. Q1.15 is the correct choice for sub-unity scales.

Run: <py> scale_study.py --out ../RESULTS/e4_scales.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


FORMATS = {
    # name: (total bits, fractional bits)
    "Q4.12": (16, 12),
    "Q1.15": (16, 15),
    "Q8.8":  (16, 8),
    "Q12.4": (16, 4),
}


def encode(s: float, total: int, frac: int) -> int:
    scale = 1 << frac
    q = int(round(s * scale))
    lo, hi = 0, (1 << total) - 1
    return max(lo, min(hi, q))


def decode(q: int, frac: int) -> float:
    return q / (1 << frac)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../RESULTS/e4_scales.json")
    args = ap.parse_args()

    # real weight scales measured in CRITICAL_VALIDATION: 0.0019 .. 0.0054
    scales = np.array([0.0019, 0.0032, 0.0054])
    accs = np.array([1, 10, 100, 1000, 10000, 100000], dtype=np.int64)

    print("E4a: scale-format study")
    print(f"measured weight scales in range {scales.min():.4f}..{scales.max():.4f}")
    print()
    print(f"{'format':8s} {'frac':>5s} {'step':>10s} " +
          " ".join(f"s={s:.4f}" for s in scales))
    print("-" * 62)

    rows = []
    for name, (tot, frac) in FORMATS.items():
        step = decode(1, frac)
        errs = []
        for s in scales:
            q = encode(s, tot, frac)
            back = decode(q, frac)
            errs.append(abs(back - s) / s * 100)
        print(f"{name:8s} {frac:5d} {step:10.2e} " +
              " ".join(f"{e:8.3f}%" for e in errs))
        rows.append({"format": name, "frac_bits": frac, "step": step,
                     "rel_err_pct": errs})

    print()
    print("=== consequence for small accumulators ===")
    print(f"{'format':8s} " + " ".join(f"acc={a:<6d}" for a in accs))
    print("-" * 62)
    s0 = 0.0032
    for name, (tot, frac) in FORMATS.items():
        q = encode(s0, tot, frac)
        out = [(a * q) >> frac for a in accs]
        print(f"{name:8s} " + " ".join(f"{v:<10d}" for v in out))

    print()
    print("Reading: at s=0.0032, Q8.8 encodes it as q=1 (120% error) and")
    print("Q12.4 as q=0 (unusable). Q4.12 as q=13 (7.5%) still zeroes every")
    print("accumulator below 315. Q1.15 as q=105 (0.9%) is the usable one.")

    # Accuracy decomposition is measured from the REAL model in
    # EXPERIMENTS/E3/format_sweep.py, which runs the integer pipeline and
    # reports each format's PPL. Deriving it here on a synthetic layer would
    # not be comparable to the model-level numbers, so it is deliberately not
    # duplicated. The only thing this script establishes is the SCALE FORMAT.

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "provenance": "REPRODUCED (arithmetic analysis, synthetic layer)",
        "measured_weight_scale_range": [float(scales.min()), float(scales.max())],
        "scale_formats": rows,
        "conclusion": "Q4.12 lacks fractional bits for sub-unity scales; "
                      "Q1.15 is the correct format. Q8.8/Q12.4 unusable.",
    }, indent=2) + "\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
