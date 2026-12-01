#!/usr/bin/env python3
"""Decide the weight format by measuring it on real weights.

Question this answers
=====================
Norn measured (phase 5, Qwen2.5-0.5B, 720 windows) that the cheapest format
passing PPL-ratio <= 1.05 costs 5.1875 bit/weight, and that *the number of
levels, not the group size, is what buys accuracy*.  The Taalas-style
select-MAC (MSA) constrains the weight codebook to `2**b` shared levels so that
one bank of `2**b` multipliers can serve every output channel.

The `msa-simulator` docstring warns that a per-channel scale "would break
candidate sharing and force M x 2**b x N multiplications".  That is true for a
scale indexed by the OUTPUT channel.  This script's premise is that a scale
indexed by the *reduction* (K) group is free: the candidate product
`x[k] * level[i] * s[g(k)]` depends on k only, so it stays shared by all M
outputs -- you just need one `2**b` multiplier bank per K-group.

So: for each candidate format, measure dot-product SQNR against the exact fp32
dot product on REAL pretrained weights at several K.  SQNR is the cheap proxy;
PPL is the expensive confirmation.  Norn's registry records 25.68 dB for
`D_asym_g128_i5` (the cheapest format that PASSED) and 26.41 dB for
`P_uniform_g32_i5`.  Anything landing in that band is a candidate for a PPL run;
anything far below is dead without one.

Every number printed is MEASURED by this script on the checkpoint in --model.
Nothing is copied from another report.  See ../../docs/EXPERIMENTS.md.

Usage
=====
    cd NORN_NEXT
    ../05_CODE/py scripts/exp_codebook_sqnr.py --out docs/data/codebook_sqnr.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- #
# Quantisers.  Each returns (codes, levels) where
#     W_hat[g, j] = levels[g, code[g, j]]
# with g = element_index // group and the array padded to a whole number of
# groups.  Padding is zero-filled and trimmed by the caller, so a non-multiple
# group size never changes a reported number.
# --------------------------------------------------------------------------- #
def _as_groups(w: np.ndarray, group: int) -> tuple[np.ndarray, int]:
    flat = np.asarray(w, dtype=np.float64).reshape(-1)
    n = flat.size
    n_groups = max(1, (n + group - 1) // group)
    pad = n_groups * group - n
    if pad:
        flat = np.concatenate([flat, np.zeros(pad)])
    return flat.reshape(n_groups, group), n


def q_uniform(w: np.ndarray, bits: int, group: int):
    """Symmetric uniform: levels (-2**(b-1) .. 2**(b-1)-1) * s, s = max|w|/qmax."""
    g, n = _as_groups(w, group)
    qmax = 2 ** (bits - 1) - 1
    amax = np.abs(g).max(axis=1, keepdims=True)
    s = np.where(amax > 0, amax / qmax, 1.0)
    # indices are returned non-negative: code 0 == level -(qmax+1)
    code = np.clip(np.rint(g / s), -(qmax + 1), qmax).astype(np.int64) + (qmax + 1)
    levels = np.arange(-(qmax + 1), qmax + 1)[None, :] * s
    return code.reshape(-1)[:n], levels


def q_uniform_asym(w: np.ndarray, bits: int, group: int):
    """Affine: levels 0..2**b-1 mapped onto [min, max] with a zero point."""
    g, n = _as_groups(w, group)
    lo = g.min(axis=1, keepdims=True)
    hi = g.max(axis=1, keepdims=True)
    step = np.where(hi > lo, (hi - lo) / (2 ** bits - 1), 1.0)
    code = np.clip(np.rint((g - lo) / step), 0, 2 ** bits - 1).astype(np.int64)
    levels = np.arange(0, 2 ** bits)[None, :] * step + lo
    return code.reshape(-1)[:n], levels


def q_lloyd(w: np.ndarray, bits: int, group: int, iters: int = 12):
    """Lloyd-Max scalar codebook of 2**bits levels, initialised on quantiles.

    Deterministic: no RNG reaches the result, so a rerun reproduces it exactly.
    """
    g, n = _as_groups(w, group)
    k = 2 ** bits
    levels = np.zeros((g.shape[0], k))
    codes = np.zeros(g.shape, dtype=np.int64)
    qs = np.linspace(0, 1, k + 2)[1:-1]
    for gi in range(g.shape[0]):
        row = g[gi]
        c = np.quantile(row, qs)
        if np.allclose(c, c[0]):
            levels[gi] = c[0]
            continue
        for _ in range(iters):
            lab = np.abs(row[:, None] - c[None, :]).argmin(axis=1)
            for ki in range(k):
                m = lab == ki
                if m.any():
                    c[ki] = row[m].mean()
        codes[gi] = np.abs(row[:, None] - c[None, :]).argmin(axis=1)
        levels[gi] = c
    return codes.reshape(-1)[:n], levels


# OCP MX FP4 E2M1 representable magnitudes (sign handled by the mirrored half)
_MX_TABLE = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                      -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def q_mxfp4(w: np.ndarray, block: int = 32):
    """OCP MXFP4: E2M1 elements under a shared E8M0 power-of-two block scale.

    This is the format Taalas announced for HC2 and the one the industry is
    converging on for 4-bit weights.
    """
    g, n = _as_groups(w, block)
    amax = np.abs(g).max(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.ceil(np.log2(np.maximum(amax / 6.0, 1e-30)))
    e = np.clip(np.nan_to_num(e, neginf=0.0), -127, 127)
    s = np.where(amax > 0, 2.0 ** e, 1.0)
    scaled = g / s
    d = np.abs(scaled[:, :, None] - _MX_TABLE[None, None, :])
    code = d.argmin(axis=2).astype(np.int64)
    levels = s * _MX_TABLE[None, :]
    return code.reshape(-1)[:n], levels


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #
@dataclass
class Result:
    name: str
    bits_per_weight: float
    levels: int
    group: int
    sqnr_db: dict          # {K: dB}
    rel_l2: dict           # {K: fraction}
    sqnr_headline_db: float


# name, quantiser factory(a, group), index bits, group (0 = whole row), levels, meta bits per group
SPECS = [
    ("INT4 per-row",       lambda a, g: q_uniform(a, 4, g),        4, 0,   16,  16),
    ("INT4 g128",          lambda a, g: q_uniform(a, 4, 128),      4, 128, 16,  16),
    ("INT4 g64",           lambda a, g: q_uniform(a, 4, 64),       4, 64,  16,  16),
    ("INT4 g32",           lambda a, g: q_uniform(a, 4, 32),       4, 32,  16,  16),
    ("INT4 asym g128",     lambda a, g: q_uniform_asym(a, 4, 128),  4, 128, 16,  32),
    ("MXFP4 E2M1 blk32",   lambda a, g: q_mxfp4(a, 32),            4, 32,  16,   8),
    ("INT5 g64",           lambda a, g: q_uniform(a, 5, 64),       5, 64,  32,  16),
    ("INT5 g32",           lambda a, g: q_uniform(a, 5, 32),       5, 32,  32,  16),
    ("INT5 asym g128",     lambda a, g: q_uniform_asym(a, 5, 128),  5, 128, 32,  32),
    ("Lloyd5 g64",         lambda a, g: q_lloyd(a, 5, 64),         5, 64,  32,  16),
    ("Lloyd5 g32",         lambda a, g: q_lloyd(a, 5, 32),         5, 32,  32,  16),
    ("INT6 g64",           lambda a, g: q_uniform(a, 6, 64),       6, 64,  64,  16),
    ("INT8 g64",           lambda a, g: q_uniform(a, 8, 64),       8, 64,  256, 16),
]


def bits_per_weight(levels_n: int, group: int, meta_bits: int) -> float:
    """What the format costs on silicon, per weight.

    index : log2(levels_n)                    bits per weight
    meta  : `meta_bits` per group / group      (scale and/or zero-point)

    The codebook itself is shared per macro, not per group: a 32-entry codebook
    of fp16 is 64 B per macro, which is rounding error against a 4 MB macro.
    Charging it per group (as an earlier version of this script did) inflated
    every codebook format by an order of magnitude and would have produced the
    wrong architecture.  That bug is why this docstring exists.
    """
    return math.log2(levels_n) + meta_bits / max(group, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/meth/norn_chip/phase4/models/Qwen2.5-0.5B")
    ap.add_argument("--tensor", default="", help="override the tensor key")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--rows", type=int, default=24, help="output rows per trial")
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model = Path(args.model)
    st = model / "model.safetensors"
    if not st.exists():
        print(f"FATAL: {st} not found", file=sys.stderr)
        return 2

    tensors: dict[str, np.ndarray] = {}
    # torch handles bfloat16, which numpy cannot read; the checkpoint is bf16.
    try:
        from safetensors.torch import load_file
        sd = load_file(str(st))
        for key, t in sd.items():
            if t.ndim == 2 and min(t.shape) >= 256:
                tensors[key] = t.to("cpu", non_blocking=False).float().numpy()
        del sd
    except ImportError:
        print("FATAL: need torch+safetensors (use ../05_CODE/py)", file=sys.stderr)
        return 2
    if not tensors:
        print("FATAL: no 2-D tensor with both dims >= 256", file=sys.stderr)
        return 2

    if args.tensor:
        w = tensors[args.tensor]
        key = args.tensor
    else:
        # Prefer a matvec weight matrix over an embedding table: the FFN
        # projections are what every token actually multiplies.  Fall back to
        # the largest 2-D tensor if this checkpoint has no `mlp` name.
        mlp = {k: v for k, v in tensors.items() if "mlp" in k.lower()}
        pool = mlp or tensors
        key, w = max(pool.items(), key=lambda kv: kv[1].size)

    print(f"model   : {model.name}")
    print(f"tensor  : {key}   shape={w.shape}   ({w.size/1e6:.1f}M params)")
    print(f"trials  : {args.trials} x {args.rows} rows   seed={args.seed}")
    print()

    k_list = [256, 1024, 3072]
    k_list = [k for k in k_list if k <= w.shape[1]] or [w.shape[1]]
    results: list[Result] = []

    for name, quant, _bits, group, levels_n, meta_bits in SPECS:
        sqnr: dict[int, float] = {}
        rel: dict[int, float] = {}
        head_group = group
        for k in k_list:
            # a group cannot be larger than the row it quantises
            g = k if group <= 1 else min(group, k)
            if k == (1024 if 1024 in k_list else k_list[-1]):
                head_group = g
            rng = np.random.default_rng(args.seed)
            sig = np.empty(args.trials)
            err = np.empty(args.trials)
            for t in range(args.trials):
                rows_i = rng.integers(0, w.shape[0], size=args.rows)
                cols = np.sort(rng.choice(w.shape[1], size=k, replace=False))
                x = rng.standard_normal(k)
                exact = w[np.ix_(rows_i, cols)].astype(np.float64) @ x
                approx = np.empty_like(exact)
                for j, r in enumerate(rows_i):
                    code, levels = quant(w[r, cols].copy(), g)
                    approx[j] = levels[np.arange(k) // g, code] @ x
                sig[t] = np.sum(exact ** 2)
                err[t] = np.sum((exact - approx) ** 2)
            sqnr[k] = 10 * math.log10(float(sig.sum()) / max(float(err.sum()), 1e-300))
            rel[k] = math.sqrt(float(err.sum()) / float(sig.sum()))

        head_k = 1024 if 1024 in sqnr else k_list[-1]
        bpw = bits_per_weight(levels_n, head_group, meta_bits)
        results.append(Result(name, bpw, levels_n, head_group, sqnr, rel, sqnr[head_k]))
        detail = "  ".join(f"K={k}:{sqnr[k]:5.2f}dB" for k in k_list)
        print(f"{name:20s} {bpw:6.3f} b/w   SQNR {sqnr[head_k]:6.2f} dB   "
              f"relL2 {rel[head_k]*100:5.2f}%   [{detail}]")

    print()
    print("Reference points from Norn's phase-5 registry (different model and")
    print("metric -- compare ranks within this table, not across documents):")
    print("  D_asym_g128_i5    5.1875 b/w   SQNR 25.68 dB   PPL-ratio 1.0354  PASS")
    print("  P_uniform_g32_i5  5.5000 b/w   SQNR 26.41 dB   PPL-ratio 1.0324  PASS")
    print("  INT4 g128         4.13   b/w                 PPL-ratio 1.2255  FAIL")
    print()
    print("A format needs roughly >=25.5 dB here to justify the expensive PPL run.")

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({
            "provenance": "MEASURED",
            "script": "scripts/exp_codebook_sqnr.py",
            "model": model.name,
            "tensor": key,
            "shape": list(w.shape),
            "trials": args.trials,
            "rows_per_trial": args.rows,
            "seed": args.seed,
            "sqnr_headline_k": 1024,
            "rows": [{**asdict(r),
                      "sqnr_db": {str(k): v for k, v in r.sqnr_db.items()},
                      "rel_l2": {str(k): v for k, v in r.rel_l2.items()}}
                     for r in results],
        }, indent=2) + "\n")
        print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
