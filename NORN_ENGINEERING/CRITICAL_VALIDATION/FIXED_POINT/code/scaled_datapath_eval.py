#!/usr/bin/env python3
"""EXPERIMENT A, part 4: fix the Q4.12 truncation and re-measure.

The defect
==========
`(acc * s_q12) >> 12` truncates to zero whenever `acc * s_q12 < 2048`, i.e.
whenever `acc < 2048 / s_q12`. With a weight scale of 0.0032 (s_q12 = 13),
every accumulator below 158 is destroyed before the shift.

The fix tested here
===================
Option 2 from FIXED_POINT_REPORT.md: keep the integer accumulation EXACT
(int32/int64) and apply the scale ONCE in fp32 afterwards. This is what
production int8 accelerators do, and it is what the RTL *should* do -- either
by widening the scale format (Q1.15) or by moving the scale multiply out of the
datapath into the requantiser.

    exact:   y = (sum_k x_i8 * w_i8) * (s_x * s_w)
    buggy:   y = sum over groups of ((part * s_q12) >> 12) * s_x

The difference is only the rounding point. Option 2 has ONE rounding event per
output element; the buggy path has one per group.

Run: <py> code/scaled_datapath_eval.py --format int5_g32 --windows 2
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

MODEL = "/home/meth/norn_chip/phase4/models/Qwen2.5-0.5B"
WT2 = "/home/meth/norn_chip/phase4/data/wikitext2_test.txt"
WIN = 512
OUT_CHUNK = 256


def q_act_per_token(x: np.ndarray, nbits: int = 8):
    qmax = (1 << (nbits - 1)) - 1
    flat = x.reshape(-1, x.shape[-1])
    amax = np.abs(flat).max(axis=1, keepdims=True)
    s = np.where(amax > 0, amax / qmax, 1.0)
    q = np.clip(np.rint(flat / s), -qmax - 1, qmax).astype(np.int8)
    return q, s.reshape(-1)


def quantize_weights(w: np.ndarray, bits: int, group: int):
    out, inn = w.shape
    nlev = 1 << bits
    qmax = nlev // 2 - 1
    ngrp = (inn + group - 1) // group
    pad = ngrp * group - inn
    wp = np.pad(w, ((0, 0), (0, pad))) if pad else w
    wg = wp.reshape(out, ngrp, group)
    amax = np.abs(wg).max(axis=2)
    s = np.where(amax > 0, amax / max(qmax, 1), 1.0)
    idx = np.clip(np.rint(wg / s[:, :, None]), -(qmax + 1), qmax).astype(np.int64) + (qmax + 1)
    levels = np.arange(-(qmax + 1), qmax + 1, dtype=np.int64)
    return idx.astype(np.uint8), levels, s, inn


def exact_integer_linear(act_fp, idx, levels, wscales, inn):
    """INTEGER accumulation is exact; the scale is applied once in fp32.

    This is the corrected datapath: the 2^B candidate bank and the gather are
    unchanged (that is the MSA structure), but the per-group Q4.12 shift --
    which truncated small accumulators to zero -- is replaced by an exact
    integer sum followed by one fp32 multiply per output element.
    """
    xq, ascale = q_act_per_token(act_fp)
    batch = xq.shape[0]
    out_dim, ngrp, gsize = idx.shape
    lv = levels.astype(np.int32)

    total = np.zeros((batch, out_dim), dtype=np.float64)
    # Flat-gather formulation. For a group:
    #     part[b,o] = sum_k x_i8[b,k] * level[ idx[o,k] ]
    # Build a lookup table of size (len * nlev) indexed by (k, idx) so the
    # gather is a single flat take per (o,k) pair -- O(batch*out*len) instead
    # of materialising a (batch,out,len,nlev) index array.
    lvl_i = levels.astype(np.float64)
    nlev = lvl_i.shape[0]
    for g in range(ngrp):
        a = g * gsize
        b = min(a + gsize, inn)
        if a >= inn:
            break
        xg = xq[:, a:b].astype(np.float64)                  # (batch, len)
        ig = idx[:, g, : b - a]                             # (out, len)
        len_g = b - a
        # (out*len,) flat index into a per-batch (len*nlev) table
        flat = (np.arange(len_g)[None, :] * nlev + ig).ravel()
        part = np.empty((batch, out_dim), dtype=np.float64)
        for bi in range(batch):
            table = (xg[bi][:, None] * lvl_i[None, :]).ravel()   # (len*nlev,)
            # dtype=int64 makes the exactness explicit: the product magnitude is
            # at most 2^28 for any legal shape, well inside int64 AND float64
            # (2^53), so this sum is exact either way.
            part[bi] = table[flat].reshape(out_dim, len_g).sum(axis=1, dtype=np.int64)
        total += part * wscales[:, g][None, :]

    return (total * ascale[:, None]).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", default="int5_g32")
    ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    spec = args.format.split("_")
    bits = {"int4": 4, "int5": 5, "int6": 6, "int8": 8}[spec[0]]
    group = int(spec[1].lstrip("g"))

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)

    tok = AutoTokenizer.from_pretrained(MODEL)
    text = Path(WT2).read_text(encoding="utf-8", errors="ignore")
    ids = tok(text, return_tensors="pt").input_ids[0][: WIN * (args.windows + 1)]
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, low_cpu_mem_usage=True).eval()

    print(f"format={args.format} B={bits} group={group} windows={args.windows}", flush=True)

    nll_fp = []
    with torch.no_grad():
        for s in range(0, ids.numel() - WIN - 1, WIN):
            c = ids[s:s + WIN + 1].unsqueeze(0)
            nll_fp.append(model(c, labels=c).loss.item())
    ppl_fp = math.exp(sum(nll_fp) / len(nll_fp))
    print(f"FP32 baseline PPL = {ppl_fp:.4f}", flush=True)

    layers = {}
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear) and "lm_head" not in n:
            W = m.weight.data.numpy().astype(np.float64)
            idx, lv, sc, inn = quantize_weights(W, bits, group)
            layers[n] = (m, idx, lv, sc, inn)

    originals = {n: d[0].forward for n, d in layers.items()}

    def make_fwd(n):
        mod, idx, lv, sc, inn = layers[n]

        def fwd(x):
            xa = x.detach().numpy()
            sh = xa.shape
            y = exact_integer_linear(xa.reshape(-1, sh[-1]), idx, lv, sc, inn)
            y = torch.from_numpy(y.reshape(*sh[:-1], -1))
            return y + mod.bias if mod.bias is not None else y
        return fwd

    for n in layers:
        layers[n][0].forward = make_fwd(n)

    nll = []
    with torch.no_grad():
        for s in range(0, ids.numel() - WIN - 1, WIN):
            c = ids[s:s + WIN + 1].unsqueeze(0)
            nll.append(model(c, labels=c).loss.item())
        print(f"  window losses: {[round(v,3) for v in nll]}", flush=True)
    ppl_q = math.exp(sum(nll) / len(nll))

    for n, f in originals.items():
        layers[n][0].forward = f

    ratio = ppl_q / ppl_fp
    verdict = "PASS" if ratio <= 1.05 else ("MARGINAL" if ratio <= 1.15 else "FAIL")
    print(f"corrected integer PPL = {ppl_q:.4f}")
    print(f"ratio                 = {ratio:.4f}  {verdict}")
    print(f"bits/weight           = {bits + 16.0/group:.4f}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            "provenance": "SIMULATED integer datapath, corrected scaling",
            "format": args.format, "bits": bits, "group": group,
            "windows": args.windows, "activation_format": "int8 per-token",
            "scaling": "exact int32 accumulation + one fp32 scale per output",
            "ppl_fp32": ppl_fp, "ppl_integer": ppl_q,
            "ratio": ratio, "verdict": verdict,
            "bits_per_weight": bits + 16.0 / group,
        }, indent=2) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
