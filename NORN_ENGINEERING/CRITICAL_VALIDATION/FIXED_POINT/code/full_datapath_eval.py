#!/usr/bin/env python3
"""EXPERIMENT A — the real end-to-end fixed-point datapath, vectorised.

Design of the integer path (matches rtl/msa_tile.sv + msa_tile_grouped.sv)
=========================================================================
For each Linear layer, with activation x (fp32, from the previous block):

  1. act_i8, act_scale = per-channel int8 quantise(x)
  2. for each reduction group g of size G:
       a. candidate bank: cand[b,k,i] = act_i8[b,k] * level[i]   (int16 exact)
          -- i runs over the 2^B codebook entries; this is the 2^B*K multiplier
          -- bank, which is the whole point of MSA
       b. select: sel[b,k] = cand[b,k, idx[o,k]]  (a gather, no arithmetic)
       c. accumulate: part[b,o] = sum_k sel[b,k]                  (int64)
       d. scale: Q4.12 with round-half-away-from-zero, saturate to int32
  3. sum the scaled groups, saturate to int32
  4. dequantise with act_scale * weight_scale for the next fp32 block

The weight is never multiplied by the activation directly: it only steers a
gather. That is the architectural claim, and this script implements it.

Why the first attempt failed (recorded, not hidden)
===================================================
Version 1 used PER-TENSOR int8 activations and produced PPL 618,316,361.
`activation_quant_study.py` proved the cause: this model's activation tensors
reach amax/amean = 22,107:1, so a per-tensor step is 174x the mean signal.
Per-channel activations give 1.0047, per-tensor gives 4.1173. The activation
format must be per-channel.

Run: <py> code/full_datapath_eval.py --format int5_g32 --windows 2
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
OUT_CHUNK = 256        # bound peak memory in the gather


def q_act_per_token(x: np.ndarray, nbits: int = 8):
    """int8 activations, ONE SCALE PER TOKEN (row of the batch*seq matrix).

    This is the architectural choice, and it is forced by the datapath:

    A per-CHANNEL activation scale varies along the reduction axis K, so it
    sits INSIDE the dot product and cannot be factored out of the integer
    accumulation. Factoring it out (which the first version did, using
    ascale.mean()) is mathematically wrong and produced PPL 1.5e35.

    A per-TOKEN scale is constant along K, so it factors out cleanly:

        sum_k (x_k / s) * w_k  =  (1/s) * sum_k x_k * w_k

    which is exactly what a weight-stationary MSA tile computes. Per-token int8
    measured 1.0078 PPL-ratio in activation_quant_study.py -- it both works
    numerically and is the only int8 activation scheme compatible with MSA.
    """
    qmax = (1 << (nbits - 1)) - 1
    flat = x.reshape(-1, x.shape[-1])
    amax = np.abs(flat).max(axis=1, keepdims=True)
    s = np.where(amax > 0, amax / qmax, 1.0)
    q = np.clip(np.rint(flat / s), -qmax - 1, qmax).astype(np.int8)
    return q, s.reshape(-1)


def quantize_weights(w: np.ndarray, bits: int, group: int):
    """Symmetric 2^bits-level codebook, one scale per reduction group."""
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


def integer_linear(act_fp: np.ndarray, idx, levels, wscales, inn) -> np.ndarray:
    """Pure-integer MSA matmul; returns fp32 dequantised output."""
    xq, ascale = q_act_per_token(act_fp)            # (batch, inn) int8, (batch,) scales
    batch = xq.shape[0]
    out_dim, ngrp, gsize = idx.shape
    lv = levels.astype(np.int32)

    s_q12 = np.maximum(np.rint(wscales * 4096).astype(np.int64), 1)  # (out, ngrp)
    total = np.zeros((batch, out_dim), dtype=np.int64)

    for g in range(ngrp):
        a = g * gsize
        b = min(a + gsize, inn)
        if a >= inn:
            break
        xg = xq[:, a:b].astype(np.int32)                        # (batch, len)
        cand = xg[:, :, None] * lv[None, None, :]               # (batch, len, nlev)
        ig = idx[:, g, : b - a]                                 # (out, len)
        for o0 in range(0, out_dim, OUT_CHUNK):
            o1 = min(o0 + OUT_CHUNK, out_dim)
            sel = np.take_along_axis(
                cand, np.broadcast_to(ig[o0:o1].T[None], (batch, b - a, o1 - o0)),
                axis=2)                                          # (batch, len, chunk)
            part = sel.sum(axis=1, dtype=np.int64)               # (batch, chunk)
            wide = part * s_q12[o0:o1, g][None, :]
            total[:, o0:o1] += np.where(wide >= 0, (wide + 2048) >> 12,
                                                       (wide + 2047) >> 12)

    total = np.clip(total, -(1 << 31), (1 << 31) - 1)
    # total already includes wscales (applied via the Q4.12 shift), so only the
    # per-token activation scale remains to be divided out -- and because it is
    # constant along K it factors out of the sum exactly.
    return total.astype(np.float32) * ascale[:, None].astype(np.float32)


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
    print(f"quantized {len(layers)} Linear layers", flush=True)

    originals = {n: d[0].forward for n, d in layers.items()}

    def make_fwd(n):
        mod, idx, lv, sc, inn = layers[n]

        def fwd(x):
            xa = x.detach().numpy()
            sh = xa.shape
            y = integer_linear(xa.reshape(-1, sh[-1]), idx, lv, sc, inn)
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
    print(f"full integer PPL  = {ppl_q:.4f}")
    print(f"ratio             = {ratio:.4f}  {verdict}")
    print(f"bits/weight       = {bits + 16.0/group:.4f}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            "provenance": "SIMULATED integer datapath (no silicon)",
            "format": args.format, "bits": bits, "group": group,
            "windows": args.windows, "activation_format": "int8 per-token",
            "ppl_fp32": ppl_fp, "ppl_integer": ppl_q,
            "ratio": ratio, "verdict": verdict,
            "bits_per_weight": bits + 16.0 / group,
        }, indent=2) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
