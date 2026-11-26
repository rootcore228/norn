#!/usr/bin/env python3
"""EXPERIMENT D — re-evaluate quantization grouping with honest metadata cost.

The contradiction being tested
==============================
Phase 5 (280 windows) concluded "levels decide, not group size". My earlier
2048-token run found g128 = 1.0905 MARGINAL vs g32 = 1.0426 PASS at 5 bits,
i.e. grouping DOES matter. The new fixed-point run adds: g64 = 1.0723 vs
g32 = 1.0653, again g32 better.

This script answers: is g32 genuinely required, and what does it cost?

Metadata accounting (the point of this experiment)
=================================================
A group of G weights needs:
  * G * b bits of index
  * one 16-bit scale
so bits/weight = b + 16/G.

  g32  -> 5 + 0.500 = 5.500
  g64  -> 5 + 0.250 = 5.250
  g128 -> 5 + 0.125 = 5.125

ALSO tested: a GLOBAL codebook (one 2^b table per tensor, shared by all
groups). That was requested explicitly. Its cost is b + 16/G + (2^b * 16)/P
where P is the weight count, i.e. the table is amortised over the whole
tensor and is negligible for P > 10^5.

Run: <py> code/grouping_study.py --out results/grouping.json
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


def q_group(W, bits, group, codebook):
    out, inn = W.shape
    nlev = 1 << bits
    qmax = nlev // 2 - 1
    ngrp = (inn + group - 1) // group
    pad = ngrp * group - inn
    wp = np.pad(W, ((0, 0), (0, pad))) if pad else W
    wg = wp.reshape(out, ngrp, group)

    if codebook == "uniform":
        amax = np.abs(wg).max(axis=2)
        s = np.where(amax > 0, amax / max(qmax, 1), 1.0)
        idx = np.clip(np.rint(wg / s[:, :, None]), -(qmax + 1), qmax)
        lv = np.arange(-(qmax + 1), qmax + 1, dtype=np.float64)
        rec = lv[(idx + (qmax + 1)).astype(np.int64)] * s[:, :, None]
    elif codebook == "global":
        # ONE table for the whole tensor, one scale per group
        flat = wg.reshape(-1)
        qs = np.linspace(0, 1, nlev + 2)[1:-1]
        cent = np.quantile(flat, qs)
        for _ in range(12):
            lab = np.abs(flat[:, None] - cent[None, :]).argmin(axis=1)
            for k in range(nlev):
                m = lab == k
                if m.any():
                    cent[k] = flat[m].mean()
        d = np.abs(wg[:, :, :, None] - cent[None, None, None, :])
        idx = d.argmin(axis=3)
        chosen = cent[idx]
        num = (wg * chosen).sum(axis=2)
        den = (chosen * chosen).sum(axis=2)
        s = np.where(den > 0, num / np.maximum(den, 1e-12), 1.0)
        rec = chosen * s[:, :, None]
    else:
        raise ValueError(codebook)

    return rec.reshape(out, -1)[:, :inn]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--out", default="results/grouping.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)

    tok = AutoTokenizer.from_pretrained(MODEL)
    text = Path(WT2).read_text(encoding="utf-8", errors="ignore")
    ids = tok(text, return_tensors="pt").input_ids[0][: WIN * (args.windows + 1)]
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, low_cpu_mem_usage=True).eval()

    def ppl():
        nll = []
        with torch.no_grad():
            for s in range(0, ids.numel() - WIN - 1, WIN):
                c = ids[s:s + WIN + 1].unsqueeze(0)
                nll.append(model(c, labels=c).loss.item())
        return math.exp(sum(nll) / len(nll))

    base = ppl()
    print(f"baseline PPL {base:.4f} ({args.windows} windows)")
    print()
    print(f"{'bits':>4s} {'group':>6s} {'codebook':>9s} {'b/w':>6s} {'PPL':>9s} {'ratio':>7s} {'verdict':>9s}")
    print("-" * 62)

    orig = {n: m.weight.data.clone() for n, m in model.named_modules()
            if isinstance(m, nn.Linear) and "lm_head" not in n}
    rows = []
    cases = []
    for bits in (4, 5, 6):
        for group in (32, 64, 128):
            cases.append((bits, group, "uniform"))
    cases.append((5, 64, "global"))
    cases.append((5, 128, "global"))
    cases.append((5, 32, "global"))

    for bits, group, cb in cases:
        for n, m in model.named_modules():
            if n in orig:
                W = orig[n].numpy().astype(np.float64)
                m.weight.data = torch.from_numpy(
                    q_group(W, bits, group, cb).astype(np.float32))
        p = ppl()
        r = p / base
        v = "PASS" if r <= 1.05 else ("MARGINAL" if r <= 1.15 else "FAIL")
        bw = bits + 16.0 / group
        if cb == "global":
            P = sum(v_.numel() for v_ in orig.values())
            bw += (1 << bits) * 16.0 / P
        print(f"{bits:4d} {group:6d} {cb:>9s} {bw:6.3f} {p:9.4f} {r:7.4f} {v:>9s}")
        rows.append({"bits": bits, "group": group, "codebook": cb,
                     "bits_per_weight": bw, "ppl": p, "ratio": r, "verdict": v})

    for n, m in model.named_modules():
        if n in orig:
            m.weight.data = orig[n]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "provenance": "REPRODUCED (fp32 weights, weight-only quantization)",
        "model": "Qwen2.5-0.5B", "windows": args.windows,
        "baseline_ppl": base, "rows": rows,
    }, indent=2) + "\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
