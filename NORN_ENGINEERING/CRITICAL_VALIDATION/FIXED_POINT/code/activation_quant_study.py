#!/usr/bin/env python3
"""EXPERIMENT A, part 2: WHY per-tensor int8 activations destroy the model.

Finding
=======
A first attempt at the full integer path (int8 activations + int5 weights)
gave PPL 618,316,361 -- a ratio of 3.9e7. That is not noise: the model is
annihilated.

Root cause hypothesis
====================
Maturation values in this model have extreme outliers. Measured on a real
forward pass: per-layer |x|max ranges from 0.27 to 1554.8 while |x|mean is
~0.05. A PER-TENSOR int8 scale must cover the maximum, so the quantisation
step becomes 1554.8/127 = 12.2 for a signal whose mean is 0.05 -- a ~244:1
ratio, which zeros out almost every value.

This script measures that directly and tests the fix that hardware actually
uses: PER-CHANNEL (or per-token) activation scales, which is standard in every
production int8 inference stack.

What this decides
=================
* if per-tensor int8 activations fail and per-channel pass, then the Norn
  activation quantizer MUST be per-channel -- an architecture requirement that
  was not in TECHNICAL_SPEC.md
* if even per-channel fails, the datapath cannot use int8 activations at all
  and the whole MSA activation format is wrong

Run: <py> code/activation_quant_study.py --out results/activation_quant.json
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


def q_per_tensor(x: np.ndarray, nbits: int = 8):
    qmax = (1 << (nbits - 1)) - 1
    amax = float(np.abs(x).max())
    s = amax / qmax if amax > 0 else 1.0
    return np.clip(np.rint(x / s), -qmax - 1, qmax) * s


def q_per_token(x: np.ndarray, nbits: int = 8):
    """One scale per token (last-axis reduction is per feature; this is per
    row of the (batch*seq, hidden) matrix)."""
    qmax = (1 << (nbits - 1)) - 1
    flat = x.reshape(-1, x.shape[-1])
    amax = np.abs(flat).max(axis=1, keepdims=True)
    s = np.where(amax > 0, amax / qmax, 1.0)
    q = np.clip(np.rint(flat / s), -qmax - 1, qmax) * s
    return q.reshape(x.shape)


def q_per_channel(x: np.ndarray, nbits: int = 8):
    """One scale per FEATURE, estimated over all tokens. Closest to what a
    weight-stationary accelerator can do without a second pass."""
    qmax = (1 << (nbits - 1)) - 1
    flat = x.reshape(-1, x.shape[-1])
    amax = np.abs(flat).max(axis=0, keepdims=True)
    s = np.where(amax > 0, amax / qmax, 1.0)
    q = np.clip(np.rint(flat / s), -qmax - 1, qmax) * s
    return q.reshape(x.shape)


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(((a - b) ** 2).sum() / max((a ** 2).sum(), 1e-12)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--out", default="results/activation_quant.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(2)

    tok = AutoTokenizer.from_pretrained(MODEL)
    text = Path(WT2).read_text(encoding="utf-8", errors="ignore")
    ids = tok(text, return_tensors="pt").input_ids[0][: WIN * (args.windows + 1)]

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, low_cpu_mem_usage=True).eval()

    # ---- 1. measure the outlier structure ------------------------------
    print("=== 1. activation range structure (one forward pass) ===")
    recorded = []
    hooks = []
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear) and "lm_head" not in n:
            def mk(name):
                def h(mod, inp, out):
                    x = inp[0].detach().numpy()
                    recorded.append((name, x.copy()))
                return h
            hooks.append(m.register_forward_hook(mk(n)))
    with torch.no_grad():
        model(ids[:64].unsqueeze(0))
    for h in hooks:
        h.remove()

    ratios = []
    for name, x in recorded:
        amax = float(np.abs(x).max())
        amean = float(np.abs(x).mean())
        if amean > 0:
            ratios.append((name, amax, amean, amax / amean))
    ratios.sort(key=lambda r: -r[3])
    print(f"{'layer':40s} {'amax':>10s} {'amean':>8s} {'ratio':>9s}")
    for r in ratios[:5]:
        print(f"{r[0]:40s} {r[1]:10.2f} {r[2]:8.4f} {r[3]:9.0f}")
    worst = ratios[0][3]
    print(f"\nworst amax/amean ratio: {worst:.0f}:1")
    print("A per-tensor int8 scale must cover amax, so its step is amax/127.")
    print(f"With ratio {worst:.0f}:1 the step is {worst/127:.0f}x the mean signal.")

    # ---- 2. reconstruction error per scheme ----------------------------
    print("\n=== 2. activation reconstruction error (all recorded tensors) ===")
    schemes = {
        "per-tensor": q_per_tensor,
        "per-token": q_per_token,
        "per-channel": q_per_channel,
    }
    err = {k: [] for k in schemes}
    for name, x in recorded:
        for k, f in schemes.items():
            err[k].append(rel_l2(x, f(x)))
    for k in schemes:
        e = np.array(err[k])
        print(f"  {k:12s} mean relL2 {e.mean()*100:7.3f}%  max {e.max()*100:7.3f}%")

    # ---- 3. end-to-end PPL per activation scheme ----------------------
    print("\n=== 3. PPL with int8 activations, fp32 weights ===")
    base = None
    results = {}
    for scheme, f in [("none", lambda x: x)] + list(schemes.items()):
        # patch every Linear to quantize its input
        originals = {}
        for n, m in model.named_modules():
            if isinstance(m, nn.Linear) and "lm_head" not in n:
                originals[n] = m.forward

                def mk(mod, fn):
                    def fwd(x):
                        xq = torch.from_numpy(fn(x.detach().numpy()).astype(np.float32))
                        y = xq @ mod.weight.data.T
                        if mod.bias is not None:
                            y = y + mod.bias
                        return y
                    return fwd
                m.forward = mk(m, f)

        nll = []
        with torch.no_grad():
            for s in range(0, ids.numel() - WIN - 1, WIN):
                c = ids[s:s + WIN + 1].unsqueeze(0)
                nll.append(model(c, labels=c).loss.item())
        ppl = math.exp(sum(nll) / len(nll))
        if base is None:
            base = ppl
        ratio = ppl / base
        verdict = "PASS" if ratio <= 1.05 else ("MARGINAL" if ratio <= 1.15 else "FAIL")
        print(f"  {scheme:12s} PPL {ppl:14.4f}  ratio {ratio:14.4f}  {verdict}")
        results[scheme] = {"ppl": ppl, "ratio": ratio, "verdict": verdict}

        for n, m in model.named_modules():
            if n in originals:
                m.forward = originals[n]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "provenance": "REPRODUCED (fp32 weights, int8 activations, software model)",
        "model": "Qwen2.5-0.5B",
        "outlier_summary": {
            "worst_layer": ratios[0][0],
            "worst_amax": ratios[0][1],
            "worst_amean": ratios[0][2],
            "worst_ratio": ratios[0][3],
        },
        "reconstruction_relL2": {k: {"mean": float(np.mean(err[k])),
                                     "max": float(np.max(err[k]))} for k in schemes},
        "ppl": results,
    }, indent=2) + "\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
