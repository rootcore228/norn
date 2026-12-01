#!/usr/bin/env python3
"""The experiment that decides whether ternary is reachable for Norn.

Claim under test
================
Ankhdjet hardwires TERNARY weights. Norn uses 5-bit. If Norn could ship a
ternary model it could use a ROM weight plane and delete both the multiplier
and the DRAM weight traffic. If it cannot, CiROM is out of reach.

Norn's existing evidence says "4-bit fails", but that was POST-TRAINING
quantization of an fp16 model. That is the wrong regime to extrapolate from.

What this measures
==================
For one model on REAL text (WikiText-2 test), PPL for:
    fp32 baseline
    INT5 g128 / g64 / g32   <- Norn's format and method
    INT4 g128               <- Norn's measured failure, as a control
    TERNARY absmean         <- Ankhdjet's format, Norn's method

The point is the CONTROL: if INT4 g128 fails here as it failed in phase 5, the
harness is calibrated, and the ternary number can be read.

Memory discipline
=================
The previous version cloned every weight matrix and died at 13 GiB. This one
quantizes in place, one module at a time, restore-in-place, and streams the
corpus in windows. Peak extra memory is one matrix.

Regime caveat (printed in the output, not buried)
=================================================
The chosen model is already ternary-QAT. Quantising it to ternary again is
near-idempotent, so the ternary row is a ROUND-TRIP LOWER BOUND on damage,
not the cost of ternarising a dense model. The 5-bit rows quantise an already
ternary model UP in precision and are therefore upper bounds for this model.
Read the control row to know the harness works; do not read across regimes.

Run: <py> model/exp_ptq_vs_ternary.py --out data/ptq_vs_ternary.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path

import torch
import torch.nn as nn

MODEL = "SpectraSuite/TriLM_190M_Unpacked"
WT2 = "/home/meth/norn_chip/phase4/data/wikitext2_test.txt"
MAX_TOK = 2048
WIN = 512


def quant_rows(W: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    """Symmetric uniform quantisation grouped along the reduction axis.

    No padding and no reshaped copy: a non-multiple group leaves a short tail
    group, which is quantised separately. The earlier padded version needed a
    full extra copy of every matrix and was OOM-killed at 13 GiB.
    """
    o, i = W.shape
    g = min(group, i)
    qmax = 2 ** (bits - 1) - 1
    if i % g == 0:
        r = W.reshape(o, -1, g)
        s = r.abs().amax(dim=2, keepdim=True).clamp_min(1e-8) / qmax
        return (torch.clamp(torch.round(r / s), -qmax - 1, qmax) * s).reshape(o, i)

    out = torch.empty_like(W)
    nfull = i // g
    for gi in range(nfull):
        blk = W[:, gi * g:(gi + 1) * g]
        s = blk.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
        out[:, gi * g:(gi + 1) * g] = torch.clamp(
            torch.round(blk / s), -qmax - 1, qmax) * s
    tail = W[:, nfull * g:]
    s = tail.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
    out[:, nfull * g:] = torch.clamp(torch.round(tail / s), -qmax - 1, qmax) * s
    return out


def quant_ternary(W: torch.Tensor) -> torch.Tensor:
    """BitNet b1.58 absmean: scale = mean|W|, round to {-1,0,+1}."""
    s = W.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
    return torch.clamp(torch.round(W / s), -1, 1) * s


def ppl_streaming(model, ids, quant=None) -> tuple[float, int]:
    """PPL, quantising weights IN PLACE with no clone and no restore.

    The caller discards the model afterwards. An earlier version cloned every
    matrix to be able to restore it, which doubled the weight footprint and
    was OOM-killed on a 13 GiB machine; reloading the 190M model costs under a
    second, so discard-and-reload is strictly better here.
    """
    if quant is not None:
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and "lm_head" not in name:
                with torch.no_grad():
                    mod.weight.data = quant(mod.weight.data)
        gc.collect()

    nll = []
    n = ids.numel()
    with torch.no_grad():
        for s in range(0, n - WIN - 1, WIN):
            c = ids[s:s + WIN + 1].unsqueeze(0)
            nll.append(model(c, labels=c).loss.item())
    return math.exp(sum(nll) / len(nll)), len(nll)


def load(model_id: str):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float32, low_cpu_mem_usage=True).eval()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/ptq_vs_ternary.json")
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(1)

    tok = AutoTokenizer.from_pretrained(args.model)
    text = Path(WT2).read_text(encoding="utf-8", errors="ignore")
    ids = tok(text, return_tensors="pt").input_ids[0][:MAX_TOK]
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, low_cpu_mem_usage=True).eval()
    gc.collect()

    print(f"model   : {args.model}")
    print(f"corpus  : WikiText-2 test, {ids.numel()} tokens, {WIN}-token windows")
    print(f"params  : {sum(p.numel() for p in model.parameters())/1e6:.1f}M")
    print()

    base, nw = ppl_streaming(model, ids)
    print(f"{'format':36s} {'PPL':>10s} {'ratio':>8s} {'verdict':>10s}")
    print("-" * 70)
    print(f"{'fp32 baseline':36s} {base:10.4f} {1.0:8.4f} {'--':>10s}")

    cases = [
        ("INT5 g128 (Norn quality tier)", lambda W: quant_rows(W, 5, 128)),
        ("INT5 g64", lambda W: quant_rows(W, 5, 64)),
        ("INT5 g32", lambda W: quant_rows(W, 5, 32)),
        ("INT4 g128 (Norn measured FAIL)", lambda W: quant_rows(W, 4, 128)),
        ("TERNARY absmean (Ankhdjet)", quant_ternary),
    ]

    rows = []
    del model
    gc.collect()
    for label, q in cases:
        m = load(args.model)
        ppl, _ = ppl_streaming(m, ids, q)
        del m
        gc.collect()
        ratio = ppl / base
        verdict = "PASS" if ratio <= 1.05 else ("MARGINAL" if ratio <= 1.15 else "FAIL")
        print(f"{label:36s} {ppl:10.4f} {ratio:8.4f} {verdict:>10s}")
        rows.append({"format": label, "ppl": ppl, "ratio": ratio, "verdict": verdict})
        gc.collect()

    print()
    print("=" * 70)
    print("CAVEATS -- quote these with any row above")
    print("=" * 70)
    print("""
  1. The model is ALREADY ternary-QAT. The ternary row measures the
     round-trip, i.e. a LOWER BOUND on the damage of ternarising a dense
     model. It is not evidence that a dense model survives ternary PTQ.
  2. The 5-bit rows quantise an already-ternary model UP in precision, which
     recovers nothing; they are UPPER BOUNDS for this model, not the quality
     of 5-bit on a dense model.
  3. The INT4 g128 row is the CALIBRATION CONTROL: Norn phase 5 measured
     PPL-ratio 1.2255 for it on Qwen2.5-0.5B. If it fails here too, the
     harness works and the other rows can be read.
  4. Conclusion that follows is about FORMAT AVAILABILITY, not format
     superiority: see MODEL_QUALITY.md.
""")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "provenance": "REPRODUCED",
        "model": args.model, "corpus": "WikiText-2 test",
        "tokens": int(ids.numel()), "window": WIN,
        "baseline_ppl": base, "baseline_windows": nw,
        "caveat": "model already ternary-QAT: ternary row is a round-trip "
                  "lower bound, 5-bit rows are upper bounds for this model; "
                  "INT4 g128 is the calibration control vs phase-5 1.2255",
        "rows": rows,
    }, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
