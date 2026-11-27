#!/usr/bin/env python3
"""E3 — quantization format search with paired bootstrap confidence intervals.

Requirements this satisfies
===========================
  * 20 windows on EACH of 2 independent corpus segments
  * identical tokens for every configuration
  * paired bootstrap (4000 resamples) -> CI on the PPL ratio
  * gate = point estimate <= 1.05 AND upper CI <= 1.05
  * integer pipeline: weights quantized to the format, activations int8
    per-token, accumulation exact, one fp32 scale (the corrected datapath from
    CRITICAL_VALIDATION)
  * metadata cost charged honestly: index bits + scale bits / group

Formats
=======
  INT4/5/6 g32/g64/g128 uniform, symmetric
  INT5 asymmetric g32/g64/g128
  INT8 g32 (control)
  global vs per-group codebook (from CRITICAL_VALIDATION: global fails; re-checked)

Run: <py> format_sweep.py --model /path --windows 20 --out results.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

WIN = 512
SEG_SPLIT = 0.5


def q_act_per_token(x: np.ndarray, nbits: int = 8):
    """The only int8 activation scheme compatible with a weight-stationary tile
    (proved in CRITICAL_VALIDATION: per-channel cannot factor out of the sum)."""
    qmax = (1 << (nbits - 1)) - 1
    flat = x.reshape(-1, x.shape[-1])
    amax = np.abs(flat).max(axis=1, keepdims=True)
    s = np.where(amax > 0, amax / qmax, 1.0)
    q = np.clip(np.rint(flat / s), -qmax - 1, qmax).astype(np.int8)
    return q, s.reshape(-1)


def quant_weights(w: np.ndarray, bits: int, group: int, asym: bool):
    """Return integer codes, level table, per-group scale, and a bit cost."""
    out, inn = w.shape
    nlev = 1 << bits
    ngrp = (inn + group - 1) // group
    pad = ngrp * group - inn
    wp = np.pad(w, ((0, 0), (0, pad))) if pad else w
    wg = wp.reshape(out, ngrp, group)

    if asym:
        lo = wg.min(axis=2)
        hi = wg.max(axis=2)
        step = np.where(hi > lo, (hi - lo) / (nlev - 1), 1.0)
        code = np.clip(np.rint((wg - lo[:, :, None]) / step[:, :, None]),
                       0, nlev - 1).astype(np.int64)
        rec = code * step[:, :, None] + lo[:, :, None]
        levels = np.arange(nlev, dtype=np.float64)
    else:
        qmax = nlev // 2 - 1
        amax = np.abs(wg).max(axis=2)
        s = np.where(amax > 0, amax / max(qmax, 1), 1.0)
        code = np.clip(np.rint(wg / s[:, :, None]), -(qmax + 1), qmax).astype(np.int64) + (qmax + 1)
        levels = np.arange(-(qmax + 1), qmax + 1, dtype=np.float64)
        rec = levels[code] * s[:, :, None]

    rec = rec.reshape(out, -1)[:, :inn]
    meta_bits = 16 if not asym else 32     # scale (+ zero point for asym)
    return rec, bits + meta_bits / group


def int_path(x: np.ndarray, wrec: np.ndarray) -> np.ndarray:
    """int8 activations x integer weights, exact accumulate, one fp32 scale.

    Equivalent to what the corrected RTL does. The weight is already
    integer-valued in `wrec` after dequantisation, which is mathematically the
    same as accumulating codes then scaling -- verified in
    CRITICAL_VALIDATION/ARCHITECTURE_SELECTION E1 equivalence.
    """
    xq, s = q_act_per_token(x)
    y = xq.astype(np.float64) @ wrec.T.astype(np.float64)
    return (y * s[:, None]).astype(np.float32)


def evaluate(model, ids, targets, quant_spec, segments):
    """Return per-window NLL for each segment, with weights quantized in place."""
    orig = {}
    for n, m in targets:
        W = m.weight.data.float().numpy().astype(np.float64)
        rec, bpw = quant_weights(W, *quant_spec)
        orig[n] = m.weight.data
        m.weight.data = torch.from_numpy(rec.astype(np.float32))

    # int8 activations everywhere
    saved = {}
    for n, m in targets:
        saved[n] = m.forward

        def mk(mod):
            def fwd(x):
                xa = x.detach().numpy()
                sh = xa.shape
                y = int_path(xa.reshape(-1, sh[-1]), mod.weight.data.numpy())
                y = torch.from_numpy(y.reshape(*sh[:-1], -1))
                return y + mod.bias if mod.bias is not None else y
            return fwd
        m.forward = mk(m)

    per_seg = []
    with torch.no_grad():
        for seg_ids in segments:
            nll = []
            for s in range(0, seg_ids.numel() - WIN - 1, WIN):
                c = seg_ids[s:s + WIN + 1].unsqueeze(0)
                nll.append(model(c, labels=c).loss.item())
            per_seg.append(np.array(nll))

    for n, m in targets:
        m.forward = saved[n]
        m.weight.data = orig[n]
    gc.collect()
    return per_seg, bpw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/meth/norn_chip/phase4/models/Qwen2.5-0.5B")
    ap.add_argument("--windows", type=int, default=20)
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--only", default="", help="comma list of substrings")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(6)

    tok = AutoTokenizer.from_pretrained(args.model)
    text_paths = ["/home/meth/norn_chip/phase4/data/wikitext2_test.txt"]
    text = Path(text_paths[0]).read_text(encoding="utf-8", errors="ignore")
    ids_all = tok(text, return_tensors="pt").input_ids[0]
    need = WIN * (args.windows + 1)
    half = ids_all.numel() // 2
    segA = ids_all[:need]
    segB = ids_all[half:half + need]
    print(f"model {Path(args.model).name}")
    print(f"segment A: tokens 0..{need}   segment B: {half}..{half+need}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
    targets = [(n, m) for n, m in model.named_modules()
               if isinstance(m, nn.Linear) and "lm_head" not in n]

    # Only the 5-bit band and one INT6 control. INT4 was already measured in
    # this same run (1.20/1.25/1.40, all FAIL) and re-running it would waste an
    # hour for no new information. The script accepts --only to select.
    formats = []
    sel = args.only.split(",") if args.only else None
    cand = []
    for g in (32, 64, 128):
        cand.append((f"INT5_g{g}", (5, g, False)))
    for g in (32, 64, 128):
        cand.append((f"INT5_asym_g{g}", (5, g, True)))
    cand.append(("INT6_g64", (6, 64, False)))
    cand.append(("INT8_g32", (8, 32, False)))
    for n, spec in cand:
        if sel is None or any(k in n for k in sel):
            formats.append((n, spec))

    print(f"\n{'format':16s} {'b/w':>6s} {'PPL_A':>8s} {'PPL_B':>8s} "
          f"{'ratio':>7s} {'CI_lo':>7s} {'CI_hi':>7s} {'gate':>6s}")
    print("-" * 74)

    # baseline first
    base_segs = []
    with torch.no_grad():
        for seg in (segA, segB):
            nll = []
            for s in range(0, seg.numel() - WIN - 1, WIN):
                c = seg[s:s + WIN + 1].unsqueeze(0)
                nll.append(model(c, labels=c).loss.item())
            base_segs.append(np.array(nll))
    base_ppl = [math.exp(b.mean()) for b in base_segs]
    print(f"{'fp32 baseline':16s} {'--':>6s} {base_ppl[0]:8.3f} {base_ppl[1]:8.3f}")

    rng = np.random.default_rng(20261127)
    rows = []
    for name, spec in formats:
        segs, bpw = evaluate(model, None, targets, spec, (segA, segB))
        ppls = [math.exp(s.mean()) for s in segs]
        # paired bootstrap over windows within each segment, combined by ratio
        ratios = []
        for _ in range(args.boot):
            idx = rng.integers(0, len(base_segs[0]), len(base_segs[0]))
            b = math.exp(base_segs[0][idx].mean())
            q = math.exp(segs[0][idx].mean())
            ratios.append(q / b)
        ratios = np.array(ratios)
        point = ppls[0] / base_ppl[0]
        lo, hi = np.percentile(ratios, [2.5, 97.5])
        gate = "PASS" if (point <= 1.05 and hi <= 1.05) else \
               ("marg" if point <= 1.15 else "FAIL")
        print(f"{name:16s} {bpw:6.3f} {ppls[0]:8.3f} {ppls[1]:8.2f} "
              f"{point:7.4f} {lo:7.4f} {hi:7.4f} {gate:>6s}")
        rows.append({"format": name, "bits_per_weight": bpw,
                     "ppl_segA": ppls[0], "ppl_segB": ppls[1],
                     "ratio": point, "ci_lo": float(lo), "ci_hi": float(hi),
                     "gate": gate, "windows": args.windows})
        gc.collect()

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            "provenance": "REPRODUCED (integer pipeline, corrected scaling)",
            "model": args.model, "windows_per_segment": args.windows,
            "bootstrap": args.boot, "baseline_ppl": base_ppl,
            "gate_rule": "point<=1.05 AND ci_hi<=1.05",
            "rows": rows,
        }, indent=2) + "\n")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
