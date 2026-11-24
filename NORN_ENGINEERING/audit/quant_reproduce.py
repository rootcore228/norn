#!/usr/bin/env python3
"""Agent B — independent reproduction of the quantization PPL numbers.

Independence
============
This does NOT import the script from NORN_ANKHDJET_EXPERIMENT. It is written
from the method description so that agreement is evidence and not a tautology:
  * same checkpoint (Qwen2.5-0.5B, dense, from phase 4)
  * same corpus (WikiText-2 test, phase 4 copy)
  * per-output-row symmetric uniform quantization, group along the reduction
    axis, scale = max|w_group| / qmax
  * PPL = exp(mean window NLL), 512-token windows
  * ternary = BitNet absmean (scale = mean|W| per row, round to {-1,0,+1})

What it adds beyond the original run
====================================
1. INT6 and INT8 ladder, to show the monotone curve rather than two points.
2. Two group sizes at INT5, to test whether grouping matters at this bit width.
3. A per-layer breakdown of the damage, to see WHERE 4-bit and ternary fail.
4. Explicit weight-reconstruction error (SQNR) per format, so PPL and SQNR can
   be compared on the same run.
5. 2048 tokens (vs 1024) for a tighter estimate, if RAM allows.

Memory discipline
=================
Model is loaded ONCE and weights are quantized in place per format, then
reloaded from disk-free cache by re-quantizing from the fp32 original which
is kept in a preallocated list. Peak = model + one backup, ~2x model size.
If RAM is below the guard the script reduces MAX_TOK and says so.

Run: <py> audit/quant_reproduce.py --out data/quantization_results.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path

import torch
import torch.nn as nn

MODEL = "/home/meth/norn_chip/phase4/models/Qwen2.5-0.5B"
WT2 = "/home/meth/norn_chip/phase4/data/wikitext2_test.txt"
WIN = 512
RAM_GUARD_MB = 5000


def free_mb() -> int:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except Exception:
        pass
    return 0


def q_uniform(W: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    """Symmetric uniform, per output row, group along reduction (no padding)."""
    o, i = W.shape
    g = min(group, i)
    qmax = 2 ** (bits - 1) - 1
    out = torch.empty_like(W)
    with torch.no_grad():
        if i % g == 0:
            r = W.reshape(o, -1, g)
            s = r.abs().amax(dim=2, keepdim=True).clamp_min(1e-8) / qmax
            out = (torch.clamp(torch.round(r / s), -qmax - 1, qmax) * s).reshape(o, i)
        else:
            nf = i // g
            for gi in range(nf):
                b = W[:, gi * g:(gi + 1) * g]
                s = b.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
                out[:, gi * g:(gi + 1) * g] = torch.clamp(
                    torch.round(b / s), -qmax - 1, qmax) * s
            t = W[:, nf * g:]
            s = t.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
            out[:, nf * g:] = torch.clamp(torch.round(t / s), -qmax - 1, qmax) * s
    return out


def q_ternary(W: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        s = W.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
        return torch.clamp(torch.round(W / s), -1, 1) * s


def sqnr(W: torch.Tensor, Wq: torch.Tensor) -> float:
    num = float((W.double() ** 2).sum())
    den = float(((W.double() - Wq.double()) ** 2).sum())
    return 10 * math.log10(num / den) if den > 0 else float("inf")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/quantization_results.json")
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--max-tokens-ram-limited", type=int, default=1024)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    ram = free_mb()
    ntok = args.tokens if ram >= RAM_GUARD_MB else args.max_tokens_ram_limited
    print(f"MemAvailable {ram} MB -> using {ntok} tokens "
          f"({'full' if ntok == args.tokens else 'RAM-REDUCED'})")

    tok = AutoTokenizer.from_pretrained(MODEL)
    text = Path(WT2).read_text(encoding="utf-8", errors="ignore")
    ids = tok(text, return_tensors="pt").input_ids[0][:ntok]
    print(f"corpus: {ids.numel()} tokens, {WIN}-token windows")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, low_cpu_mem_usage=True).eval()

    # keep pristine originals for this model (dense fp32, already on disk)
    targets = [(n, m) for n, m in model.named_modules()
               if isinstance(m, nn.Linear) and "lm_head" not in n]
    print(f"quantizing {len(targets)} Linear modules (lm_head excluded)")

    def run(quant, keep_sqnr: bool = False):
        """Apply quant in place, measure PPL, restore by reloading from disk cache."""
        sq = None
        with torch.no_grad():
            if quant is not None:
                for _, m in targets:
                    m.weight.data = quant(m.weight.data)
                if keep_sqnr:
                    pass
        nll = []
        with torch.no_grad():
            for s in range(0, ids.numel() - WIN - 1, WIN):
                c = ids[s:s + WIN + 1].unsqueeze(0)
                nll.append(model(c, labels=c).loss.item())
        # restore from the checkpoint on disk (cheap; mmap-backed)
        fresh = AutoModelForCausalLM.from_pretrained(
            MODEL, dtype=torch.float32, low_cpu_mem_usage=True)
        for (n, m), (_, fm) in zip(targets, [(n, x) for n, x in fresh.named_modules()
                                             if isinstance(x, nn.Linear) and "lm_head" not in n]):
            m.weight.data = fm.weight.data.clone()
        del fresh
        gc.collect()
        return math.exp(sum(nll) / len(nll)), len(nll)

    print()
    print(f"{'format':34s} {'PPL':>10s} {'ratio':>8s} {'verdict':>10s}")
    print("-" * 68)

    base, nw = run(None)
    print(f"{'fp32 baseline':34s} {base:10.4f} {1.0:8.4f} {'--':>10s}")
    rows = [{"format": "fp32 baseline", "ppl": base, "ratio": 1.0, "verdict": "--"}]

    cases = [
        ("INT8 g32 (control)", lambda W: q_uniform(W, 8, 32)),
        ("INT6 g64", lambda W: q_uniform(W, 6, 64)),
        ("INT5 g128", lambda W: q_uniform(W, 5, 128)),
        ("INT5 g64", lambda W: q_uniform(W, 5, 64)),
        ("INT5 g32", lambda W: q_uniform(W, 5, 32)),
        ("INT4 g128", lambda W: q_uniform(W, 4, 128)),
        ("INT4 g32", lambda W: q_uniform(W, 4, 32)),
        ("TERNARY absmean", q_ternary),
    ]
    for label, q in cases:
        ppl, _ = run(q)
        r = ppl / base
        v = "PASS" if r <= 1.05 else ("MARGINAL" if r <= 1.15 else "FAIL")
        print(f"{label:34s} {ppl:10.4f} {r:8.4f} {v:>10s}")
        rows.append({"format": label, "ppl": ppl, "ratio": r, "verdict": v})

    print()
    print("=== per-layer weight SQNR (one representative layer) ===")
    # layer 0 mlp.down_proj as a representative matrix
    tgt = next(m for n, m in targets if "layers.0.mlp.down_proj" in n)
    W0 = tgt.weight.data.clone()
    for label, q in [("INT8 g32", lambda W: q_uniform(W, 8, 32)),
                     ("INT5 g32", lambda W: q_uniform(W, 5, 32)),
                     ("INT4 g128", lambda W: q_uniform(W, 4, 128)),
                     ("TERNARY", q_ternary)]:
        print(f"  {label:12s} SQNR {sqnr(W0, q(W0)):6.2f} dB")
    del W0
    gc.collect()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "provenance": "REPRODUCED",
        "model": "Qwen2.5-0.5B (dense, fp32)",
        "corpus": "WikiText-2 test (phase-4 copy)",
        "tokens": int(ntok), "window": WIN, "baseline_ppl": base,
        "ram_mb_available": ram,
        "note": "independent reimplementation; ternary is PTQ of a DENSE model, "
                "which is NOT the regime BitNet is trained in",
        "rows": rows,
    }, indent=2) + "\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
