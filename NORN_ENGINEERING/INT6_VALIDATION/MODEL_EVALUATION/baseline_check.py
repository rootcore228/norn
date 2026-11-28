#!/usr/bin/env python3
"""E2a — is the bf16 reference valid?

The 1.5B model cannot be loaded in fp32 on this machine (6.2 GB vs ~4 GB
headroom under swap pressure). So the gate must use a bf16 baseline. That is
only legitimate if bf16 does not materially change PPL.

Test on the 0.5B model, where BOTH fit:
    fp32 PPL  vs  bf16 PPL
If the difference is small, a bf16 reference on 1.5B is acceptable and the
limitation is recorded. If it is large, the 1.5B result would be invalid.

Run: <py> baseline_check.py
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

WT2 = "/home/meth/norn_chip/phase4/data/wikitext2_test.txt"
WIN = 512
N_WIN = 20


@torch.no_grad()
def token_nll(model, ids, chunk=1024):
    out = []
    n = ids.numel()
    for s in range(0, n - 1, chunk):
        e = min(s + chunk, n - 1)
        c = ids[s:e]
        t = ids[s + 1:e + 1]
        logits = model(c.unsqueeze(0)).logits[0]
        logp = torch.log_softmax(logits.float(), dim=-1)
        out.append((-logp.gather(1, t.unsqueeze(1)).squeeze(1)).numpy())
    return np.concatenate(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/meth/norn_chip/phase4/models/Qwen2.5-0.5B")
    ap.add_argument("--out", default="../RESULTS/baseline_bf16_vs_fp32.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(8)

    tok = AutoTokenizer.from_pretrained(args.model)
    text = Path(WT2).read_text(encoding="utf-8", errors="ignore")
    ids = tok(text, return_tensors="pt").input_ids[0][: WIN * N_WIN + 1]
    print(f"model {Path(args.model).name}, {ids.numel()} tokens, {N_WIN} windows")

    res = {}
    for dt, name in ((torch.float32, "fp32"), (torch.bfloat16, "bf16")):
        m = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=dt, low_cpu_mem_usage=True).eval()
        nl = token_nll(m, ids)
        wins = np.array([nl[i*WIN:(i+1)*WIN].mean() for i in range(N_WIN)])
        ppl = math.exp(wins.mean())
        res[name] = {"ppl": ppl, "windows": wins.tolist()}
        print(f"  {name}: PPL {ppl:.6f}")
        del m
        import gc; gc.collect()

    delta = res["bf16"]["ppl"] / res["fp32"]["ppl"]
    print(f"\nbf16 / fp32 PPL ratio = {delta:.6f}")
    print(f"absolute difference   = {res['bf16']['ppl'] - res['fp32']['ppl']:+.6f}")
    ok = abs(delta - 1.0) < 0.01
    print(f"\n{'VALID' if ok else 'INVALID'}: a bf16 reference on 1.5B is "
          f"{'acceptable' if ok else 'NOT acceptable'} (|delta| < 1%)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "provenance": "REPRODUCED",
        "model": args.model, "windows": N_WIN,
        "fp32_ppl": res["fp32"]["ppl"], "bf16_ppl": res["bf16"]["ppl"],
        "ratio": delta, "bf16_reference_valid": bool(ok),
    }, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
