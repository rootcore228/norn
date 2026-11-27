#!/usr/bin/env python3
"""E2b — TTFT and prefill, with the bottleneck checked, not assumed.

The previous phase's TTFT of 1.4 ms came from a formula that assumed prefill
scales with tile count and never checked whether bandwidth intervenes. This
computes both limits and reports the binding one.

Prefill arithmetic
==================
For a prompt of P tokens, prefill processes all P tokens through the weights:

  MACs required  = P * linear_params
  compute time   = MACs / (tiles * M_tile * K_tile * clock)
  bytes required = linear_params * bits/8  (weights are read ONCE per prompt)
  bandwidth time = bytes / sustained_BW

The real TTFT is max(compute_time, bandwidth_time) + overhead.

Note the crucial difference from decode: decode re-reads all weights per TOKEN,
prefill reads them once per PROMPT. So prefill is bandwidth-cheap and
compute-heavy -- the opposite of decode.

Run: <py> ttft_model.py
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

MODELS = {
    "Qwen2.5-0.5B": dict(layers=24, hidden=896, ffn=4864, heads=14,
                         kv_heads=2, head_dim=128, vocab=151936),
    "Qwen2.5-1.5B": dict(layers=28, hidden=1536, ffn=8960, heads=12,
                         kv_heads=2, head_dim=128, vocab=151936),
    "Qwen2.5-3B": dict(layers=36, hidden=2048, ffn=11008, heads=16,
                       kv_heads=2, head_dim=128, vocab=151936),
}


def linear_params(m):
    h, f, L = m["hidden"], m["ffn"], m["layers"]
    qo = m["heads"] * m["head_dim"]
    kvd = m["kv_heads"] * m["head_dim"]
    per = h*qo + h*kvd + h*kvd + qo*h + 2*h*f + f*h
    return per * L


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=float, default=5.5)
    ap.add_argument("--m-tile", type=int, default=32)
    ap.add_argument("--k-tile", type=int, default=8)
    ap.add_argument("--clock-mhz", type=float, default=200.0)
    ap.add_argument("--tiles", type=int, default=4)
    ap.add_argument("--bw-gbs", type=float, default=261.1)
    ap.add_argument("--out", default="../RESULTS/e2_ttft.json")
    args = ap.parse_args()

    prompts = [128, 512, 1024, 2048, 4096, 8192]
    out = {}
    print(f"E2b: TTFT, tiles={args.tiles}, M{args.m_tile}xK{args.k_tile} @ "
          f"{args.clock_mhz} MHz, BW {args.bw_gbs} GB/s")
    print()
    for name, m in MODELS.items():
        P = linear_params(m)
        wbytes = P * args.bits / 8
        per_cycle = args.tiles * args.m_tile * args.k_tile
        print(f"=== {name} ===  Linear {P/1e6:.0f}M, weights {wbytes/1e9:.3f} GB")
        print(f"  {'prompt':>7s} {'compute ms':>11s} {'BW ms':>7s} {'TTFT ms':>9s} {'bound by':>10s}")
        rows = []
        for p in prompts:
            macs = p * P
            t_comp = macs / per_cycle / (args.clock_mhz * 1e6)
            t_bw = wbytes / (args.bw_gbs * 1e9)
            ttft = max(t_comp, t_bw)
            bound = "compute" if t_comp >= t_bw else "bandwidth"
            print(f"  {p:7d} {t_comp*1000:11.1f} {t_bw*1000:7.1f} "
                  f"{ttft*1000:9.1f} {bound:>10s}")
            rows.append({"prompt": p, "compute_ms": t_comp*1000,
                         "bw_ms": t_bw*1000, "ttft_ms": ttft*1000,
                         "bound_by": bound})
        out[name] = rows
        print()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "provenance": "COMPUTED (formula); bottleneck reported, not assumed",
        "config": {"bits": args.bits, "M": args.m_tile, "K": args.k_tile,
                   "clock_mhz": args.clock_mhz, "tiles": args.tiles,
                   "bw_gbs": args.bw_gbs},
        "models": out,
    }, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
