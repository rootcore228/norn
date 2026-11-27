#!/usr/bin/env python3
"""E2 — how many tiles does Norn actually need? Derived, not assumed.

The previous phase used 256 tiles as an input. That is not allowed: the tile
count must come OUT of the analysis, not go in.

Method
======
1. Compute bytes per token EXACTLY, per model, from real config numbers.
2. Decode tok/s is capped by DRAM: tok/s = sustained_BW / bytes_per_token.
   That cap does not depend on the tile count at all.
3. Compute what ONE tile delivers, then find the tile count at which compute
   stops being the limit -- i.e. where compute matches bandwidth.
4. Any tile beyond that point is wasted.

The question "how many tiles" therefore has a unique answer: ceil(compute
needed / compute per tile), and it is bounded above by the bandwidth crossover.

Run: <py> tile_count_model.py --out ../RESULTS/e2_tiles.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

# --------------------------------------------------------------------------- #
# Real model configs (from the published config.json of each Qwen2.5 size)
# --------------------------------------------------------------------------- #
MODELS = {
    "Qwen2.5-0.5B": dict(
        params=0.494e9, layers=24, hidden=896, ffn=4864,
        kv_heads=2, head_dim=128, vocab=151936, heads=14,
    ),
    "Qwen2.5-1.5B": dict(
        params=1.54e9, layers=28, hidden=1536, ffn=8960,
        kv_heads=2, head_dim=128, vocab=151936, heads=12,
    ),
    "Qwen2.5-3B": dict(
        params=3.09e9, layers=36, hidden=2048, ffn=11008,
        kv_heads=2, head_dim=128, vocab=151936, heads=16,
    ),
}

# LPDDR5X options: (name, bus_bits, MT/s, bytes/s theoretical)
LPDDR = [
    ("LPDDR5X-128 @ 9.6Gb/s", 128, 9600),
    ("LPDDR5X-256 @ 9.6Gb/s", 256, 9600),
    ("LPDDR5X-256 @ 10.667Gb/s", 256, 10667),
]

EFFICIENCIES = [0.50, 0.70, 0.85, 0.95]


def theoretical_bw_gbs(bus_bits: int, mtps: int) -> float:
    """bytes/s = bits * MT/s / 8 / 1000 -> GB/s"""
    return bus_bits * mtps / 8 / 1000


def layer_weight_bytes(m: dict, bits: float) -> float:
    """Exact weight bytes for all Linear layers + embeddings + lm_head.

    Per layer (llama-family):
      q: hidden x q_out          (q_out = heads*head_dim)
      k: hidden x kv_dim         (kv_dim = kv_heads*head_dim)
      v: hidden x kv_dim
      o: q_out x hidden
      gate, up: hidden x ffn
      down: ffn x hidden
    Embeddings and lm_head are stored at HIGHER precision (fp16) because they
    are lookup tables and are not part of the quantized matmul path.
    """
    h = m["hidden"]; f = m["ffn"]; L = m["layers"]
    qo = m["heads"] * m["head_dim"]
    kvd = m["kv_heads"] * m["head_dim"]
    per_layer = (h * qo) + (h * kvd) + (h * kvd) + (qo * h) + (2 * h * f) + (f * h)
    linear = per_layer * L
    emb = m["vocab"] * h
    lm = m["vocab"] * h
    return linear * bits / 8 + (emb + lm) * 2, linear


def kv_bytes(m: dict, ctx: int, bits: int) -> float:
    return 2 * m["layers"] * m["kv_heads"] * m["head_dim"] * ctx * bits / 8


def tile_throughput(linear_params: float, m_tile: int, k_tile: int,
                    clock_mhz: float) -> float:
    """Tokens/s for ONE tile on a model with `linear_params` Linear weights.

    A token touches every weight once. One tile consumes k_tile*m_tile weights
    per clock, so the tile needs linear_params/(k_tile*m_tile) clocks per token.
    The earlier version omitted linear_params and returned 6.25e6 tok/s, which
    made every model look like it needed exactly one tile.
    """
    visits = linear_params / (m_tile * k_tile)
    return (clock_mhz * 1e6) / visits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../RESULTS/e2_tiles.json")
    ap.add_argument("--bits", type=float, default=5.5)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--m-tile", type=int, default=32)
    ap.add_argument("--k-tile", type=int, default=8)
    ap.add_argument("--clock", type=float, default=200.0)
    args = ap.parse_args()

    print(f"E2: tile count derived from DRAM ceiling")
    print(f"weights at {args.bits} bits/weight, KV int8 at {args.ctx} tokens")
    print(f"one tile = M{args.m_tile} x K{args.k_tile} @ {args.clock} MHz")
    print()

    rows = []
    for name, m in MODELS.items():
        wb, linear = layer_weight_bytes(m, args.bits)
        kvb = kv_bytes(m, args.ctx, 8)
        total = wb + kvb
        print(f"=== {name} ({m['params']/1e9:.2f}B params) ===")
        print(f"  Linear weights : {linear/1e6:8.0f} M params")
        print(f"  5-bit weights  : {wb/1e9:8.3f} GB")
        print(f"  KV @{args.ctx//1024}k int8 : {kvb/1e9:8.3f} GB")
        print(f"  total/token    : {total/1e9:8.3f} GB")
        print()

        for bw_name, bus, mtps in LPDDR:
            theo = theoretical_bw_gbs(bus, mtps)
            for eff in EFFICIENCIES:
                sust = theo * eff
                tps = sust / (total / 1e9) if total else 0
                # compute per tile in tok/s, for one tile only
                tps_1tile = tile_throughput(linear, args.m_tile, args.k_tile, args.clock)
                # how many tiles to match the bandwidth ceiling
                tiles_needed = math.ceil(tps / tps_1tile) if tps_1tile else 0
                rows.append({
                    "model": name, "weights_gb": wb / 1e9, "kv_gb": kvb / 1e9,
                    "total_gb": total / 1e9,
                    "memory": bw_name, "theoretical_gbs": theo,
                    "efficiency": eff, "sustained_gbs": sust,
                    "decode_tps": tps, "tiles_to_match": tiles_needed,
                })

        # print a compact table for the 256-bit part at 85% eff
        for bw_name, bus, mtps in LPDDR:
            if bus != 256 or mtps != 9600:
                continue
            theo = theoretical_bw_gbs(bus, mtps)
            print(f"  {bw_name}:")
            print(f"    {'eff':>5s} {'sustained':>10s} {'DRAM tok/s':>11s} {'1 tile':>8s} {'tiles':>6s}")
            for eff in EFFICIENCIES:
                sust = theo * eff
                tps = sust / (total / 1e9)
                tn = math.ceil(tps / tile_throughput(linear, args.m_tile, args.k_tile, args.clock))
                one = tile_throughput(linear, args.m_tile, args.k_tile, args.clock)
                print(f"    {eff*100:4.0f}% {sust:10.1f} {tps:11.1f} {one:8.1f} {tn:6d}")
            print()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "provenance": "COMPUTED from published model configs + LPDDR5X specs",
        "bits_per_weight": args.bits, "ctx": args.ctx,
        "tile": {"M": args.m_tile, "K": args.k_tile, "clock_mhz": args.clock},
        "rows": rows,
    }, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
