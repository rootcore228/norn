#!/usr/bin/env python3
"""EXPERIMENT E -- one performance model, one parameter set, all product numbers.

Why this file exists
====================
Norn's documents quote 6.6 W, 15 W, 126 tok/s, 60 tok/s, 0.98 GB, 1.03 GB,
5.03 b/w, 5.5 b/w, TTFT, BOM -- from different places, at different times, with
different assumptions. This script computes every one of them from a single
config so they cannot silently disagree.

Nothing here is measured. Each output is tagged:
    [F] formula from stated inputs
    [M] measured elsewhere in the project, cited
    [A] assumption, value chosen by hand
    [U] unknown, cannot be computed

Run: <py> model.py --config config.json
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, asdict, field
from pathlib import Path


# --------------------------------------------------------------------------- #
# Config: every tunable in one place, no magic numbers in the code
# --------------------------------------------------------------------------- #
DEFAULT = {
    "model": {
        "name": "1.5B-5bit",
        "params": 1.5e9,
        "layers": 28,
        "hidden": 1536,
        "ffn": 8960,
        "kv_heads": 2,
        "head_dim": 128,
        "vocab": 151936,
    },
    "format": {
        "index_bits": 5,          # [M] fixed-point report: g32 at 5 bits is the floor
        "group": 32,              # [M] grouping_study: g32 required at 5 bits
        "scale_bits": 16,         # per-group scale
        "bits_per_weight": None,  # computed
    },
    "memory": {
        "tech": "LPDDR5X-128",
        "peak_gbps": 153.6,       # [A] 128-bit @ 9.6 Gb/s
        "efficiency": 0.80,       # [A] measured 74-80% on real stacks
        "package_gb": 2.0,        # [A] a 2 GB LPDDR5X package
        "cost_per_gb": 11.5,      # [M] 2026 central, NORN_RESEARCH AGENT_4
        "energy_nj_per_byte": 0.12,  # [A] LPDDR5X industry figure
    },
    "context": {
        "max_ctx": 32768,
        "kv_bits": 8,             # [A] int8 KV
    },
    "compute": {
        "clock_mhz": 200,         # [A] FPGA target; ASIC could be higher
        "m_tile": 256,
        "k_tile": 64,
        "b": 5,
        # How many tiles run CONCURRENTLY. This was missing from the first
        # version, so the model silently assumed one tile per layer in series
        # and produced 104 tok/s -- a 280x understatement. A real accelerator
        # has one tile per (K_tile x M_tile) block of every projection.
        "tiles_parallel": 256,
    },
    "product": {
        "bandwidth_bound_tok_s": None,
        "markup_low": 2.5,
        "markup_high": 3.5,
    },
    "bom": {
        "asic_28nm_60mm2": 45,    # [A] BOM.md
        "pcb_10layer": 26,
        "vrm": 9,
        "cooling": 11,
        "connector": 5,
        "assembly_test": 8,
        "yield_divisor": 0.93,
    },
}


def bits_per_weight(cfg) -> float:
    """index bits + one scale per group. Uniform levels => no stored table."""
    f = cfg["format"]
    return f["index_bits"] + f["scale_bits"] / f["group"]


def weight_bytes(cfg) -> float:
    m = cfg["model"]
    bw = bits_per_weight(cfg)
    # weights only count the matmul parameters, not embeddings (those stay fp16)
    matmul = m["params"] * 0.75     # [A] ~75% of params are in Linear layers
    return matmul * bw / 8 / 1e9      # GB


def kv_bytes(cfg, ctx: int) -> float:
    m, c = cfg["model"], cfg["context"]
    per_tok = 2 * m["layers"] * m["kv_heads"] * m["head_dim"] * c["kv_bits"] / 8
    return per_tok * ctx / 1e9        # GB


def effective_bw(cfg) -> float:
    mm = cfg["memory"]
    return mm["peak_gbps"] * mm["efficiency"]


def tok_s_decode(cfg, ctx: int) -> float:
    """Batch-1 decode is bandwidth-bound: bytes/token / BW."""
    total = weight_bytes(cfg) + kv_bytes(cfg, ctx)
    return effective_bw(cfg) / total


def tok_s_compute(cfg) -> float:
    """Arithmetic ceiling with `tiles_parallel` tiles working at once.

    A token touches every weight once. Each tile consumes K_tile activations x
    M_tile channels per cycle. Total tile-visits per token =
    weights/(K_tile*M_tile); with N tiles in parallel the visits take
    ceil(visits/N) cycles.
    """
    m, cp = cfg["model"], cfg["compute"]
    visits = math.ceil(m["params"] * 0.75 / (cp["k_tile"] * cp["m_tile"]))
    cyc = math.ceil(visits / max(1, cp["tiles_parallel"]))
    return cp["clock_mhz"] * 1e6 / cyc


def ttft_s(cfg, prompt_tokens: int) -> float:
    """Prefill: all prompt tokens go through the weights TOGETHER.

    Unlike decode, prefill amortises one weight read across the whole prompt.
    The arithmetic cost is prompt_tokens x weights MACs, executed at
    tiles_parallel * K_tile * M_tile per cycle.
    """
    m, cp = cfg["model"], cfg["compute"]
    macs = prompt_tokens * m["params"] * 0.75
    per_cycle = cp["tiles_parallel"] * cp["k_tile"] * cp["m_tile"]
    return macs / per_cycle / (cp["clock_mhz"] * 1e6)


def power_w(cfg) -> dict:
    mm = cfg["memory"]
    wb = weight_bytes(cfg) + kv_bytes(cfg, cfg["context"]["max_ctx"])
    # energy per byte * bytes per second at the bandwidth-bound rate
    tps = tok_s_decode(cfg, cfg["context"]["max_ctx"])
    e_per_tok = wb * 1e9 * mm["energy_nj_per_byte"] * 1e-9
    p_mem = e_per_tok * tps
    p_compute = 3.0        # [A] placeholder from PERFORMANCE_MODEL
    p_phy = 3.0
    subtotal = p_mem + p_compute + p_phy
    vrm = subtotal * 0.11
    return {
        "memory_w": p_mem, "compute_w": p_compute, "phy_w": p_phy,
        "vrm_w": vrm, "total_w": subtotal + vrm,
        "j_per_token": e_per_tok,
    }


def battery(cfg) -> dict:
    bw = cfg["bom"]
    sub = (bw["asic_28nm_60mm2"] + bw["pcb_10layer"] + bw["vrm"] +
           bw["cooling"] + bw["connector"] + bw["assembly_test"])
    dram = cfg["memory"]["package_gb"] * cfg["memory"]["cost_per_gb"]
    bom = (sub + dram) / bw["yield_divisor"]
    return {
        "subtotal": sub, "dram": dram, "bom": bom,
        "retail_low": bom * cfg["product"]["markup_low"],
        "retail_high": bom * cfg["product"]["markup_high"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="")
    ap.add_argument("--out", default="results/performance.json")
    args = ap.parse_args()

    cfg = dict(DEFAULT)
    if args.config:
        cfg.update(json.loads(Path(args.config).read_text()))

    bw = bits_per_weight(cfg)
    wb = weight_bytes(cfg)
    kv4 = kv_bytes(cfg, 4096)
    kv32 = kv_bytes(cfg, 32768)
    eff = effective_bw(cfg)
    tps4 = tok_s_decode(cfg, 4096)
    tps32 = tok_s_decode(cfg, 32768)
    tcomp = tok_s_compute(cfg)
    pw = power_w(cfg)
    bm = battery(cfg)

    m = cfg["model"]
    print(f"model        : {m['name']}  {m['params']/1e9:.2f}B params")
    print(f"format       : {cfg['format']['index_bits']}-bit codebook, g{cfg['format']['group']}")
    print(f"bits/weight  : {bw:.4f}   [F] index + scale/group")
    print(f"weights      : {wb:.3f} GB   [F] (75% of params in Linear [A])")
    print(f"KV @4k int8  : {kv4:.3f} GB   [F]")
    print(f"KV @32k int8 : {kv32:.3f} GB   [F]")
    print(f"total @32k   : {wb + kv32:.3f} GB   [F]")
    print(f"package      : {cfg['memory']['package_gb']} GB   "
          f"{'FITS' if wb + kv32 <= cfg['memory']['package_gb'] else 'DOES NOT FIT'}")
    print()
    print(f"effective BW : {eff:.1f} GB/s   [F] peak*efficiency")
    print(f"decode tok/s : 4k {tps4:6.1f}   32k {tps32:6.1f}   [F] bandwidth-bound")
    print(f"compute ceil : {tcomp:10.0f} tok/s   [F] tiles x clock  <- not the limit")
    print(f"binding      : {'BANDWIDTH' if tps4 < tcomp else 'COMPUTE'}")
    print()
    print(f"TTFT @1k     : {ttft_s(cfg, 1024)*1000:.1f} ms   [F] compute-bound prefill")
    print(f"TTFT @4k     : {ttft_s(cfg, 4096)*1000:.1f} ms")
    print()
    print(f"power        : mem {pw['memory_w']:.1f} + comp {pw['compute_w']:.1f} "
          f"+ phy {pw['phy_w']:.1f} + vrm {pw['vrm_w']:.1f} = {pw['total_w']:.1f} W   [F]")
    print(f"energy/token : {pw['j_per_token']:.4f} J   [F] from [A] 0.12 nJ/B")
    print()
    print(f"BOM          : sub {bm['subtotal']:.0f} + dram {bm['dram']:.0f} "
          f"= {bm['bom']:.0f}   [F] from [A] component prices")
    print(f"retail       : {bm['retail_low']:.0f} - {bm['retail_high']:.0f}   [F]")

    out = {
        "provenance": "COMPUTED from config; inputs tagged [A]/[M] in source",
        "config": cfg,
        "derived": {
            "bits_per_weight": bw,
            "weight_gb": wb,
            "kv4k_gb": kv4, "kv32k_gb": kv32,
            "total_32k_gb": wb + kv32,
            "fits_package": wb + kv32 <= cfg["memory"]["package_gb"],
            "effective_bw_gbps": eff,
            "tok_s_4k": tps4, "tok_s_32k": tps32,
            "compute_ceiling": tcomp,
            "ttft_1k_ms": ttft_s(cfg, 1024) * 1000,
            "ttft_4k_ms": ttft_s(cfg, 4096) * 1000,
            **{f"power_{k}": v for k, v in pw.items()},
            **{f"bom_{k}": v for k, v in bm.items()},
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
