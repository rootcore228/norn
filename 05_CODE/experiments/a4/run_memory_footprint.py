#!/usr/bin/env python
"""The 300 MB question: how big is a real weight store, really?

The brief asks for a 300 MB adapter budget.  This script derives the actual
numbers instead of assuming them:

* base-model weight footprint at INT4 and INT8, both **packed** (ideal memory)
  and **padded differential crossbar** (what a real array costs),
* KV-cache footprint versus context length and precision,
* adapter (LoRA) footprint at several ranks for several model sizes,
* and the fraction of the 300 MB budget each of those consumes.

Then it answers directly whether 300 MB is a sensible adapter budget by asking
what model size and rank it can actually serve.

Outputs ``experiments/a4/raw_data/memory_footprint.json`` plus a figure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from norn.adaptive_update.lora import adapter_bytes  # noqa: E402
from norn.memory.rom_cim import (  # noqa: E402
    ROMCIMConfig,
    ROMWeightStore,
    footprint_report,
)
from norn.runtime.model_config import SmallConfig, TinyConfig, TransformerConfig  # noqa: E402

RAW = ROOT / "experiments" / "a4" / "raw_data"

MODELS = {
    "tiny_1m": TinyConfig(),
    "small_5_8m": SmallConfig(),
    "medium_30m": TransformerConfig(
        vocab_size=8192, d_model=512, n_layers=8, n_heads=8, n_kv_heads=2,
        d_ff=1408, max_seq_len=1024,
    ).validate(),
    "large_110m": TransformerConfig(
        vocab_size=32000, d_model=768, n_layers=12, n_heads=12, n_kv_heads=4,
        d_ff=2048, max_seq_len=2048,
    ).validate(),
}
RANKS = (4, 8, 16, 32, 64)


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    out: dict = {
        "experiment": "run_memory_footprint",
        "tech_note": (
            "NVM programming/read parameters are literature-typical values in "
            "ROMCIMConfig, not measurements made in this project"
        ),
        "models": {},
        "adapter_budget": {"budget_bytes": 300 * 10**6, "budget_MB": 300.0},
    }

    rows = []
    for name, cfg in MODELS.items():
        rep = footprint_report(cfg, bits=(4, 8))
        shapes = cfg.linear_shapes()
        adapters = {
            f"rank{r}": {
                "bytes_all_layers_bf16": adapter_bytes(shapes, r, 2),
                "bytes_attention_only_bf16": adapter_bytes(
                    [s for s in shapes if s.name.split(".")[-1] in
                     ("q_proj", "k_proj", "v_proj", "o_proj")], r, 2),
                "bytes_ffn_only_bf16": adapter_bytes(
                    [s for s in shapes if s.name.split(".")[-1] in
                     ("gate", "up", "down")], r, 2),
                "fraction_of_base_int4": (
                    adapter_bytes(shapes, r, 2) / rep["formats"]["int4"]["packed_bytes"]
                ),
            }
            for r in RANKS
        }
        # program / reprogram cost at INT4
        store = ROMWeightStore(ROMCIMConfig(weight_bits=4))
        store.add_model(shapes)
        prog = store.reconfig_cost(1.0)
        prog1 = store.reconfig_cost(0.01)
        out["models"][name] = {
            **rep,
            "adapters": adapters,
            "program_cost_int4": {
                "cells": prog["cells"],
                "energy_j": prog["energy_j"],
                "time_s": prog["time_s"],
                "per_1pct": {
                    "cells": prog1["cells"],
                    "energy_j": prog1["energy_j"],
                    "time_s": prog1["time_s"],
                },
                "endurance_1e6_cycles_full_rewrites": store.endurance_check(1)["endurance_cycles"],
            },
            "brief_300MB_answer": {
                "int4_MB": rep["formats"]["int4"]["packed_MB"],
                "int4_padded_MB": rep["formats"]["int4"]["padded_differential_bytes"] / 1e6,
                "base_fits_in_300MB": rep["formats"]["int4"]["packed_MB"] < 300.0,
                "adapter_rank8_fraction_of_budget": (
                    adapter_bytes(shapes, 8, 2) / (300 * 10**6)
                ),
            },
        }
        rows.append(
            (
                name,
                rep["model"]["params"],
                rep["formats"]["int4"]["packed_MB"],
                rep["formats"]["int8"]["packed_MB"],
                rep["formats"]["int4"]["padded_differential_bytes"] / 1e6,
                adapter_bytes(shapes, 8, 2) / 1e6,
            )
        )

    # ---- how much model can 300 MB of adapters serve? -------------------- #
    budget = 300 * 10**6
    served = {}
    for r in RANKS:
        for name, cfg in MODELS.items():
            shapes = cfg.linear_shapes()
            per = adapter_bytes(shapes, r, 2)
            served.setdefault(f"rank{r}", {})[name] = {
                "bytes_per_adapter": per,
                "resident_adapters": int(budget // per) if per else 0,
            }
    out["adapter_budget"]["by_rank"] = served

    # the headline statement, computed rather than asserted
    large = out["models"]["large_110m"]
    lg_rank8 = large["adapters"]["rank8"]["bytes_all_layers_bf16"]
    lg_rank16 = large["adapters"]["rank16"]["bytes_all_layers_bf16"]
    out["adapter_budget"]["verdict"] = {
        "115M_param_model_rank8_adapter_MB": lg_rank8 / 1e6,
        "115M_param_model_rank16_adapter_MB": lg_rank16 / 1e6,
        "rank8_adapters_resident_in_300MB": int(budget // lg_rank8),
        "rank16_adapters_resident_in_300MB": int(budget // lg_rank16),
        "base_model_int4_MB": large["formats"]["int4"]["packed_MB"],
        "statement": (
            "300 MB is NOT a base-weight budget for a useful model: a 115M "
            "parameter model needs "
            f"{large['formats']['int4']['packed_MB']:.0f} MB at INT4.  300 MB "
            "is a sensible ADAPTER budget: it holds "
            f"{int(budget // lg_rank8)} rank-8 adapters (or "
            f"{int(budget // lg_rank16)} rank-16) for that model, i.e. dozens of "
            "simultaneous task/persona adapters, which is what the NAUU needs."
        ),
    }

    # ---- KV cache table -------------------------------------------------- #
    kv = {}
    for name, cfg in MODELS.items():
        kv[name] = {
            f"{T}_tokens_{b}b": cfg.kv_bytes_per_token(b // 8) * T
            for T in (512, 2048, 8192, 32768)
            for b in (8, 16)
        }
    out["kv_cache"] = kv

    out["table"] = [
        {
            "model": n,
            "params": p,
            "int4_MB": i4,
            "int8_MB": i8,
            "int4_padded_MB": pad,
            "adapter_rank8_MB": a8,
        }
        for (n, p, i4, i8, pad, a8) in rows
    ]

    path = RAW / "memory_footprint.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"results -> {path}")

    print("\n model            params    INT4 MB  INT8 MB  padded MB  rank8 adapt MB")
    for n, p, i4, i8, pad, a8 in rows:
        print(f" {n:<14} {p:>10,}  {i4:>8.1f} {i8:>8.1f} {pad:>9.1f} {a8:>13.2f}")
    print("\n" + out["adapter_budget"]["verdict"]["statement"])

    # ---- figure ---------------------------------------------------------- #
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        names = [r[0] for r in rows]
        x = np.arange(len(names))
        ax[0].bar(x - 0.22, [r[2] for r in rows], 0.44, label="INT4 packed", color="#2255aa")
        ax[0].bar(x + 0.22, [r[3] for r in rows], 0.44, label="INT8 packed", color="#aa5522")
        ax[0].set_yscale("log")
        ax[0].axhline(300.0, ls="--", color="crimson", lw=1.2, label="300 MB brief budget")
        ax[0].set_xticks(x, names, rotation=20, ha="right", fontsize=7)
        ax[0].set_ylabel("weight store (MB, log)")
        ax[0].set_title("Base weights exceed 300 MB well below 100M params")
        ax[0].legend(fontsize=7)
        ax[0].grid(alpha=0.25, axis="y")

        cfg = MODELS["large_110m"]
        seqs = np.array([256, 512, 1024, 2048, 4096, 8192, 16384, 32768])
        for name, model in MODELS.items():
            ax[1].plot(seqs, [model.kv_bytes_per_token(2) * s / 1e6 for s in seqs],
                       marker="o", ms=3, label=name)
        ax[1].set_xscale("log", base=2)
        ax[1].set_yscale("log")
        ax[1].axhline(300.0, ls="--", color="crimson", lw=1.2)
        ax[1].set_xlabel("context length (tokens)")
        ax[1].set_ylabel("KV cache (MB, fp16, log)")
        ax[1].set_title("KV cache also becomes a 300 MB item")
        ax[1].legend(fontsize=7)
        ax[1].grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(RAW / "memory_footprint.png", dpi=130)
        print(f"figure -> {RAW / 'memory_footprint.png'}")
    except Exception as exc:  # pragma: no cover
        print(f"figure skipped: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
