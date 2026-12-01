#!/usr/bin/env python
"""KV cache: bytes, fragmentation, and access cost versus sequence length.

What is measured
----------------
* **Bytes.**  Per-token and total footprint for several model geometries and
  GQA ratios, and the ratio against a multi-head-attention baseline.  This is
  where GQA's value becomes a number.
* **Fragmentation.**  The paged allocator's internal fragmentation against
  block size, because a paged cache trades fragmentation for indirection.
* **Access cost.**  Read/write bytes per decode step priced through the
  hierarchy, so "KV cache I/O" is a joule figure at a stated level, not a
  hand-wave.
* **The crossover.**  The context length at which KV traffic exceeds the weight
  traffic for a decode step — the point where a compute-in-memory design stops
  being weight-bandwidth-bound and starts being KV-bandwidth-bound.

Everything goes through `norn.memory.hierarchy`, so each number is traceable to
a level and a per-bit energy from the project tech table.

Outputs ``experiments/a4/raw_data/kv_cache.json`` and a figure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from norn.memory.hierarchy import Hierarchy, decode_accesses  # noqa: E402
from norn.runtime.kv_cache import PagedKVCache  # noqa: E402
from norn.runtime.model_config import SmallConfig, TinyConfig, TransformerConfig  # noqa: E402

RAW = ROOT / "experiments" / "a4" / "raw_data"

MODELS = {
    "tiny_1m_gqa2": TinyConfig(),
    "tiny_1m_mha": TinyConfig(n_kv_heads=4),
    "small_5_8m_gqa2": SmallConfig(),
    "small_5_8m_mha": SmallConfig(n_kv_heads=8),
    "large_110m_gqa3": TransformerConfig(
        vocab_size=32000, d_model=768, n_layers=12, n_heads=12, n_kv_heads=4,
        d_ff=2048, max_seq_len=2048,
    ).validate(),
}
SEQS = (128, 512, 1024, 2048, 4096, 8192, 16384, 32768)


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    out: dict = {
        "experiment": "run_kv_cache",
        "note": (
            "KV bytes are architectural (n_layers, n_kv_heads, head_dim, dtype); "
            "sram/hbm energies come from the Horowitz table in norn.core.energy"
        ),
        "models": {},
        "fragmentation": {},
        "crossover": {},
    }

    # ---- 1. bytes vs context --------------------------------------------- #
    for name, cfg in MODELS.items():
        per_tok = {
            f"{bits}b": cfg.kv_bytes_per_token(bits // 8) for bits in (8, 16, 32)
        }
        by_seq = {
            str(T): {
                "fp16_bytes": cfg.kv_bytes_per_token(2) * T,
                "fp16_MB": cfg.kv_bytes_per_token(2) * T / 1e6,
                "int8_bytes": cfg.kv_bytes_per_token(1) * T,
                "int8_MB": cfg.kv_bytes_per_token(1) * T / 1e6,
            }
            for T in SEQS
        }
        out["models"][name] = {
            "geometry": {
                "d_model": cfg.d_model,
                "n_layers": cfg.n_layers,
                "n_heads": cfg.n_heads,
                "n_kv_heads": cfg.n_kv_heads,
                "head_dim": cfg.head_dim,
                "gqa_repeat": cfg.n_rep,
            },
            "bytes_per_token": per_tok,
            "by_context": by_seq,
            "kv_fraction_of_params": (
                cfg.kv_bytes_per_token(2) * 2048 / (cfg.param_count() * 0.5)
            ),
        }

    # GQA saving, computed not asserted
    out["gqa_saving"] = {}
    for gqa, mha in (("tiny_1m_gqa2", "tiny_1m_mha"), ("small_5_8m_gqa2", "small_5_8m_mha")):
        a = MODELS[gqa].kv_bytes_per_token(2)
        b = MODELS[mha].kv_bytes_per_token(2)
        out["gqa_saving"][gqa] = {
            "gqa_bytes_per_token": a,
            "mha_bytes_per_token": b,
            "reduction_factor": b / a,
            "repeat": MODELS[gqa].n_rep,
        }

    # ---- 2. fragmentation vs block size ---------------------------------- #
    cfg = MODELS["small_5_8m_gqa2"]
    for bs in (4, 8, 16, 32, 64):
        pool = PagedKVCache(cfg, n_blocks=4096, block_size=bs)
        # many short sequences: the realistic serving pattern
        rng = np.random.default_rng(0)
        lengths = rng.integers(1, 3 * bs + 40, size=24)
        seqs = []
        for L in lengths:
            s = pool.new_sequence()
            try:
                s.begin_step(int(L))
                k = np.zeros((cfg.n_kv_heads, int(L), cfg.head_dim))
                for layer in range(cfg.n_layers):
                    s.append(layer, k, k)
                s.end_step()
                seqs.append(s)
            except MemoryError:
                break
        st = pool.stats()
        out["fragmentation"][f"block{bs}"] = {
            "block_size": bs,
            "sequences": st.sequences,
            "blocks_used": st.blocks_used,
            "tokens_live": st.tokens_live,
            "bytes_live": st.bytes_live,
            "bytes_reserved": st.bytes_reserved,
            "internal_frag_bytes": st.internal_frag_bytes,
            "frag_fraction": (
                st.internal_frag_bytes / st.bytes_reserved if st.bytes_reserved else 0.0
            ),
            "utilisation": st.utilisation,
            "block_table_bytes": st.block_table_bytes,
            "block_table_overhead_fraction": (
                st.block_table_bytes / st.bytes_reserved if st.bytes_reserved else 0.0
            ),
        }

    # ---- 3. access cost vs context --------------------------------------- #
    hier_cost = {}
    for name in ("small_5_8m_gqa2", "small_5_8m_mha", "large_110m_gqa3"):
        cfg = MODELS[name]
        rows = {}
        for T in SEQS:
            for level in ("sram", "hbm"):
                h = Hierarchy()
                plan = decode_accesses(
                    cfg, n_tokens_cached=T, weight_level="nvm", kv_level=level,
                    kv_bits=16, weight_bits=4,
                )
                r = h.trace_plan(plan)
                by = h.by_level()
                rows.setdefault(str(T), {})[level] = {
                    "total_energy_j": r["energy_j"],
                    "kv_energy_j": by[level]["energy_j"],
                    "weight_energy_j": by["nvm"]["energy_j"],
                    "kv_bytes": by[level]["bytes"],
                    "weight_bytes": by["nvm"]["bytes"],
                    "kv_share": (
                        by[level]["energy_j"] / r["energy_j"] if r["energy_j"] else 0.0
                    ),
                }
                # the crossover: KV traffic exceeding weight traffic
                if by[level]["bytes"] > by["nvm"]["bytes"]:
                    out["crossover"].setdefault(name, {})[level] = {
                        "context_tokens": T,
                        "kv_bytes": by[level]["bytes"],
                        "weight_bytes": by["nvm"]["bytes"],
                        "ratio": by[level]["bytes"] / by["nvm"]["bytes"],
                    }
                    break
        hier_cost[name] = rows
    out["decode_cost_vs_context"] = hier_cost

    # exact crossover token count, solved rather than scanned
    out["crossover_exact"] = {}
    for name, cfg in MODELS.items():
        weight_bytes = int(np.ceil(cfg.param_count() * 4 / 8))
        per_tok = cfg.kv_bytes_per_token(2)
        out["crossover_exact"][name] = {
            "weight_bytes_int4": weight_bytes,
            "kv_bytes_per_token_fp16": per_tok,
            "tokens_until_kv_matches_weights": weight_bytes / per_tok,
        }

    path = RAW / "kv_cache.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"results -> {path}")

    # ---- console summary -------------------------------------------------- #
    print("\n context   small_5_8m KV MB   vs INT4 weights   KV share of decode energy (SRAM)")
    cfg = MODELS["small_5_8m_gqa2"]
    w_bytes = int(np.ceil(cfg.param_count() * 4 / 8))
    for T in SEQS:
        kv = cfg.kv_bytes_per_token(2) * T
        share = hier_cost["small_5_8m_gqa2"][str(T)]["sram"]["kv_share"]
        print(f" {T:>7}   {kv / 1e6:>14.2f}   {kv / w_bytes:>14.2f}x   {share:>10.1%}")
    print(f"\n crossover (KV bytes == INT4 weight bytes) at "
          f"{out['crossover_exact']['small_5_8m_gqa2']['tokens_until_kv_matches_weights']:.0f} "
          f"tokens for small_5_8m")
    print(f" GQA reduction: {out['gqa_saving']['small_5_8m_gqa2']['reduction_factor']:.1f}x "
          f"fewer KV bytes than MHA at the same d_model")

    # ---- figure ----------------------------------------------------------- #
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        seqs = np.array(SEQS)
        for name in ("tiny_1m_gqa2", "small_5_8m_gqa2", "large_110m_gqa3"):
            cfg = MODELS[name]
            ax[0].plot(seqs, [cfg.kv_bytes_per_token(2) * t / 1e6 for t in seqs],
                       marker="o", ms=3, label=name)
        cfg = MODELS["small_5_8m_gqa2"]
        ax[0].axhline(cfg.param_count() * 0.5 / 1e6, ls="--", color="crimson", lw=1.2,
                      label="INT4 weight bytes (small_5_8m)")
        ax[0].set_xscale("log", base=2)
        ax[0].set_yscale("log")
        ax[0].set_xlabel("context length (tokens)")
        ax[0].set_ylabel("KV cache (MB, fp16)")
        ax[0].set_title("KV cache grows past the weights")
        ax[0].legend(fontsize=7)
        ax[0].grid(alpha=0.25)

        bs = [int(k.replace("block", "")) for k in out["fragmentation"]]
        fr = [out["fragmentation"][f"block{b}"]["frag_fraction"] for b in bs]
        ut = [out["fragmentation"][f"block{b}"]["utilisation"] for b in bs]
        ax[1].plot(bs, [f * 100 for f in fr], marker="o", label="internal fragmentation %",
                   color="#cc3300")
        ax[1].plot(bs, [u * 100 for u in ut], marker="s", label="utilisation %",
                   color="#2255aa")
        ax[1].set_xscale("log", base=2)
        ax[1].set_xlabel("block size (tokens)")
        ax[1].set_ylabel("% of reserved bytes")
        ax[1].set_title("Paged cache: block size trades fragmentation for table size")
        ax[1].legend(fontsize=7)
        ax[1].grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(RAW / "kv_cache.png", dpi=130)
        print(f"figure -> {RAW / 'kv_cache.png'}")
    except Exception as exc:  # pragma: no cover
        print(f"figure skipped: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
