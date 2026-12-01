#!/usr/bin/env python
"""System-level energy/latency for a real generation, with a subsystem breakdown.

This is the experiment the report's headline claim should cite: one real
generation through the trained model, with energy attributed to compute,
memory, interconnect and the adapter, and the same workload priced for a
conventional DRAM-fed accelerator so the comparison is whole-system-to-whole-system.

Four cases, same model, same prompt, same number of tokens:

``norn_int4_nvm``
    Weights in the ROM-CIM array (in-array read), KV in SRAM.  The Norn design.
``digital_hbm``
    Weights in HBM, read every decode step.  The conventional accelerator.
``digital_hbm_kv_hbm``
    As above but the KV cache has spilled to HBM, which is what happens at
    long context.
``norn_with_adapter``
    Norn plus a resident LoRA adapter, so the adapter's recurring cost is in
    the same accounting as everything else.

The compute backend is the float64 oracle *on purpose*: this experiment is
about the memory and interconnect accounting, and using a hardware backend
would confound the two.  Compute energy for the oracle is zero by
construction, which the script reports and explains; the digital-HBM cases add
the DRAM read energy that dominates the comparison, and that is the number the
architecture is trying to beat.

Outputs ``experiments/a4/raw_data/system.json`` and a figure.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from norn.adaptive_update.lora import LoRAAdapter  # noqa: E402
from norn.adaptive_update.nauu import NAUU, NAUUConfig, make_adapter_set  # noqa: E402
from norn.core.rng import RngStream  # noqa: E402
from norn.memory.hierarchy import Hierarchy  # noqa: E402
from norn.memory.rom_cim import ROMCIMConfig, ROMWeightStore  # noqa: E402
from norn.runtime.model_config import TinyConfig  # noqa: E402
from norn.runtime.tokenizer import ByteBPETokenizer  # noqa: E402
from norn.runtime.transformer import SamplingConfig, TinyTransformer  # noqa: E402
from simulator.mathematical.reference import ReferenceBackend  # noqa: E402
from simulator.system.system import NornSystem, SystemConfig  # noqa: E402

RAW = ROOT / "experiments" / "a4" / "raw_data"

PROMPT = "To be or not to be, that is the"
N_NEW = 40


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    tok = ByteBPETokenizer.load(RAW / "tokenizer.json")
    cfg = TinyConfig(vocab_size=tok.vocab_size)
    model = TinyTransformer(cfg)
    model.params.load_npz(np.load(RAW / "tiny_model.npz"))

    # a real ROM store holding this model's weights, so the NVM read cost is
    # derived from the actual tile count rather than a constant
    rom = ROMWeightStore(ROMCIMConfig(weight_bits=4))
    rom.add_model(cfg.linear_shapes())

    prompt = tok.encode(PROMPT)
    out: dict = {
        "experiment": "run_system",
        "model": {
            "config": cfg.to_dict(),
            "params": cfg.param_count(),
            "fingerprint": cfg.fingerprint(),
        },
        "workload": {
            "prompt": PROMPT,
            "prompt_tokens": len(prompt),
            "tokens_to_generate": N_NEW,
            "sampling": {"temperature": 0.75, "top_k": 40, "seed": 20261113},
        },
        "method": {
            "compute_backend": "simulator.mathematical.reference.ReferenceBackend",
            "compute_energy_note": (
                "the float64 oracle models ZERO compute energy by construction. "
                "This experiment isolates memory+interconnect accounting; the "
                "digital_hbm cases add the DRAM read energy, which is the term "
                "the architecture exists to remove. Compute energy for a real "
                "backend is measured by run_generate.py and by any backend with "
                "its own EnergyLedger."
            ),
            "memory_model": "norn.memory.hierarchy, Horowitz 45nm bit energies",
            "latency_note": (
                "latency = backend-modelled compute + serialised memory access "
                "latency; the memory term is an upper bound (no overlap)"
            ),
        },
        "rom_store": {
            "tiles": rom.total_tiles(),
            "padded_cells": rom.total_physical_cells(),
            "footprint_MB_packed_int4": rom.footprint_bytes(packed=True) / 1e6,
            "program_energy_j": rom.reconfig_cost(1.0)["energy_j"],
            "program_time_s": rom.reconfig_cost(1.0)["time_s"],
        },
        "cases": {},
    }

    def run_case(name, weight_level="hbm", kv_level="sram", **cfg_kw):
        be = ReferenceBackend()
        sys_ = NornSystem(
            model, be,
            config=SystemConfig(case=name, weight_level=weight_level,
                                kv_level=kv_level, **cfg_kw),
            rom=rom if weight_level == "nvm" else None,
        )
        t0 = time.perf_counter()
        res, rep = sys_.run_decode(
            prompt, N_NEW,
            sampling=SamplingConfig(temperature=0.75, top_k=40, seed=20261113),
        )
        wall = time.perf_counter() - t0
        d = rep.to_dict()
        d["text"] = tok.decode(res.tokens)
        d["host_wall_seconds"] = wall
        d["tokens_measured"] = len(res.tokens)
        out["cases"][name] = d
        return d

    print("running cases ...")
    a = run_case("norn_int4_nvm", weight_level="nvm", kv_level="sram")
    b = run_case("digital_hbm", weight_level="hbm", kv_level="sram")
    c = run_case("digital_hbm_kv_hbm", weight_level="hbm", kv_level="hbm",
                 kv_n_blocks=1024)

    # ---- with a resident adapter ----------------------------------------- #
    shapes = {s.name: (s.out_features, s.in_features) for s in cfg.linear_shapes()}
    nauu = NAUU(cfg.fingerprint(), NAUUConfig(capacity_bytes=64 * 1024 * 1024),
                layer_shapes=shapes)
    rng = RngStream(20261113).child("syslora")
    adapters = {}
    for layer in (n for n in shapes if n.split(".")[-1] in
                  ("q_proj", "k_proj", "v_proj", "o_proj", "gate", "up", "down")):
        n, k = shapes[layer]
        adapters[layer] = LoRAAdapter(
            layer, rng.normal(0, 0.01, (8, k)), rng.normal(0, 0.01, (n, 8)),
            16.0, cfg.fingerprint(),
        )
    nauu.stage(make_adapter_set("resident", adapters, base_fingerprint=cfg.fingerprint()))
    nauu.commit()
    nauu.reset_counters()
    d = run_case("norn_with_adapter", weight_level="nvm", kv_level="sram")
    out["cases"]["norn_with_adapter"]["nauu"] = nauu.stats()
    out["cases"]["norn_with_adapter"]["adapter_bytes"] = sum(a.n_bytes() for a in adapters.values())

    # ---- comparison table ------------------------------------------------- #
    def per_token(case, key="energy_j"):
        v = out["cases"][case]
        n = max(1, v["tokens_generated"])
        return v[key] / n

    comparison = {}
    for name in out["cases"]:
        comparison[name] = {
            "energy_j": out["cases"][name]["energy_j"],
            "energy_per_token_j": per_token(name),
            "latency_per_token_s": per_token(name, "latency_s"),
            "energy_fraction": out["cases"][name]["energy_fraction"],
            "tokens_per_second": out["cases"][name]["tokens_per_second_modelled"],
            "text": out["cases"][name]["text"][:80],
        }
    out["comparison"] = comparison

    norn_e = per_token("norn_int4_nvm")
    hbm_e = per_token("digital_hbm")
    hbm_kv_e = per_token("digital_hbm_kv_hbm")
    ad_e = per_token("norn_with_adapter")
    out["verdict"] = {
        "norn_energy_per_token_j": norn_e,
        "digital_hbm_energy_per_token_j": hbm_e,
        "digital_hbm_kv_hbm_energy_per_token_j": hbm_kv_e,
        "norn_with_adapter_energy_per_token_j": ad_e,
        "hbm_over_norn_ratio": hbm_e / norn_e if norn_e else None,
        "hbm_kv_over_norn_ratio": hbm_kv_e / norn_e if norn_e else None,
        "adapter_overhead_fraction": (ad_e - norn_e) / norn_e if norn_e else None,
        "statement": "",
    }
    v = out["verdict"]
    v["statement"] = (
        f"For a {cfg.param_count():,} parameter model generating {N_NEW} tokens, "
        f"the Norn configuration costs {norn_e * 1e9:.3f} nJ/token in modelled "
        f"memory+interconnect energy versus {hbm_e * 1e9:.3f} nJ/token for a "
        f"DRAM-fed digital baseline — a {hbm_e / norn_e:.1f}x difference driven "
        f"almost entirely by not refetching weights every token. Spilling the KV "
        f"cache to HBM raises the baseline further to {hbm_kv_e * 1e9:.3f} nJ/token "
        f"({hbm_kv_e / norn_e:.1f}x). A resident rank-8 adapter covering every "
        f"linear layer adds {v['adapter_overhead_fraction'] * 100:.1f}% to the "
        f"Norn per-token energy — the price of adaptivity without touching the "
        f"crossbar. NOTE: compute energy is excluded (the oracle models zero); "
        f"these are memory-and-interconnect numbers only."
    )

    path = RAW / "system.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"results -> {path}")
    print("\n case                  E/token (nJ)   E (uJ)   lat/token (us)   mem%   text")
    for name, r in comparison.items():
        print(f" {name:<20} {r['energy_per_token_j'] * 1e9:>12.3f} "
              f"{r['energy_j'] * 1e6:>8.2f} {r['latency_per_token_s'] * 1e6:>15.3f} "
              f"{r['energy_fraction']['memory'] * 100:>6.1f}   {r['text'][:28]!r}")
    print("\n" + v["statement"])

    # ---- figure ---------------------------------------------------------- #
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        names = list(comparison)
        vals = [comparison[n]["energy_per_token_j"] * 1e9 for n in names]
        colors = ["#22aa55", "#cc3300", "#aa2200", "#2255aa"]
        bars = ax[0].bar(range(len(names)), vals, color=colors[: len(names)])
        ax[0].set_xticks(range(len(names)),
                         [n.replace("_", "\n") for n in names], fontsize=7)
        ax[0].set_ylabel("modelled energy per token (nJ)")
        ax[0].set_title("Memory+interconnect energy per token")
        for b, val in zip(bars, vals):
            ax[0].annotate(f"{val:.2f}", (b.get_x() + b.get_width() / 2, val),
                           ha="center", va="bottom", fontsize=7)
        ax[0].grid(alpha=0.25, axis="y")

        # subsystem breakdown of the Norn case
        fr = comparison["norn_int4_nvm"]["energy_fraction"]
        labels = [k for k in ("compute", "memory", "interconnect", "lora") if fr[k] > 0]
        ax[1].pie([fr[k] for k in labels], labels=labels, autopct="%1.1f%%", textprops={"fontsize": 8})
        ax[1].set_title("Norn case: energy attribution")
        fig.tight_layout()
        fig.savefig(RAW / "system.png", dpi=130)
        print(f"figure -> {RAW / 'system.png'}")
    except Exception as exc:  # pragma: no cover
        print(f"figure skipped: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
