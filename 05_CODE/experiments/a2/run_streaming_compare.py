"""A2 weight-stationary vs DRAM-streaming comparison: the project's core claim.

The whole reason Norn exists is the inequality

    E_dram(one weight bit)  >>  E_sram(one weight bit)  >=  E_mac

so this script measures, on the *same* layers and the same datapaths, what the
digital backend costs when its weights are weight-stationary (resident in SRAM)
versus streamed from DRAM.  Nothing else changes: same tiles, same MACs, same
requantiser, same clock model.  That makes the ratio attributable.

Also reports the tiling overhead (padded vs useful MACs) for the real
transformer shapes A4/A5 will ask about, and the accumulator widths those layers
require.

Run:  ./py experiments/a2/run_streaming_compare.py
Writes: experiments/a2/raw_data/streaming_compare.json + .csv, figures.
"""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from norn.core.contracts import LayerShape, MatVecRequest  # noqa: E402
from norn.core.rng import RngStream  # noqa: E402
from norn.digital.mac import bits_needed, exact_bits_needed  # noqa: E402
from norn.digital.tiling import TileConfig, map_shape  # noqa: E402
from simulator.digital.backend import DigitalBackend  # noqa: E402
from simulator.digital.pipeline import DigitalConfig  # noqa: E402

OUT = Path(__file__).resolve().parent / "raw_data"

#: A transformer block at LLaMA-7B proportions but narrowed so the sweep is
#: cheap: attention projections at 768, MLP at 3072.  These are the shapes that
#: decide tiling efficiency in a real model.
LAYERS = [
    ("q_proj", 768, 768),
    ("k_proj", 768, 768),
    ("v_proj", 768, 768),
    ("o_proj", 768, 768),
    ("gate_proj", 3072, 768),
    ("up_proj", 3072, 768),
    ("down_proj", 768, 3072),
]

#: Shapes that stress tiling rather than flatter it.  Two groups:
#:
#: * large real models, where the *coarse* tile (128) divides everything and
#:   efficiency is 1.0 -- the honest finding is that big models tile perfectly;
#: * odd widths, which real models do contain (vocabulary-projection layers,
#:   small models, and any layer whose K is set by a non-power-of-two head dim).
#:   These are what the padding table is for.
AWKWARD_LAYERS = [
    ("llama_gate", 11008, 4096),     # 86 x 32 tiles, exact
    ("llama_down", 4096, 11008),     # 32 x 86 tiles, exact
    ("qwen_gate", 4864, 896),        # exact at 128
    ("vocab_32k", 32000, 4096),      # 250 x 32, exact
    ("vocab_50k", 50000, 4096),      # 391 x 32 -> 0.9978
    ("vocab_151k", 151936, 4096),    # 1187 x 32 -> 0.99977
    ("tiny_head", 768, 1000),        # K not divisible by 64/128
    ("odd_mlp", 3000, 768),
    ("odd_attn", 1000, 1000),
]

CLOCK_HZ = 1.0e9
BATCH = 1  # decode: the regime where weight movement dominates


def run_mode(shape_name: str, n: int, k: int, bits: int, traffic: str,
             tile: int = 128) -> dict:
    """One (layer, bits, traffic) measurement."""
    stream = RngStream(20261113).child(f"{shape_name}_{bits}_{traffic}")
    g = stream.generator
    w = g.normal(size=(n, k))
    norms = np.sqrt(np.sum(w * w, axis=1, keepdims=True))
    w = w / np.maximum(norms, 1e-30)
    x = g.normal(size=(BATCH, k))

    cfg = DigitalConfig(
        weight_bits=bits, act_bits=bits, output_bits=bits,
        weight_axis=0, output_scale="analytic", output_sigma=4.0,
        tile_rows=tile, tile_cols=tile, clock_hz=CLOCK_HZ, n_pes=4,
        diagnostics=False,
    )
    be = DigitalBackend(cfg, weight_traffic=traffic)
    be.prepare(LayerShape(shape_name, n, k), w)
    be.linear(MatVecRequest(shape_name, x=x))

    st = be.stats()
    comp = be.ledger.by_component()
    useful = max(st.tiles.digital_macs, 1)
    return {
        "layer": shape_name,
        "n": n,
        "k": k,
        "bits": bits,
        "weight_traffic": traffic,
        "tile": tile,
        "batch": BATCH,
        "clock_hz": CLOCK_HZ,
        "useful_macs": int(useful),
        "padded_macs": int(st.extra["padded_macs"]),
        "tiling_efficiency": st.extra["tiling_efficiency"],
        "cycles": int(st.extra["cycles"]),
        "modelled_latency_s": st.modelled_latency_s,
        "modelled_latency_us": st.modelled_latency_s * 1e6,
        "modelled_energy_j": st.modelled_energy_j,
        "modelled_energy_uj": st.modelled_energy_j * 1e6,
        "energy_mac_j": comp.get("digital_mac", 0.0),
        "energy_sram_j": comp.get("digital_sram", 0.0),
        "energy_dram_j": comp.get("dram", 0.0),
        "energy_requant_j": comp.get("controller", 0.0),
        "pj_per_useful_mac": st.modelled_energy_j / useful * 1e12,
        "sram_bit_share": (comp.get("digital_sram", 0.0)
                           / max(st.modelled_energy_j, 1e-300)),
        "dram_bit_share": (comp.get("dram", 0.0)
                           / max(st.modelled_energy_j, 1e-300)),
        "weight_bytes": int(n * k * bits / 8),
    }


def tiling_table(tile: int = 128) -> list[dict]:
    """Padding cost for the real shapes, from dimensions alone (no allocation)."""
    cfg = TileConfig(rows=tile, cols=tile, weight_bits=8, act_bits=8)
    rows = []
    for name, n, k in LAYERS + AWKWARD_LAYERS:
        rep = map_shape(n, k, cfg, layer=name)
        rows.append({
            "layer": name,
            "n": n,
            "k": k,
            "tile": tile,
            "n_tiles": rep.n_tiles,
            "padded_k": rep.padded_k,
            "padded_n": rep.padded_n,
            "useful_macs": rep.useful_macs,
            "padded_macs": rep.padded_macs,
            "tiling_efficiency": rep.efficiency,
            "padding_waste_macs": rep.padding_waste,
            "weight_bytes_int8": rep.weight_bytes,
            "ideal_weight_bytes_int8": rep.ideal_weight_bytes,
        })
    return rows


def make_figures(rows: list[dict], tiling: list[dict], outdir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made = []

    # 1. Energy per useful MAC, SRAM-resident vs DRAM-streamed, by layer.
    fig, ax = plt.subplots(figsize=(8, 4.4))
    layers = [r["layer"] for r in rows if r["bits"] == 8 and r["weight_traffic"] == "sram"]
    xpos = np.arange(len(layers))
    width = 0.36
    for i, bits in enumerate((4, 8)):
        for j, traffic in enumerate(("sram", "dram")):
            vals = []
            for lay in layers:
                m = [r for r in rows if r["layer"] == lay and r["bits"] == bits
                     and r["weight_traffic"] == traffic]
                vals.append(m[0]["pj_per_useful_mac"] if m else 0.0)
            style = "-" if traffic == "sram" else "--"
            ax.bar(xpos + (i * 2 + j - 2) * width / 2, vals, width / 2,
                   label=f"INT{bits} {traffic}", hatch=None if traffic == "sram" else "//")
    ax.set_yscale("log")
    ax.set_xticks(xpos)
    ax.set_xticklabels(layers, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("modelled energy (pJ / useful MAC, log)")
    ax.set_title("Digital weight-stationary (SRAM) vs weight-streaming (DRAM)\n"
                 "same tiles, same MACs, same clock -- only residency differs")
    ax.grid(True, axis="y", alpha=0.3, which="both")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    p = outdir / "fig_sram_vs_dram.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    made.append(p.name)

    # 2. Energy breakdown by component, one stacked bar per layer at INT4.
    fig, ax = plt.subplots(figsize=(8, 4.4))
    sub = [r for r in rows if r["bits"] == 4 and r["weight_traffic"] == "dram"]
    comps = ["energy_mac_j", "energy_sram_j", "energy_dram_j", "energy_requant_j"]
    names = ["MAC", "SRAM", "DRAM", "requant"]
    bottom = np.zeros(len(sub))
    for c, nm in zip(comps, names):
        vals = np.array([r[c] * 1e6 for r in sub])
        ax.bar([r["layer"] for r in sub], vals, bottom=bottom, label=nm)
        bottom += vals
    ax.set_ylabel("modelled energy (uJ), INT4, DRAM-streamed")
    ax.set_title("Where the energy goes without on-chip weight residency")
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = outdir / "fig_energy_breakdown.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    made.append(p.name)

    # 3. Tiling efficiency for real shapes.
    fig, ax = plt.subplots(figsize=(8, 3.8))
    eff = [t["tiling_efficiency"] for t in tiling]
    ax.barh([t["layer"] for t in tiling], eff, color="tab:blue")
    ax.axvline(1.0, color="black", linestyle=":")
    ax.set_xlim(0.95, 1.005)
    ax.set_xlabel("tiling efficiency (useful / padded MACs)")
    ax.set_title("Tiling waste on real transformer shapes (128x128 tiles)")
    ax.grid(True, axis="x", alpha=0.3)
    for i, v in enumerate(eff):
        ax.text(min(v, 1.0) + 0.001, i, f"{v:.4f}", va="center", fontsize=7)
    fig.tight_layout()
    p = outdir / "fig_tiling_efficiency.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    made.append(p.name)

    return made


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT.parent / "configs").mkdir(parents=True, exist_ok=True)
    (OUT.parent / "configs" / "streaming_compare.json").write_text(
        json.dumps({"layers": LAYERS, "awkward_layers": AWKWARD_LAYERS,
                    "clock_hz": CLOCK_HZ, "batch": BATCH, "technologies": [4, 8],
                    "modes": ["sram", "dram"], "tile": 128}, indent=2)
    )

    rows: list[dict] = []
    t0 = time.perf_counter()
    for name, n, k in LAYERS:
        for bits in (4, 8):
            for traffic in ("sram", "dram"):
                row = run_mode(name, n, k, bits, traffic)
                rows.append(row)
                print(f"[a2] {name:10s} INT{bits} {traffic:4s} "
                      f"E {row['modelled_energy_uj']:9.3f} uJ  "
                      f"lat {row['modelled_latency_us']:8.2f} us  "
                      f"eff {row['tiling_efficiency']:.4f}", flush=True)
    elapsed = time.perf_counter() - t0

    tiling = tiling_table()
    payload = {
        "meta": {
            "agent": "A2",
            "experiment": "streaming_compare",
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "clock_hz": CLOCK_HZ,
            "batch": BATCH,
            "run_seconds": elapsed,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "provenance": {
                "latency": "cycle model at clock_hz -- MODELLED, not wall-clock",
                "energy": "EnergyLedger, Horowitz ISSCC 2014 45nm, estimated",
            },
            "what_changes_between_modes": (
                "Only weight residency.  Same tile geometry, same MAC count, same "
                "requantiser, same clock model.  'dram' charges a DRAM fetch of "
                "the padded weight bytes per invocation; 'sram' charges an "
                "on-chip read.  This isolates the weight-movement term."
            ),
        },
        "rows": rows,
        "tiling": tiling,
        "accumulator_widths": [
            {"bits": b, "k": kk,
             "acc_bits_required": bits_needed(kk, b, b),
             "acc_bits_required_exact": exact_bits_needed(kk, b, b)}
            for kk in (256, 768, 1000, 1024, 3072, 4096, 11008)
            for b in (4, 8)
        ],
    }

    (OUT / "streaming_compare.json").write_text(json.dumps(payload, indent=2))
    with (OUT / "streaming_compare.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with (OUT / "tiling_efficiency.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tiling[0].keys()))
        w.writeheader()
        w.writerows(tiling)

    figs = make_figures(rows, tiling, OUT)
    print(f"[a2] figures: {figs}", flush=True)

    # -- headline: the ratio that motivates the project -------------------- #
    print("\n[a2] === weight residency: the central comparison ===", flush=True)
    for bits in (4, 8):
        sram = [r for r in rows if r["bits"] == bits and r["weight_traffic"] == "sram"]
        dram = [r for r in rows if r["bits"] == bits and r["weight_traffic"] == "dram"]
        e_s = sum(r["modelled_energy_j"] for r in sram)
        e_d = sum(r["modelled_energy_j"] for r in dram)
        l_s = sum(r["modelled_latency_s"] for r in sram)
        print(f"  INT{bits}: SRAM-resident {e_s*1e6:9.2f} uJ | "
              f"DRAM-streamed {e_d*1e6:10.2f} uJ | ratio {e_d/e_s:6.1f}x | "
              f"latency {l_s*1e6:7.1f} us", flush=True)

    print("\n[a2] === tiling efficiency on real shapes ===", flush=True)
    for t in tiling:
        print(f"  {t['layer']:12s} ({t['n']:5d} x {t['k']:5d}): "
              f"{t['tiling_efficiency']:.5f}  ({t['padding_waste_macs']} wasted MACs)",
              flush=True)

    print(f"\n[a2] run time {elapsed:.1f} s (host wall-clock, NOT hardware latency)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
