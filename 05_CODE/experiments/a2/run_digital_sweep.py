"""A2 digital sweep: accuracy, modelled latency and energy across the design space.

Sweeps ``{INT4, INT8} x {per-tensor, per-channel} x tile {32, 64, 128}
x K {256, 768, 1024, 4096}`` on a synthetic transformer-shaped workload and writes
every row to JSON + CSV, plus figures.

What is measured, and how
=========================
Accuracy
    SQNR, max abs error and cosine similarity against a float64 oracle
    (`simulator.mathematical.reference.affine_reference`), on the *final output*
    of each layer.  The oracle is imported, never re-implemented, so a shared bug
    cannot hide.
Latency
    From `norn.digital.scheduler`'s cycle model at the stated clock.  Host
    wall-clock is recorded separately in ``simulation_seconds`` and is never
    presented as hardware time.
Energy
    From the `EnergyLedger` after every layer, split by component.  All events
    are ``estimated`` (the technology table is Horowitz 45 nm, not a measurement).
Tiling efficiency
    ``useful_macs / padded_macs`` from `norn.digital.tiling.MapReport`.
Accumulator overflow
    Counted from `norn.digital.mac`'s overflow mask per tile pass.

Workload
========
A synthetic but realistically shaped transformer block: four attention
projections at ``(768, 768)`` and two MLP projections at ``(3072, 768)`` and
``(768, 3072)``, which are the Qwen-0.5B/LLaMA-shape proportions.  K is swept by
truncating/extending the in-feature dimension so the accumulator analysis sees
the full range from a tiny head to a long projection.

Reproducibility
===============
Every random draw goes through `norn.core.rng.RngStream`, seeded from the config
file, so a rerun reproduces every digit.  The config is written next to the data.
"""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from norn.core.contracts import LayerShape, MatVecRequest  # noqa: E402
from norn.core.rng import RngStream  # noqa: E402
from norn.digital.mac import bits_needed, exact_bits_needed  # noqa: E402
from norn.digital.quant import (  # noqa: E402
    cosine_similarity,
    max_abs_error,
    sqnr_db,
)
from simulator.digital.backend import DigitalBackend  # noqa: E402
from simulator.digital.pipeline import DigitalConfig  # noqa: E402
from simulator.mathematical.reference import affine_reference  # noqa: E402

OUT = Path(__file__).resolve().parent / "raw_data"


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class SweepConfig:
    seed: int = 20261113
    bits: tuple[int, ...] = (4, 8)
    scale_modes: tuple[str, ...] = ("per_tensor", "per_channel")
    tile_sizes: tuple[int, ...] = (32, 64, 128)
    # 1000 is deliberately included: it is not divisible by 32/64/128, so the
    # sweep measures the padding cost on a real shape rather than assuming it
    # away.  The rest are the transformer-typical K values.
    k_values: tuple[int, ...] = (256, 768, 1000, 1024, 4096)
    n: int = 768
    batch: int = 8
    clock_hz: float = 1.0e9
    n_pes: int = 4
    output_sigma: float = 4.0
    weight_distribution: str = "orthogonal"
    tile_cols: int | None = None  # None -> square tiles (rows == cols)

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items()}
        d["bits"] = list(self.bits)
        d["scale_modes"] = list(self.scale_modes)
        d["tile_sizes"] = list(self.tile_sizes)
        d["k_values"] = list(self.k_values)
        return d


# --------------------------------------------------------------------------- #
# Weight generation
# --------------------------------------------------------------------------- #
def make_weights(n: int, k: int, distribution: str, stream: RngStream) -> np.ndarray:
    """Row-normalised weights: ``sum_k W[n,k]**2 = 1``.

    Row normalisation makes every layer's output variance independent of K, so the
    SQNR comparison across K is like-for-like.  ``orthogonal`` gives orthonormal
    rows (perfectly conditioned); ``heavy`` gives Student-t(3) rows normalised to
    the same norm, so the only difference is the shape of the distribution --
    which is exactly what punishes max-abs calibration and motivates grouping.
    """
    g = stream.generator
    if distribution == "orthogonal":
        a = g.normal(size=(k, n))
        q, _ = np.linalg.qr(a)
        w = np.ascontiguousarray(q[:, :n].T)
        if w.shape != (n, k):  # n > k: QR gives fewer columns
            extra = g.normal(size=(n - k, k))
            norm = np.sqrt(np.sum(extra * extra, axis=1, keepdims=True))
            w = np.vstack([w, extra / np.maximum(norm, 1e-30)])
        return w
    if distribution == "heavy":
        w = g.standard_t(3, size=(n, k))
        norms = np.sqrt(np.sum(w * w, axis=1, keepdims=True))
        return w / np.maximum(norms, 1e-30)
    if distribution == "gaussian":
        w = g.normal(size=(n, k))
        norms = np.sqrt(np.sum(w * w, axis=1, keepdims=True))
        return w / np.maximum(norms, 1e-30)
    raise ValueError(f"unknown distribution {distribution!r}")


# --------------------------------------------------------------------------- #
# One sweep cell
# --------------------------------------------------------------------------- #
def run_cell(cfg: SweepConfig, bits: int, mode: str, tile: int, k: int) -> dict:
    """Run one (bits, scale-mode, tile, K) configuration and return a flat row."""
    stream = RngStream(cfg.seed).child(f"{bits}_{mode}_{tile}_{k}")

    axis = 0 if mode == "per_channel" else None
    # Per-tensor mode: one weight scale for the whole matrix.  Norn's calibrated
    # quantiser supports both; per-tensor is the ablation that shows why
    # per-channel is the default.
    tile_cols = cfg.tile_cols or tile

    w = make_weights(cfg.n, k, cfg.weight_distribution, stream.child("w"))
    x = stream.child("x").generator.normal(size=(cfg.batch, k))

    dcfg = DigitalConfig(
        weight_bits=bits,
        act_bits=bits,
        acc_bits=32,
        output_bits=bits,
        act_per_token=True,
        weight_calibration="maxabs",
        weight_axis=axis,
        output_scale="analytic",
        output_sigma=cfg.output_sigma,
        tile_rows=tile,
        tile_cols=tile_cols,
        clock_hz=cfg.clock_hz,
        n_pes=cfg.n_pes,
        diagnostics=True,
    )

    be = DigitalBackend(dcfg)
    shape = LayerShape(f"L{bits}_{mode}_{tile}_{k}", cfg.n, k)

    t_prepare = time.perf_counter()
    be.prepare(shape, w)
    prepare_seconds = time.perf_counter() - t_prepare

    t0 = time.perf_counter()
    y = be.linear(MatVecRequest(shape.name, x=x))
    linear_seconds = time.perf_counter() - t0

    ref = affine_reference(x, w)
    st = be.stats()
    rep = be.layer_report(shape.name)
    energy = be.ledger.by_component()

    useful = st.tiles.digital_macs
    padded = int(st.extra["padded_macs"])
    e_j = st.modelled_energy_j
    macs = max(useful, 1)

    row = {
        "bits": bits,
        "scale_mode": mode,
        "tile_rows": tile,
        "tile_cols": tile_cols,
        "k": k,
        "n": cfg.n,
        "batch": cfg.batch,
        "weight_distribution": cfg.weight_distribution,
        # -- accuracy -------------------------------------------------- #
        "sqnr_db": sqnr_db(ref, y),
        "max_abs_error": max_abs_error(ref, y),
        "cosine": cosine_similarity(ref, y),
        "relative_l2_error": float(
            np.linalg.norm(y - ref) / max(np.linalg.norm(ref), 1e-30)
        ),
        "output_rms": float(np.sqrt(np.mean(ref * ref))),
        # -- tiling ---------------------------------------------------- #
        "n_tiles": int(rep["calib_n_tiles"]),
        "tiling_efficiency": st.extra["tiling_efficiency"],
        "useful_macs": int(useful),
        "padded_macs": padded,
        # -- accumulator ----------------------------------------------- #
        "acc_bits": dcfg.acc_bits,
        "acc_bits_required": bits_needed(tile, bits, bits),
        "acc_bits_required_exact": exact_bits_needed(tile, bits, bits),
        "acc_bits_required_full_k": bits_needed(k, bits, bits),
        "overflow_lanes": int(st.extra["overflow_lanes"]),
        "overflow_fraction": st.extra["overflow_lanes"] / max(
            cfg.batch * cfg.n, 1
        ),
        # -- timing (MODELLED, not wall-clock) ------------------------- #
        "clock_hz": cfg.clock_hz,
        "cycles": int(st.extra["cycles"]),
        "modelled_latency_s": st.modelled_latency_s,
        "modelled_latency_us": st.modelled_latency_s * 1e6,
        "simulation_seconds": linear_seconds,
        "prepare_seconds": prepare_seconds,
        # -- energy (from the ledger) ---------------------------------- #
        "modelled_energy_j": e_j,
        "modelled_energy_uj": e_j * 1e6,
        "energy_mac_j": energy.get("digital_mac", 0.0),
        "energy_sram_j": energy.get("digital_sram", 0.0),
        "energy_dram_j": energy.get("dram", 0.0),
        "energy_requant_j": energy.get("controller", 0.0),
        "pj_per_useful_mac": e_j / macs * 1e12,
        # -- quality of the weight scale ------------------------------- #
        "weight_mse_improvement": rep["calib_weight_mse_improvement"],
        "output_scale_min": rep["output_scale"][0] if rep["output_scale"] else None,
        "output_scale_max": rep["output_scale"][1] if rep["output_scale"] else None,
        "n_compared": rep["n_compared"],
    }
    return row


# --------------------------------------------------------------------------- #
# Accumulator width table (supporting artefact)
# --------------------------------------------------------------------------- #
def accumulator_table(k_values, bits_list) -> list[dict]:
    rows = []
    for k, bits in product(k_values, bits_list):
        rows.append(
            {
                "bits": bits,
                "k": k,
                "acc_bits_required": bits_needed(k, bits, bits),
                "acc_bits_required_exact": exact_bits_needed(k, bits, bits),
                "fits_int32": int(bits_needed(k, bits, bits) <= 32),
                "fits_int16": int(bits_needed(k, bits, bits) <= 16),
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def make_figures(rows: list[dict], outdir: Path, cfg: SweepConfig) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made: list[str] = []

    # 1. SQNR vs K, one line per (bits, scale mode) at the middle tile size.
    tile_mid = sorted({r["tile_rows"] for r in rows})[len({r["tile_rows"] for r in rows}) // 2]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for bits in sorted({r["bits"] for r in rows}):
        for mode in sorted({r["scale_mode"] for r in rows}):
            sub = sorted(
                (r for r in rows
                 if r["bits"] == bits and r["scale_mode"] == mode
                 and r["tile_rows"] == tile_mid),
                key=lambda r: r["k"],
            )
            if not sub:
                continue
            ax.plot([r["k"] for r in sub], [r["sqnr_db"] for r in sub],
                    marker="o", label=f"INT{bits} {mode}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("K (in-features)")
    ax.set_ylabel("SQNR vs float64 oracle (dB)")
    ax.set_title(f"Digital CIM accuracy vs K (tile {tile_mid}x{tile_mid}, "
                 f"{cfg.weight_distribution} weights)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    p = outdir / "fig_sqnr_vs_k.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    made.append(p.name)

    # 2. Modelled energy per useful MAC vs tile size, INT4 vs INT8.
    fig, ax = plt.subplots(figsize=(7, 4.2))
    widths = 0.35
    tiles = sorted({r["tile_rows"] for r in rows})
    for i, bits in enumerate(sorted({r["bits"] for r in rows})):
        vals, errs = [], []
        for t in tiles:
            sub = [r["pj_per_useful_mac"] for r in rows
                   if r["bits"] == bits and r["tile_rows"] == t]
            vals.append(float(np.mean(sub)) if sub else 0.0)
            errs.append(float(np.std(sub)) if sub else 0.0)
        xs = np.arange(len(tiles)) + (i - 0.5) * widths
        ax.bar(xs, vals, widths, yerr=errs, capsize=3, label=f"INT{bits}")
    ax.set_xticks(np.arange(len(tiles)))
    ax.set_xticklabels([f"{t}x{t}" for t in tiles])
    ax.set_xlabel("tile geometry")
    ax.set_ylabel("modelled energy (pJ / useful MAC)")
    ax.set_title("Digital CIM energy per MAC vs tile size\n"
                 "(ledger total, Horowitz 45 nm, estimated)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    p = outdir / "fig_energy_per_mac.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    made.append(p.name)

    # 3. Accuracy vs modelled latency: the actual design tradeoff.
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for bits in sorted({r["bits"] for r in rows}):
        for mode in sorted({r["scale_mode"] for r in rows}):
            sub = [r for r in rows if r["bits"] == bits and r["scale_mode"] == mode]
            if not sub:
                continue
            ax.scatter([r["modelled_latency_us"] for r in sub],
                       [r["sqnr_db"] for r in sub],
                       s=28, alpha=0.75, label=f"INT{bits} {mode}")
    ax.set_xscale("log")
    ax.set_xlabel("modelled latency (us, cycle model @ "
                  f"{cfg.clock_hz/1e9:.1f} GHz, {cfg.n_pes} PEs)")
    ax.set_ylabel("SQNR (dB)")
    ax.set_title("Accuracy vs modelled latency: the actual design trade")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    p = outdir / "fig_accuracy_vs_latency.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    made.append(p.name)

    # 4. Accumulator headroom: required bits vs K, with the INT32 line.
    fig, ax = plt.subplots(figsize=(7, 3.6))
    kk = sorted({r["k"] for r in rows})
    for bits in sorted({r["bits"] for r in rows}):
        need = [bits_needed(k, bits, bits) for k in kk]
        ax.plot(kk, need, marker="o", label=f"INT{bits} x INT{bits} (closed form)")
        ax.plot(kk, [exact_bits_needed(k, bits, bits) for k in kk],
                linestyle="--", alpha=0.6, label=f"INT{bits} exact-minimum")
    ax.axhline(32, color="black", linestyle=":", label="INT32 accumulator")
    ax.axhline(16, color="grey", linestyle=":", label="INT16 accumulator")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("K (accumulation length)")
    ax.set_ylabel("accumulator bits required")
    ax.set_title("Accumulator width: bits_needed = a + w - 2 + ceil(log2 K) + 1")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    p = outdir / "fig_accumulator_bits.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    made.append(p.name)

    return made


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    cfg = SweepConfig()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT.parent / "configs").mkdir(parents=True, exist_ok=True)

    n_cells = (
        len(cfg.bits) * len(cfg.scale_modes) * len(cfg.tile_sizes) * len(cfg.k_values)
    )
    print(f"[a2] digital sweep: {n_cells} cells "
          f"(bits {cfg.bits} x {cfg.scale_modes} x tiles {cfg.tile_sizes} "
          f"x K {cfg.k_values})", flush=True)

    rows: list[dict] = []
    t_start = time.perf_counter()
    for i, (bits, mode, tile, k) in enumerate(
        product(cfg.bits, cfg.scale_modes, cfg.tile_sizes, cfg.k_values)
    ):
        row = run_cell(cfg, bits, mode, tile, k)
        rows.append(row)
        print(
            f"[{i + 1:3d}/{n_cells}] INT{bits} {mode:11s} tile {tile:3d} K {k:5d}  "
            f"SQNR {row['sqnr_db']:6.2f} dB  "
            f"lat {row['modelled_latency_us']:8.2f} us  "
            f"E {row['modelled_energy_uj']:8.2f} uJ  "
            f"tile_eff {row['tiling_efficiency']:.3f}  "
            f"ovf {row['overflow_lanes']}",
            flush=True,
        )

    elapsed = time.perf_counter() - t_start

    payload = {
        "meta": {
            "agent": "A2",
            "experiment": "digital_sweep",
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "config": cfg.to_dict(),
            "n_cells": n_cells,
            "run_seconds": elapsed,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "provenance": {
                "accuracy": "float64 oracle (simulator.mathematical.reference)",
                "latency": "cycle model at the stated clock_hz -- MODELLED, "
                           "not wall-clock",
                "energy": "EnergyLedger, Horowitz ISSCC 2014 45nm table, estimated",
            },
            "notes": [
                "simulation_seconds is HOST wall-clock of the numpy work and is "
                "never a hardware latency.",
                "model_macs are useful MACs; padded_macs includes tiling waste.",
                "overflow_lanes counts accumulator lanes that would have wrapped "
                "at the modelled acc_bits.",
            ],
        },
        "accumulator_widths": accumulator_table(cfg.k_values, cfg.bits),
        "rows": rows,
    }

    json_path = OUT / "digital_sweep.json"
    with json_path.open("w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"[a2] wrote {json_path}", flush=True)

    csv_path = OUT / "digital_sweep.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[a2] wrote {csv_path} ({len(rows)} rows)", flush=True)

    acc_csv = OUT / "accumulator_widths.csv"
    acc_rows = payload["accumulator_widths"]
    with acc_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(acc_rows[0].keys()))
        writer.writeheader()
        writer.writerows(acc_rows)

    with (OUT.parent / "configs" / "digital_sweep.json").open("w") as fh:
        json.dump(cfg.to_dict(), fh, indent=2)

    figs = make_figures(rows, OUT, cfg)
    print(f"[a2] wrote figures: {figs}", flush=True)

    # -- headline summary -------------------------------------------------- #
    def best(bits, key="sqnr_db"):
        sub = [r for r in rows if r["bits"] == bits]
        return max(sub, key=lambda r: r[key])

    print("\n[a2] === headline ===", flush=True)
    for bits in cfg.bits:
        for mode in cfg.scale_modes:
            sub = [r for r in rows if r["bits"] == bits and r["scale_mode"] == mode]
            sq = [r["sqnr_db"] for r in sub]
            print(
                f"  INT{bits} {mode:11s}: SQNR median {np.median(sq):6.2f} dB  "
                f"min {min(sq):6.2f}  max {max(sq):6.2f}  "
                f"mean E {np.mean([r['modelled_energy_uj'] for r in sub]):8.2f} uJ  "
                f"mean lat {np.mean([r['modelled_latency_us'] for r in sub]):8.2f} us",
                flush=True,
            )
    assert all(r["overflow_lanes"] == 0 for r in rows), (
        "a swept configuration overflowed its accumulator; the design point is "
        "unsafe and this must be fixed before reporting"
    )
    print(f"\n[a2] run time {elapsed:.1f} s (host wall-clock, NOT hardware latency)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
