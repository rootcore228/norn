"""A2 quantisation study: what grouping, MSE calibration and per-token scales buy.

Three levers, each measured through the *same* end-to-end layer path (float64
oracle vs the digital datapath), plus the requantiser's integer-vs-float
difference.  These are the numbers `docs/digital_cim.md` quotes.

1. **Grouped weights** at INT4: one scale per ``group_size`` contiguous K, as every
   production INT4 accelerator does.  Measured on weights with a K-varying
   magnitude profile, which is where grouping matters.
2. **MSE calibration** vs max-abs, at both bit widths.
3. **Per-token activation scales** vs per-tensor, with a realistic activation
   outlier token.
4. **Integer requantisation** vs float requantisation: how many codes differ and
   by how much.

Run:  ./py experiments/a2/run_quant_study.py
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

from norn.core.contracts import LayerShape, MatVecRequest, QuantSpec  # noqa: E402
from norn.core.rng import RngStream  # noqa: E402
from norn.digital.quant import (  # noqa: E402
    QuantCalibration,
    cosine_similarity,
    max_abs_error,
    quantize,
    quantize_activations,
    quantize_per_group,
    sqnr_db,
)
from norn.digital.requant import compare_requant  # noqa: E402
from simulator.digital.backend import DigitalBackend  # noqa: E402
from simulator.digital.pipeline import DigitalConfig, prepare_layer, run_layer  # noqa: E402
from simulator.mathematical.reference import affine_reference  # noqa: E402

OUT = Path(__file__).resolve().parent / "raw_data"
SEED = 20261113
N, K, BATCH = 512, 1024, 8


def weights(profile: str, stream: RngStream) -> np.ndarray:
    """Row-normalised weights with a chosen magnitude profile along K."""
    g = stream.generator
    if profile == "gaussian":
        w = g.normal(size=(N, K))
    elif profile == "heavy":
        w = g.standard_t(3, size=(N, K))
    elif profile == "varying_k":
        # magnitude varies along K by 240x: proxy-a for per-head / per-frequency
        # structure in trained attention weights, and the case grouping fixes.
        w = g.normal(size=(N, K)) * np.geomspace(0.05, 12.0, K)[None, :]
    elif profile == "spiky":
        w = g.normal(size=(N, K))
        mask = g.random(w.shape) < 0.01
        w[mask] *= 12.0
    else:
        raise ValueError(profile)
    norms = np.sqrt(np.sum(w * w, axis=1, keepdims=True))
    return w / np.maximum(norms, 1e-30)


# --------------------------------------------------------------------------- #
# 1 + the weight-quantisation rows
# --------------------------------------------------------------------------- #
def weight_quant_rows() -> list[dict]:
    rows = []
    for profile in ("gaussian", "heavy", "varying_k", "spiky"):
        w = weights(profile, RngStream(SEED).child(profile))
        for bits in (4, 8):
            # max-abs, per-channel
            pc = QuantCalibration.from_tensor(w, bits, axis=0)
            # max-abs, per-tensor
            pt = QuantCalibration.from_tensor(w, bits, axis=None)
            # MSE search, per-channel
            mse = QuantCalibration.from_mse_search(w, bits, axis=0)
            for tag, cal in (("maxabs_per_channel", pc), ("maxabs_per_tensor", pt),
                             ("mse_per_channel", mse)):
                est = cal.quantize(w).dequantize()
                rows.append({
                    "study": "weight_scale",
                    "profile": profile,
                    "bits": bits,
                    "method": tag,
                    "sqnr_db": sqnr_db(w, est),
                    "mse": float(np.mean((est - w) ** 2)),
                    "max_abs_error": max_abs_error(w, est),
                    "calib_improvement_vs_maxabs": (
                        cal.improvement if tag.startswith("mse") else 0.0
                    ),
                })
            # grouped
            for g in (256, 128, 64, 32):
                est = quantize_per_group(w, bits, g).dequantize()
                rows.append({
                    "study": "weight_scale",
                    "profile": profile,
                    "bits": bits,
                    "method": f"maxabs_group{g}",
                    "sqnr_db": sqnr_db(w, est),
                    "mse": float(np.mean((est - w) ** 2)),
                    "max_abs_error": max_abs_error(w, est),
                    "calib_improvement_vs_maxabs": 0.0,
                })
    return rows


# --------------------------------------------------------------------------- #
# 2. end-to-end with grouped weights
# --------------------------------------------------------------------------- #
def end_to_end_grouped() -> list[dict]:
    """Layer-level SQNR with per-channel vs block-wise INT4 weight scales.

    Implemented by building the layer twice: once through the backend's normal
    per-channel tiled path, and once by replacing the weights in a float path with
    their group-dequantised values.  The second is legitimate here because we are
    measuring the *quantisation scheme*, not the datapath: the datapath's
    exactness is proven separately and bit-exactly in the unit tests.
    """
    rows = []
    for profile in ("gaussian", "varying_k", "spiky"):
        w = weights(profile, RngStream(SEED).child(profile))
        x = RngStream(SEED).child(profile + "_x").generator.normal(size=(BATCH, K))
        ref = affine_reference(x, w)
        for bits in (4, 8):
            be = DigitalBackend(DigitalConfig(
                weight_bits=bits, act_bits=bits, output_bits=bits,
                weight_axis=0, output_sigma=4.0, tile_rows=128, tile_cols=128,
                diagnostics=False,
            ))
            be.prepare(LayerShape(f"q_{profile}", N, K), w)
            y_pc = be.linear(MatVecRequest(f"q_{profile}", x=x))
            xq = quantize_activations(x, bits, per_token=True)
            wq_pc = quantize(w, QuantSpec(bits, axis=0))
            base = {
                "study": "end_to_end_grouped",
                "profile": profile,
                "bits": bits,
                "x_scale": "per_token",
                "sqnr_pc_backend": sqnr_db(ref, y_pc),
                "cos_pc_backend": cosine_similarity(ref, y_pc),
                "sqnr_pc_float_path": sqnr_db(ref, xq.dequantize() @ wq_pc.dequantize().T),
            }
            for g in (128, 32):
                wg = quantize_per_group(w, bits, g).dequantize()
                y_g = xq.dequantize() @ wg.T
                r = dict(base)
                r["group_size"] = g
                r["sqnr_group"] = sqnr_db(ref, y_g)
                r["cos_group"] = cosine_similarity(ref, y_g)
                r["max_abs_group"] = max_abs_error(ref, y_g)
                r["delta_db_vs_per_channel"] = r["sqnr_group"] - base["sqnr_pc_float_path"]
                rows.append(r)
    return rows


# --------------------------------------------------------------------------- #
# 3. activation scale mode
# --------------------------------------------------------------------------- #
def activation_rows() -> list[dict]:
    rows = []
    for outlier in (1.0, 5.0, 20.0, 50.0):
        x = RngStream(SEED).child(f"act{outlier}").generator.normal(size=(BATCH, K))
        x[0] *= outlier
        for bits in (4, 8):
            for mode in ("per_token", "per_tensor"):
                qt = quantize_activations(x, bits, per_token=(mode == "per_token"))
                est = qt.dequantize()
                rows.append({
                    "study": "activation_scale",
                    "bits": bits,
                    "mode": mode,
                    "outlier_token_scale": outlier,
                    "sqnr_all_db": sqnr_db(x, est),
                    "sqnr_quiet_tokens_db": sqnr_db(x[1:], est[1:]),
                    "max_abs_error": max_abs_error(x, est),
                })
    return rows


# --------------------------------------------------------------------------- #
# 4. integer vs float requantisation
# --------------------------------------------------------------------------- #
def requant_rows() -> list[dict]:
    rows = []
    g = RngStream(SEED).child("requant").generator
    for acc_range in (2 ** 12, 2 ** 16, 2 ** 20, 2 ** 24, 2 ** 30):
        acc = g.integers(-acc_range, acc_range, size=(256, 64)).astype(np.int64)
        for ratio in (1e-5, 3.7e-4, 5e-3, 0.02):
            for out_bits in (4, 8):
                rep = compare_requant(acc, ratio, out_bits)
                rows.append({
                    "study": "requant",
                    "acc_range_bits": int(np.log2(acc_range)),
                    "ratio": ratio,
                    "out_bits": out_bits,
                    "frac_differ": rep["frac_differ"],
                    "max_lsb_diff": rep["max_lsb_diff"],
                    "mean_abs_lsb_diff": rep["mean_abs_lsb_diff"],
                    "frac_off_by_more_than_1_lsb": rep["frac_off_by_more_than_1_lsb"],
                })
    return rows


def make_figures(w_rows, e_rows, a_rows, outdir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made = []

    # 1. Weight SQNR by scheme, INT4, per profile.
    fig, ax = plt.subplots(figsize=(8, 4.2))
    schemes = ["maxabs_per_tensor", "maxabs_per_channel", "mse_per_channel",
               "maxabs_group128", "maxabs_group32"]
    profiles = ["gaussian", "heavy", "varying_k", "spiky"]
    width = 0.16
    for i, prof in enumerate(profiles):
        vals = []
        for s in schemes:
            m = [r for r in w_rows if r["profile"] == prof and r["bits"] == 4
                 and r["method"] == s]
            vals.append(m[0]["sqnr_db"] if m else 0.0)
        ax.bar(np.arange(len(schemes)) + (i - 1.5) * width, vals, width, label=prof)
    ax.set_xticks(np.arange(len(schemes)))
    ax.set_xticklabels([s.replace("maxabs_", "").replace("_", "\n") for s in schemes],
                       fontsize=8)
    ax.set_ylabel("weight SQNR (dB)")
    ax.set_title("INT4 weight quantisation: block scales and MSE search\n"
                 "recover accuracy that max-abs wastes on the tail")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = outdir / "fig_weight_schemes.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    made.append(p.name)

    # 2. Activation SQNR on quiet tokens vs outlier magnitude.
    fig, ax = plt.subplots(figsize=(7, 4.0))
    outs = sorted({r["outlier_token_scale"] for r in a_rows})
    for bits in (4, 8):
        for mode in ("per_token", "per_tensor"):
            sub = sorted(
                (r for r in a_rows if r["bits"] == bits and r["mode"] == mode),
                key=lambda r: r["outlier_token_scale"],
            )
            ax.plot([r["outlier_token_scale"] for r in sub],
                    [r["sqnr_quiet_tokens_db"] for r in sub],
                    marker="o", label=f"INT{bits} {mode}")
    ax.set_xscale("log")
    ax.set_xlabel("outlier token magnitude (x normal)")
    ax.set_ylabel("SQNR on the *other* tokens (dB)")
    ax.set_title("Per-token activation scales protect quiet tokens\n"
                 "from a single loud token")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    p = outdir / "fig_activation_scales.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    made.append(p.name)

    # 3. End-to-end: grouping gain.
    fig, ax = plt.subplots(figsize=(7, 4.0))
    for bits in (4, 8):
        sub = [r for r in e_rows if r["bits"] == bits]
        profs = sorted({r["profile"] for r in sub})
        deltas = []
        for prof in profs:
            m = [r for r in sub if r["profile"] == prof and r["group_size"] == 32]
            deltas.append(m[0]["delta_db_vs_per_channel"] if m else 0.0)
        ax.bar(np.arange(len(profs)) + (bits - 6) * 0.18, deltas, 0.18,
               label=f"INT{bits}")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(np.arange(len(profs)))
    ax.set_xticklabels(profs)
    ax.set_ylabel("SQNR gain from group-32 scales (dB)")
    ax.set_title("End-to-end layer accuracy gain from block-wise INT4 weight scales")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    p = outdir / "fig_grouping_gain.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    made.append(p.name)

    return made


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT.parent / "configs").mkdir(parents=True, exist_ok=True)
    (OUT.parent / "configs" / "quant_study.json").write_text(json.dumps(
        {"seed": SEED, "n": N, "k": K, "batch": BATCH,
         "profiles": ["gaussian", "heavy", "varying_k", "spiky"],
         "bits": [4, 8], "groups": [256, 128, 64, 32],
         "outlier_scales": [1.0, 5.0, 20.0, 50.0]}, indent=2))

    t0 = time.perf_counter()
    w_rows = weight_quant_rows()
    e_rows = end_to_end_grouped()
    a_rows = activation_rows()
    r_rows = requant_rows()
    elapsed = time.perf_counter() - t0

    payload = {
        "meta": {
            "agent": "A2",
            "experiment": "quant_study",
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seed": SEED, "n": N, "k": K, "batch": BATCH,
            "run_seconds": elapsed,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "provenance": {
                "accuracy": "float64 oracle + analytic quantiser metrics",
                "requant": "integer multiplier vs float requantiser, same input",
            },
        },
        "weight_scale": w_rows,
        "end_to_end_grouped": e_rows,
        "activation_scale": a_rows,
        "requant": r_rows,
    }
    (OUT / "quant_study.json").write_text(json.dumps(payload, indent=2))

    for name, rows in (("weight_scale", w_rows), ("end_to_end_grouped", e_rows),
                       ("activation_scale", a_rows), ("requant", r_rows)):
        with (OUT / f"quant_{name}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    figs = make_figures(w_rows, e_rows, a_rows, OUT)
    print(f"[a2] figures: {figs}", flush=True)

    # -- headline --------------------------------------------------------- #
    print("\n[a2] === INT4 weight quantisation schemes (weight SQNR, dB) ===",
          flush=True)
    schemes = ["maxabs_per_tensor", "maxabs_per_channel", "mse_per_channel",
               "maxabs_group128", "maxabs_group32"]
    for prof in ("gaussian", "heavy", "varying_k", "spiky"):
        line = f"  {prof:10s}"
        for s in schemes:
            m = [r for r in w_rows if r["profile"] == prof and r["bits"] == 4
                 and r["method"] == s]
            line += f" {m[0]['sqnr_db']:7.2f}" if m else "    n/a"
        print(line, flush=True)
    print(f"  {'':10s}" + "".join(f" {s[:7]:>7s}" for s in schemes), flush=True)

    print("\n[a2] === end-to-end: group-32 vs per-channel INT4 ===", flush=True)
    for prof in ("gaussian", "varying_k", "spiky"):
        for bits in (4, 8):
            m = [r for r in e_rows if r["profile"] == prof and r["bits"] == bits
                 and r["group_size"] == 32]
            if m:
                print(f"  {prof:10s} INT{bits}: per-channel "
                      f"{m[0]['sqnr_pc_float_path']:6.2f} dB -> group32 "
                      f"{m[0]['sqnr_group']:6.2f} dB "
                      f"({m[0]['delta_db_vs_per_channel']:+.2f} dB)", flush=True)

    print("\n[a2] === activation scale mode (SQNR on quiet tokens) ===", flush=True)
    for bits in (4, 8):
        for outlier in (1.0, 20.0, 50.0):
            pt = [r for r in a_rows if r["bits"] == bits
                  and r["mode"] == "per_token" and r["outlier_token_scale"] == outlier]
            ts = [r for r in a_rows if r["bits"] == bits
                  and r["mode"] == "per_tensor" and r["outlier_token_scale"] == outlier]
            if pt and ts:
                print(f"  INT{bits} outlier x{outlier:4.0f}: per_token "
                      f"{pt[0]['sqnr_quiet_tokens_db']:5.1f} dB | per_tensor "
                      f"{ts[0]['sqnr_quiet_tokens_db']:5.1f} dB", flush=True)

    print("\n[a2] === integer vs float requantisation ===", flush=True)
    worst = max(r_rows, key=lambda r: r["max_lsb_diff"])
    print(f"  worst case over {len(r_rows)} configurations: "
          f"max LSB difference {worst['max_lsb_diff']:.0f}, "
          f"max fraction differing {max(r['frac_differ'] for r in r_rows):.4f}, "
          f"fraction off by >1 LSB "
          f"{max(r['frac_off_by_more_than_1_lsb'] for r in r_rows):.6f}", flush=True)

    print(f"\n[a2] run time {elapsed:.1f} s (host wall-clock, NOT hardware latency)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
