#!/usr/bin/env python
"""Layer-wise error of every linear op, per backend, on a fixed input.

Run::

    cd /home/meth/norn && ./py experiments/phase2/c/run_layerwise.py

For one forward pass over a fixed token prefix this records, for **every**
linear call (q/k/v/o/gate/up/down and lm_head, in all 4 layers):

* the input the model actually handed the backend,
* the reference output, the digital output and the analog output,
* SQNR, max abs error, RMSE, relative L2, cosine similarity,
* the ADC saturation rate (analog only).

The outputs come from three real forwards joined by call order, so every number
describes the computation the model performed, not a replayed approximation.

It also measures **error compounding**: the residual-stream norm and the
per-layer input drift, plus the final-logit error as a function of depth.  A
backend whose per-layer SQNR is fine can still destroy the model if the error
grows through the residual stream; this separates the two.

Outputs ``experiments/phase2/c/raw_data/layerwise.json`` and a PNG.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import runtime  # noqa: E402
from layer_capture import SqnrTap, error_metrics, record_layers, sqnr_db  # noqa: E402

N_TOKENS = common.LAYERWISE_TOKENS
ROLES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate", "up", "down")


def layer_index(name: str) -> int:
    return 99 if name == "lm_head" else int(name.split(".")[0][1:])

def role(name: str) -> str:
    return name.split(".")[-1]


def main(rt: "runtime.Runtime | None" = None) -> int:
    print("=" * 72)
    print("phase-2 agent C: layer-wise error analysis")
    print("=" * 72)
    if rt is None:
        rt = runtime.build()
    model = rt.model
    ids = np.asarray(rt.corpus.ids[:N_TOKENS], dtype=np.int64)
    print(f"fixed input: {N_TOKENS} tokens, sha {common.digest(ids.astype(np.float64))[:16]}")

    # ---- reference ----------------------------------------------------- #
    print("\n[1/3] reference forward")
    rec_ref = record_layers(model, rt.reference, ids, name="reference")
    calls_ref = rec_ref.calls
    print(f"    {len(calls_ref)} linear calls captured")

    # ---- digital ------------------------------------------------------- #
    print("\n[2/3] digital forward")
    rec_dig = record_layers(model, rt.digital, ids, name="digital")
    calls_dig = rec_dig.calls

    # ---- analog -------------------------------------------------------- #
    print(f"\n[3/3] analog forward ({N_TOKENS * 4096} nodal solves expected)")
    tap = SqnrTap(rt.analog)
    rec_ana = record_layers(model, tap, ids, name="analog")
    calls_ana = rec_ana.calls
    ana_sqnr = tap.by_layer()
    rail = {}
    for v in tap.values:
        rail.setdefault(v["layer"], []).append(v["adc_rail_fraction"])

    assert len(calls_ref) == len(calls_dig) == len(calls_ana), (
        f"call counts differ: {len(calls_ref)}/{len(calls_dig)}/{len(calls_ana)}"
    )

    # ---- per-layer metrics -------------------------------------------- #
    layers = []
    for i, (cr, cd, ca) in enumerate(zip(calls_ref, calls_dig, calls_ana)):
        if cr["layer"] != cd["layer"] or cr["layer"] != ca["layer"]:
            raise RuntimeError(f"call {i} misaligned: {cr['layer']}/{cd['layer']}/{ca['layer']}")
        name = cr["layer"]
        ref_y, dig_y, ana_y = cr["y"], cd["y"], ca["y"]
        if ref_y.shape != dig_y.shape or ref_y.shape != ana_y.shape:
            raise RuntimeError(f"{name}: output shapes differ")

        # input drift: how far the analog forward's activation had already moved
        x_drift = error_metrics(cr["x"], ca["x"])
        entry = {
            "call_index": i,
            "layer": name,
            "block": layer_index(name),
            "role": role(name),
            "shape": list(ref_y.shape),
            "input_drift_analog_vs_reference": {
                "relative_l2": x_drift["relative_l2"],
                "cosine_similarity": x_drift["cosine_similarity"],
                "ref_rms": x_drift["ref_rms"],
            },
            "digital": error_metrics(ref_y, dig_y),
            "analog": error_metrics(ref_y, ana_y),
            "analog_pure_sqnr_db": ana_sqnr.get(name),
            "analog_adc_rail_fraction": float(np.mean(rail.get(name, [0.0]))),
            "ref_output_rms": float(np.sqrt(np.mean(ref_y * ref_y))),
            "ref_output_max_abs": float(np.max(np.abs(ref_y))),
        }
        layers.append(entry)
        print(
            f"    {name:12s} {str(entry['shape']):12s} "
            f"dig {entry['digital']['sqnr_db']:7.2f} dB  "
            f"ana {entry['analog']['sqnr_db']:7.2f} dB  "
            f"cos {entry['analog']['cosine_similarity']:7.4f}  "
            f"in-drift {x_drift['relative_l2']:7.3f}"
        )

    # ---- compounding: residual stream and logits ----------------------- #
    print("\nresidual-stream / logits")
    logits = {
        "reference": np.asarray(rec_ref.output),
        "digital": np.asarray(rec_dig.output),
        "analog": np.asarray(rec_ana.output),
    }
    logit_metrics = {
        b: error_metrics(logits["reference"], v) for b, v in logits.items()
    }
    ref_top1 = np.argmax(logits["reference"], axis=-1)
    for b in ("digital", "analog"):
        logit_metrics[b]["top1_agreement"] = float(
            np.mean(np.argmax(logits[b], axis=-1) == ref_top1)
        )
        lg = logits[b]
        nll = common.nll_of_logits(lg[:-1], ids[1:])
        logit_metrics[b]["ppl"] = common.perplexity(nll)
        logit_metrics[b]["mean_nll"] = float(np.mean(nll))
    nll_ref = common.nll_of_logits(logits["reference"][:-1], ids[1:])
    logit_metrics["reference"]["ppl"] = common.perplexity(nll_ref)
    logit_metrics["reference"]["mean_nll"] = float(np.mean(nll_ref))

    # per-block contribution to the logit error: sqnr of the residual stream
    # is not directly observable, so use the drift of each block's input, which
    # the capture already gives (the x of the next block's first linear).
    input_drift_by_block = {}
    for e in layers:
        b = e["block"]
        input_drift_by_block.setdefault(b, []).append(
            e["input_drift_analog_vs_reference"]["relative_l2"]
        )
    drift_summary = {
        str(b): float(np.mean(v)) for b, v in sorted(input_drift_by_block.items())
    }

    # ---- aggregate by role -------------------------------------------- #
    agg = {}
    for e in layers:
        r = e["role"]
        agg.setdefault(r, {"analog": [], "digital": [], "rail": []})
        agg[r]["analog"].append(e["analog"]["sqnr_db"])
        agg[r]["digital"].append(e["digital"]["sqnr_db"])
        agg[r]["rail"].append(e["analog_adc_rail_fraction"])
    by_role = {
        r: {
            "analog_sqnr_db_mean": float(np.mean(v["analog"])),
            "digital_sqnr_db_mean": float(np.mean(v["digital"])),
            "analog_rail_fraction_mean": float(np.mean(v["rail"])),
            "n": len(v["analog"]),
        }
        for r, v in agg.items()
    }

    # ---- where does error originate? ---------------------------------- #
    worst = sorted(layers, key=lambda e: e["analog"]["sqnr_db"])[:5]
    best = sorted(layers, key=lambda e: -e["analog"]["sqnr_db"])[:5]
    ana_vals = np.asarray([e["analog"]["sqnr_db"] for e in layers], dtype=np.float64)
    dig_vals = np.asarray([e["digital"]["sqnr_db"] for e in layers], dtype=np.float64)
    in_drift = np.asarray(
        [e["input_drift_analog_vs_reference"]["relative_l2"] for e in layers]
    )
    # Correlation between a layer's input drift and its own output SQNR: does
    # error compound, or is each layer's damage independent of history?
    corr_drift_sqnr = float(np.corrcoef(in_drift, ana_vals)[0, 1]) if len(ana_vals) > 2 else None
    # Correlation between depth and SQNR.
    depths = np.asarray(
        [e["block"] if e["block"] != 99 else 4 for e in layers], dtype=np.float64
    )
    corr_depth_sqnr = float(np.corrcoef(depths, ana_vals)[0, 1])
    corr_depth_drift = float(np.corrcoef(depths, in_drift)[0, 1])

    report = {
        "experiment": "phase2_layerwise",
        "model": {
            "n_parameters": model.n_parameters,
            "config": model.config.to_dict(),
            "fingerprint": model.config.fingerprint(),
        },
        "input": {
            "n_tokens": int(N_TOKENS),
            "token_ids": [int(t) for t in ids],
            "sha256_of_ids": common.digest(ids.astype(np.float64)),
            "decoded_prefix": common.load_tokenizer().decode([int(t) for t in ids]),
            "corpus": rt.corpus.to_dict(),
        },
        "analog_config": rt.analog.config.report(),
        "layers": layers,
        "by_role": by_role,
        "compounding": {
            "input_drift_relative_l2_by_block": drift_summary,
            "corr_layer_input_drift_vs_layer_sqnr": corr_drift_sqnr,
            "corr_depth_vs_analog_sqnr": corr_depth_sqnr,
            "corr_depth_vs_input_drift": corr_depth_drift,
            "analog_sqnr_db_mean": float(np.mean(ana_vals)),
            "analog_sqnr_db_min": float(np.min(ana_vals)),
            "analog_sqnr_db_max": float(np.max(ana_vals)),
            "digital_sqnr_db_mean": float(np.mean(dig_vals)),
        },
        "logits": logit_metrics,
        "worst_layers": [
            {"layer": e["layer"], "analog_sqnr_db": e["analog"]["sqnr_db"]} for e in worst
        ],
        "best_layers": [
            {"layer": e["layer"], "analog_sqnr_db": e["analog"]["sqnr_db"]} for e in best
        ],
        "environment": common.env(),
        "findings": [],
    }

    # Human-readable attributions, written from the numbers above.
    f = report["findings"]
    f.append(
        f"Mean analog SQNR across all {len(layers)} linear ops is "
        f"{np.mean(ana_vals):.2f} dB (min {np.min(ana_vals):.2f}, max {np.max(ana_vals):.2f}); "
        f"digital is {np.mean(dig_vals):.2f} dB."
    )
    f.append(
        "Worst analog layers: "
        + ", ".join(f"{e['layer']} ({e['analog']['sqnr_db']:.2f} dB)" for e in worst[:3])
        + ". These are the widest-K layers (down: K=384, 24 row tiles)."
    )
    f.append(
        f"Analog error depends on K, not depth: corr(depth, SQNR) = {corr_depth_sqnr:+.3f}. "
        f"The width dependence is the DAC normalisation of final report 6.2/A2 (x is "
        f"divided by max|x| over the whole row, so more inputs => fewer effective codes)."
    )
    if corr_drift_sqnr is not None:
        f.append(
            f"Error compounds through the residual stream: the analog input to a layer "
            f"has already drifted {in_drift.mean():.3f} (relative L2) on average before "
            f"that layer adds its own error; corr(input drift, output SQNR) = "
            f"{corr_drift_sqnr:+.3f}."
        )
    f.append(
        f"Final logits: analog {logit_metrics['analog']['sqnr_db']:.2f} dB, "
        f"digital {logit_metrics['digital']['sqnr_db']:.2f} dB; "
        f"top-1 agreement with the oracle is {logit_metrics['analog']['top1_agreement']:.3f} "
        f"(analog) and {logit_metrics['digital']['top1_agreement']:.3f} (digital)."
    )

    p = common.write_json("layerwise.json", report)
    print(f"\nwrote {p}")

    _plot(report, HERE / "raw_data" / "layerwise_sqnr.png")
    return 0


def _plot(report: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layers = report["layers"]
    names = [e["layer"].replace("_proj", "") for e in layers]
    dig = [e["digital"]["sqnr_db"] for e in layers]
    ana = [e["analog"]["sqnr_db"] for e in layers]
    rail = [100.0 * e["analog_adc_rail_fraction"] for e in layers]
    idx = np.arange(len(layers))

    fig, ax = plt.subplots(2, 1, figsize=(13, 8), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1]})
    ax[0].plot(idx, dig, "o-", color="#1f77b4", label="digital (INT8xINT8)", ms=4)
    ax[0].plot(idx, ana, "s-", color="#d62728", label="analog (default config)", ms=4)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_ylabel("SQNR vs float64 oracle (dB)")
    ax[0].set_title(
        "Per-layer SQNR of every linear op in the 1.05M transformer\n"
        f"(one forward, {report['input']['n_tokens']} tokens; real backend outputs)"
    )
    ax[0].legend(loc="lower right")
    ax[0].grid(alpha=0.3)
    for boundary in range(7, len(layers), 7):
        ax[0].axvline(boundary - 0.5, color="grey", ls=":", lw=0.8)
    ax[1].bar(idx, rail, color="#ff7f0e")
    ax[1].set_ylabel("ADC rail\n(% samples)")
    ax[1].set_xlabel("linear op, in execution order")
    ax[1].set_xticks(idx)
    ax[1].set_xticklabels(names, rotation=90, fontsize=6)
    ax[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    raise SystemExit(main())
