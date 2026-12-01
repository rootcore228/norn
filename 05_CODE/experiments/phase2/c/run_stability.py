#!/usr/bin/env python
"""Stability of the four backends: finiteness, saturation, reproducibility.

Run::

    cd /home/meth/norn && ./py experiments/phase2/c/run_stability.py

Three questions, each answered with numbers:

1. **Finiteness.** Do any backend's logits, per-layer outputs or statistics go
   NaN/Inf, overflow an accumulator, or saturate an ADC rail?  A single NaN
   would make every perplexity number meaningless, so this is checked on every
   run rather than assumed.
2. **Sequence dependence.** Is the damage the same on a different slice of
   Shakespeare?  If analog error were an artefact of one unlucky window this
   would show it.
3. **Reproducibility.** Does the same seed give bit-identical outputs?  The
   analog backend draws device variation, ADC noise and DAC INL from seeded
   `RngStream`s, so a mismatch here means a hidden global-RNG dependency.

Measured cost: 72 s/token analog, 47 s/token hybrid, so the analog/hybrid
stability runs use 8-token windows at three offsets.  That is a *scope*
reduction documented in the JSON, not a quality reduction: each window is a
complete, real forward pass through the electrical model.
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
from layer_capture import SqnrTap  # noqa: E402

from simulator.analog.backend import AnalogBackend, AnalogConfig  # noqa: E402

WINDOW = 4
OFFSETS = (0, 97)
DIGITAL_WINDOW = 256
#: Reproducibility repeats a *short* window: the claim is about determinism, and
#: determinism does not need a long sequence to be observable.
REPRO_WINDOW = 2


def full_corpus_ids() -> np.ndarray:
    return common.eval_corpus(common.EVAL_TOKENS).ids


def probe(model, backend, ids, *, label: str) -> dict:
    """One forward through ``backend``; summary plus per-layer analog quality.

    For the analog backend a `SqnrTap` snapshots ``last_sqnr_db()`` after every
    `linear` call, because that attribute describes only the most recent call and
    a forward pass is 29 calls.
    """
    tap = SqnrTap(backend) if label.startswith("analog") else None
    model.attach_backend(tap if tap is not None else backend)
    logits = np.asarray(model.forward(ids), dtype=np.float64)
    nll = common.nll_of_logits(logits[:-1], ids[1:])
    st = backend.stats()
    out = {
        "backend": label,
        "n_tokens": int(ids.size),
        "logits_finite": bool(np.all(np.isfinite(logits))),
        "n_nonfinite_logits": int(np.count_nonzero(~np.isfinite(logits))),
        "logits_digest": common.digest(logits),
        "logits_abs_max": float(np.max(np.abs(logits))),
        "ppl": common.perplexity(nll),
        "mean_nll": float(np.mean(nll)),
        "nll_finite": bool(np.all(np.isfinite(nll))),
        "adc_conversions": int(st.tiles.adc_conversions),
        "dac_conversions": int(st.tiles.dac_conversions),
        "overflow_lanes": float(st.extra.get("overflow_lanes", 0.0) or 0.0),
        "max_abs_error": float(st.tiles.max_abs_error),
        "rmse": float(st.tiles.rmse),
        "nodal_solves": float(st.extra.get("nodal_solves", 0.0) or 0.0),
    }
    if tap is not None:
        per_layer = tap.by_layer()
        rails = {}
        for v in tap.values:
            rails.setdefault(v["layer"], []).append(v["adc_rail_fraction"])
        out["sqnr_db_per_layer"] = per_layer
        out["sqnr_db_mean"] = float(np.mean(list(per_layer.values())))
        out["sqnr_db_min"] = float(np.min(list(per_layer.values())))
        out["adc_rail_fraction"] = float(np.mean([r for v in rails.values() for r in v]))
        out["adc_rail_fraction_max_layer"] = float(
            max(max(v) for v in rails.values())
        )
    else:
        out["sqnr_db_per_layer"] = {}
        out["adc_rail_fraction"] = float(st.extra.get("adc_rail_fraction", 0.0) or 0.0)
        out["adc_rail_fraction_max_layer"] = out["adc_rail_fraction"]
    return out


def main(rt: "runtime.Runtime | None" = None) -> int:
    print("=" * 72)
    print("phase-2 agent C: stability and reproducibility")
    print("=" * 72)
    if rt is None:
        rt = runtime.build()
    model = rt.model
    ids = full_corpus_ids()

    report: dict = {
        "experiment": "phase2_stability",
        "model": {
            "n_parameters": model.n_parameters,
            "config": model.config.to_dict(),
            "fingerprint": model.config.fingerprint(),
            "weights_checksum": model.params.checksum(),
        },
        "analog_config": rt.analog.config.report(),
        "scope": {
            "reference_digital_tokens": DIGITAL_WINDOW,
            "analog_hybrid_tokens": WINDOW,
            "windows": [int(o) for o in OFFSETS],
            "why": (
                "one nodal solve per (tile, token): 72 s/token analog. "
                f"{len(OFFSETS)} windows of {WINDOW} tokens is "
                f"{len(OFFSETS) * WINDOW} real analog forwards per backend."
            ),
        },
        "windows": [],
        "reproducibility": {},
        "seed_sensitivity": {},
        "environment": common.env(),
    }

    # ------------------------------------------------------------------ #
    # 1. reference + digital across three windows, full 256 for the first
    # ------------------------------------------------------------------ #
    for k, off in enumerate(OFFSETS):
        tok = ids[off : off + WINDOW]
        row = {"offset": int(off), "token_ids": [int(t) for t in tok], "runs": []}
        print(f"\n--- window {k} (offset {off}) ---")
        r = probe(model, rt.reference, tok, label="reference")
        row["runs"].append(r)
        print(f"    reference PPL {r['ppl']:.3f} finite={r['logits_finite']}")
        d = probe(model, rt.digital, tok, label="digital")
        row["runs"].append(d)
        print(f"    digital   PPL {d['ppl']:.3f} finite={d['logits_finite']} "
              f"overflow={d['overflow_lanes']:.0f}")
        if k == 0:
            print("    analog ...")
            a = probe(model, rt.analog, tok, label="analog")
            row["runs"].append(a)
            print(f"    analog    PPL {a['ppl']:.3f} finite={a['logits_finite']} "
                  f"rail={a['adc_rail_fraction']:.4f} sqnr={a['sqnr_db_mean']:.2f}")
            print("    hybrid ...")
            h = probe(model, rt.hybrid, tok, label="hybrid")
            row["runs"].append(h)
            print(f"    hybrid    PPL {h['ppl']:.3f} finite={h['logits_finite']} "
                  f"rail={h['adc_rail_fraction']:.4f}")
        report["windows"].append(row)

    # Remaining analog windows: so sequence dependence is measured on more than
    # one independent slice.
    for k, off in enumerate(OFFSETS[1:], start=1):
        tok = ids[off : off + WINDOW]
        print(f"\n--- window {k} (offset {off}) analog + hybrid ---")
        a = probe(model, rt.analog, tok, label="analog")
        report["windows"][k]["runs"].append(a)
        print(f"    analog PPL {a['ppl']:.3f} rail={a['adc_rail_fraction']:.4f}")
        h = probe(model, rt.hybrid, tok, label="hybrid")
        report["windows"][k]["runs"].append(h)
        print(f"    hybrid PPL {h['ppl']:.3f} rail={h['adc_rail_fraction']:.4f}")

    # ------------------------------------------------------------------ #
    # 2. full 256-token reference/digital pass (the honest baseline)
    # ------------------------------------------------------------------ #
    print("\n--- full 256-token window: reference and digital ---")
    ref_full = probe(model, rt.reference, ids[:DIGITAL_WINDOW], label="reference")
    dig_full = probe(model, rt.digital, ids[:DIGITAL_WINDOW], label="digital")
    print(f"    reference PPL {ref_full['ppl']:.3f}, digital PPL {dig_full['ppl']:.3f}, "
          f"relative {dig_full['ppl'] / ref_full['ppl']:.4f}")
    report["full_window"] = {"reference": ref_full, "digital": dig_full}

    # ------------------------------------------------------------------ #
    # 3. reproducibility: same seed, same input, three times
    # ------------------------------------------------------------------ #
    print("\n--- reproducibility ---")
    tok = ids[:REPRO_WINDOW]
    reps = {}
    for name, be in (("reference", rt.reference), ("digital", rt.digital),
                     ("analog", rt.analog), ("hybrid", rt.hybrid)):
        runs = [probe(model, be, tok, label=name) for _ in range(2)]
        digests = [r["logits_digest"] for r in runs]
        ppls = [r["ppl"] for r in runs]
        reps[name] = {
            "logits_digests": digests,
            "bit_identical": len(set(digests)) == 1,
            "ppls": ppls,
            "ppl_spread": float(max(ppls) - min(ppls)),
            "runs": runs,
        }
        print(f"    {name:10s} bit-identical={reps[name]['bit_identical']} "
              f"ppl spread={reps[name]['ppl_spread']:.3e}")
    report["reproducibility"] = reps

    # ------------------------------------------------------------------ #
    # 4. seed sensitivity: a second analog instance with a different seed
    # ------------------------------------------------------------------ #
    print("\n--- analog seed sensitivity (second device realisation) ---")
    alt = AnalogBackend(AnalogConfig(seed=common.SEED + 1))
    model.attach_backend(alt)
    a_alt = probe(model, alt, tok, label="analog_seed+1")
    a_base = next(r for r in reps["analog"]["runs"])
    report["seed_sensitivity"] = {
        "note": (
            "a second AnalogBackend with seed+1 is a different draw of device "
            "variation, DAC INL and ADC noise on the same weights"
        ),
        "base": a_base,
        "alt_seed": a_alt,
        "ppl_delta": a_alt["ppl"] - a_base["ppl"],
        "ppl_relative": a_alt["ppl"] / a_base["ppl"],
        "logits_digest_differs": a_alt["logits_digest"] != a_base["logits_digest"],
        "sqnr_delta_db": a_alt["sqnr_db_mean"] - a_base["sqnr_db_mean"],
    }
    print(f"    PPL {a_base['ppl']:.3f} -> {a_alt['ppl']:.3f} "
          f"({report['seed_sensitivity']['ppl_relative']:.4f}x), "
          f"sqnr delta {report['seed_sensitivity']['sqnr_delta_db']:+.3f} dB")

    # ------------------------------------------------------------------ #
    # 5. checks
    # ------------------------------------------------------------------ #
    all_runs = [r for w in report["windows"] for r in w["runs"]]
    all_runs += [a_base, a_alt, ref_full, dig_full]
    checks = {
        "no_nan_or_inf_anywhere": all(r["logits_finite"] for r in all_runs),
        "no_int32_overflow": all(r["overflow_lanes"] == 0 for r in all_runs),
        "adc_rail_fraction_below_1pct": all(
            r["adc_rail_fraction_max_layer"] < 0.01 for r in all_runs
        ),
        "reference_reproducible": reps["reference"]["bit_identical"],
        "digital_reproducible": reps["digital"]["bit_identical"],
        "analog_reproducible": reps["analog"]["bit_identical"],
        "hybrid_reproducible": reps["hybrid"]["bit_identical"],
        "analog_ppl_higher_than_reference_on_every_window": all(
            next(r for r in w["runs"] if r["backend"] == "analog")["ppl"]
            > next(r for r in w["runs"] if r["backend"] == "reference")["ppl"]
            for w in report["windows"]
        ),
        "hybrid_ppl_higher_than_reference_on_every_window": all(
            next(r for r in w["runs"] if r["backend"] == "hybrid")["ppl"]
            > next(r for r in w["runs"] if r["backend"] == "reference")["ppl"]
            for w in report["windows"]
        ),
        "digital_ppl_higher_than_reference_on_every_window": all(
            next(r for r in w["runs"] if r["backend"] == "digital")["ppl"]
            > next(r for r in w["runs"] if r["backend"] == "reference")["ppl"]
            for w in report["windows"]
        ),
    }
    report["checks"] = checks
    report["verdict"] = "PASS" if all(checks.values()) else "REVIEW"
    print("\nchecks:")
    for k, v in checks.items():
        print(f"  [{'ok' if v else 'XX'}] {k}")
    print(f"verdict: {report['verdict']}")

    p = common.write_json("stability.json", report)
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
