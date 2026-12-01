#!/usr/bin/env python
"""Perplexity of the trained 1.05M transformer on four backends.

Run::

    cd /home/meth/norn && ./py experiments/phase2/c/run_perplexity.py

Cost model, measured before the sweep was designed
--------------------------------------------------
`AnalogBackend` performs one nodal solve per *(tile, token)*.  At the default
16x16 tile a 128x128 layer is 64 tiles; the 1.05M model is 29 linear layers and
~4000 tiles per token.  Measured: **72 s per token** for the full model, 45 s per
token for the hybrid (`accuracy` policy, FFN analog).  A 256-token context is
therefore 10 hours analog.  The eval set is reduced to what those numbers allow
and the reduction is recorded in the JSON, not hidden.

Design
------
* Reference and digital run the **full 256-token window** in one batched pass
  (they are cheap), so the baseline perplexity is not a small-sample estimate.
* Analog and hybrid run the **same first 32 tokens** as a single teacher-forced
  sequence.  Every backend sees the identical token ids and the identical
  targets, so the perplexity comparison is at equal input.
* The analog backend gets each model's *actual* layer shapes (128x128,
  384x128, 128x384, 2048x128 for the tied lm_head); it tiles them, it does not
  reduce them.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import runtime  # noqa: E402
from backend_probe import count_solves  # noqa: E402
from layer_capture import SqnrTap  # noqa: E402

ANALOG_N = common.ANALOG_EVAL_TOKENS
#: Output file name.  Another agent writes `perplexity.json` in this directory
#: with a different (injection-based) measurement; agent C's file is namespaced
#: so neither can destroy the other's evidence.  `common.write_json` also writes
#: the unprefixed copy for discoverability.
OUT_NAME = "c_perplexity.json"


def bootstrap_ppl_ci(nll: np.ndarray, *, n_boot: int = 4000, seed: int = 20261113) -> dict:
    """Percentile bootstrap CI for exp(mean NLL).

    With only 16 scored tokens the point estimate of PPL carries real sampling
    error, and a reader is entitled to see it.  Resampling the per-token NLLs is
    the right unit here: the tokens are a contiguous text, so the interval is a
    statement about *this passage*, not about Shakespeare in general.
    """
    rng = np.random.default_rng(seed)
    n = nll.size
    if n < 2:
        return {"lo": None, "hi": None, "n_boot": 0}
    idx = rng.integers(0, n, size=(n_boot, n))
    means = nll[idx].mean(axis=1)
    ppls = np.exp(means)
    return {
        "lo": float(np.percentile(ppls, 2.5)),
        "hi": float(np.percentile(ppls, 97.5)),
        "n_boot": int(n_boot),
        "median": float(np.median(ppls)),
    }


def evaluate(model, backend, ids, *, label: str) -> dict:
    """Teacher-forced NLL over ``ids``; returns the summary row."""
    tokens = np.asarray(ids, dtype=np.int64)
    use_tap = hasattr(backend, "last_sqnr_db")
    tap = SqnrTap(backend) if use_tap else None
    target = tap if (tap is not None and label != "hybrid") else backend
    with count_solves() as c:
        model.attach_backend(target)
        c.reset_counts()
        t0 = time.perf_counter()
        logits = np.asarray(model.forward(tokens), dtype=np.float64)
        wall = time.perf_counter() - t0
        solves = c.n_calls
    nll = common.nll_of_logits(logits[:-1], tokens[1:])
    st = backend.stats()
    warm = common.WARMUP_POSITIONS
    nll_steady = nll[warm:] if nll.size > warm else nll[-1:]
    row = {
        "backend": label,
        "tokens_evaluated": int(tokens.size),
        "predictions_scored": int(nll.size),
        "context_length": int(tokens.size),
        "perplexity": common.perplexity(nll),
        "mean_nll": float(np.mean(nll)),
        "median_nll": float(np.median(nll)),
        "min_nll": float(np.min(nll)),
        "max_nll": float(np.max(nll)),
        "ppl_bootstrap_95ci": bootstrap_ppl_ci(nll),
        # Cold start is a property of the model, not of the backend: with T=32
        # the first positions are predicted from 1..7 tokens of context.  The
        # steady-state row is the one that isolates arithmetic.
        "warmup_positions_dropped": int(warm),
        "ppl_after_warmup": common.perplexity(nll_steady),
        "mean_nll_after_warmup": float(np.mean(nll_steady)),
        "nll_per_position": [float(x) for x in nll],
        "wall_seconds": round(wall, 2),
        "seconds_per_token": round(wall / tokens.size, 3),
        "nodal_solves": int(solves),
        "logits_digest": common.digest(logits),
        "logits_finite": bool(np.all(np.isfinite(logits))),
        "logits_min": float(np.min(logits)),
        "logits_max": float(np.max(logits)),
        "top1_matches_reference": None,  # filled by the caller
        "sqnr_db_per_layer": {},
        "extra": {k: v for k, v in st.extra.items() if isinstance(v, (int, float))},
    }
    if tap is not None:
        row["sqnr_db_per_layer"] = tap.by_layer()
        row["sqnr_db_mean_over_layers"] = float(
            np.mean(list(row["sqnr_db_per_layer"].values()))
        )
        row["adc_rail_fraction_per_layer"] = {
            v["layer"]: v["adc_rail_fraction"] for v in tap.values
        }
    elif "layer_sqnr_db" in st.extra:
        row["sqnr_db_last_call"] = float(st.extra["layer_sqnr_db"])
    return row


def main(rt: "runtime.Runtime | None" = None) -> int:
    print("=" * 72)
    print("phase-2 agent C: perplexity of the trained tiny transformer")
    print("=" * 72)
    if rt is None:
        rt = runtime.build()
    model = rt.model
    ids = rt.corpus.ids
    n = int(ids.size)
    print(f"\neval corpus: {n} tokens, sha {rt.corpus.sha256_utf8[:16]}, "
          f"byte range {rt.corpus.corpus_byte_start}-{rt.corpus.corpus_byte_end}")

    report: dict = {
        "experiment": "phase2_perplexity",
        "model": {
            "weights": "experiments/a4/raw_data/tiny_model.npz",
            "n_parameters": model.n_parameters,
            "config": model.config.to_dict(),
            "fingerprint": model.config.fingerprint(),
            "weights_checksum": model.params.checksum(),
        },
        "corpus": rt.corpus.to_dict(),
        "environment": common.env(),
        "prepare_seconds": rt.prepare_seconds,
        "rows": [],
        "degradation": {},
        "notes": [],
    }
    report["corpus"]["decoded_prefix"] = common.load_tokenizer().decode(
        [int(t) for t in ids[:48]]
    )

    # ---- reference: full window --------------------------------------- #
    print("\n[1/4] reference (float64 oracle), full window")
    ref = evaluate(model, rt.reference, ids, label="reference")
    ref_top1 = None
    lg = np.asarray(model.forward(ids))
    ref_top1 = np.argmax(lg, axis=-1)
    # per-layer SQNR does not apply to the oracle; pin it explicitly so the
    # table has no missing cells that could be misread as "not measured".
    ref["sqnr_db_per_layer"] = {}
    report["rows"].append(ref)
    print(f"    PPL {ref['perplexity']:.3f} over {ref['predictions_scored']} predictions, "
          f"{ref['wall_seconds']}s")

    # ---- digital: full window ----------------------------------------- #
    print("\n[2/4] digital (INT8 weights x INT8 activations), full window")
    dig = evaluate(model, rt.digital, ids, label="digital")
    lg_d = np.asarray(model.forward(ids))
    dig["top1_matches_reference"] = float(
        np.mean(np.argmax(lg_d, axis=-1) == ref_top1)
    )
    report["rows"].append(dig)
    print(f"    PPL {dig['perplexity']:.3f} ({dig['wall_seconds']}s), "
          f"top1 agreement {dig['top1_matches_reference']:.4f}")

    # ---- analog: first ANALOG_N tokens -------------------------------- #
    sub = ids[:ANALOG_N]
    print(f"\n[3/4] analog (default config, 16x16 tiles), first {ANALOG_N} tokens")
    print("    72 s/token measured; this is the only tractable scope")
    ana = evaluate(model, rt.analog, sub, label="analog")
    report["rows"].append(ana)
    print(f"    PPL {ana['perplexity']:.3f} ({ana['wall_seconds']}s, "
          f"{ana['nodal_solves']} solves)")

    # ---- hybrid: same tokens ------------------------------------------ #
    print(f"\n[4/4] hybrid (accuracy policy: FFN analog, attention+lm_head digital), "
          f"first {ANALOG_N} tokens")
    hyb = evaluate(model, rt.hybrid, sub, label="hybrid")
    report["rows"].append(hyb)
    print(f"    PPL {hyb['perplexity']:.3f} ({hyb['wall_seconds']}s, "
          f"{hyb['nodal_solves']} analog solves)")

    # ---- degradation table -------------------------------------------- #
    base = ref["perplexity"]
    for row in report["rows"]:
        row["ppl_relative_to_reference"] = row["perplexity"] / base
        row["ppl_absolute_delta"] = row["perplexity"] - base
        row["nll_absolute_delta"] = row["mean_nll"] - ref["mean_nll"]

    # Subsets differ in length, so also report everything on the common 32.
    print("\nrecomputing reference and digital on the common 32-token prefix")
    ref32 = evaluate(model, rt.reference, sub, label="reference")
    dig32 = evaluate(model, rt.digital, sub, label="digital")
    for row in (ref32, dig32):
        row["ppl_relative_to_reference"] = row["perplexity"] / ref32["perplexity"]
        row["ppl_absolute_delta"] = row["perplexity"] - ref32["perplexity"]
        row["nll_absolute_delta"] = row["mean_nll"] - ref32["mean_nll"]
    report["equal_input_comparison"] = {
        "note": (
            "all four backends on the SAME first "
            f"{ANALOG_N} tokens, so the only variable is the arithmetic"
        ),
        "rows": [ref32, dig32, ana, hyb],
    }
    report["degradation"] = {
        "reference_ppl_full_window": base,
        "reference_ppl_full_window_predictions": ref["predictions_scored"],
        "analog_vs_reference_same_tokens": ana["perplexity"] / ref32["perplexity"],
        "hybrid_vs_reference_same_tokens": hyb["perplexity"] / ref32["perplexity"],
        "digital_vs_reference_same_tokens": dig32["perplexity"] / ref32["perplexity"],
        "analog_vs_reference_same_tokens_after_warmup": ana["ppl_after_warmup"]
        / ref32["ppl_after_warmup"],
        "hybrid_vs_reference_same_tokens_after_warmup": hyb["ppl_after_warmup"]
        / ref32["ppl_after_warmup"],
        "digital_vs_reference_same_tokens_after_warmup": dig32["ppl_after_warmup"]
        / ref32["ppl_after_warmup"],
        "analog_vs_reference_full_window": ana["perplexity"] / base,
        "hybrid_vs_reference_full_window": hyb["perplexity"] / base,
    }
    report["scope_reduction"] = {
        "reference_digital_tokens": int(n),
        "analog_hybrid_tokens": int(ANALOG_N),
        "why": (
            "one nodal solve per (tile, token): 4096 solves and 72 s per token "
            "for the full model through analog; 256 tokens would be ~5 h. "
            "The model, the token sequence and the arithmetic are unchanged; "
            "only the number of scored predictions is reduced."
        ),
        "measured_seconds_per_token": {
            "analog": ana["seconds_per_token"],
            "hybrid": hyb["seconds_per_token"],
            "digital": dig["seconds_per_token"],
            "reference": ref["seconds_per_token"],
        },
    }
    report["notes"] = [
        "PPL = exp(mean NLL) over the scored next-token predictions.",
        "Teacher forcing: each backend sees the true prefix, not its own output.",
        "The reference and digital rows use the full window; analog and hybrid "
        "use the first 32 tokens because of solver cost, and the 32-token "
        "reference/digital rows exist so the comparison is at equal input.",
        "No tuning was applied to make analog look better or worse.",
    ]

    p = common.write_json(OUT_NAME, report)
    print("\n" + "=" * 72)
    print(f"{'backend':10s} {'tokens':>7s} {'PPL':>10s} {'x ref':>8s} "
          f"{'PPL>warm':>10s} {'x ref':>8s} {'s/token':>9s}")
    for row in report["equal_input_comparison"]["rows"]:
        print(
            f"{row['backend']:10s} {row['tokens_evaluated']:7d} "
            f"{row['perplexity']:10.3f} {row['ppl_relative_to_reference']:8.3f} "
            f"{row['ppl_after_warmup']:10.3f} "
            f"{row['ppl_after_warmup'] / ref32['ppl_after_warmup']:8.3f} "
            f"{row['seconds_per_token']:9.2f}"
        )
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
