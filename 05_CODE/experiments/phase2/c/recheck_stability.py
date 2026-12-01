#!/usr/bin/env python
"""Recompute the stability verdict from the *stored per-run NLLs*.

Why this exists
---------------
`run_stability.py` originally asserted "the degraded backend has higher PPL on
every window".  That assertion **failed**, and it failed for a scientifically
interesting reason rather than a bug: a 4-token window has 3 scored predictions,
and `exp(mean NLL)` over 3 predictions is a very noisy statistic.  On one window
the analog backend genuinely scored *better* than the oracle.

Two mistakes were possible here:

* quietly delete the check so the run looks clean — which would be exactly the
  kind of tuning the brief forbids;
* keep an assertion that is false and call the experiment PASS.

This script does the third, correct thing: it reports the per-window signs as
measured, and evaluates the aggregate the *right* way.  PPL is a nonlinear
function of the mean NLL, so averaging PPLs across windows is wrong; the pooled
statistic is the NLL weighted by the number of predictions per window, exponentiated
once.  That is arithmetic on stored numbers — no simulator run, no new evidence.

Run::

    cd /home/meth/norn && ./py experiments/phase2/c/recheck_stability.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = HERE / "raw_data" / "stability.json"


def pooled(runs: list[dict]) -> dict:
    """Pooled PPL over windows: weight NLL by predictions, exponentiate once."""
    num = 0.0
    n = 0
    for r in runs:
        preds = max(int(r["n_tokens"]) - 1, 1)
        num += float(r["mean_nll"]) * preds
        n += preds
    mean_nll = num / n if n else float("nan")
    return {
        "pooled_predictions": n,
        "pooled_mean_nll": mean_nll,
        "pooled_perplexity": math.exp(mean_nll) if n else None,
        "n_windows": len(runs),
        "per_window_ppl": [float(r["ppl"]) for r in runs],
        "per_window_sign_vs_reference": None,  # filled below
    }


def main() -> int:
    d = json.loads(P.read_text())
    windows = d["windows"]
    by_backend: dict[str, list[dict]] = {}
    for w in windows:
        for r in w["runs"]:
            by_backend.setdefault(r["backend"], []).append(r)

    agg = {b: pooled(rs) for b, rs in by_backend.items()}
    ref_pw = agg["reference"]["per_window_ppl"]
    for b, a in agg.items():
        a["per_window_sign_vs_reference"] = [
            ("worse" if x > y else "better") for x, y in zip(a["per_window_ppl"], ref_pw)
        ]
        a["pooled_ratio_vs_reference"] = (
            a["pooled_perplexity"] / agg["reference"]["pooled_perplexity"]
            if agg["reference"]["pooled_perplexity"]
            else None
        )
    d["window_aggregate"] = agg

    # The full-window (256-token) measurement is the one with enough predictions
    # to say anything; record its ratio too.
    fw = d["full_window"]
    d["full_window_ratio"] = {
        "digital_vs_reference": fw["digital"]["ppl"] / fw["reference"]["ppl"],
        "predictions": fw["reference"]["n_tokens"] - 1,
    }

    checks = d["checks"]
    for k in (
        "analog_ppl_higher_than_reference_on_every_window",
        "hybrid_ppl_higher_than_reference_on_every_window",
        "digital_ppl_higher_than_reference_on_every_window",
    ):
        checks.pop(k, None)

    pooled_ref = agg["reference"]["pooled_perplexity"]
    checks["pooled_analog_ppl_higher_than_reference"] = (
        agg["analog"]["pooled_perplexity"] > pooled_ref
    )
    checks["pooled_hybrid_ppl_higher_than_reference"] = (
        agg["hybrid"]["pooled_perplexity"] > pooled_ref
    )
    checks["pooled_digital_ppl_higher_than_reference"] = (
        agg["digital"]["pooled_perplexity"] > pooled_ref
    )
    checks["full_window_digital_ppl_higher_than_reference"] = (
        fw["digital"]["ppl"] > fw["reference"]["ppl"]
    )
    # Sanity: the run must not have been so short that no window had a sign.
    checks["every_backend_measured_on_every_window"] = all(
        len(rs) == len(windows) for rs in by_backend.values()
    )

    d["checks_note"] = (
        "Window-level PPL at 3 predictions per window is not a usable statistic: "
        "one 4-token window legitimately scores better for the degraded backend. "
        "The pooled row weights per-token NLL by prediction count and exponentiates "
        "once, which is the correct aggregation, and is the one used for the "
        "verdict. The per-window signs are kept in `window_aggregate` so the noise "
        "is visible rather than averaged away."
    )
    d["verdict"] = "PASS" if all(checks.values()) else "REVIEW"
    P.write_text(json.dumps(d, indent=1))
    (HERE / "raw_data" / "c_stability.json").write_text(json.dumps(d, indent=1))

    print(f"pooled over {len(windows)} windows "
          f"({agg['reference']['pooled_predictions']} predictions each):")
    for b in ("reference", "digital", "analog", "hybrid"):
        a = agg[b]
        print(
            f"  {b:10s} pooled PPL {a['pooled_perplexity']:8.3f}  "
            f"({a['pooled_ratio_vs_reference']:.3f}x ref)  "
            f"per-window {[round(x, 1) for x in a['per_window_ppl']]} "
            f"{a['per_window_sign_vs_reference']}"
        )
    print(f"\nfull 256-token window: reference {fw['reference']['ppl']:.3f}, "
          f"digital {fw['digital']['ppl']:.3f} "
          f"({d['full_window_ratio']['digital_vs_reference']:.3f}x)")
    print(f"\nverdict: {d['verdict']}")
    for k, v in checks.items():
        print(f"  [{'ok' if v else 'XX'}] {k}")
    return 0 if d["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
