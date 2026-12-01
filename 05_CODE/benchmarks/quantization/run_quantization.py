"""Quantisation SQNR benchmark.

Measures, on the same workload families the differential engine uses, the SQNR
that symmetric affine quantisation alone costs.  This is the floor: no hardware
noise, no IR drop, no ADC error — just the information destroyed by having
``2**bits`` levels.

The table is what makes the analog results interpretable.  If a crossbar
achieves 50 dB total and 4-bit weight quantisation alone already costs 26 dB,
then the crossbar is not the problem and the precision budget is.

Everything is computed from the oracle's own quantiser definition
(`affine_quantize_ref`), so this benchmark inherits no implementation's opinion
of what quantisation means.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from simulator.mathematical.reference import affine_quantize_ref, exact_int_linear

#: SQNR is reported against the *unquantised float64* layer output, which is the
#: honest reference: it isolates the damage done by quantisation from every
#: other modelled effect.
FAMILIES = {
    "uniform": lambda g, N, K, B: (g.uniform(-1, 1, (N, K)), g.uniform(-1, 1, (B, K))),
    "gaussian": lambda g, N, K, B: (g.normal(0, 0.05, (N, K)), g.normal(0, 1, (B, K))),
    "heavy_tail": lambda g, N, K, B: (
        g.standard_t(3, (N, K)) * 0.02,
        g.standard_t(3, (B, K)),
    ),
    "sparse": lambda g, N, K, B: (
        np.where(g.random((N, K)) > 0.1, g.normal(0, 0.05, (N, K)), 0.0),
        g.normal(0, 1, (B, K)),
    ),
    "lowrank": lambda g, N, K, B: (
        g.normal(0, 0.05, (N, 2)) @ g.normal(0, 1, (2, K)),
        g.normal(0, 1, (B, K)),
    ),
}


def _sqnr_db(y_ref: np.ndarray, y: np.ndarray) -> float:
    err = np.asarray(y, dtype=np.float64) - np.asarray(y_ref, dtype=np.float64)
    sse = float(np.sum(err * err))
    sref = float(np.sum(np.asarray(y_ref) ** 2))
    if sse == 0:
        return float("inf")
    if sref == 0:
        return float("-inf")
    return float(10.0 * np.log10(sref / sse))


def sqnr_table(*, seed: int = 20261113, quick: bool = False, **_: Any) -> dict[str, Any]:
    """SQNR of weight-only, activation-only, and both quantised, vs bit width."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x9A11]))
    N, K, B = (16, 24, 8) if quick else (64, 128, 16)
    bits_list = [2, 3, 4, 5, 6, 8]
    rows: list[dict[str, Any]] = []

    for fam, make in FAMILIES.items():
        W, x = make(rng, N, K, B)
        y_ref = x @ W.T
        for bits in bits_list:
            # weight-only, per-output-channel (the hardware default)
            cw, sw = affine_quantize_ref(W, bits, axis=0)
            y_w = x @ (cw.astype(np.float64) * np.asarray(sw).reshape(-1, 1)).T
            # activation-only, per-tensor
            cx, sx = affine_quantize_ref(x, bits, axis=None)
            x_q = cx.astype(np.float64) * float(np.asarray(sx))
            y_a = x_q @ W.T
            # both, through the integer-exact path
            y_both = exact_int_linear(cx, cw, sx, np.asarray(sw).reshape(-1))
            rows.append(
                {
                    "family": fam,
                    "bits": bits,
                    "sqnr_weight_only_db": _sqnr_db(y_ref, y_w),
                    "sqnr_act_only_db": _sqnr_db(y_ref, y_a),
                    "sqnr_both_db": _sqnr_db(y_ref, y_both),
                    "n_levels": 2**bits,
                }
            )

    # Theoretical rule of thumb: SQNR ~ 6.02*bits + const for a full-scale sinusoid.
    # Check whether the measured slope is in the right ballpark (a sanity check on
    # the quantiser, and a statement we can defend in the report).
    by_family: dict[str, Any] = {}
    for fam in FAMILIES:
        pts = [(r["bits"], r["sqnr_both_db"]) for r in rows if r["family"] == fam]
        pts = [(b, s) for b, s in pts if np.isfinite(s)]
        if len(pts) >= 2:
            bb = np.array([p[0] for p in pts], dtype=float)
            ss = np.array([p[1] for p in pts], dtype=float)
            slope = float(np.polyfit(bb, ss, 1)[0])
        else:
            slope = float("nan")
        by_family[fam] = {
            "slope_db_per_bit": slope,
            "sqnr_at_4bit_db": next((r["sqnr_both_db"] for r in rows if r["family"] == fam and r["bits"] == 4), None),
            "sqnr_at_8bit_db": next((r["sqnr_both_db"] for r in rows if r["family"] == fam and r["bits"] == 8), None),
        }

    return {
        "shape": {"N": N, "K": K, "B": B},
        "rows": rows,
        "summary_by_family": by_family,
        "theory_note": "full-scale quantisation slope is 6.02 dB/bit; per-channel "
        "weight scales should land near that",
    }
