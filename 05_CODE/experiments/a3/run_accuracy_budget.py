#!/usr/bin/env python3
"""Accuracy vs shape, with the P-001 error budget decomposed mechanism by mechanism.

Writes one JSON row per (shape, config) to ``experiments/a3/raw_data/`` and prints
a summary table.  This is the script whose numbers the report quotes, and the one
that produced the "before" column in the P-001 finding.

Run:  ./py experiments/a3/run_accuracy_budget.py [--seeds N] [--shapes KxN,...]
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from norn.core.contracts import LayerShape, MatVecRequest
from simulator.analog.backend import AnalogBackend, AnalogConfig
from simulator.mathematical import ReferenceBackend

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw_data"

#: Configs sweep the *mechanisms* in the order they contribute, so the budget is
#: additive: each row changes one thing relative to its parent.
CONFIGS: list[tuple[str, dict]] = [
    # -- the reference design point, and what it is limited by ---------------
    ("default_4bw_4ba_6badc_lv32", dict()),
    ("wide_acts_4bw_8ba_6badc", dict(act_bits=8)),
    ("wide_weights_8bw_8ba_6badc", dict(weight_bits=8, act_bits=8, device_levels=256)),
    ("wide_both_10badc", dict(weight_bits=8, act_bits=8, adc_bits=10, device_levels=256)),
    # -- mechanism isolation -------------------------------------------------
    ("device_16_levels", dict(device_levels=16)),
    ("device_64_levels", dict(device_levels=64)),
    ("device_256_levels", dict(device_levels=256)),
    ("no_variation", dict(sigma_rel=0.0)),
    ("no_calibration", dict(calibrate=False, verify_iterations=0)),
    ("no_ir_drop", dict(mode="ideal")),
    ("adc_8b", dict(adc_bits=8)),
    ("adc_10b", dict(adc_bits=10)),
    # -- sizing policy: the log2(K) dynamic-range question -------------------
    ("worstcase_adc_sizing", dict(adc_sizing="worst_case")),
]

DEFAULT_SHAPES = [(16, 16), (17, 16), (32, 16), (33, 32), (64, 32), (128, 64)]


def _fingerprint() -> dict:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "host": platform.node(),
    }


def evaluate(K: int, N: int, seed: int, cfg: dict, weight_bits: int) -> dict:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(N, K)) / np.sqrt(K)
    x = rng.normal(size=(1, K))
    shape = LayerShape("l", N, K)

    oracle = ReferenceBackend()
    oracle.prepare(shape, w)
    y_true = oracle.linear(MatVecRequest("l", x=x))

    be = AnalogBackend(AnalogConfig(**cfg))
    t0 = time.perf_counter()
    be.prepare(shape, w)
    t_prep = time.perf_counter() - t0
    t0 = time.perf_counter()
    y = be.linear(MatVecRequest("l", x=x))
    t_lin = time.perf_counter() - t0

    err = y - y_true
    sig = float(np.sum(y_true**2))
    e = float(np.sum(err**2))
    return {
        "K": K,
        "N": N,
        "seed": seed,
        "sqnr_db": 10.0 * np.log10(sig / e) if e > 0 else None,
        "cosine": float(np.sum(y_true * y) / (np.linalg.norm(y_true) * np.linalg.norm(y))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "adc_rail_fraction": be.adc_rail_fraction(),
        "n_row_tiles": be.stats().extra.get("l_n_row_tiles"),
        "n_col_tiles": be.stats().extra.get("l_n_col_tiles"),
        "tile_gain_spread_diagnostic": be.stats().extra.get(
            "l_tile_gain_spread_diagnostic"
        ),
        "i_fs_a": be.stats().extra.get("l_i_fs_a"),
        "v_fs_v": be.stats().extra.get("l_v_fs_v"),
        "energy_pj_per_mac": be.stats().extra.get("extrapolated_pj_per_mac"),
        "energy_by_component_j": be.energy_breakdown(),
        "prepare_s": t_prep,
        "linear_s": t_lin,
        "config": cfg,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--shapes", type=str, default=None, help="e.g. 16x16,64x32")
    args = ap.parse_args()

    shapes = (
        [tuple(int(v) for v in s.split("x")) for s in args.shapes.split(",")]
        if args.shapes
        else DEFAULT_SHAPES
    )

    RAW.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for name, cfg in CONFIGS:
        for K, N in shapes:
            for seed in range(args.seeds):
                row = evaluate(K, N, seed, cfg, cfg.get("weight_bits", 4))
                row["config_name"] = name
                rows.extend([row])

    out = RAW / "accuracy_budget.json"
    payload = {
        "script": "experiments/a3/run_accuracy_budget.py",
        "fingerprint": _fingerprint(),
        "seeds": args.seeds,
        "shapes": shapes,
        "configs": {n: c for n, c in CONFIGS},
        "rows": rows,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out.write_text(json.dumps(payload, indent=1))

    # ---- summary -------------------------------------------------------- #
    print(f"wrote {out} ({len(rows)} rows)")
    by: dict[tuple[str, int, int], list[float]] = {}
    for r in rows:
        if r["sqnr_db"] is None:
            continue
        by.setdefault((r["config_name"], r["K"], r["N"]), []).append(r["sqnr_db"])
        by.setdefault((r["config_name"], r["K"], r["N"]), []).append(r["sqnr_db"])
    hdr = f"{'config':34s}"
    for K, N in shapes:
        hdr += f" {K}x{N:>3d}"
    print(hdr)
    for name, _ in CONFIGS:
        line = f"{name:34s}"
        for K, N in shapes:
            vals = by.get((name, K, N), [])
            line += f" {(np.mean(vals) if vals else float('nan')):6.1f}"
        print(line)

    railed = max((r["adc_rail_fraction"] or 0.0) for r in rows)
    print(f"\nmax ADC rail fraction over all rows: {railed:.5f}")


if __name__ == "__main__":
    main()
