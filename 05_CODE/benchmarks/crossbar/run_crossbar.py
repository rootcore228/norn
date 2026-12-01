"""Crossbar accuracy vs size benchmark.

Requires `simulator.analog.backend.AnalogBackend`.  When it is not present the
harness records the benchmark as UNAVAILABLE — it does not fabricate a number.

What is measured, and why both arms matter
==========================================
The benchmark runs every tile size **twice**: once with the backend's
per-column read calibration enabled (the shipped default) and once with it
disabled.  This is not optional.  During the audit, calibration was found to
collapse to its ridge floor on near-degenerate columns (FINDING V-001), which
drove the calibrated SQNR to -105 dB at K>=16 while the *uncalibrated* path stayed
a stable 9-14 dB.  Reporting only the default would attribute a calibration bug
to the crossbar physics; reporting only the disabled arm would hide a defect that
ships in the default configuration.

The question the benchmark answers is Q1 from `docs/project_vision.md`: is the
analog MATVEC physically accurate enough, at the tile size we actually need?  The
answer is a measured SQNR distribution, with a 95% confidence interval over seeds,
against a stated 50 dB threshold.
"""

from __future__ import annotations

import dataclasses
import importlib
from typing import Any

import numpy as np

from tests.regression.differential import make_workload, metrics
from tests.regression.stats import summarize


def _backend_available() -> bool:
    try:
        m = importlib.import_module("simulator.analog.backend")
    except Exception:  # noqa: BLE001
        return False
    return hasattr(m, "AnalogBackend")


def _make_backend(seed: int, *, calibrate: bool):
    mod = importlib.import_module("simulator.analog.backend")
    be = mod.AnalogBackend()
    if hasattr(be, "config") and dataclasses.is_dataclass(be.config):
        try:
            be.config = dataclasses.replace(be.config, calibrate=calibrate)
        except (TypeError, ValueError):
            pass
    return be


def _measure(K: int, N: int, seeds: list[int], *, calibrate: bool) -> dict[str, Any]:
    from norn.core.contracts import MatVecRequest
    from simulator.mathematical.reference import ReferenceBackend

    sqnr: list[float] = []
    max_err: list[float] = []
    rel_l2: list[float] = []

    for s in seeds:
        wl = make_workload("gaussian", s, N=N, K=K, B=4, layout="2d")
        W = np.array(wl.weight, copy=True)
        shape = wl.shape

        ref = ReferenceBackend()
        ref.prepare(shape, W)
        y_ref = ref.linear(MatVecRequest(shape.name, x=wl.x2d, bias=wl.bias))

        be = _make_backend(s, calibrate=calibrate)
        be.prepare(shape, W)
        y = np.asarray(be.linear(MatVecRequest(shape.name, x=wl.x2d, bias=wl.bias)), dtype=np.float64)

        m = metrics(y_ref, y)
        sqnr.append(m.sqnr_db)
        max_err.append(m.max_abs_error)
        rel_l2.append(m.rel_l2)

    s_sqnr = summarize(sqnr, "sqnr_db", seed=seeds[0])
    return {
        "K": K,
        "N": N,
        "tile_devices": K * N,
        "calibrate": calibrate,
        "n_seeds": s_sqnr.n_seeds,
        "sqnr_db_mean": s_sqnr.mean,
        "sqnr_db_ci95": [s_sqnr.ci_low, s_sqnr.ci_high],
        "sqnr_db_min": min(sqnr),
        "sqnr_db_max": max(sqnr),
        "max_abs_error_median": float(np.median(max_err)),
        "rel_l2_median": float(np.median(rel_l2)),
        "conclusive": s_sqnr.conclusive,
        "meets_q1_50db": bool(s_sqnr.ci_low >= 50.0),
    }


def accuracy_vs_size(*, seed: int = 20261113, quick: bool = False, **_: Any) -> dict[str, Any]:
    if not _backend_available():
        raise ImportError(
            "simulator.analog.backend.AnalogBackend not present; crossbar accuracy "
            "cannot be measured (UNAVAILABLE, not a pass)"
        )

    sizes = [(4, 4), (8, 8), (16, 16)] if quick else [(4, 4), (8, 8), (16, 16), (32, 32)]
    seeds = [seed, seed + 1, seed + 2] if quick else [seed, seed + 1, seed + 2, seed + 3, seed + 4]

    rows: list[dict[str, Any]] = []
    for (K, N) in sizes:
        for calibrate in (True, False):
            rows.append(_measure(K, N, seeds, calibrate=calibrate))

    cal = [r for r in rows if r["calibrate"]]
    nocal = [r for r in rows if not r["calibrate"]]
    return {
        "rows": rows,
        "protocol": (
            "mean over seeds with 95% CI; both the shipped default (calibrate=True) and "
            "calibrate=False are reported because calibration was found to collapse "
            "(FINDING V-001) and must not be attributed to the crossbar physics"
        ),
        "seed_list": seeds,
        "q1_threshold_sqnr_db": 50.0,
        "worst_calibrated_sqnr_db": min(r["sqnr_db_mean"] for r in cal),
        "worst_uncalibrated_sqnr_db": min(r["sqnr_db_mean"] for r in nocal),
        "any_config_meets_q1": any(r["meets_q1_50db"] for r in rows),
        "interpretation": (
            "If no row meets 50 dB, Q1 is not satisfied at any tested size and the "
            "operating point must be found by a precision ablation, not asserted."
        ),
    }
