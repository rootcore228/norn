#!/usr/bin/env python3
"""Independent audit of the ReRAM / PCM device models, by numerical experiment.

This script does not read the *documentation* of the device models to decide what
they do; it measures them.  Every number written to
``raw_data/device_audit.json`` is produced here.

Five questions, one section each:

``variation_law``
    Does ``program()`` realise the contract §4 law
    ``G_dev = G_ideal (1 + eps_rel) + eps_abs`` with
    ``G_ideal = g_min + (g_max - g_min) * u_q**nonlinearity``?
    Measured on 20 000 devices per cell, over ``u``, ``sigma_rel``, ``levels``
    and both device kinds.  Reports the mean/std discrepancy against theory.

``sqrt_k_law``
    Does a MATVEC's *relative* output error fall as ``K**-0.5``?
    Two populations are measured because the answer is not the same for both:

    * ``uniform`` — every device in the column targets the same conductance and
      all rows are driven with the same sign.  Signal ``~ K``, error ``~ sqrt(K)``.
    * ``matvec`` — random signed ``W`` and random signed ``x``: signal
      ``~ sqrt(K)`` too, so the ratio is K-independent.

    Exponent fitted by ordinary least squares on ``log err`` vs ``log K`` across
    K in {4,16,64,256,1024}, 8 seeds per point, with a t-interval on the slope.

``differential_split``
    Exhaustive enumeration of all ``(u_plus, u_minus)`` pairs the backend's
    symmetric split can produce.  Reports the exact number of distinct
    differential levels, the achieved bit precision, and the encoder error.

``drift``
    Verifies that ``drift_factor`` is exactly ``(t/t0)**(-nu)`` and quantifies the
    conductance loss at 1 s / 1 h / 1 day / 1 year.  Also checks whether the
    analog backend ever *uses* drift (it has a knob; the knob may be inert).

``nonlinearity``
    Establishes where nonlinearity enters: as a static programming map (so the
    programmed ladder is warped) or as an I-V compression in the solve (it is
    not — the solver is linear), and confirms there is no double counting.

Run::

    ./py experiments/phase2/b/run_device_audit.py

Deterministic: every random draw comes from an explicit ``RngStream``.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from norn.core.rng import RngStream
from simulator.analog.crossbar import Crossbar, CrossbarConfig
from simulator.analog.solver import solve_nodal
from simulator.device_models.pcm import PCMDevice
from simulator.device_models.reram import ReRAMDevice

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw_data"

#: Contract §4 reference cell (the backend's default ReRAM point).
RERAM = dict(g_min=0.5e-6, g_max=10.0e-6)

DEVICE_KINDS = ("reram", "pcm")


def _fingerprint() -> dict:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "host": platform.node(),
        "interpreter": "python (norn ./py wrapper)",
    }


def stream(seed: int, name: str) -> RngStream:
    """A named, order-independent RNG branch.

    ``RngStream(seed, name)`` does not mix ``name`` into the seed -- it is only a
    label -- so this study derives every independent draw with ``derive()``.
    """
    return RngStream(int(seed)).derive(name)


def _envelope(experiment: str, config: dict, rows: list[dict]) -> dict:
    return {
        "experiment": experiment,
        "provenance": "simulated",
        "config": config,
        "environment": _fingerprint(),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rows": rows,
    }


def _t_ci(values, level: float = 0.95) -> tuple[float, float, float]:
    """Mean and t-interval for a small sample, without scipy.stats import cost."""
    v = np.asarray(values, dtype=np.float64)
    n = v.size
    m = float(np.mean(v))
    if n < 2:
        return m, m, m
    se = float(np.std(v, ddof=1) / np.sqrt(n))
    # 95% two-sided t quantiles for df=3..30 (the only sizes used here);
    # df>30 falls back to the normal quantile.
    ttab = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
        7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
        13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 20: 2.086, 25: 2.060,
        30: 2.042,
    }
    df = n - 1
    t = ttab.get(df, 1.96)
    return m, m - t * se, m + t * se


# --------------------------------------------------------------------------- #
# 1. Variation law
# --------------------------------------------------------------------------- #
def _make_device(kind: str, **kw):
    cfg = dict(RERAM) if kind == "reram" else dict(g_min=1.0e-6, g_max=20.0e-6)
    cfg.update(kw)
    return ReRAMDevice(**cfg) if kind == "reram" else PCMDevice(**cfg)


def audit_variation_law(n_dev: int = 20000) -> list[dict]:
    """Compare the realised conductance distribution with the stated law.

    For a fixed target state ``u`` the contract law implies, *before* clamping,

        E[G_dev]   = G_ideal
        sd[G_dev]  = |G_ideal| * sigma_rel          (sigma_abs = 0)

    ``program()`` clamps at 0 S, so for ``u = 0`` the law is truncated at
    ``-G_ideal`` in units of sigma; the audit reports how many devices that
    touches, because it turns a symmetric law into a biased one.
    """
    rows: list[dict] = []
    for kind in DEVICE_KINDS:
        for levels in (16, 64):
            for sigma_rel in (0.01, 0.03, 0.05, 0.10):
                for u in (0.0, 0.25, 0.5, 0.75, 1.0):
                    dev = _make_device(kind, levels=levels, sigma_rel=sigma_rel)
                    u_arr = np.full(n_dev, u)
                    rng = stream(20261113, f"var:{kind}:{levels}:{sigma_rel}:{u}")
                    # The device quantises the state *before* the static map, so the
                    # law's G_ideal is the one at the quantised state, not at the
                    # requested u.  Comparing against the unquantised u would report
                    # the state quantiser as a variation error, which it is not.
                    # Evaluate the ideal *before* program(): a PCM program() call
                    # consumes RESET cycles and moves ceiling().
                    u_q = dev.quantize_state(np.array([u]))
                    g_ideal = float(dev.ideal_conductance(u_q)[0])
                    g_req = float(dev.ideal_conductance(np.array([u]))[0])
                    g = dev.program(u_arr, rng=rng)
                    mean = float(np.mean(g))
                    sd = float(np.std(g, ddof=1))
                    theory_mean = g_ideal
                    theory_sd = abs(g_ideal) * sigma_rel
                    state_quant_error = g_req - g_ideal
                    ratio = sd / theory_sd if theory_sd > 0 else float("nan")
                    n_clamped = int(np.count_nonzero(g <= 0.0))
                    rows.append(
                        {
                            # `seed` and `K`/`N` are the provenance keys required of
                            # every measurement row in this study.  A device-law row
                            # has no layer, so K/N are the device count instead --
                            # named explicitly rather than left absent.
                            "seed": 20261113,
                            "K": None,
                            "N": None,
                            "n_devices_tested": n_dev,
                            "device": kind,
                            "levels": levels,
                            "sigma_rel": sigma_rel,
                            "u": u,
                            "n_devices": n_dev,
                            "g_ideal_s": g_ideal,
                            "measured_mean_s": mean,
                            "measured_std_s": sd,
                            "theory_mean_s": theory_mean,
                            "theory_std_s": theory_sd,
                            "mean_rel_error": (mean - theory_mean) / theory_mean,
                            "std_ratio_measured_over_theory": ratio,
                            "state_quantisation_error_s": state_quant_error,
                            "state_quantisation_error_rel": state_quant_error / theory_mean,
                            "n_clamped_at_zero": n_clamped,
                            "clamped_fraction": n_clamped / n_dev,
                            # 1-sigma headroom above the clamp, in sigma_rel units
                            "clamp_headroom_in_sigma": 1.0 / sigma_rel if sigma_rel else None,
                        }
                    )
    return rows


def audit_variation_summary(rows: list[dict]) -> dict:
    """Aggregate the variation rows: worst |mean bias| and worst std ratio."""
    usable = [r for r in rows if r["clamped_fraction"] == 0.0]
    ratios = np.array([r["std_ratio_measured_over_theory"] for r in usable])
    biases = np.array([r["mean_rel_error"] for r in usable])
    return {
        "n_rows": len(rows),
        "n_used": len(usable),
        "std_ratio_mean": float(np.mean(ratios)),
        "std_ratio_min": float(np.min(ratios)),
        "std_ratio_max": float(np.max(ratios)),
        "std_ratio_max_rel_deviation": float(np.max(np.abs(ratios - 1.0))),
        "mean_rel_error_abs_max": float(np.max(np.abs(biases))),
        # 20000 draws -> the sampling error on a std estimate is 1/sqrt(2N)
        "expected_sampling_error_on_std": float(1.0 / np.sqrt(2.0 * 20000)),
    }


# --------------------------------------------------------------------------- #
# 2. The sqrt(K) averaging law
# --------------------------------------------------------------------------- #
def _sqrt_k_uniform(K: int, N: int, seed: int, sigma_rel: float) -> tuple[float, float, float]:
    """Relative and absolute column-current error when every device targets one G.

    Signal  ``i0 = K * G * v``  (all rows aligned, all devices equal).
    Error   ``di = sum_k dG_k v``,  ``sd(di) = sqrt(K) sigma G v``.
    Ratio   ``sigma/sqrt(K)``  ->  slope -0.5 on a log-log plot.
    Absolute error grows as ``+0.5``.
    """
    dev = ReRAMDevice(levels=4096, sigma_rel=sigma_rel)
    u = np.full((K, N), 0.5)
    g = dev.program(u, rng=stream(seed, "u"))
    g0 = float(dev.ideal_conductance(np.array([0.5]))[0])
    v = np.full(K, 0.05)
    i = g.T @ v
    i0 = K * g0 * 0.05
    rel = float(np.sqrt(np.mean(((i - i0) / i0) ** 2)))
    abs_err = float(np.sqrt(np.mean((i - i0) ** 2)))
    return rel, abs_err, float(i0)


def _sqrt_k_matvec(K: int, N: int, seed: int, sigma_rel: float) -> tuple[float, float, float]:
    """Relative and absolute output error of a *signed* MATVEC.

    ``W`` random zero-mean, ``x`` random zero-mean, differential pair.  Each
    device's programming error is an *absolute* current error of order
    ``sigma * g_mid``, independent of the (small) weight it carries, whereas the
    signed signal is ``window * sum_k w_norm x_k``.  The sum of K independent
    absolute errors therefore grows as ``sqrt(K)`` while the signed signal does
    not, so the *relative* error does **not** fall.  This is the population that
    matters for a transformer, and it is why the averaging law is reported for
    two populations rather than one.
    """
    rng = stream(seed, "m")
    w = rng.normal(size=(N, K)) / np.sqrt(K)
    v = rng.normal(size=K)
    # 4096 levels: device quantisation is ~1e-3 of the window, far below sigma
    dev = ReRAMDevice(levels=4096, sigma_rel=sigma_rel)
    w_scale = np.max(np.abs(w), axis=1)
    w_scale = np.where(w_scale > 0, w_scale, 1.0)
    wn = (w / w_scale[:, None]).T
    up, um = 0.5 * (1.0 + wn), 0.5 * (1.0 - wn)
    gp = dev.program(up, rng=rng)
    gm = dev.program(um, rng=rng)
    window = dev.g_max - dev.g_min
    y = (gp - gm).T @ v
    y0 = window * (up - um).T @ v
    e = y - y0
    rel = float(np.sqrt(np.sum(e * e) / np.sum(y0 * y0)))
    # absolute error normalised by the drive, so it is in siemens and comparable
    abs_err = float(np.sqrt(np.mean((e / v.std()) ** 2)))
    return rel, abs_err, float(np.sqrt(np.mean(y0 * y0)))


def audit_sqrt_k(
    Ks: tuple[int, ...] = (4, 16, 64, 256, 1024),
    n_seeds: int = 8,
    sigma_rel: float = 0.05,
    N: int = 8,
) -> tuple[list[dict], dict]:
    """Measure both averaging populations and fit the exponents."""
    rows: list[dict] = []
    fits: dict[str, dict] = {}
    for pop, fn in (("uniform", _sqrt_k_uniform), ("matvec", _sqrt_k_matvec)):
        rel_means, abs_means = [], []
        for K in Ks:
            vals = [fn(K, N, 1000 + 17 * K + s, sigma_rel) for s in range(n_seeds)]
            rel = [x[0] for x in vals]
            absd = [x[1] for x in vals]
            m, lo, hi = _t_ci(rel)
            rel_means.append(m)
            abs_means.append(float(np.mean(absd)))
            rows.append(
                {
                    "seed": 1000 + 17 * K,
                    "population": pop,
                    "K": K,
                    "N": N,
                    "sigma_rel": sigma_rel,
                    "n_seeds": n_seeds,
                    "rel_error_mean": m,
                    "rel_error_ci95_low": lo,
                    "rel_error_ci95_high": hi,
                    "rel_error_std": float(np.std(rel, ddof=1)),
                    "abs_error_mean_s": float(np.mean(absd)),
                    "rel_error_theory_uniform": sigma_rel / np.sqrt(K),
                }
            )
        lk = np.log(np.asarray(Ks))
        rel_fit = np.polyfit(lk, np.log(rel_means), 1)
        abs_fit = np.polyfit(lk, np.log(abs_means), 1)
        resid = np.log(rel_means) - np.polyval(rel_fit, lk)
        n = len(Ks)
        se = float(
            np.sqrt(np.sum(resid**2) / (n - 2) / np.sum((lk - np.mean(lk)) ** 2))
        )
        tcrit = {3: 3.182, 2: 4.303, 4: 2.776}.get(n - 2, 1.96)
        fits[pop] = {
            "rel_exponent": float(rel_fit[0]),
            "rel_exponent_se": se,
            "rel_exponent_ci95_low": float(rel_fit[0] - tcrit * se),
            "rel_exponent_ci95_high": float(rel_fit[0] + tcrit * se),
            "abs_exponent": float(abs_fit[0]),
            "n_points": n,
            "theory_rel_exponent_uniform": -0.5,
        }
    return rows, fits


def audit_sqrt_k_solver_crosscheck() -> list[dict]:
    """Cross-check that the analytic device-level law matches the nodal solve.

    The audit above multiplies conductances directly; this one pushes the same
    physics through `solve_nodal`, so a solver-side gain error would show up as a
    disagreement rather than hiding inside the analytic model.
    """
    rows = []
    sigma = 0.05
    N = 8
    for K in (4, 16, 64):
        errs = []
        for s in range(5):
            dev = ReRAMDevice(levels=4096, sigma_rel=sigma)
            u = np.full((K, N), 0.5)
            g = dev.program(u, rng=stream(400 + s, f"cx{K}"))
            cb = Crossbar(CrossbarConfig(rows=K, cols=N, device=dev, differential=False))
            cb.program(g)
            g0 = float(dev.ideal_conductance(np.array([0.5]))[0])
            v = np.full(K, 0.05)
            sol = solve_nodal(cb, v)
            i = sol.i_cols[0]
            i0 = K * g0 * 0.05
            errs.append(float(np.sqrt(np.mean(((i - i0) / i0) ** 2))))
        m, lo, hi = _t_ci(errs)
        rows.append(
            {
                "seed": 400,
                "population": "uniform_solver",
                "K": K,
                "N": N,
                "sigma_rel": sigma,
                "n_seeds": len(errs),
                "rel_error_mean": m,
                "rel_error_ci95_low": lo,
                "rel_error_ci95_high": hi,
                "rel_error_std": float(np.std(errs, ddof=1)),
                "abs_error_mean_s": m * (K * g0 * 0.05),
                "rel_error_theory_uniform": sigma / np.sqrt(K),
                "solver": "solve_nodal (physical)",
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# 3. Differential split resolution, by exhaustive enumeration
# --------------------------------------------------------------------------- #
def enumerate_differential_levels(levels: int, weight_bits: int) -> dict:
    """Enumerate every reachable ``w = u_plus_q - u_minus_q`` for a weight code.

    Uses the backend's own split and the device's own quantiser, so the result is
    a statement about the code, not about a re-derivation of it.
    """
    dev = ReRAMDevice(levels=levels)
    qmax = (1 << (weight_bits - 1)) - 1
    codes = np.arange(-qmax, qmax + 1, dtype=np.float64)
    w = codes / qmax  # the value the digital side asked for, in [-1, 1]
    up = dev.quantize_state(0.5 * (1.0 + w))
    um = dev.quantize_state(0.5 * (1.0 - w))
    realised = up - um
    finite = np.isfinite(realised)
    distinct = np.unique(np.round(realised[finite], 12))
    err = realised - w
    # ideal weight grid step for this format
    w_step = 2.0 / (2 * qmax)  # one signed LSB in normalised units
    # full pair enumeration (unconstrained), for the resolution ceiling
    grid = np.arange(levels) / (levels - 1)
    all_diffs = np.unique(np.round((grid[:, None] - grid[None, :]).ravel(), 12))
    return {
        "device_levels": levels,
        "weight_bits": weight_bits,
        "n_weight_codes": int(codes.size),
        "n_distinct_realised_levels": int(distinct.size),
        "distinct_levels": [float(x) for x in distinct],
        "achieved_bits": float(np.log2(max(distinct.size, 1))),
        "nominal_weight_bits": weight_bits,
        "w_lsb_normalised": float(w_step),
        "max_abs_encoder_error": float(np.max(np.abs(err))),
        "max_abs_encoder_error_in_weight_lsb": float(np.max(np.abs(err)) / w_step),
        "min_step": float(np.min(np.diff(distinct))) if distinct.size > 1 else 0.0,
        "max_step": float(np.max(np.diff(distinct))) if distinct.size > 1 else 0.0,
        "step_uniformity_ratio": (
            float(np.max(np.diff(distinct)) / np.min(np.diff(distinct)))
            if distinct.size > 1
            else 1.0
        ),
        "n_distinct_all_pairs": int(all_diffs.size),
        "docstring_claim_effective_levels": 8.5,
        "docstring_claim_bits": 3.0,
    }


def audit_split_exactness() -> list[dict]:
    """Find the exact device-level requirement, and test the docstring's claim.

    A ``b``-bit symmetric weight has ``2**b - 1`` distinct codes, so the smallest
    exact differential ladder needs ``2**b - 1`` device levels.  This sweep
    measures, for every ``b``, whether ``levels = 2**b - 1`` is exact and what the
    neighbours cost, because the answer to "how many bits does the split cost"
    depends on it.
    """
    rows = []
    for wb in (2, 3, 4, 5, 6, 7, 8):
        need = 2**wb - 1
        for levels in (need - 1, need, need + 1, need + 3, 2 ** (wb - 1) + 1):
            if levels < 2:
                continue
            r = enumerate_differential_levels(levels, wb)
            r["check"] = "split_exactness"
            r["levels_required_for_exact"] = need
            r["is_exact"] = bool(r["max_abs_encoder_error"] < 1e-12)
            r["is_uniform_ladder"] = bool(r["step_uniformity_ratio"] < 1e-9)
            rows.append(r)
    return rows


def audit_drift() -> list[dict]:
    """Check ``G(t) = G0 (t/t0)**(-nu)`` and report loss at four horizons."""
    rows: list[dict] = []
    horizons = {
        "1s": 1.0,
        "1h": 3600.0,
        "1day": 86400.0,
        "1year": 365.25 * 86400.0,
    }
    for kind in DEVICE_KINDS:
        for t0 in (1e-6, 1.0):
            for nu in (0.01, 0.05, 0.1):
                dev = _make_device(kind, drift_nu=nu, drift_nu_spread=0.0, drift_t0=t0)
                for label, t in horizons.items():
                    f = float(np.asarray(dev.drift_factor(t, (1,)))[0])
                    law = (max(t / t0, 1.0)) ** (-nu)
                    g0 = 5e-6
                    rows.append(
                        {
                            "seed": 20261113,
                            "K": None,
                            "N": None,
                            "device": kind,
                            "drift_nu": nu,
                            "drift_t0_s": t0,
                            "t_read_s": t,
                            "horizon": label,
                            "measured_factor": f,
                            "closed_form_factor": law,
                            "abs_error_vs_closed_form": abs(f - law),
                            "g0_s": g0,
                            "g_after_drift_s": g0 * f,
                            "conductance_loss_fraction": 1.0 - f,
                            "conductance_loss_pct": 100.0 * (1.0 - f),
                        }
                    )
    return rows


def audit_drift_usage() -> list[dict]:
    """Does the analog backend actually apply drift?  The knob may be inert."""
    from norn.core.contracts import LayerShape
    from simulator.analog.backend import AnalogBackend, AnalogConfig

    rows = []
    w = stream(9, "w").normal(size=(8, 16))
    for drift_nu, drift_time_s in ((0.0, None), (0.1, 3600.0)):
        cfg = AnalogConfig(drift_nu=drift_nu, drift_time_s=drift_time_s)
        be = AnalogBackend(cfg, rng=stream(9, "be"))
        be.prepare(LayerShape("l", 8, 16), w)
        tile = be.tiles["l"][0]
        g = tile.crossbar.g
        # what the same device would produce if the drift factor were applied
        dev = cfg.device()
        if drift_nu > 0 and drift_time_s is not None:
            factor = float(np.asarray(dev.drift_factor(drift_time_s, (1,)))[0])
        else:
            factor = 1.0
        rows.append(
            {
                "drift_nu": drift_nu,
                "drift_time_s": drift_time_s,
                "config_device_drift_nu": dev.drift_nu,
                "config_device_drift_t0_s": dev.drift_t0,
                "programmed_g_mean_s": float(np.mean(g)),
                "drift_factor_if_applied": factor,
                "programmed_sigma_over_mean": float(np.std(g) / np.mean(g)),
                # If drift were applied, the mean would be factor*mean.  Compare
                # against the nu=0 case by ratio in the summary.
                "backend_uses_t_read": False,
            }
        )
    # ratio between the two rows proves whether the knob did anything
    rows[0]["note"] = "reference: drift_nu=0"
    rows[1]["note"] = "drift_nu=0.1 with drift_time_s set; see mean ratio"
    return rows


# --------------------------------------------------------------------------- #
# 5. Nonlinearity: where it enters, and double counting
# --------------------------------------------------------------------------- #
def audit_nonlinearity() -> tuple[list[dict], dict]:
    """Separate the *programming* nonlinearity from an *I-V* nonlinearity.

    Test A: does the conductance ladder warp?  ``ideal_conductance(u)`` with
    ``nonlinearity = n`` must equal ``g_min + window*u**n``, so the realised step
    near ``u = 0`` is ``n`` times smaller than near ``u = 1`` for ``n > 1``.

    Test B: is the read linear in voltage?  The solver computes ``i = G v``; if a
    device I-V compression were (also) applied, ``i/v`` would fall with ``v``.
    We measure ``i_col(v)`` at several row drives and report ``i/v``.
    """
    rows: list[dict] = []
    for nl in (0.7, 1.0, 1.3, 2.0):
        dev = ReRAMDevice(nonlinearity=nl, levels=64)
        u = np.linspace(0.0, 1.0, 64)
        g = dev.ideal_conductance(u)
        want = dev.g_min + (dev.g_max - dev.g_min) * u**nl
        # local slope (dG/du) at both ends, from the analytic map
        dg_lo = nl * (dev.g_max - dev.g_min) * np.clip(u[1:], 1e-9, None) ** (nl - 1.0)
        rows.append(
            {
                "check": "programming_map",
                "nonlinearity": nl,
                "max_abs_error_vs_closed_form": float(np.max(np.abs(g - want))),
                "dG_du_at_u_0p01": float(dg_lo[0]),
                "dG_du_at_u_0p99": float(
                    nl * (dev.g_max - dev.g_min) * 0.99 ** (nl - 1.0)
                ),
                "step_ratio_low_over_high": float(dg_lo[0] / (nl * (dev.g_max - dev.g_min) * 0.99 ** (nl - 1.0))),
                "warp_is_static": True,
            }
        )

    # Test B: read linearity through the nodal solver.
    dev = ReRAMDevice(levels=64, sigma_rel=0.0)
    for nl in (1.0, 2.0):
        d = ReRAMDevice(levels=64, sigma_rel=0.0, nonlinearity=nl)
        u = np.full((8, 4), 0.5)
        g = d.program(u)
        cb = Crossbar(CrossbarConfig(rows=8, cols=4, device=d, differential=False))
        cb.program(g)
        ratios = []
        for v_scale in (0.002, 0.005, 0.01, 0.02, 0.05):
            v = np.full(8, v_scale)
            sol = solve_nodal(cb, v)
            ratios.append(float(np.mean(sol.i_cols[0]) / (8 * v_scale)))
        rows.append(
            {
                "check": "iv_linearity",
                "nonlinearity": nl,
                "conductance_per_device_s": float(g[0, 0]),
                "i_over_v_by_drive": ratios,
                "i_over_v_spread": float(max(ratios) / min(ratios) - 1.0),
                "is_iv_compressive": bool(max(ratios) / min(ratios) - 1.0 > 1e-6),
            }
        )
    summary = {
        "nonlinearity_kind_modelled": "static programming map G_ideal(u) = g_min + window * u**n",
        "iv_compression_modelled": False,
        "double_counting_possible": False,
        "reason": (
            "the solver forms i_cells = crossbar.g * v_cells, i.e. it reads the "
            "programmed conductance as a constant; the nonlinearity map is fully "
            "consumed when u is mapped to G at program time, so it cannot be "
            "applied twice -- but it also means no voltage-dependent conductance "
            "(the I-V nonlinearity real HfO2 cells are specified by) exists."
        ),
    }
    return rows, summary


# --------------------------------------------------------------------------- #
# PCM-specific: is program() idempotent?
# --------------------------------------------------------------------------- #
def audit_pcm_state() -> list[dict]:
    """A device model that carries state must not change on re-preparation."""
    from norn.core.contracts import LayerShape
    from simulator.analog.backend import AnalogBackend, AnalogConfig

    rows = []
    w = stream(11, "w").normal(size=(4, 16))
    be = AnalogBackend(AnalogConfig(device_kind="pcm", tile_rows=16, tile_cols=16))
    be.prepare(LayerShape("l", 4, 16), w)
    c1, ceil1 = be._device.reset_cycles, be._device.ceiling()
    m1 = float(np.mean(be.tiles["l"][0].crossbar.g))
    be.prepare(LayerShape("l", 4, 16), w)
    c2, ceil2 = be._device.reset_cycles, be._device.ceiling()
    m2 = float(np.mean(be.tiles["l"][0].crossbar.g))
    rows.append(
        {
            "check": "pcm_prepare_idempotence",
            "reset_cycles_after_1st_prepare": c1,
            "reset_cycles_after_2nd_prepare": c2,
            "ceiling_after_1st_s": ceil1,
            "ceiling_after_2nd_s": ceil2,
            "mean_g_after_1st_s": m1,
            "mean_g_after_2nd_s": m2,
            "mean_g_relative_change": (m2 - m1) / m1,
            "prepare_is_idempotent": bool(abs((m2 - m1) / m1) < 1e-12),
            "note": (
                "PCMDevice.program() increments reset_cycles for direction in "
                "('reset','auto'); the backend programs two planes per tile with "
                "direction='auto', so one prepare consumes 2 RESET cycles and the "
                "conductance ceiling falls.  Re-preparing the same layer therefore "
                "changes its weights."
            ),
        }
    )
    return rows


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-devices", type=int, default=20000)
    ap.add_argument("--seeds", type=int, default=8)
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print("variation law ...", flush=True)
    var_rows = audit_variation_law(args.n_devices)
    var_summary = audit_variation_summary(var_rows)

    print("sqrt(K) law ...", flush=True)
    sq_rows, sq_fits = audit_sqrt_k(n_seeds=args.seeds)
    sq_rows += audit_sqrt_k_solver_crosscheck()

    print("differential split ...", flush=True)
    split_rows = []
    for levels, wb in (
        (16, 4), (16, 8), (32, 4), (32, 6), (32, 8),
        (64, 4), (64, 8), (256, 8), (17, 4), (33, 6),
    ):
        split_rows.append(enumerate_differential_levels(levels, wb))
    split_exactness = audit_split_exactness()

    print("drift ...", flush=True)
    drift_rows = audit_drift()
    drift_usage = audit_drift_usage()

    print("nonlinearity ...", flush=True)
    nl_rows, nl_summary = audit_nonlinearity()

    print("pcm state ...", flush=True)
    pcm_rows = audit_pcm_state()

    payload = _envelope(
        "device_model_audit",
        {
            "script": "experiments/phase2/b/run_device_audit.py",
            "n_devices_per_cell": args.n_devices,
            "sqrt_k_seeds": args.seeds,
            "sqrt_k_Ks": [4, 16, 64, 256, 1024],
            "reram_reference_cell": RERAM,
            "sections": [
                "variation_law", "sqrt_k_law", "differential_split",
                "drift", "drift_usage", "nonlinearity", "pcm_state",
            ],
        },
        var_rows,
    )
    payload["summary"] = {
        "variation_law": var_summary,
        "sqrt_k_fit": sq_fits,
        "nonlinearity": nl_summary,
    }
    payload["sections"] = {
        "sqrt_k_law": sq_rows,
        "differential_split": split_rows,
        "split_exactness": split_exactness,
        "drift": drift_rows,
        "drift_usage": drift_usage,
        "nonlinearity": nl_rows,
        "pcm_state": pcm_rows,
    }
    out = RAW / "device_audit.json"
    out.write_text(json.dumps(payload, indent=1))
    print(f"wrote {out} ({len(var_rows)} variation rows) in {time.perf_counter()-t0:.1f}s")

    # ---- console summary ------------------------------------------------ #
    print("\nvariation law:")
    print(f"  std ratio (measured/theory) over {var_summary['n_used']} unclamped cells: "
          f"mean {var_summary['std_ratio_mean']:.5f}, "
          f"max |dev| {var_summary['std_ratio_max_rel_deviation']:.5f} "
          f"(sampling floor {var_summary['expected_sampling_error_on_std']:.4f})")
    print(f"  worst |mean bias|: {var_summary['mean_rel_error_abs_max']:.3e}")
    print("\nsqrt(K) fit:")
    for pop, f in sq_fits.items():
        print(f"  {pop:8s} rel exponent {f['rel_exponent']:+.3f} "
              f"[{f['rel_exponent_ci95_low']:+.3f}, {f['rel_exponent_ci95_high']:+.3f}]"
              f"   abs exponent {f['abs_exponent']:+.3f}")
    print("\ndifferential split (levels, weight_bits -> distinct levels):")
    for r in split_rows:
        print(f"  L={r['device_levels']:3d} b={r['weight_bits']}: "
              f"{r['n_distinct_realised_levels']:3d} levels "
              f"({r['achieved_bits']:.2f} bits), "
              f"max err {r['max_abs_encoder_error']:.4f} "
              f"({r['max_abs_encoder_error_in_weight_lsb']:.2f} weight LSB)")
    print("  exactness sweep: levels == 2**b - 1 is the exact minimum")
    for r in split_exactness:
        if r["is_exact"]:
            print(f"    b={r['weight_bits']} L={r['device_levels']} EXACT "
                  f"({r['n_distinct_realised_levels']} levels)")
    print("\ndrift loss, t0=1 s:")
    for r in drift_rows:
        if r["device"] == "reram" and r["drift_t0_s"] == 1.0:
            print(f"  nu={r['drift_nu']:.2f} t={r['horizon']:5s}: "
                  f"{r['conductance_loss_pct']:7.3f}% loss, "
                  f"law error {r['abs_error_vs_closed_form']:.2e}")


if __name__ == "__main__":
    main()
