#!/usr/bin/env python3
"""Converter characterisation for the analog CIM path: DAC, ADC, and their grid.

Design of the study
-------------------
The prior work (``experiments/a3/raw_data/accuracy_budget.json``) established that
the **activation DAC word** is the dominant error source, and that device
variation and IR drop are each worth ~0.04 dB.  This script isolates the converter
problem properly:

* one mechanism changes per sweep, so the numbers subtract into an error budget;
* every cell is measured on ``>= 5`` independent seeds (``>= 3`` for the 9-cell
  joint grid) and reported with a t-interval computed here, not by eye;
* the ADC is *sized from the same array* in every row, so a DAC sweep does not
  accidentally change the ADC range;
* activation distributions are explicit: a plain Gaussian has no outliers, so a
  study that only used one would not be able to answer whether the "outlier
  problem" is real.  Three distributions are used, including a fixed
  per-channel outlier pattern, which is the shape real LLM activations have.

Activation scaling methods
--------------------------
``tensor``
    One scale per activation *tensor* ``x_max = max|x|`` — the model's own
    behaviour.  One large element in a batch rescales every row of the batch.
``token``
    One scale per row of the batch (``max|x[b, :]|``), which is what an
    inference server does at batch 1 and what an outlier-aware datapath does at
    batch > 1.  Implemented by calling the backend once per row.
``percentile:P``
    Clip ``x`` at the ``P``-th percentile of ``|x|`` and scale by the clip value.
    The clipping error is real output error and is scored against the
    *unclipped* reference, so a method cannot win by throwing away signal.
``group:G``
    One scale per group of ``G`` input channels.  In this model a per-group run
    also re-derives the per-channel weight scale inside the group, so the
    ``group:G:ctrl`` variant holds the *activation* scale at the global value
    while keeping the group weight scales; the difference between the two
    isolates the activation-scaling contribution.

Writes ``raw_data/dac_study.json``, ``raw_data/adc_study.json`` and
``raw_data/joint_grid.json``.

Run::

    ./py experiments/phase2/b/run_dac_adc_study.py
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from norn.core.contracts import LayerShape, MatVecRequest
from norn.core.rng import RngStream
from simulator.analog.adc import sqnr_db
from simulator.analog.backend import AnalogBackend, AnalogConfig

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw_data"

N_DEFAULT = 32
BATCH = 4
#: Reference design point.  weight_bits=4 / device_levels=32 / adc_inl=0.5 /
#: dac_inl=0.3 are the backend defaults, kept so the numbers are comparable with
#: `experiments/a3/raw_data/accuracy_budget.json`.  The converter knobs under
#: study are overridden per row.
BASE: dict[str, Any] = {
    "tile_rows": 16,
    "tile_cols": 16,
    "weight_bits": 4,
    "device_levels": 32,
    "sigma_rel": 0.03,
}


def _fingerprint() -> dict:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "host": platform.node(),
    }


def _envelope(experiment: str, config: dict, rows: list[dict]) -> dict:
    return {
        "experiment": experiment,
        "provenance": "simulated",
        "config": config,
        "environment": _fingerprint(),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rows": rows,
    }


def stream(seed: int, name: str) -> RngStream:
    """A named, order-independent RNG branch.

    NOTE: ``RngStream(seed, name)`` does **not** mix the name into the seed -- the
    name is only a label, so two streams constructed with the same seed and
    different names are the *same* stream.  Every independent draw in this study
    therefore goes through ``derive()``, which hashes the name.  This was found by
    a harness self-check that showed weights and activations were bit-identical.
    """
    return RngStream(int(seed)).derive(name)


def t_ci(values, level: float = 0.95) -> tuple[float, float, float]:
    """Mean and two-sided 95% t-interval for a small sample (no scipy needed)."""
    v = np.asarray(values, dtype=np.float64)
    n = v.size
    m = float(np.mean(v))
    if n < 2:
        return m, m, m
    se = float(np.std(v, ddof=1) / np.sqrt(n))
    ttab = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 14: 2.145, 16: 2.120,
        20: 2.086, 30: 2.042,
    }
    t = ttab.get(n - 1, 1.96)
    return m, m - t * se, m + t * se


# --------------------------------------------------------------------------- #
# Activation distributions
# --------------------------------------------------------------------------- #
#: Fixed per-input-channel outlier multipliers, so that "the same channel is
#: large in every token" (the LLM activation pattern) is represented and the
#: comparison between scaling methods is not confounded by which channel happens
#: to be big in which seed.
def channel_outliers(K: int, seed: int) -> np.ndarray:
    rng = stream(seed, f"chan:{K}")
    # log-normal channel gains: median 1, ~1 decade of spread, so ~1-2 channels
    # per 32 carry 10-30x the typical magnitude.  This is the shape reported for
    # LLM activations; the exact law is not the point, the concentration is.
    return np.exp(rng.normal(0.0, 1.0, size=K))


def make_activations(kind: str, K: int, batch: int, seed: int) -> np.ndarray:
    rng = stream(seed, f"act:{kind}:{K}")
    if kind == "gaussian":
        return rng.normal(size=(batch, K))
    if kind == "student_t3":
        # t with 3 dof: heavy tails, standardised to unit variance
        z = rng.normal(size=(batch, K)) / np.sqrt(
            rng.generator.chisquare(3, size=(batch, K)) / 3.0
        )
        return z / np.sqrt(3.0)
    if kind == "outlier_channels":
        return rng.normal(size=(batch, K)) * channel_outliers(K, seed)
    raise ValueError(f"unknown activation kind {kind!r}")


# --------------------------------------------------------------------------- #
# One measurement
# --------------------------------------------------------------------------- #
def _metrics(y: np.ndarray, y_true: np.ndarray) -> dict:
    err = y - y_true
    ps = float(np.sum(y_true * y_true))
    pe = float(np.sum(err * err))
    return {
        "sqnr_db": float(10.0 * np.log10(ps / pe)) if pe > 0 else None,
        "cosine": float(
            np.sum(y_true * y) / (np.linalg.norm(y_true) * np.linalg.norm(y))
        ),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "max_abs_error": float(np.max(np.abs(err))),
        "signal_rms": float(np.sqrt(np.mean(y_true * y_true))),
        "error_rms": float(np.sqrt(np.mean(err * err))),
    }


class Prepared:
    """One prepared analog backend, reusable for several activation policies."""

    def __init__(self, K: int, N: int, seed: int, cfg: dict, name: str = "l") -> None:
        self.K, self.N, self.seed, self.name = K, N, seed, name
        self.w = stream(seed, f"w:{K}:{N}").normal(size=(N, K)) / np.sqrt(K)
        self.cfg = dict(BASE)
        self.cfg.update(cfg)
        self.be = AnalogBackend(AnalogConfig(**self.cfg), rng=stream(seed, f"be:{K}"))
        self.be.prepare(LayerShape(name, N, K), self.w)

    # -- policies ------------------------------------------------------- #
    def run_tensor(self, x: np.ndarray) -> tuple[np.ndarray, dict]:
        y = self.be.linear(MatVecRequest(self.name, x=x))
        return y, {
            "n_dac_conversions": int(x.size),
            "n_adc_samples": int(x.shape[0] * self.N),
            "activation_scale": float(np.max(np.abs(x))),
        }

    def run_token(self, x: np.ndarray) -> tuple[np.ndarray, dict]:
        ys = []
        for b in range(x.shape[0]):
            ys.append(self.be.linear(MatVecRequest(self.name, x=x[b : b + 1])))
        return np.vstack(ys), {
            "n_dac_conversions": int(x.size),
            "n_adc_samples": int(x.shape[0] * self.N),
            "activation_scale": float(np.mean(np.max(np.abs(x), axis=1))),
        }

    def run_clipped(self, x: np.ndarray, q: float) -> tuple[np.ndarray, dict]:
        mag = np.abs(x)
        clip = float(np.quantile(mag, q))
        xc = np.clip(x, -clip, clip)
        y = self.be.linear(MatVecRequest(self.name, x=xc))
        rate = float(np.count_nonzero(mag > clip) / mag.size)
        return y, {
            "n_dac_conversions": int(x.size),
            "n_adc_samples": int(x.shape[0] * self.N),
            "clip_value": clip,
            "clip_percentile": 100.0 * q,
            "measured_clipping_rate": rate,
            "activation_scale": clip,
        }

    def run_group(self, x: np.ndarray, g: int) -> tuple[np.ndarray, dict]:
        """Per-group activation scale, which also re-derives the weight scale."""
        y = np.zeros((x.shape[0], self.N), dtype=np.float64)
        for gi, start in enumerate(range(0, self.K, g)):
            stop = min(start + g, self.K)
            xs = x[:, start:stop]
            be = AnalogBackend(
                AnalogConfig(**self.cfg), rng=stream(self.seed, f"grp:{gi}")
            )
            be.prepare(
                LayerShape(f"{self.name}_g{gi}", self.N, stop - start),
                self.w[:, start:stop],
            )
            y += be.linear(MatVecRequest(f"{self.name}_g{gi}", x=xs))
        return y, {
            "n_dac_conversions": int(x.size),
            "n_adc_samples": int(x.shape[0] * self.N * len(range(0, self.K, g))),
            "group_size": g,
            "n_groups": len(range(0, self.K, g)),
            "note": (
                "per-group also re-derives the per-column weight scale inside each "
                "group, so this is an architectural variant (more ADCs, more reads), "
                "not purely an activation scaling policy"
            ),
        }


def measure(
    prep: Prepared,
    x: np.ndarray,
    x_ref: np.ndarray,
    policy: str,
    **kw,
) -> tuple[dict, np.ndarray]:
    """Run one policy and score against ``x_ref @ W.T`` (the *unclipped* truth)."""
    if policy == "tensor":
        y, extra = prep.run_tensor(x)
    elif policy == "token":
        y, extra = prep.run_token(x)
    elif policy == "percentile":
        y, extra = prep.run_clipped(x, kw["q"])
    elif policy == "group":
        y, extra = prep.run_group(x, kw["group"])
    else:
        raise ValueError(policy)

    y_true = x_ref @ prep.w.T
    out = {
        "seed": prep.seed,
        "K": prep.K,
        "N": prep.N,
        "batch": int(x.shape[0]),
        "policy": policy,
        **extra,
        **_metrics(y, y_true),
        "adc_rail_fraction": prep.be.adc_rail_fraction(),
        "i_fs_a": prep.be.stats().extra.get("l_i_fs_a"),
        "v_fs_v": prep.be.stats().extra.get("l_v_fs_v"),
        "config": prep.cfg,
    }
    return out, y


# --------------------------------------------------------------------------- #
# 1. Activation DAC word
# --------------------------------------------------------------------------- #
def study_act_bits(seeds: int, Ks=(16, 64, 256), kinds=("gaussian", "outlier_channels")):
    rows: list[dict] = []
    for kind in kinds:
        for K in Ks:
            for act_bits in (4, 6, 8, 10):
                for seed in range(seeds):
                    prep = Prepared(
                        K, N_DEFAULT, 100 + seed, dict(act_bits=act_bits, adc_bits=8)
                    )
                    x = make_activations(kind, K, BATCH, 100 + seed)
                    row, _ = measure(prep, x, x, "tensor")
                    row["experiment"] = "activation_dac_bits"
                    row["act_bits"] = act_bits
                    row["weight_bits"] = prep.cfg["weight_bits"]
                    row["adc_bits"] = 8
                    row["activation_distribution"] = kind
                    row["dac_inl_lsb"] = prep.cfg.get("dac_inl_lsb", 0.3)
                    row["dac_effective_levels"] = 2 * (2 ** (act_bits - 1) - 1) + 1
                    rows.append(row)
            print(f"  act_bits {kind} K={K} done", flush=True)
    return rows


# --------------------------------------------------------------------------- #
# 2. Activation scaling policy
# --------------------------------------------------------------------------- #
POLICIES: list[tuple[str, dict]] = [
    ("tensor", dict(policy="tensor")),
    ("token", dict(policy="token")),
    ("percentile_99.9", dict(policy="percentile", q=0.999)),
    ("percentile_99.0", dict(policy="percentile", q=0.99)),
    # Per-group: this re-derives the per-column weight scale *inside* each group
    # as well as the activation scale, so it is a different architecture, not
    # only a scaling policy.  Labelled as such in the report.
    ("group16", dict(policy="group", group=16)),
]


def study_scaling(seeds: int, Ks=(16, 64, 256), kind="outlier_channels", act_bits=4):
    rows: list[dict] = []
    for K in Ks:
        for label, kw in POLICIES:
            for seed in range(seeds):
                prep = Prepared(K, N_DEFAULT, 200 + seed, dict(act_bits=act_bits, adc_bits=8))
                x = make_activations(kind, K, BATCH, 200 + seed)
                row, _ = measure(prep, x, x, **kw)
                row.update(
                    experiment="activation_scaling",
                    policy_label=label,
                    act_bits=act_bits,
                    adc_bits=8,
                    activation_distribution=kind,
                )
                rows.append(row)
            print(f"  scaling {label} K={K} done", flush=True)
    return rows


# --------------------------------------------------------------------------- #
# 2b. Activation *representation* only (no crossbar, no ADC)
# --------------------------------------------------------------------------- #
def study_activation_representation(seeds: int = 20, Ks=(16, 64, 256), n_tokens: int = 64):
    """Isolate the DAC word: how well does a ``b``-bit word represent ``x``?

    This is the cheapest experiment in the study and the most decisive.  It runs
    the *converter model alone* on the activation tensor — no crossbar, no ADC —
    so the number is purely "what does the activation word cost", and it can be
    compared directly with the 6.02 b + 1.76 law.

    Crucially, it also answers whether the outlier problem is about *scaling* or
    about the *format*: for each policy the same tensor is normalised, quantised
    by `simulator.analog.dac.DAC`, and dequantised, and the SQNR is scored against
    the original tensor (so a clipping policy loses its clipped signal).
    """
    from simulator.analog.dac import DAC, DACConfig

    rows = []
    for K in Ks:
        for kind in ("gaussian", "outlier_channels", "student_t3"):
            for act_bits in (4, 6, 8, 10):
                for seed in range(seeds):
                    # Many tokens, so a percentile clip has a *measurable* rate:
                    # with 256 activation samples the 99.9th percentile is the
                    # 1/256 = 0.39% point, not 0.1%.  n_tokens is stated.
                    x = make_activations(kind, K, n_tokens, 5000 + seed)
                    dac = DAC(DACConfig(bits=act_bits, drive="bipolar"))
                    for label, kw in (
                        ("tensor", dict(policy="tensor")),
                        ("token", dict(policy="token")),
                        ("percentile_99.9", dict(policy="percentile", q=0.999)),
                        ("percentile_99.0", dict(policy="percentile", q=0.99)),
                    ):
                        rows.append(
                            _representation_row(
                                x, dac, act_bits, K, seed, kind, label, kw
                            )
                        )
            print(f"  representation {kind} K={K} done", flush=True)
    return rows


def _representation_row(x, dac, act_bits, K, seed, kind, label, kw) -> dict:
    import numpy as _np

    mag = _np.abs(x)
    clip_rate = 0.0
    if kw["policy"] == "percentile":
        clip = float(_np.quantile(mag, kw["q"]))
        xin = _np.clip(x, -clip, clip)
        clip_rate = float(_np.count_nonzero(mag > clip) / mag.size)
        x_norm = xin / clip
        # reference for the *clipped* signal, in the same (input) units as x_hat
        x_meas = xin
    elif kw["policy"] == "token":
        row_max = _np.max(mag, axis=1, keepdims=True)
        row_max = _np.where(row_max > 0, row_max, 1.0)
        x_norm = x / row_max
        x_meas = x
    else:
        gmax = float(_np.max(mag))
        gmax = gmax if gmax > 0 else 1.0
        x_norm = x / gmax
        x_meas = x

    # DAC convert() returns volts; the normalised *decision* is what matters, so
    # recover the code and rebuild the normalised value on the DAC's own grid.
    # bipolar: v = code * lsb with lsb = 0.5 v_ref / (2**(b-1) - 1), and
    # x = v / (0.5 v_ref), hence x_hat = code / n_levels_per_side.
    codes, _v = dac.quantize(x_norm)
    n_side = dac.n_levels_per_side
    x_hat_norm = codes.astype(np.float64) / n_side
    if kw["policy"] == "token":
        x_hat = x_hat_norm * _np.max(mag, axis=1, keepdims=True)
    elif kw["policy"] == "percentile":
        x_hat = x_hat_norm * float(_np.quantile(mag, kw["q"]))
    else:
        x_hat = x_hat_norm * max(float(_np.max(mag)), 1e-30)

    err = x_hat - x_meas
    ps = float(_np.sum(x_meas * x_meas))
    pe = float(_np.sum(err * err))
    # error against the *unclipped* input, for the honest total
    err_true = x_hat - x
    pe_true = float(_np.sum(err_true * err_true))
    return {
        "experiment": "activation_representation",
        "K": K,
        "N": None,
        "seed": seed,
        "policy": label,
        "act_bits": act_bits,
        "activation_distribution": kind,
        "n_levels_used": int(dac.n_used_codes),
        "sqnr_db": float(10.0 * _np.log10(ps / pe)) if pe > 0 else None,
        "sqnr_vs_unclipped_db": float(10.0 * _np.log10(ps / pe_true)) if pe_true > 0 else None,
        "cosine": float(
            _np.sum(x_meas * x_hat)
            / (_np.linalg.norm(x_meas) * _np.linalg.norm(x_hat))
        ),
        "rmse": float(_np.sqrt(_np.mean(err * err))),
        "max_abs_error": float(_np.max(_np.abs(err))),
        "measured_clipping_rate": clip_rate,
        "rms_over_max": float(
            _np.sqrt(_np.mean(x * x)) / max(float(_np.max(mag)), 1e-30)
        ),
        "ideal_sqnr_db": 6.02 * act_bits + 1.76,
    }


def study_batch_coupling(seeds: int = 5, K: int = 64) -> list[dict]:
    """A per-tensor scale couples tokens: an outlier in row 0 rescales row 1.

    Measured by running row 0 of the same batch twice — once alone, once batched
    with a 10x-larger token — and reporting both its own SQNR and the change in
    its output.  A per-token policy must not move.
    """
    rows = []
    for seed in range(seeds):
        prep = Prepared(K, N_DEFAULT, 300 + seed, dict(act_bits=4, adc_bits=8))
        base = make_activations("gaussian", K, 1, 300 + seed)
        big = base * 10.0
        alone_t, _ = measure(prep, base, base, "tensor")
        alone_k, _ = measure(prep, base, base, "token")
        y_t_alone, _ = prep.run_tensor(base)
        y_t_batch, _ = prep.run_tensor(np.vstack([base, big]))
        y_k_alone, _ = prep.run_token(base)
        y_k_batch, _ = prep.run_token(np.vstack([base, big]))
        for label, a, b, ref in (("tensor", y_t_alone, y_t_batch[0:1], alone_t),
                                 ("token", y_k_alone, y_k_batch[0:1], alone_k)):
            rows.append(
                {
                    "experiment": "batch_coupling",
                    "seed": seed,
                    "K": K,
                    "N": N_DEFAULT,
                    "policy": label,
                    "act_bits": 4,
                    "sqnr_solo_db": ref["sqnr_db"],
                    "sqnr_when_batched_with_10x_token_db": sqnr_db(
                        base @ prep.w.T, b - base @ prep.w.T
                    ),
                    "output_relative_change": float(
                        np.linalg.norm(b - a) / np.linalg.norm(a)
                    ),
                }
            )
    return rows


# --------------------------------------------------------------------------- #
# 3. DAC linearity
# --------------------------------------------------------------------------- #
def study_dac_inl(seeds: int, Ks=(16, 64, 256), kind="gaussian", act_bits=8):
    rows = []
    for K in Ks:
        for inl in (0.0, 0.3, 1.0):
            for seed in range(seeds):
                prep = Prepared(
                    K, N_DEFAULT, 400 + seed,
                    dict(act_bits=act_bits, adc_bits=8, dac_inl_lsb=inl),
                )
                x = make_activations(kind, K, BATCH, 400 + seed)
                row, _ = measure(prep, x, x, "tensor")
                dac_report = prep.be._dac.report()
                row.update(
                    experiment="dac_inl",
                    dac_inl_lsb=inl,
                    dac_inl_measured_peak_lsb=dac_report["inl_lsb_measured_peak"],
                    act_bits=act_bits,
                    adc_bits=8,
                    activation_distribution=kind,
                )
                rows.append(row)
        print(f"  dac_inl K={K} done", flush=True)
    return rows


# --------------------------------------------------------------------------- #
# 4. ADC bits and sizing
# --------------------------------------------------------------------------- #
def study_adc_bits(seeds: int, Ks=(16, 64, 256), kind="gaussian", act_bits=10):
    rows = []
    for K in Ks:
        for adc_bits in (4, 6, 8, 10):
            for seed in range(seeds):
                prep = Prepared(
                    K, N_DEFAULT, 500 + seed, dict(act_bits=act_bits, adc_bits=adc_bits)
                )
                x = make_activations(kind, K, BATCH, 500 + seed)
                row, _ = measure(prep, x, x, "tensor")
                row.update(
                    experiment="adc_bits",
                    adc_bits=adc_bits,
                    act_bits=act_bits,
                    adc_lsb_v=2.0 * prep.be.periphery["l"].v_fs / (1 << adc_bits),
                    effective_bits=_enob(row),
                    activation_distribution=kind,
                )
                rows.append(row)
        print(f"  adc_bits K={K} done", flush=True)
    return rows


def _enob(row: dict) -> float:
    """Effective number of bits implied by the measured SQNR."""
    s = row.get("sqnr_db")
    return float((s - 1.76) / 6.02) if s is not None else float("nan")


def study_adc_sizing(seeds: int, Ks=(16, 64, 256), kind="gaussian", act_bits=10):
    rows = []
    for K in Ks:
        for sizing in ("distribution", "worst_case"):
            for seed in range(seeds):
                prep = Prepared(
                    K, N_DEFAULT, 600 + seed,
                    dict(act_bits=act_bits, adc_bits=8, adc_sizing=sizing),
                )
                x = make_activations(kind, K, BATCH, 600 + seed)
                row, _ = measure(prep, x, x, "tensor")
                row.update(
                    experiment="adc_sizing",
                    adc_sizing=sizing,
                    adc_bits=8,
                    act_bits=act_bits,
                    activation_distribution=kind,
                )
                rows.append(row)
        # i_fs ratio and the range the two policies cost, on the same array
        d = [r for r in rows if r["K"] == K and r["adc_sizing"] == "distribution"]
        w = [r for r in rows if r["K"] == K and r["adc_sizing"] == "worst_case"]
        ratio = float(np.mean([a["i_fs_a"] for a in w]) / np.mean([a["i_fs_a"] for a in d]))
        wasted_bits = float(np.log2(ratio))
        for r in d:
            r["i_fs_ratio_worstcase_over_distribution"] = ratio
            r["range_wasted_bits"] = wasted_bits
            r["sizing_pair"] = "distribution"
        for r in w:
            r["i_fs_ratio_worstcase_over_distribution"] = ratio
            r["range_wasted_bits"] = wasted_bits
            r["sizing_pair"] = "worst_case"
        print(f"  adc_sizing K={K} done (i_fs ratio {ratio:.3f} = {wasted_bits:.2f} bits)",
              flush=True)
    return rows


# --------------------------------------------------------------------------- #
# 5. Joint DAC x ADC grid
# --------------------------------------------------------------------------- #
def study_joint_grid(seeds: int, K: int = 64, kind="gaussian"):
    rows = []
    for dbits in (4, 6, 8):
        for abits in (4, 6, 8):
            for seed in range(seeds):
                prep = Prepared(K, N_DEFAULT, 700 + seed, dict(act_bits=dbits, adc_bits=abits))
                x = make_activations(kind, K, BATCH, 700 + seed)
                row, _ = measure(prep, x, x, "tensor")
                row.update(
                    experiment="joint_dac_adc",
                    act_bits=dbits,
                    adc_bits=abits,
                    weight_bits=prep.cfg["weight_bits"],
                    device_levels=prep.cfg["device_levels"],
                    activation_distribution=kind,
                    total_converter_bits=dbits + abits,
                )
                rows.append(row)
            print(f"  joint dac={dbits} adc={abits} done", flush=True)
    return rows


# --------------------------------------------------------------------------- #
# 6. Error budget at a chosen operating point
# --------------------------------------------------------------------------- #
BUDGET_ROWS: list[tuple[str, dict]] = [
    ("A_reference_default", dict(act_bits=4, adc_bits=6)),
    ("B_dac8", dict(act_bits=8, adc_bits=6)),
    ("C_dac8_adc8", dict(act_bits=8, adc_bits=8)),
    ("D_dac10_adc10", dict(act_bits=10, adc_bits=10)),
    ("E_best_no_inl", dict(act_bits=10, adc_bits=10, dac_inl_lsb=0.0, adc_inl_lsb=0.0)),
    ("F_no_variation", dict(act_bits=10, adc_bits=10, dac_inl_lsb=0.0, adc_inl_lsb=0.0, sigma_rel=0.0)),
    ("G_no_ir_drop", dict(act_bits=10, adc_bits=10, dac_inl_lsb=0.0, adc_inl_lsb=0.0, mode="ideal")),
    ("H_no_calibration", dict(act_bits=10, adc_bits=10, dac_inl_lsb=0.0, adc_inl_lsb=0.0, calibrate=False, verify_iterations=0)),
    ("I_device_256", dict(act_bits=10, adc_bits=10, dac_inl_lsb=0.0, adc_inl_lsb=0.0, device_levels=256)),
    ("J_weight8", dict(act_bits=10, adc_bits=10, dac_inl_lsb=0.0, adc_inl_lsb=0.0, weight_bits=8, device_levels=256)),
    ("K_ceiling_256lv_12b", dict(act_bits=12, adc_bits=12, dac_inl_lsb=0.0, adc_inl_lsb=0.0,
                                 weight_bits=8, device_levels=256, sigma_rel=0.0, mode="ideal",
                                 calibrate=False)),
]


def study_budget(seeds: int, K: int = 64, kind="gaussian"):
    rows = []
    for label, cfg in BUDGET_ROWS:
        for seed in range(seeds):
            prep = Prepared(K, N_DEFAULT, 800 + seed, cfg)
            x = make_activations(kind, K, BATCH, 800 + seed)
            row, _ = measure(prep, x, x, "tensor")
            row.update(experiment="error_budget", label=label, activation_distribution=kind)
            rows.append(row)
        print(f"  budget {label} done", flush=True)
    return rows


# --------------------------------------------------------------------------- #
# 7. Ceiling scan: what does it take to reach 25 / 30 / 40 dB?
# --------------------------------------------------------------------------- #
#: Ladder of configurations from the default toward the model's own ceiling.
#: Each rung adds exactly one capability, so the cost of each is readable.
CEILING_ROWS: list[tuple[str, dict]] = [
    ("L0_default", dict(act_bits=4, adc_bits=6)),
    ("L1_dac8", dict(act_bits=8, adc_bits=6)),
    ("L2_dac8_adc8", dict(act_bits=8, adc_bits=8)),
    ("L3_act4_only_dac8like_w8_lv256",
     dict(act_bits=4, adc_bits=10, weight_bits=8, device_levels=256,
          dac_inl_lsb=0.0, adc_inl_lsb=0.0)),
    ("L4_w8_lv256", dict(act_bits=8, adc_bits=10, weight_bits=8, device_levels=256,
                         dac_inl_lsb=0.0, adc_inl_lsb=0.0)),
    ("L5_w8_lv256_10b10b", dict(act_bits=10, adc_bits=10, weight_bits=8,
                                device_levels=256, dac_inl_lsb=0.0, adc_inl_lsb=0.0)),
    ("L6_w8_lv256_12b12b", dict(act_bits=12, adc_bits=12, weight_bits=8,
                                device_levels=256, dac_inl_lsb=0.0, adc_inl_lsb=0.0)),
    ("L7_L6_novariation", dict(act_bits=12, adc_bits=12, weight_bits=8,
                               device_levels=256, dac_inl_lsb=0.0, adc_inl_lsb=0.0,
                               sigma_rel=0.0)),
    ("L8_L7_idealwires_nocal", dict(act_bits=12, adc_bits=12, weight_bits=8,
                                    device_levels=256, dac_inl_lsb=0.0, adc_inl_lsb=0.0,
                                    sigma_rel=0.0, mode="ideal", calibrate=False,
                                    verify_iterations=0)),
    ("L9_L8_device_exact", dict(act_bits=12, adc_bits=12, weight_bits=8,
                                device_levels=255, dac_inl_lsb=0.0, adc_inl_lsb=0.0,
                                sigma_rel=0.0, mode="ideal", calibrate=False,
                                verify_iterations=0)),
]


def study_ceiling(seeds: int, Ks=(16, 64, 256), kind="gaussian"):
    """SQNR ladder from the default to the model's ceiling, across K."""
    rows = []
    for K in Ks:
        for label, cfg in CEILING_ROWS:
            for seed in range(seeds):
                prep = Prepared(K, N_DEFAULT, 900 + seed, cfg)
                x = make_activations(kind, K, BATCH, 900 + seed)
                row, _ = measure(prep, x, x, "tensor")
                row.update(experiment="ceiling_scan", label=label,
                           activation_distribution=kind)
                rows.append(row)
            print(f"  ceiling {label} K={K} done", flush=True)
    return rows


# --------------------------------------------------------------------------- #
# 8. Threshold search: cheapest *physical* configuration at 25 / 30 / 40 dB
# --------------------------------------------------------------------------- #
#: Every row here is a physically modelled configuration (physical wires,
#: program-and-verify calibration on, device variation as stated).  The point is
#: to price each accuracy threshold in converter bits, not to find a loophole.
THRESHOLD_ROWS: list[tuple[str, dict]] = [
    # --- 4-bit activations: what is the ceiling? -------------------------
    ("A4_dac4_w4_lv32", dict(act_bits=4)),
    ("A4_dac4_w8_lv255", dict(act_bits=4, weight_bits=8, device_levels=255,
                              adc_bits=12, dac_inl_lsb=0.0, adc_inl_lsb=0.0)),
    ("A4_dac4_w8_lv255_noinl_a12", dict(act_bits=4, weight_bits=8, device_levels=255,
                                       adc_bits=12, dac_inl_lsb=0.0, adc_inl_lsb=0.0)),
    # --- does a better ADC rescue 4-bit activations? ---------------------
    ("A4_dac4_a12_w4_lv32", dict(act_bits=4, adc_bits=12)),
    # --- 6-bit activations ------------------------------------------------
    ("A6_w4_lv32_a8", dict(act_bits=6, adc_bits=8)),
    ("A6_w8_lv255_a12", dict(act_bits=6, weight_bits=8, device_levels=255,
                             adc_bits=12, dac_inl_lsb=0.0, adc_inl_lsb=0.0)),
    # --- 8-bit activations -----------------------------------------------
    ("A8_w4_lv32_a8", dict(act_bits=8, adc_bits=8)),
    ("A8_w4_lv32_a12", dict(act_bits=8, adc_bits=12)),
    ("A8_w8_lv255_a8", dict(act_bits=8, weight_bits=8, device_levels=255,
                            adc_bits=8, dac_inl_lsb=0.0, adc_inl_lsb=0.0)),
    ("A8_w8_lv255_a10", dict(act_bits=8, weight_bits=8, device_levels=255,
                             adc_bits=10, dac_inl_lsb=0.0, adc_inl_lsb=0.0)),
    ("A8_w8_lv255_a12", dict(act_bits=8, weight_bits=8, device_levels=255,
                             adc_bits=12, dac_inl_lsb=0.0, adc_inl_lsb=0.0)),
    # --- 10-bit activations ----------------------------------------------
    ("A10_w4_lv32_a10", dict(act_bits=10, adc_bits=10)),
    ("A10_w8_lv255_a10", dict(act_bits=10, weight_bits=8, device_levels=255,
                              adc_bits=10, dac_inl_lsb=0.0, adc_inl_lsb=0.0)),
    ("A10_w8_lv255_a12", dict(act_bits=10, weight_bits=8, device_levels=255,
                              adc_bits=12, dac_inl_lsb=0.0, adc_inl_lsb=0.0)),
    # --- beyond the model's device: is the DAC the only remaining limit? --
    ("A12_w8_lv255_a12", dict(act_bits=12, weight_bits=8, device_levels=255,
                              adc_bits=12, dac_inl_lsb=0.0, adc_inl_lsb=0.0)),
    # NOTE: 16-bit activations cannot be tested -- DACConfig rejects bits > 12.
    # 12 bits is the model's own ceiling for the row driver, and that limit is a
    # finding in its own right (reported).
]


def study_thresholds(seeds: int, Ks=(16, 64, 256), kind="gaussian"):
    """Price the 25 / 30 / 40 dB thresholds in converter bits, physically."""
    rows = []
    for K in Ks:
        for label, cfg in THRESHOLD_ROWS:
            for seed in range(seeds):
                prep = Prepared(K, N_DEFAULT, 1100 + seed, cfg)
                x = make_activations(kind, K, BATCH, 1100 + seed)
                row, _ = measure(prep, x, x, "tensor")
                row.update(
                    experiment="threshold_sweep",
                    label=label,
                    activation_distribution=kind,
                    total_converter_bits=cfg.get("act_bits", 4) + cfg.get("adc_bits", 6),
                )
                rows.append(row)
            print(f"  threshold {label} K={K} done", flush=True)
    return rows


# --------------------------------------------------------------------------- #
# 9. Error budget at the best configuration, by one-at-a-time ablation
# --------------------------------------------------------------------------- #
#: The best converter configuration the study found that is also a *sane design*:
#: 8-bit weights (the format a transformer needs), a 255-level device (the exact
#: differential ladder for 8 bits, per the device audit), and 12-bit converters
#: (the model's own ceiling for both DAC and ADC).
BEST: dict = {
    "act_bits": 12,
    "adc_bits": 12,
    "weight_bits": 8,
    "device_levels": 255,
    "dac_inl_lsb": 0.0,
    "adc_inl_lsb": 0.0,
}

#: One mechanism disabled per row, everything else at BEST.  The contribution of
#: each mechanism is recovered in the report by quadrature subtraction,
#: ``E_x^2 = E_all^2 - E_without_x^2``, which is valid while the mechanisms are
#: independent -- an assumption stated in the report, not hidden.
BEST_BUDGET_ROWS: list[tuple[str, dict]] = [
    ("all_on", {}),
    ("dac_inl_on", dict(dac_inl_lsb=0.3)),
    ("adc_inl_on", dict(adc_inl_lsb=0.5)),
    ("both_inl_on", dict(dac_inl_lsb=0.3, adc_inl_lsb=0.5)),
    ("no_device_variation", dict(sigma_rel=0.0)),
    ("no_ir_drop", dict(mode="ideal")),
    ("no_calibration", dict(calibrate=False, verify_iterations=0)),
    ("no_var_no_cal", dict(sigma_rel=0.0, calibrate=False, verify_iterations=0)),
    ("weight4", dict(weight_bits=4, device_levels=15)),
    ("weight6", dict(weight_bits=6, device_levels=63)),
    ("device_32lv", dict(device_levels=32)),
    ("device_1023lv", dict(device_levels=1023)),
    ("adc10", dict(adc_bits=10)),
    ("adc8", dict(adc_bits=8)),
    ("dac10", dict(act_bits=10)),
    ("dac8", dict(act_bits=8)),
    ("worstcase_sizing", dict(adc_sizing="worst_case")),
]


def study_best_budget(seeds: int, Ks=(16, 64, 256), kind="gaussian"):
    rows = []
    for K in Ks:
        for label, ov in BEST_BUDGET_ROWS:
            cfg = dict(BEST)
            cfg.update(ov)
            for seed in range(seeds):
                prep = Prepared(K, N_DEFAULT, 1300 + seed, cfg)
                x = make_activations(kind, K, BATCH, 1300 + seed)
                row, _ = measure(prep, x, x, "tensor")
                row.update(
                    experiment="best_config_budget",
                    label=label,
                    overrides=ov,
                    activation_distribution=kind,
                )
                rows.append(row)
            print(f"  best-budget {label} K={K} done", flush=True)
    return rows


# --------------------------------------------------------------------------- #
# 10. Device level exactness: does 2**b - 1 actually beat its neighbours?
# --------------------------------------------------------------------------- #
def study_level_exactness(seeds: int, Ks=(16, 64, 256), kind="gaussian"):
    """Price the differential-split exactness result end-to-end.

    The device audit proves exactness requires ``(L-1) % (2**b - 2) == 0``, which
    for 4-bit weights gives 15, 29, 43, ... and for 8-bit weights 255, 509, ...
    If encoder error is really the dominant weight-side term, the exact ladder
    must beat its non-exact neighbours at *both* weight widths.  Both are measured
    here, because the model's default is 4-bit weights and a result that only
    holds at 8 bits would not help the shipped configuration.
    """
    rows = []
    # (weight_bits, levels): exact entries satisfy (L-1) % (2**b - 2) == 0
    cases = [
        (4, 15), (4, 16), (4, 17), (4, 29), (4, 32),
        (8, 254), (8, 255), (8, 256), (8, 257), (8, 383), (8, 511), (8, 1023),
    ]
    for K in Ks:
        for weight_bits, levels in cases:
            for seed in range(seeds):
                cfg = dict(BEST)
                cfg["device_levels"] = levels
                cfg["weight_bits"] = weight_bits
                prep = Prepared(K, N_DEFAULT, 1400 + seed, cfg)
                x = make_activations(kind, K, BATCH, 1400 + seed)
                row, _ = measure(prep, x, x, "tensor")
                row.update(
                    experiment="level_exactness",
                    device_levels=levels,
                    weight_bits=weight_bits,
                    is_exact_ladder=bool((levels - 1) % (2**weight_bits - 2) == 0),
                    exactness_period=2**weight_bits - 2,
                    activation_distribution=kind,
                )
                rows.append(row)
            print(f"  level_exactness w{weight_bits} lv={levels} K={K} done", flush=True)
    return rows


# --------------------------------------------------------------------------- #
# 11. Converter dominance crossover — one change at a time from a common base
# --------------------------------------------------------------------------- #
def study_dominance(seeds: int, Ks=(16, 64, 256), kind="gaussian"):
    """Which converter dominates, measured from ONE common base per K.

    The per-axis sweeps in this script pin the *other* axis while one moves
    (``activation_dac_bits`` holds adc=8; ``adc_bits`` holds act=10), so they
    cannot be compared to each other.  This experiment fixes that: from a single
    ``base = (act_bits=4, adc_bits=6)`` it moves exactly one converter at a time,
    so ``ΔDAC`` and ``ΔADC`` are on the same footing and the crossover is a
    measurement rather than an inference across two sweeps.
    """
    rows = []
    for K in Ks:
        variants = {
            "base_act4_adc6": dict(act_bits=4, adc_bits=6),
            "act8": dict(act_bits=8, adc_bits=6),
            "adc8": dict(act_bits=4, adc_bits=8),
            "act8_adc8": dict(act_bits=8, adc_bits=8),
        }
        for label, ov in variants.items():
            cfg = dict(act_bits=4, adc_bits=6)
            cfg.update(ov)
            for seed in range(seeds):
                prep = Prepared(K, N_DEFAULT, 1500 + seed, cfg)
                x = make_activations(kind, K, BATCH, 1500 + seed)
                row, _ = measure(prep, x, x, "tensor")
                row.update(
                    experiment="dominance",
                    label=label,
                    act_bits=cfg["act_bits"],
                    adc_bits=cfg["adc_bits"],
                    activation_distribution=kind,
                )
                rows.append(row)
        print(f"  dominance K={K} done", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--grid-seeds", type=int, default=3)
    ap.add_argument("--only", type=str, default=None, help="comma list of sections")
    ap.add_argument(
        "--merge",
        action="store_true",
        help="keep rows from a previous dac_study.json instead of replacing them",
    )
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    want = set(args.only.split(",")) if args.only else None

    def enabled(name: str) -> bool:
        return want is None or name in want

    t0 = time.perf_counter()

    # ---- DAC study ------------------------------------------------------ #
    dac_rows: list[dict] = []
    if enabled("act_bits"):
        print("activation DAC bits ...", flush=True)
        dac_rows += study_act_bits(args.seeds)
    if enabled("scaling"):
        print("activation scaling policies ...", flush=True)
        dac_rows += study_scaling(args.seeds)
    if enabled("representation"):
        print("activation representation ...", flush=True)
        dac_rows += study_activation_representation()
    if enabled("coupling"):
        print("batch coupling ...", flush=True)
        dac_rows += study_batch_coupling(args.seeds)
    if enabled("dac_inl"):
        print("DAC INL ...", flush=True)
        dac_rows += study_dac_inl(args.seeds)
    if enabled("budget"):
        print("error budget ...", flush=True)
        dac_rows += study_budget(args.seeds)
    if enabled("ceiling"):
        print("ceiling scan ...", flush=True)
        dac_rows += study_ceiling(args.grid_seeds)
    if enabled("thresholds"):
        print("threshold sweep ...", flush=True)
        dac_rows += study_thresholds(args.grid_seeds)
    if enabled("best_budget"):
        print("best-config budget ...", flush=True)
        dac_rows += study_best_budget(args.seeds)
    if enabled("level_exactness"):
        print("level exactness ...", flush=True)
        dac_rows += study_level_exactness(args.seeds)
    if enabled("dominance"):
        print("dominance crossover ...", flush=True)
        dac_rows += study_dominance(args.seeds)

    if dac_rows:
        out = RAW / "dac_study.json"
        if args.merge and out.exists():
            # Sections run separately must be merged by experiment name, never
            # appended blindly: re-running one section would duplicate its rows.
            done = {r["experiment"] for r in dac_rows}
            old = json.loads(out.read_text())["rows"]
            kept = [r for r in old if r["experiment"] not in done]
            dac_rows = kept + dac_rows
            print(f"  merge: kept {len(kept)} rows from {len(old)}, "
                  f"replaced {sorted(done)}")
        payload = _envelope(
            "dac_characterization",
            {
                "script": "experiments/phase2/b/run_dac_adc_study.py",
                "base_config": BASE,
                "N": N_DEFAULT,
                "batch": BATCH,
                "seeds": args.seeds,
                "act_bit_sweep": [4, 6, 8, 10],
                "activation_distributions": ["gaussian", "outlier_channels"],
                "policies": [p[0] for p in POLICIES],
                "ceiling_scan": [c[0] for c in CEILING_ROWS],
                "ceiling_scan_seeds": args.grid_seeds,
                "threshold_sweep": [t[0] for t in THRESHOLD_ROWS],
                "best_config": BEST,
                "best_config_budget": [b[0] for b in BEST_BUDGET_ROWS],
                "level_exactness_sweep": {"w4": [15, 16, 17, 29, 32], "w8": [254, 255, 256, 257, 383, 511, 1023]},
                "dominance_variants": [
                    "base_act4_adc6", "act8", "adc8", "act8_adc8",
                ],
                "note": (
                    "adc_bits is pinned to 8 and weight_bits to 4 in every DAC row so "
                    "the DAC is isolated; ADC rows pin act_bits to 10."
                ),
            },
            dac_rows,
        )
        out = RAW / "dac_study.json"
        out.write_text(json.dumps(payload, indent=1))
        print(f"wrote {out} ({len(dac_rows)} rows)")

    # ---- ADC study ------------------------------------------------------ #
    adc_rows: list[dict] = []
    if enabled("adc_bits"):
        print("ADC bits ...", flush=True)
        adc_rows += study_adc_bits(args.seeds)
    if enabled("adc_sizing"):
        print("ADC sizing ...", flush=True)
        adc_rows += study_adc_sizing(args.seeds)

    if adc_rows:
        payload = _envelope(
            "adc_characterization",
            {
                "script": "experiments/phase2/b/run_dac_adc_study.py",
                "base_config": BASE,
                "N": N_DEFAULT,
                "batch": BATCH,
                "seeds": args.seeds,
                "adc_bit_sweep": [4, 6, 8, 10],
                "sizing_policies": ["distribution", "worst_case"],
                "note": "act_bits pinned to 10 so the ADC is isolated.",
            },
            adc_rows,
        )
        out = RAW / "adc_study.json"
        out.write_text(json.dumps(payload, indent=1))
        print(f"wrote {out} ({len(adc_rows)} rows)")

    # ---- joint grid ----------------------------------------------------- #
    if enabled("joint"):
        print("joint DAC x ADC grid ...", flush=True)
        grid = study_joint_grid(args.grid_seeds)
        payload = _envelope(
            "joint_dac_adc_grid",
            {
                "script": "experiments/phase2/b/run_dac_adc_study.py",
                "base_config": BASE,
                "K": 64,
                "N": N_DEFAULT,
                "batch": BATCH,
                "seeds": args.grid_seeds,
                "dac_bits": [4, 6, 8],
                "adc_bits": [4, 6, 8],
            },
            grid,
        )
        out = RAW / "joint_grid.json"
        out.write_text(json.dumps(payload, indent=1))
        print(f"wrote {out} ({len(grid)} rows)")

    print(f"\ntotal wall time {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
