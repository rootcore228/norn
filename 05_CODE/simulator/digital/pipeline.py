"""The digital datapath for one linear layer, from float in to float out.

This module is the executable description of the hardware; `DigitalBackend` is a
thin wrapper that owns several `PreparedLayer`s, the counters and the ledger.

Dataflow (one layer, ``y = x @ W.T + b``)::

    x float (B,K)
      |  quantise  (per-token or per-tensor, RNE + saturate)     <- 1 rounding
      v
    xq int8 (B,K), s_x
      |  tile dispatch: N x K grid of `rows x cols` transposed tiles
      v
    per-tile int8 x int8 -> int32 accumulator, exact              <- no rounding
      |  requantise: M = s_x*s_w/s_y as (m0, shift), 1 multiply + 1 shift
      v
    yq int8 (B,N), s_y                                            <- 1 rounding
      |  dequantise
      v
    y float (B,N) + bias

Two rounding points per layer, and nowhere else.  Everything about the accuracy
of this backend follows from that, and from the choices of ``s_x``, ``s_w``,
``s_y``.

Output scale
============
``s_y`` is a *compile-time constant* per output channel in real hardware: it
must be, because the requantiser loads one multiplier register per column and
never looks at the data.  Norn offers three policies, all explicit:

``analytic``
    ``s_y[n] = sigma * sqrt(sum_k (qmax_x*s_x/3 * w_hat[n,k])**2) / qmax_y``,
    the 6-sigma Gaussian tail of the accumulator.  ``w_hat`` are the
    *dequantised* weights, so the estimate is data-independent and costs one
    pass over the tile at prepare time.  This is the default and is the honest
    analogue of "calibrate once, freeze".
``calibrated``
    Run one batch of real inputs at prepare time and take the observed max per
    channel (with a small headroom factor).  This is what a deployment does when
    it has calibration data; the tests show what it buys.
``fixed``
    Caller supplies ``s_y``; used by the ablation that isolates requantisation
    error from quantisation error.
``none``
    ``output_bits=None``: the int32 accumulator is dequantised directly, no
    output rounding.  This is *not* a hardware configuration — it exists so
    tests can prove the integer accumulation is bit-exact against the oracle
    (`exact_int_linear`), separating "did we accumulate correctly" from "did the
    output format lose accuracy".

Accumulator overflow
====================
Every tile pass reports an overflow mask from `norn.digital.mac`.  An
overflowing lane is a *silent correctness failure* in a real chip, so the
pipeline counts them, exposes them in the per-layer result, and the backend
surfaces the total in `BackendStats.extra`.  The default 128x128 tile at INT8
needs 8+8-2+7+1 = 22 bits, so INT32 has 10 bits of headroom; the sweep checks
that no configuration in the study overflows.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from norn.core.contracts import LayerShape, QuantSpec, QuantTensor
from norn.core.energy import DEFAULT_TECH, EnergyLedger
from norn.digital.energy_note import quant_note
from norn.digital.quant import QuantCalibration, quantize
from norn.digital.requant import compare_requant, requantize
from norn.digital.tiling import TileConfig, TileMap, tile_layer

__all__ = [
    "DigitalConfig",
    "PreparedLayer",
    "LayerResult",
    "prepare_layer",
    "run_layer",
    "output_scale_analytic",
]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DigitalConfig:
    """Everything that is a *design choice* rather than an input."""

    weight_bits: int = 8
    act_bits: int = 8
    acc_bits: int = 32
    #: Output code width; ``None`` disables requantisation (see module docstring).
    output_bits: int | None = 8
    #: Per-token activation scales (True) or one scale per tensor (False).
    act_per_token: bool = True
    #: Weight calibration: "maxabs" (oracle-compatible) or "mse".
    weight_calibration: str = "maxabs"
    #: Scale axis for weights: 0 = per-output-channel (the hardware default,
    #: one scale register per column), None = per-tensor (one scale for the whole
    #: matrix).  Per-tensor is the ablation that shows what per-channel buys; it
    #: is never the right choice for a real layer with heterogeneous rows.
    weight_axis: int | None = 0
    #: "analytic" | "calibrated" | "fixed" | "none"
    output_scale: str = "analytic"
    #: Gaussian sigma for the analytic output scale.
    output_sigma: float = 6.0
    #: Required when ``output_scale == "fixed"``.
    fixed_output_scale: float | np.ndarray | None = None
    #: Assumed activation variance for the analytic output scale, used when no
    #: calibration batch is supplied.  1.0 = unit-variance activations, which is
    #: what a LayerNorm output approximately has.
    activation_variance: float = 1.0
    #: Tile geometry; built from the bit widths when None.
    tile_rows: int = 128
    tile_cols: int = 128
    #: Group size for block-wise weights (None = per-channel scale only).
    weight_group_size: int | None = None
    clock_hz: float = 1.0e9
    n_pes: int = 4
    pipeline_depth: int = 4
    double_buffered: bool = True
    sram_bits_per_cycle: int = 512
    #: Track error against the float oracle (holds the float weights; diagnostic
    #: only, never part of the datapath).
    diagnostics: bool = True

    def __post_init__(self) -> None:
        if self.weight_calibration not in ("maxabs", "mse"):
            raise ValueError(f"unknown weight_calibration {self.weight_calibration!r}")
        if self.weight_axis not in (0, None):
            raise ValueError("weight_axis must be 0 (per-channel) or None (per-tensor)")
        if self.output_scale not in ("analytic", "calibrated", "fixed", "none"):
            raise ValueError(f"unknown output_scale {self.output_scale!r}")
        if self.output_scale == "fixed" and self.fixed_output_scale is None:
            raise ValueError("output_scale='fixed' requires fixed_output_scale")
        if self.output_bits is None and self.output_scale != "none":
            # Allowed, but the scale is then unused; make it explicit.
            object.__setattr__(self, "output_scale", "none")
        if self.output_sigma <= 0.0:
            raise ValueError("output_sigma must be positive")

    def tile_config(self) -> TileConfig:
        return TileConfig(
            rows=self.tile_rows,
            cols=self.tile_cols,
            weight_bits=self.weight_bits,
            act_bits=self.act_bits,
            acc_bits=self.acc_bits,
            clock_hz=self.clock_hz,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "weight_bits": self.weight_bits,
            "act_bits": self.act_bits,
            "acc_bits": self.acc_bits,
            "output_bits": self.output_bits,
            "act_per_token": self.act_per_token,
            "weight_calibration": self.weight_calibration,
            "weight_axis": self.weight_axis,
            "output_scale": self.output_scale,
            "output_sigma": self.output_sigma,
            "tile": [self.tile_rows, self.tile_cols],
            "weight_group_size": self.weight_group_size,
            "clock_hz": self.clock_hz,
            "n_pes": self.n_pes,
            "pipeline_depth": self.pipeline_depth,
            "double_buffered": self.double_buffered,
        }


# --------------------------------------------------------------------------- #
# Output-scale derivation
# --------------------------------------------------------------------------- #
def output_scale_analytic(
    w_real: np.ndarray,
    output_bits: int,
    sigma: float = 6.0,
    *,
    act_variance=1.0,
) -> np.ndarray:
    """``s_y[n] = sigma * std(y_n) / qmax_y``, from the weight matrix alone.

    ``Var(y_n) = sum_k w_hat[n,k]**2 * Var(x_k)`` for independent activations,
    so with an assumed activation variance ``Var(x)``::

        std(y_n) = sqrt(sum_k w_hat[n,k]**2 * Var(x_k))

    ``w_hat`` are the *dequantised* weights (so the scale already accounts for
    the weight quantisation error's effect on the output spread).  ``sigma``
    standard deviations of a sum of ``K`` independent terms is essentially the
    full support for ``K >= 64`` by the central limit theorem; for small ``K`` it
    is conservative, which costs bits rather than clipping.

    The assumption ``Var(x)=1`` (unit-variance activations) is a *declared*
    modelling assumption, not a hidden one: real hardware obtains the same
    number offline from calibration data.  Pass ``act_variance`` (a scalar, or
    one value per input feature) to use measured statistics instead.

    Why this is a fixed, compile-time scale: the requantiser loads one
    multiplier register per output column and never inspects the data, so ``s_y``
    cannot depend on the current batch.  Any policy that peeks at the activations
    is the ``calibrated`` policy, and `DigitalConfig` says so.
    """
    w = np.asarray(w_real, dtype=np.float64)
    qmax_y = (1 << (output_bits - 1)) - 1
    var = np.asarray(act_variance, dtype=np.float64)
    if var.ndim == 1:
        if var.shape[0] != w.shape[1]:
            raise ValueError("per-feature activation variance has the wrong length")
        weighted = np.sum(w * w * var[None, :], axis=1)
    else:
        weighted = float(var) * np.sum(w * w, axis=1)
    std = np.sqrt(np.maximum(weighted, 0.0))
    scale = sigma * std / qmax_y
    # An all-zero weight row must not produce a zero scale (0/0 on dequant).
    return np.where(scale > 0.0, scale, 1.0)


# --------------------------------------------------------------------------- #
# Prepared layer
# --------------------------------------------------------------------------- #
@dataclass
class PreparedLayer:
    """A layer with weights quantised, tiled and resident.

    ``prepare`` is idempotent and is the only place weights are rounded, which
    is what "weight-stationary" means for a digital accelerator: the weight
    codes and scales never change between calls, so a decode loop pays the
    quantisation cost once.
    """

    shape: LayerShape
    cfg: DigitalConfig
    tilemap: TileMap
    weight_qt: QuantTensor
    output_scale: np.ndarray | None  # (N,) or None when requantisation is off
    float_weight: np.ndarray | None = None  # diagnostics only
    calibration_meta: dict[str, float] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.shape.name

    @property
    def out_scale(self) -> np.ndarray | None:
        return self.output_scale


def prepare_layer(
    shape: LayerShape,
    weight: np.ndarray,
    cfg: DigitalConfig,
    *,
    calibration_x: np.ndarray | None = None,
    ledger: EnergyLedger | None = None,
) -> PreparedLayer:
    """Quantise, calibrate and tile one layer's weights."""
    w = np.asarray(weight, dtype=np.float64)
    expect = (shape.out_features, shape.in_features)
    if w.shape != expect:
        raise ValueError(f"layer {shape.name}: weight shape {w.shape} != {expect}")
    tcfg = cfg.tile_config()

    if cfg.weight_calibration == "mse":
        cal = QuantCalibration.from_mse_search(w, cfg.weight_bits, axis=cfg.weight_axis)
    else:
        cal = QuantCalibration.from_tensor(w, cfg.weight_bits, axis=cfg.weight_axis)
    tm = tile_layer(w, tcfg, calibration=cal, layer=shape.name)

    # Activation scale used for the output-scale estimate: quantise the
    # calibration batch if we have one, else assume unit-variance activations.
    if calibration_x is not None:
        xq = quantize(
            np.atleast_2d(np.asarray(calibration_x, dtype=np.float64)),
            QuantSpec(bits=cfg.act_bits, axis=0 if cfg.act_per_token else None),
        )
        sx_ref = float(np.mean(np.atleast_1d(np.asarray(xq.scale, dtype=np.float64))))
    else:
        sx_ref = 1.0

    out_scale: np.ndarray | None = None
    if cfg.output_bits is not None:
        if cfg.output_scale == "fixed":
            fs = np.asarray(cfg.fixed_output_scale, dtype=np.float64)
            if fs.ndim == 0:
                fs = np.full(shape.out_features, float(fs))
            if fs.shape != (shape.out_features,):
                raise ValueError("fixed_output_scale must be scalar or length N")
            out_scale = fs
        elif cfg.output_scale == "analytic":
            var = cfg.activation_variance
            if calibration_x is not None:
                xc = np.atleast_2d(np.asarray(calibration_x, dtype=np.float64))
                var = float(np.mean(np.var(xc, axis=0)))
            out_scale = output_scale_analytic(
                w, cfg.output_bits, cfg.output_sigma, act_variance=var
            )
        elif cfg.output_scale == "calibrated":
            if calibration_x is None:
                raise ValueError("output_scale='calibrated' needs calibration_x")
            out_scale = _calibrate_output_scale(tm, w, cfg, calibration_x)
        elif cfg.output_scale == "none":
            out_scale = None

    cal_n = 0
    if calibration_x is not None:
        cal_n = int(np.atleast_2d(np.asarray(calibration_x)).shape[0])

    meta = {
        "output_calib_samples": float(cal_n),
        "output_sigma": cfg.output_sigma,
        "weight_mse": cal.objective,
        "weight_mse_maxabs": cal.baseline_objective,
        "weight_mse_improvement": cal.improvement,
        "tiling_efficiency": tm.report.efficiency,
        "n_tiles": float(tm.report.n_tiles),
        "padded_macs": float(tm.report.padded_macs),
        "useful_macs": float(tm.report.useful_macs),
        "weight_bytes": tm.report.weight_bytes,
    }
    if ledger is not None:
        ledger.add(
            "controller",
            "weight_quantisation",
            # One compare/round/clamp per weight, priced as a 32-bit int add.
            w.size * DEFAULT_TECH.e_add_int32,
            "estimated",
            note=quant_note(count=w.size, bits=cfg.weight_bits, layer=shape.name),
        )

    return PreparedLayer(
        shape=shape,
        cfg=cfg,
        tilemap=tm,
        weight_qt=_weight_qt(tm, shape, cfg),
        output_scale=out_scale,
        float_weight=w if cfg.diagnostics else None,
        calibration_meta=meta,
    )


def _weight_qt(tm: TileMap, shape: LayerShape, cfg: DigitalConfig) -> QuantTensor:
    """Reassemble the full ``(N, K)`` weight codes from the tiles.

    The tiles are the source of truth (they are what lives in SRAM); rebuilding
    the untransposed view here keeps the diagnostic path from drifting out of
    sync with the tiled payload, and it re-proves the transpose on every
    prepare: if `prepare_tiles` transposed wrongly, this reconstruction is
    wrong too, and the float-oracle diagnostic immediately shows it.
    """
    k, n = shape.in_features, shape.out_features
    codes = np.zeros((k, n), dtype=np.int32)  # (K, N) = G
    for t in tm.tiles:
        codes[t.k0:t.k0 + t.valid_rows, t.n0:t.n0 + t.valid_cols] = \
            t.g_codes[:t.valid_rows, :t.valid_cols]
    scale = np.zeros(n, dtype=np.float64)
    for t in tm.tiles:
        scale[t.n0:t.n0 + t.valid_cols] = t.scale[:t.valid_cols]
    if cfg.weight_axis is None:
        # A per-tensor calibration produces one scale; the tiles broadcast it so
        # the tiled datapath and the per-channel path share one code layout.  The
        # *reported* spec keeps axis=None so a reader cannot mistake it for
        # per-channel accuracy.
        return QuantTensor(codes=np.ascontiguousarray(codes.T), scale=float(scale[0]),
                           spec=QuantSpec(bits=cfg.weight_bits, axis=None))
    return QuantTensor(codes=np.ascontiguousarray(codes.T), scale=scale,
                       spec=QuantSpec(bits=cfg.weight_bits, axis=0))


def _calibrate_output_scale(tm: TileMap, w: np.ndarray, cfg: DigitalConfig,
                            calibration_x) -> np.ndarray:
    """Observed-max output scale from one calibration batch.

    ``s_y[n] = 1.05 * max_{calib batch} |y_n| / qmax_y``

    This is what a deployment does, and its quality depends on the calibration
    set size: with 8 samples the observed max underestimates the true tail badly
    (measured: 12 dB SQNR, heavy clipping), with 128 samples it is excellent (42
    dB, better than the 37 dB the analytic policy gets).  That sensitivity is a
    *real property of post-training calibration*, not a simulator artifact, so it
    is modelled and reported rather than smoothed away -- `prepare_layer` records
    ``output_calib_samples`` in the calibration metadata so an experiment can
    state how much data the scale was fitted on.
    """
    x = np.atleast_2d(np.asarray(calibration_x, dtype=np.float64))
    xq = quantize(x, QuantSpec(bits=cfg.act_bits, axis=0 if cfg.act_per_token else None))
    acc, _ = tm.run(xq.codes)
    sx = np.asarray(xq.scale, dtype=np.float64)
    sw = np.asarray(_per_column_scale(tm), dtype=np.float64)
    if sx.ndim == 1:
        acc_real = acc * (sx[:, None] * sw[None, :])
    else:
        acc_real = acc * (float(sx) * sw[None, :])
    qmax = (1 << (cfg.output_bits - 1)) - 1
    peak = np.max(np.abs(acc_real), axis=0)
    scale = peak / qmax * 1.05  # 5% headroom for the next batch
    return np.where(scale > 0.0, scale, 1.0)


def _per_column_scale(tm: TileMap) -> np.ndarray:
    n = tm.shape[0]
    s = np.ones(n, dtype=np.float64)
    for t in tm.tiles:
        s[t.n0:t.n0 + t.valid_cols] = t.scale[:t.valid_cols]
    return s


# --------------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------------- #
@dataclass
class LayerResult:
    """What one `run_layer` produced, plus the counters a backend merges."""

    y: np.ndarray
    x_codes: np.ndarray
    x_scale: np.ndarray | float
    accumulators: np.ndarray  # exact int64 (B, N)
    output_codes: np.ndarray | None
    overflow_lanes: int
    overflow_fraction: float
    useful_macs: int
    padded_macs: int
    matvecs: int
    sram_bits: int
    requant_mismatch_frac: float = 0.0
    simulation_seconds: float = 0.0
    cycles: int = 0

    @property
    def modelled_latency_s(self) -> float:
        return 0.0  # filled by the backend from its scheduler


def run_layer(
    layer: PreparedLayer,
    x,
    *,
    scheduler=None,
    ledger: EnergyLedger | None = None,
    collect_seconds: bool = True,
    check_requant: bool = False,
) -> LayerResult:
    """Execute the datapath for one batch of activations.

    ``scheduler`` (a `norn.digital.scheduler.Scheduler`) supplies the cycle model
    and charges MAC/memory energy.  Passing ``None`` runs the arithmetic only,
    which the unit tests use to isolate exactness from timing.
    """
    cfg = layer.cfg
    t0 = time.perf_counter() if collect_seconds else 0.0

    xf = np.atleast_2d(np.asarray(x, dtype=np.float64))
    if xf.ndim != 2:
        raise ValueError(f"x must be (B, K) or (K,), got {xf.shape}")
    if xf.shape[1] != layer.shape.in_features:
        raise ValueError(
            f"layer {layer.name}: x has K={xf.shape[1]}, "
            f"expected {layer.shape.in_features}"
        )

    # 1. Activation quantisation (rounding point #1).
    act_spec = QuantSpec(bits=cfg.act_bits, axis=0 if cfg.act_per_token else None)
    xq = quantize(xf, act_spec)
    B = xf.shape[0]

    # 2. Tiled integer accumulation (exact, no rounding).
    acc, ovf = layer.tilemap.run(xq.codes)
    useful = layer.shape.in_features * layer.shape.out_features * B
    padded = layer.tilemap.report.padded_macs * B

    sx = np.asarray(xq.scale, dtype=np.float64)
    sw = _per_column_scale(layer.tilemap)

    output_codes: np.ndarray | None = None
    mismatch = 0.0
    if cfg.output_bits is not None and layer.output_scale is not None:
        sy = np.asarray(layer.output_scale, dtype=np.float64)
        # 3. Requantisation (rounding point #2), one integer multiply + shift.
        if sx.ndim == 0:
            ratio = (float(sx) * sw / sy)[None, :]
            output_codes = requantize(acc, np.broadcast_to(ratio, acc.shape), cfg.output_bits)
        else:
            ratio = sx[:, None] * sw[None, :] / sy[None, :]
            output_codes = requantize(acc, ratio, cfg.output_bits)
        if check_requant:
            flt = compare_requant(
                acc,
                ratio if sx.ndim == 0 else sx[:, None] * sw[None, :] / sy[None, :],
                cfg.output_bits,
            )
            mismatch = flt["frac_differ"]
        # 4. Dequantise at the boundary.
        y = output_codes.astype(np.float64) * sy[None, :]
    else:
        y = acc.astype(np.float64)
        if sx.ndim == 0:
            y = y * (float(sx) * sw[None, :])
        else:
            y = y * (sx[:, None] * sw[None, :])

    if scheduler is not None:
        cycles = scheduler.charge_matvec(
            layer.name, layer.shape.in_features, layer.shape.out_features, B,
            overflow_lanes=int(np.count_nonzero(ovf)),
        )
    else:
        cycles = 0

    secs = (time.perf_counter() - t0) if collect_seconds else 0.0
    return LayerResult(
        y=y,
        x_codes=xq.codes,
        x_scale=xq.scale,
        accumulators=acc,
        output_codes=output_codes,
        overflow_lanes=int(np.count_nonzero(ovf)),
        overflow_fraction=float(np.mean(ovf)) if ovf.size else 0.0,
        useful_macs=int(useful),
        padded_macs=int(padded),
        matvecs=1,
        sram_bits=int(B * layer.shape.in_features * cfg.act_bits)
        + int(layer.tilemap.report.weight_bytes * 8),
        requant_mismatch_frac=mismatch,
        simulation_seconds=secs,
        cycles=cycles,
    )
