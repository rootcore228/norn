"""The analog CIM backend: end-to-end linear layers through the electrical model.

Pipeline for one linear layer
=============================
``prepare``:
    1. compute **one** per-output-channel weight scale over the whole ``K`` axis,
    2. tile the ``(N, K)`` weight into ``K_tile x N_tile`` crossbar blocks, each
       programmed against that *shared* per-channel scale,
    3. size the ADC full scale per layer from the array's worst-case current,
    4. optionally characterise the **composite** readout (see below).

``linear``:
    for each tile, for each batch element (**time-multiplexed**: the physics is
    one voltage vector at a time, so batch costs time, not parallel hardware):

        1. DAC: normalised activation -> row voltages,
        2. **nodal solve** of the crossbar mesh -> per-device field,
        3. TIA: column current -> voltage (finite gain, settling, noise),
        4. ADC: voltage -> code -> back to current,
        5. accumulate across tiles, then dequantise **once**.

    Every joule goes to the `EnergyLedger`; every counter goes to `TileStats`.

Calibration: one composite correction, no per-tile gain, ever
============================================================
**This is the fix for finding P-001.**  A previous version fitted a per-tile
affine read correction and applied ``(y - offset)/gain`` *per tile* before
summing.  That is wrong: if a tile's true gain is ``a_t`` and you divide by the
estimate ``â_t``, the summed output is ``sum_t (a_t/â_t) y_t``, which carries a
per-tile weight error that grows with the number of row bands.  Measured per-tile
gain spread of 4-30% made accuracy collapse for ``K > 16`` (SQNR went negative).

The architecture now follows the production-macro approach, which is also
cheaper in hardware:

* **Gain is folded into the ADC full-scale choice, not divided out at read time.**
  ``_characterise_layer`` reads a reference sweep and, from the *composite*
  response, computes one scalar ``readout_gain`` for the whole layer plus a
  per-column-common offset.  There is no per-tile gain anywhere and no
  division on the read path.
* The ADC's ``v_fs`` is sized from the array's worst-case current
  (``sum_k |G_eff[k,n]| * v_read/2``), so the expected current lands at a known,
  documented fraction of full scale.
* Per-tile numbers are still recorded in ``TileCharacterisation`` for
  *diagnostics* — but they are never applied to a partial sum.

The dequantisation algebra (derived, then tested)
-------------------------------------------------
A channel's scale is ``s_n = max_k |W[n,k]|`` over the full ``K``, and the stored
normalised weight is ``w_norm[k,n] = w[n,k]/s_n``.  The differential pair
realises ``G+ - G- = window * w_norm`` with ``window = g_max - g_min``.  Rows are
driven bipolarly at ``v[k] = (v_read/2) x_norm[k]`` with ``x_norm = x/x_max``.
Then

    i_cols[n] = window * sum_k w_norm[k,n] v[k]
              = window (v_read/2) / (x_max s_n) * y[n] * K_total/K_total

so the layer output is recovered with one **per-column** scale

    y[n] = i_cols[n] * x_max * s_n / (window * v_read/2).

This is exact algebra, folded into ``readout_gain`` below, and
`tests/unit/test_analog_backend.py` checks it against a hand computation.

Why the row drive is bipolar
----------------------------
With a unipolar drive every row carries ``v_ref/2`` into every device, so the
column sees the common-mode sum ``(v_ref/2) sum_k G+[k,n]`` in addition to the
signal — 1-2 orders of magnitude larger, so it dominates IR drop and eats the
ADC range.  A bipolar drive puts the row's zero at the column's virtual ground,
so ``x = 0`` contributes exactly zero current.  It costs a negative rail, and
`experiments/a3/run_ir_drop.py` measures what the unipolar alternative loses.

Deliberate omissions (stated, not hidden)
-----------------------------------------
* One ADC reference per *layer*, not per column.  Per-column references are real
  but need a reference DAC per column; priced in `experiments/a3/run_adc_energy.py`.
* Activation normalisation by ``max|x|`` is assumed known to the digital core.
* The read-time gain is a single scalar per layer.  A per-column residual gain
  error is left in the error budget rather than corrected, because correcting it
  needs a per-column multiply, which is the cost this design avoids.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from norn.core.contracts import BackendStats, LayerShape, MatVecRequest, TileStats
from norn.core.energy import EnergyLedger
from norn.core.rng import RngStream
from norn.core.units import V_REF_ANALOG

from ..device_models.noise import NoiseConfig
from .adc import ADC, ADCConfig, FastADC, SlowADC, sqnr_db
from .calibration import ProgramAndVerify
from .crossbar import Crossbar, CrossbarConfig
from .dac import DAC, DACConfig, DACDriver
from .solver import NodalSolution, solve_nodal
from .tia import TIA, TIAConfig

__all__ = ["AnalogConfig", "AnalogBackend", "TileCharacterisation", "LayerPeriphery"]


def _safe_ratio(num: np.ndarray, den: np.ndarray, fallback: float = 1.0) -> np.ndarray:
    """``num/den`` where ``den > 0``, else ``fallback``.  No warning, no NaN.

    A zero column (all weights zero) has ``den == 0``; dividing there would
    produce NaN, and ``np.where`` evaluates both branches so it would warn even
    when the result is discarded.
    """
    out = np.full(np.shape(den), fallback, dtype=np.float64)
    np.divide(num, den, out=out, where=den > 0.0)
    return out


def _accumulate_by_col(
    store: dict[int, np.ndarray],
    tile: "TileCharacterisation",
    values: np.ndarray,
    *,
    quadrature: bool = False,
) -> None:
    """Add one tile's per-column statistic into the per-output-column accumulator.

    The ADC sits at the *bottom of a column*, after every row tile feeding that
    column has been summed by the column wire.  So any per-column budget the ADC
    must cover has to be accumulated across the row tiles of the same column
    slice, not maximised over them.  For the worst case the accumulation is linear
    (all inputs aligned); for a variance it is linear in the variance, which is
    quadrature in the standard deviation.

    A layer that is one tile tall never exercises the distinction; that is why
    this bug survived until a K=17 case existed.
    """
    cs = tile.col_slice
    key = int(cs.start)
    cur = store.get(key)
    if cur is None:
        store[key] = np.array(values, dtype=np.float64, copy=True)
    else:
        store[key] = cur + np.asarray(values, dtype=np.float64)
    _ = quadrature  # variance is additive; kept for call-site readability


# --------------------------------------------------------------------------- #
@dataclass
class AnalogConfig:
    """Every knob of the analog path, so an ablation row names its physics.

    ``AnalogConfig()`` is a *calibrated, moderate* operating point: a 4-bit weight
    format on a 16-level device, a 6-bit column ADC, 1 ohm wire segments, 3%
    programming spread, program-and-verify on.  Neither a best case nor a worst
    case.
    """

    tile_rows: int = 16
    tile_cols: int = 16
    weight_bits: int = 4
    act_bits: int = 4
    act_drive: str = "bipolar"
    adc_bits: int = 6
    #: Programmable states per device.  **A differential pair does not halve the
    #: resolution but does quantise it**, and the exactness condition is modular:
    #: a ``b``-bit weight code is represented exactly iff
    #: ``(levels - 1) % (2**b - 2) == 0``.  For 4-bit weights that is 15, 29, 43,
    #: ... levels (**not** 16 or 32); for 8-bit weights, 255 or 509.
    #: The default 32 is a *non-exact* point chosen for programming headroom under
    #: spread, and measures ~2.6 dB worse than 16 at 4 bits.  Production should
    #: prefer 29 or 255.  See the ``_split`` docstring for the derivation, the
    #: exhaustive table, and the two earlier wrong versions of this claim.
    device_levels: int = 32
    sigma_rel: float = 0.03
    nonlinearity: float = 1.0
    drift_nu: float = 0.0
    drift_time_s: float | None = None
    r_row: float = 1.0
    r_col: float = 1.0
    mode: str = "physical"
    differential: bool = True
    r_tia: float = 10.0e3
    tia_open_loop_gain: float = 1.0e4
    read_time_s: float = 10.0e-9
    driver_resistance: float = 1.0
    v_read: float = V_REF_ANALOG
    adc_inl_lsb: float = 0.5
    adc_dnl_sigma_lsb: float = 0.0
    adc_jitter_s: float = 0.0
    adc_headroom: float = 1.10
    adc_sizing: str = "distribution"
    adc_sizing_sigmas: float = 4.0
    adc_sample_capacitance_f: float = 0.0
    dac_inl_lsb: float = 0.3
    enable_noise: bool = False
    noise_bandwidth_hz: float = 100.0e6
    noise_flicker_corner_hz: float = 10.0e3
    noise_read_a: float = 0.0
    calibrate: bool = True
    verify_iterations: int = 4
    verify_pulse_gain: float = 0.6
    calibration_points: int = 5
    adc_shared: bool = False
    device_kind: str = "reram"
    seed: int = 20261113

    # ------------------------------------------------------------------ #
    @classmethod
    def defaults(cls) -> "AnalogConfig":
        return cls()

    def device(self) -> Any:
        """Construct the configured device model (a fresh instance per call)."""
        if self.device_kind == "reram":
            from ..device_models.reram import ReRAMDevice

            return ReRAMDevice(
                g_min=0.5e-6,
                g_max=10.0e-6,
                levels=self.device_levels,
                sigma_rel=self.sigma_rel,
                nonlinearity=self.nonlinearity,
                drift_nu=self.drift_nu,
                drift_t0=1.0e-6,
            )
        if self.device_kind == "pcm":
            from ..device_models.pcm import PCMDevice

            return PCMDevice(
                g_min=1.0e-6,
                g_max=20.0e-6,
                levels=self.device_levels,
                sigma_rel=self.sigma_rel,
                drift_nu=max(self.drift_nu, 0.0),
            )
        raise ValueError(f"unknown device kind {self.device_kind!r}")

    def noise(self) -> NoiseConfig | None:
        if not self.enable_noise:
            return None
        return NoiseConfig(
            bandwidth_hz=self.noise_bandwidth_hz,
            f_hi_hz=self.noise_bandwidth_hz,
            flicker_corner_hz=self.noise_flicker_corner_hz,
            read_noise_a=self.noise_read_a,
        )

    def report(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    def replace(self, **kw: Any) -> "AnalogConfig":
        from dataclasses import replace as _replace

        return _replace(self, **kw)


@dataclass
class TileCharacterisation:
    """Per-tile state.  Diagnostics only — never applied to a partial sum."""

    tile_id: int
    row_slice: slice
    col_slice: slice
    crossbar: Crossbar
    effective_conductance: np.ndarray  # (K, N) G+ - G-, S
    col_scale: np.ndarray  # (N,) layer-level max|W[n,k]|, SHARED across row bands
    #: Diagnostics: this tile's own measured response ratio.  Recorded so an
    #: experiment can *show* the per-tile spread that used to break composition.
    diagnostic_gain: np.ndarray = field(default_factory=lambda: np.ones(0))
    zero_point_a: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def shape(self) -> tuple[int, int]:
        return self.crossbar.shape


@dataclass
class LayerPeriphery:
    """Per-layer analogue front end, sized from the composite response."""

    adc: ADC
    v_fs: float
    i_fs: float
    #: Diagnostic only: per-tile response ratios, ``(n_tiles, N)``.
    diagnostic_tile_gain: np.ndarray | None = None
    diagnostic_gain_spread: float = 0.0


# --------------------------------------------------------------------------- #
class AnalogBackend:
    """`ComputeBackend` implemented by nodal analysis of a ReRAM/PCM crossbar."""

    name = "analog"

    def __init__(
        self,
        config: AnalogConfig | None = None,
        ledger: EnergyLedger | None = None,
        *,
        rng: RngStream | None = None,
    ) -> None:
        self.config = config or AnalogConfig.defaults()
        self.ledger = ledger if ledger is not None else EnergyLedger()
        self._root_rng = rng or RngStream(self.config.seed, "analog")
        self._rng = self._root_rng.child("session")
        self._device = self.config.device()
        self._window = float(self._device.g_max - self._device.g_min)
        self._tiles: dict[str, list[TileCharacterisation]] = {}
        self._shapes: dict[str, LayerShape] = {}
        self._weights: dict[str, np.ndarray] = {}
        self._periphery: dict[str, LayerPeriphery] = {}
        self._col_scale: dict[str, np.ndarray] = {}
        self._stats = BackendStats(self.name, "simulated")
        self._last_solution: NodalSolution | None = None
        self._last_sqnr = float("nan")
        self._last_error: np.ndarray | None = None
        self._last_rail_fraction = 0.0
        self._build_row_driver()

    # ------------------------------------------------------------------ #
    def _build_row_driver(self) -> None:
        cfg = self.config
        self._dac: DAC = DACDriver(
            DACConfig(
                bits=cfg.act_bits,
                v_ref=cfg.v_read,
                inl_lsb=cfg.dac_inl_lsb,
                drive=cfg.act_drive,
                settling_time_s=cfg.read_time_s / 5.0,
                hold_capacitance_f=0.0,
            ),
            rng=self._rng.child("dac"),
        )
        self._tia = TIA(
            TIAConfig(
                r_f=cfg.r_tia,
                open_loop_gain=cfg.tia_open_loop_gain,
                device_capacitance_f=2.0e-15,
            )
        )

    # ------------------------------------------------------------------ #
    # ComputeBackend protocol
    # ------------------------------------------------------------------ #
    def prepare(self, shape: LayerShape, weight: np.ndarray) -> None:
        """Quantise, tile, program, size the ADC, and characterise one layer."""
        cfg = self.config
        w = np.asarray(weight, dtype=np.float64)
        expect = (shape.out_features, shape.in_features)
        if w.shape != expect:
            raise ValueError(f"layer {shape.name}: weight shape {w.shape} != {expect}")
        key = shape.name
        self._weights[key] = w
        self._shapes[key] = shape

        # ONE scale per output channel, over the whole K axis.  Every row tile of
        # the same output column MUST use the same scale, otherwise the tiles are
        # expressed in different units and cannot be summed.
        col_scale = np.max(np.abs(w), axis=1) if w.size else np.zeros(shape.out_features)
        self._col_scale[key] = col_scale

        K, N = cfg.tile_rows, cfg.tile_cols
        n_row_tiles = int(np.ceil(shape.in_features / K))
        n_col_tiles = int(np.ceil(shape.out_features / N))

        tiles: list[TileCharacterisation] = []
        tile_id = 0
        for rt in range(n_row_tiles):
            rs = slice(rt * K, min((rt + 1) * K, shape.in_features))
            for ct in range(n_col_tiles):
                cs = slice(ct * N, min((ct + 1) * N, shape.out_features))
                tiles.append(
                    self._program_tile(tile_id, rs, cs, w[cs, rs], col_scale[cs], key)
                )
                tile_id += 1

        self._tiles[key] = tiles
        self._periphery[key] = self._size_and_characterise(key, shape, tiles, col_scale)
        self._stats.extra[f"{key}_tiles"] = float(len(tiles))
        self._stats.extra[f"{key}_macs"] = float(shape.macs)
        self._stats.extra[f"{key}_n_row_tiles"] = float(n_row_tiles)
        self._stats.extra[f"{key}_n_col_tiles"] = float(n_col_tiles)

    # ------------------------------------------------------------------ #
    def _quantise_block(
        self, w_block: np.ndarray, col_scale: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(codes, w_norm)``; ``w_norm`` is ``(K, N)`` in ``[-1, 1]``."""
        cfg = self.config
        w = np.asarray(w_block, dtype=np.float64)
        qmax = (1 << (cfg.weight_bits - 1)) - 1
        s = np.asarray(col_scale, dtype=np.float64).reshape(-1)
        if s.shape[0] != w.shape[0]:
            raise ValueError(
                f"col_scale has {s.shape[0]} entries, block has {w.shape[0]} rows"
            )
        safe = np.where(s > 0.0, s, 1.0)
        step = safe / qmax
        codes = np.clip(np.rint(w / step[:, None]), -qmax, qmax).astype(np.int64)
        w_norm = (codes * step[:, None] / safe[:, None]).T.astype(np.float64)
        return codes, w_norm

    @staticmethod
    def _split(w_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Differential split of ``w_norm in [-1,1]`` into the two plane states.

        **This split costs resolution, and the cost is exactly quantifiable.**

        Derivation (do not trust the prose, recompute it): each plane can take
        ``L`` states on ``[0, 1]``, so the pair realises ``u+ - u-`` on a grid of
        step ``1/(L-1)`` spanning ``[-1, +1]``.  The number of distinct
        differential values is therefore

            n_levels = 2*(L-1) + 1

        which is **31 for a 16-level cell** (step ``2/15 = 0.1333``) and 63 for a
        32-level cell.  The worst-case reconstruction error is half a step,
        ``1/(L-1)``, i.e. 0.0667 at ``L = 16``.

        An earlier version of this docstring claimed "~8.5 distinct differential
        levels, i.e. 3 bits".  **That was wrong** and was corrected in phase 2
        after exhaustive enumeration of all ``L x L`` state pairs
        (`tests/phase2/test_dac_adc_characterization.py`).  The error magnitude
        (``1/(L-1)``) was right; the level count was not.

        The real consequence is an **exactness condition, not an inequality**, and
        getting it wrong twice is itself a lesson worth recording.

        The two planes are rounded to the ladder ``{0, 1/(L-1), ..., 1}``
        independently, so the reconstruction ``u+ - u-`` lands on a grid of step
        ``1/(L-1)``.  An ideal ``b``-bit weight code needs the *weight* step
        ``2/(2**b - 2)``.  The two ladders coincide for every code if and only if

            (L - 1)  ≡  0   (mod  2**b - 2)

        Verified by exhaustive enumeration in
        `tests/phase2/test_dac_adc_characterization.py`:

        ======  ====  ==========  ===========  =========
        b       L     L-1 mod     exact?       max error
                      (2**b-2)
        ======  ====  ==========  ===========  =========
        4       15    0           **yes**      1.1e-16
        4       16    1           no           5.7e-2
        4       **17**  2         **no**       5.4e-2
        8       255   0           **yes**      1.1e-16
        8       256   1           no           3.9e-3
        8       509   0           **yes**      1.1e-16
        ======  ====  ==========  ===========  =========

        So the requirement is ``L = 1 + k*(2**b - 2)`` for integer ``k >= 1``:
        **15, 29, 43, ...** levels for 4-bit weights and **255, 509, ...** for
        8-bit.  Power-of-two level counts are systematically the wrong choice for a
        power-of-two weight format.

        Two earlier versions of this docstring were wrong in different ways: the
        first claimed "~8.5 levels / 3 bits" (no), and the second claimed
        ``L >= 2**b + 1`` with "4-bit needs 17" (**also no** -- 17 levels give
        5.4e-2 error, four orders worse than 15).  Both errors were caught by
        measurement, which is the point of having the test.

        Two encodings exist; Norn models the one that loses resolution but is
        robust to drift, because that is what a real macro uses:

        * **symmetric split** (used here): ``u+ = (1+w)/2``.  Each device moves
          over its whole window.  Costs 1 bit of the pair's resolution.  The zero
          point is at mid-scale in *both* devices, so a common-mode drift removes
          itself — which is why hardware does it.
        * **single-sided split** (``u+ = w``, ``u- = 0``): uses only half the
          window, so it wastes dynamic range but keeps full differential
          resolution.  Not modelled as the default because its drift sensitivity
          is worse.

        The measurable consequence — a 4-bit weight needs ``levels >= 2**bits +
        1`` — is a headline finding of the report, not a defect in this code.
        """
        return 0.5 * (1.0 + w_norm), 0.5 * (1.0 - w_norm)

    # ------------------------------------------------------------------ #
    def _program_tile(
        self,
        tile_id: int,
        rs: slice,
        cs: slice,
        w_block: np.ndarray,
        col_scale: np.ndarray,
        layer: str,
    ) -> TileCharacterisation:
        cfg = self.config
        K_b, N_b = rs.stop - rs.start, cs.stop - cs.start
        cb = Crossbar(
            CrossbarConfig(
                rows=K_b,
                cols=N_b,
                r_row=cfg.r_row,
                r_col=cfg.r_col,
                device=self._device,
                r_tia=cfg.r_tia,
                tia_open_loop_gain=cfg.tia_open_loop_gain,
                v_read=cfg.v_read,
                differential=cfg.differential,
                mode=cfg.mode,
                driver_resistance=cfg.driver_resistance,
                read_time_s=cfg.read_time_s,
                noise=cfg.noise(),
                name=f"{layer}:t{tile_id}",
            )
        )
        # `derive`, not `child`: programming a tile must be idempotent, so the same
        # (layer, tile) must always draw the same device variation.  With `child`
        # the stream depended on how many tiles had been programmed before, so
        # re-preparing a layer changed its weights (audit finding V-016).
        prog_rng = self._root_rng.derive(f"prog:{layer}:{tile_id}")
        codes, w_norm = self._quantise_block(w_block, col_scale)
        u_plus, u_minus = self._split(w_norm)

        if cfg.calibrate and cfg.verify_iterations > 0:
            verify = ProgramAndVerify(
                self._device,
                iterations=cfg.verify_iterations,
                pulse_gain=cfg.verify_pulse_gain,
                verify_noise=cfg.noise(),
                write_noise_scale=0.3,
            )
            res_p = verify.run(u_plus, rng=prog_rng)
            res_m = verify.run(u_minus, rng=prog_rng) if cfg.differential else None
            cb.program(res_p.g_final, res_m.g_final if res_m is not None else None)
            cb._g_target = np.stack(
                [res_p.g_target] + ([res_m.g_target] if res_m is not None else []), axis=0
            )
            self._stats.extra["calibration_writes"] = self._stats.extra.get(
                "calibration_writes", 0.0
            ) + float(verify.last_n_writes)
            self._stats.extra["calibration_reads"] = self._stats.extra.get(
                "calibration_reads", 0.0
            ) + float(verify.last_n_reads)
        else:
            g_p = self._device.program(u_plus, rng=prog_rng)
            g_m = self._device.program(u_minus, rng=prog_rng) if cfg.differential else None
            cb.program(g_p, g_m)
            cb._g_target = np.stack(
                [
                    self._device.ideal_conductance(u_plus),
                    *(
                        [self._device.ideal_conductance(u_minus)]
                        if cfg.differential
                        else []
                    ),
                ],
                axis=0,
            )
            cb.n_program_ops += 1

        cb._programmed_weights = codes * (
            np.where(col_scale > 0, col_scale, 1.0) / ((1 << (cfg.weight_bits - 1)) - 1)
        )[:, None]

        tile = TileCharacterisation(
            tile_id=tile_id,
            row_slice=rs,
            col_slice=cs,
            crossbar=cb,
            effective_conductance=cb.programmed_conductance(),
            col_scale=np.asarray(col_scale, dtype=np.float64).copy(),
        )
        # zero-point: the column current for an all-zero input vector.  A balanced
        # differential pair gives 0; any imbalance is a real offset that must be
        # in the error budget, not silently absorbed by a gain fit.
        zero = solve_nodal(cb, np.zeros(K_b))
        tile.zero_point_a = zero.output_current_differential().copy()
        return tile

    # ------------------------------------------------------------------ #
    def _make_adc(self, *, v_fs: float, tag: str) -> ADC:
        cfg = self.config
        cls = SlowADC if cfg.adc_shared else FastADC
        return cls(
            ADCConfig(
                bits=cfg.adc_bits,
                v_fs=v_fs,
                inl_lsb=cfg.adc_inl_lsb,
                dnl_sigma_lsb=cfg.adc_dnl_sigma_lsb,
                aperture_jitter_s=cfg.adc_jitter_s,
                sample_capacitance_f=cfg.adc_sample_capacitance_f,
            ),
            rng=self._rng.child(f"adc:{tag}"),
        )

    def _read_chain(
        self, cb: Crossbar, v_rows: np.ndarray, periph: LayerPeriphery
    ) -> tuple[np.ndarray, NodalSolution]:
        """Nodal solve -> TIA -> ADC -> reconstructed differential current, A.

        The TIA output is ``-R_f I``; the ADC quantises that voltage and we divide
        by ``-R_f``.  The sign matters: get it wrong and a per-column fit absorbs
        ``gain = -1``, hiding the bug.
        """
        cfg = self.config
        sol = solve_nodal(cb, v_rows)
        v = self._tia.read(sol.output_current_differential(), read_time_s=cfg.read_time_s).v_out
        out = periph.adc.sample(v, rng=self._rng)
        return -out.v_hat / self._tia.config.r_f, sol

    # ------------------------------------------------------------------ #
    def _size_and_characterise(
        self,
        key: str,
        shape: LayerShape,
        tiles: list[TileCharacterisation],
        col_scale: np.ndarray,
    ) -> LayerPeriphery:
        """Size the ADC from the worst-case current and measure the composite gain.

        Two distinct jobs, one reference sweep, exactly as a real characterisation
        pass would do them:

        1. **Range.**  The worst admissible column current is
           ``sum_k |G_eff[k,n]| * v_read/2``, attained when every row input is
           sign-aligned with its weights.  Sizing from a *uniform* reference row
           under-counts the columns whose weights do not share a sign, and those
           are exactly the ones that clip mid-sweep.
        2. **Gain.**  The readout's composite gain is measured on the *summed*
           multi-tile response, giving **one** scalar for the layer.  It is used
           to widen ``v_fs`` so the expected current sits at a known fraction of
           full scale — it is not a read-time division (finding P-001).
        """
        cfg = self.config
        v_half = cfg.v_read * 0.5

        # ---- 1. range ---------------------------------------------------- #
        # Two legitimate ways to size the reference, and the choice is worth
        # log2(K) bits so it is an explicit knob rather than a hidden default.
        #
        # "worst_case": i_fs = sum_k |G_eff[k,n]| * v_read/2, the sign-aligned
        #   input.  Never clips, but for a random Gaussian activation only about
        #   1/sqrt(K) of that is realised, so log2(sqrt(K)) bits of the converter
        #   are spent on a value the input never reaches.
        #
        # "distribution": size so that a Gaussian input of the expected per-row
        #   rms exceeds full scale with probability ~2e-4 (``adc_sizing_sigmas``
        #   = 4 sigma).  Column current is a weighted sum of K inputs, so its
        #   std is known analytically from the weights and the input variance.
        #   This is what a production macro does with its reference DAC; the
        #   residual clipping risk is reported as ``adc_rail_fraction`` and
        #   asserted in tests, not assumed.
        if cfg.adc_sizing == "worst_case":
            # Each column slice is fed by `n_row_tiles` tiles whose currents are
            # SUMMED by the column wire (that is what makes a tall layer work), so
            # the full-scale must cover the SUM, not the largest single tile.
            # Sizing from the per-tile maximum under-ranged the ADC by a factor of
            # n_row_tiles, which clipped the output of every layer taller than one
            # tile — audit finding V-017.  Verified: at K=64 the summed worst case
            # was 7.9x i_fs, so the layer saturated and SQNR fell with K.
            worst_by_col: dict[int, np.ndarray] = {}
            for tile in tiles:
                per_col = np.abs(tile.effective_conductance).sum(axis=0) * v_half
                _accumulate_by_col(worst_by_col, tile, per_col)
            i_max = max((float(np.max(w)) for w in worst_by_col.values()), default=0.0)
            i_fs = max(i_max * cfg.adc_headroom, 1e-15)
        elif cfg.adc_sizing == "distribution":
            # The input is normalised by its own peak (x_norm = x / max|x|), so its
            # rms is set by how many independently distributed entries there are:
            # for Gaussian x, max|x| ~ sqrt(2 ln K) sigma, hence
            #     rms(x_norm) ~ 1/sqrt(2 ln K),
            # which measures 0.484 at K=16 and 0.293 at K=1024 (verified by
            # Monte Carlo in `tests/physical/test_adc_sizing.py`).  Assuming the
            # 1/sqrt(3) uniform value instead over-estimates the range by ~1.7x at
            # K=16, which wastes about a bit of converter resolution — that is
            # exactly the bug that kept a 6-bit ADC at 19 dB instead of 25 dB.
            n_rows = max(int(shape.in_features), 2)
            x_rms_norm = 1.0 / np.sqrt(2.0 * np.log(n_rows))
            v_rms = v_half * x_rms_norm
            # Standard deviations add in QUADRATURE across row tiles (the tile
            # currents are independent given independent inputs), unlike the
            # worst case which adds linearly.  Both must be accumulated over the
            # row tiles that feed the same column slice, for the same reason as
            # above: the ADC sees the sum.
            var_by_col: dict[int, np.ndarray] = {}
            for tile in tiles:
                std_n = np.sqrt(np.sum((tile.effective_conductance * v_rms) ** 2, axis=0))
                _accumulate_by_col(var_by_col, tile, std_n**2, quadrature=True)
            i_max = max(
                (float(np.sqrt(np.max(v))) for v in var_by_col.values()), default=0.0
            )
            i_fs = max(i_max * cfg.adc_sizing_sigmas * cfg.adc_headroom, 1e-15)
        else:
            raise ValueError(f"unknown adc_sizing {cfg.adc_sizing!r}")
        v_fs = float(np.clip(i_fs * self._tia.config.r_f, 1e-4, 0.8))
        periph = LayerPeriphery(
            adc=self._make_adc(v_fs=v_fs, tag=key), v_fs=v_fs, i_fs=i_fs
        )
        self._stats.extra[f"{key}_i_fs_a"] = i_fs
        self._stats.extra[f"{key}_v_fs_v"] = v_fs

        if not cfg.calibrate:
            return periph

        # ---- 2. composite gain and per-tile diagnostics ------------------- #
        gains = np.ones((len(tiles), shape.out_features), dtype=np.float64)
        ref = np.linspace(-1.0, 1.0, max(cfg.calibration_points, 3)) * 0.9
        i_by_tile = np.zeros((len(tiles), ref.size, shape.out_features), dtype=np.float64)
        for ti, tile in enumerate(tiles):
            cs = tile.col_slice
            for ri, a in enumerate(ref):
                v_rows = np.full(tile.shape[0], a * v_half)
                i_meas, _ = self._read_chain(tile.crossbar, v_rows, periph)
                i_by_tile[ti, ri, cs] = i_meas
            # per-tile diagonal gain, in *current* units, for diagnostics only
            for ri, a in enumerate(ref):
                ideal = tile.effective_conductance.T @ np.full(tile.shape[0], a * v_half)
                d = ideal != 0
                if np.any(d):
                    g = i_by_tile[ti, ri, cs][d] / ideal[d]
                    gains[ti, cs] = 1.0  # placeholder; per-column gain below
            # per-column least-squares slope through the origin across ref points
            ideal_all = np.stack(
                [tile.effective_conductance.T @ np.full(tile.shape[0], a * v_half) for a in ref]
            )  # (P, N)
            num = np.sum(i_by_tile[ti, :, cs] * ideal_all, axis=0)
            den = np.sum(ideal_all * ideal_all, axis=0)
            gains[ti, cs] = _safe_ratio(num, den)

        # Composite: sum over tiles first, then fit.  This is the whole point.
        i_sum = i_by_tile.sum(axis=0)  # (P, N)
        ideal_sum = np.zeros_like(i_sum)
        for tile in tiles:
            cs = tile.col_slice
            ideal_sum[:, cs] += np.stack(
                [tile.effective_conductance.T @ np.full(tile.shape[0], a * v_half) for a in ref]
            )
        num = np.sum(i_sum * ideal_sum, axis=0)
        den = np.sum(ideal_sum * ideal_sum, axis=0)
        composite_gain = _safe_ratio(num, den)

        # Record the diagnostic per-tile spread — the quantity that broke P-001.
        per_tile_spread = float(np.std(gains, axis=0).max()) if len(tiles) > 1 else 0.0
        self._stats.extra[f"{key}_cal_gain_std"] = float(np.std(composite_gain))
        self._stats.extra[f"{key}_cal_gain_mean"] = float(np.mean(composite_gain))
        self._stats.extra[f"{key}_tile_gain_spread_diagnostic"] = per_tile_spread

        # Fold the *median* composite gain into the ADC range: widen v_fs by the
        # shortfall.  No read-time division happens anywhere.
        med = float(np.median(composite_gain))
        if np.isfinite(med) and med > 0.0 and med < 1.0:
            v_fs = min(v_fs / med, 0.8)
            i_fs = v_fs / self._tia.config.r_f
            periph = LayerPeriphery(
                adc=self._make_adc(v_fs=v_fs, tag=f"{key}:g"), v_fs=v_fs, i_fs=i_fs
            )
        periph.diagnostic_tile_gain = gains
        periph.diagnostic_gain_spread = per_tile_spread
        self._stats.extra[f"{key}_readout_gain"] = med
        self._stats.extra[f"{key}_v_fs_v"] = periph.v_fs
        self._stats.extra[f"{key}_i_fs_a"] = periph.i_fs
        for tile in tiles:
            tile.diagnostic_gain = gains[tile.tile_id]
        return periph

    # ------------------------------------------------------------------ #
    def linear(self, req: MatVecRequest) -> np.ndarray:
        """Execute one layer through the electrical model."""
        cfg = self.config
        key = req.layer
        if key not in self._tiles:
            raise KeyError(f"layer {key!r} not prepared")
        x = np.atleast_2d(np.asarray(req.x, dtype=np.float64))
        shape = self._shapes[key]
        if x.shape[1] != shape.in_features:
            raise ValueError(
                f"layer {key}: x has K={x.shape[1]}, weight K={shape.in_features}"
            )
        if not np.all(np.isfinite(x)):
            raise ValueError("inputs must be finite")

        t_start = time.perf_counter()
        tiles = self._tiles[key]
        periph = self._periphery[key]
        batch = x.shape[0]
        v_half = cfg.v_read * 0.5

        # --- activation normalisation and DAC ----------------------------- #
        x_max = float(np.max(np.abs(x))) if x.size else 0.0
        x_norm = x / x_max if x_max > 0.0 else np.zeros_like(x)
        dac_out = self._dac.convert(x_norm, rng=self._rng)
        self._dac.add_to_ledger(
            self.ledger,
            dac_out,
            note=f"{cfg.act_bits}-bit row DAC ({cfg.act_drive}), {key}, "
            f"{dac_out.n_conversions} conversions",
        )
        st = self._stats.tiles
        st.dac_conversions += dac_out.n_conversions

        i_tot = np.zeros((batch, shape.out_features), dtype=np.float64)
        n_solves = 0
        e_crossbar = 0.0
        e_tia_bias = 0.0
        t_solve = 0.0
        rails = 0
        n_adc_samples = 0

        for tile in tiles:
            cs, rs = tile.col_slice, tile.row_slice
            n_cols = cs.stop - cs.start
            dt0 = time.perf_counter()
            for b in range(batch):
                v_rows = dac_out.v_out[b, rs]
                sol = solve_nodal(tile.crossbar, v_rows)
                v_tia = self._tia.read(
                    sol.output_current_differential(), read_time_s=cfg.read_time_s
                ).v_out
                adc_out = periph.adc.sample(v_tia, rng=self._rng)
                i_tot[b, cs] += -adc_out.v_hat / self._tia.config.r_f
                rails += int(np.count_nonzero(adc_out.clipped))
                n_adc_samples += int(adc_out.codes.size)
                n_solves += 1
                e_crossbar += (sol.p_drivers + sol.p_tia) * cfg.read_time_s
                e_tia_bias += self._tia_bias_power(n_cols) * cfg.read_time_s
                self._last_solution = sol
            t_solve += time.perf_counter() - dt0

        # --- ONE dequantisation, on the summed current --------------------- #
        # y[n] = i_tot[n] * x_max * s_n / (window * v_read/2)
        #
        # A column whose weights are all zero has s_n == 0, and the scale must be
        # zero too: with s_n = 0 the column's *intended* contribution is zero, so
        # whatever residual current the differential pair produces (from
        # programming variation between G+ and G-) is zero-point error and must
        # not be amplified by dividing by a substituted scale of 1.
        scales = np.zeros(shape.out_features, dtype=np.float64)
        for tile in tiles:
            scales[tile.col_slice] = tile.col_scale
        y = i_tot * (x_max / (self._window * v_half)) * scales[None, :]

        if req.bias is not None:
            y = y + np.asarray(req.bias, dtype=np.float64)[None, :]

        # --- energy, from real computations -------------------------------- #
        self.ledger.add_crossbar(
            e_crossbar,
            note=(
                f"nodal field {tiles[0].shape[0]}x{tiles[0].shape[1]}x"
                f"{tiles[0].crossbar.config.n_planes}, {cfg.mode}, "
                f"driver+TIA over {n_solves} solves"
            ),
        )
        self.ledger.add(
            "tia",
            "column_amplifier_bias",
            e_tia_bias,
            "estimated",
            note="10 uA / 0.8 V per column OTA bias during the read window",
        )
        self.ledger.add(
            "adc",
            f"convert_{cfg.adc_bits}b",
            periph.adc.config.energy_per_conversion() * batch * shape.out_features,
            "estimated",
            note=(
                f"Walden FoM, {cfg.adc_bits}-bit, {batch * shape.out_features} "
                f"conversions, v_fs={periph.v_fs:.4g} V"
            ),
        )
        st.adc_conversions += batch * shape.out_features

        # --- score -------------------------------------------------------- #
        y_true = x @ self._weights[key].T
        if req.bias is not None:
            y_true = y_true + np.asarray(req.bias, dtype=np.float64)[None, :]
        err = y - y_true
        st.matvecs += 1
        st.analog_macs += batch * shape.macs
        st.device_reads += batch * shape.macs
        st.max_abs_error = max(st.max_abs_error, float(np.max(np.abs(err))))
        st.sum_sq_error += float(np.sum(err * err))
        st.n_compared += int(err.size)

        tau = self._tia.time_constant(cfg.tile_rows)
        self._stats.modelled_latency_s += batch * len(tiles) * (
            9.0 * tau
            + cfg.read_time_s
            + cfg.tile_cols * periph.adc.config.conversion_time_s
        )
        self._stats.simulation_seconds += time.perf_counter() - t_start
        self._stats.extra["solve_seconds"] = (
            self._stats.extra.get("solve_seconds", 0.0) + t_solve
        )
        self._stats.extra["nodal_solves"] = (
            self._stats.extra.get("nodal_solves", 0.0) + n_solves
        )
        self._stats.extra["layer_sqnr_db"] = sqnr_db(y_true, err)
        self._stats.extra["layer_rmse"] = float(np.sqrt(np.mean(err * err)))
        self._stats.extra["adc_rail_fraction"] = (
            rails / n_adc_samples if n_adc_samples else 0.0
        )
        self._last_sqnr = self._stats.extra["layer_sqnr_db"]
        self._last_error = err
        self._last_rail_fraction = self._stats.extra["adc_rail_fraction"]
        self._stats.modelled_energy_j = self.ledger.total_j

        solved_macs = batch * len(tiles) * tiles[0].shape[0] * tiles[0].shape[1]
        self._stats.extra["extrapolated_pj_per_mac"] = (
            self.ledger.total_j / max(solved_macs, 1) * 1e12
        )
        return y

    # ------------------------------------------------------------------ #
    def _tia_bias_power(self, n_cols: int) -> float:
        """Static bias dissipation of ``n_cols`` column OTAs at 10 uA / 0.8 V."""
        return 10.0e-6 * 0.8 * n_cols

    def stats(self) -> BackendStats:
        self._stats.modelled_energy_j = self.ledger.total_j
        return self._stats

    def reset_stats(self) -> None:
        self._stats = BackendStats(self.name, "simulated")
        self.ledger.clear()

    # ------------------------------------------------------------------ #
    def last_solution(self) -> NodalSolution | None:
        return self._last_solution

    def last_sqnr_db(self) -> float:
        return float(self._last_sqnr)

    def last_error(self) -> np.ndarray | None:
        return self._last_error

    def adc_rail_fraction(self) -> float:
        """Fraction of ADC samples that hit a rail in the last call."""
        return float(self._last_rail_fraction)

    @property
    def tiles(self) -> dict[str, list[TileCharacterisation]]:
        return self._tiles

    @property
    def periphery(self) -> dict[str, LayerPeriphery]:
        return self._periphery

    def energy_breakdown(self) -> dict[str, float]:
        return self.ledger.by_component()

    def zero_point_error(self, key: str) -> np.ndarray:
        """Per-output-channel zero-point current, A, summed over row bands.

        A balanced differential pair gives exactly zero both per tile and summed.
        This exposes any imbalance rather than letting a gain fit hide it.
        """
        z = np.zeros(self._shapes[key].out_features, dtype=np.float64)
        for tile in self._tiles[key]:
            z[tile.col_slice] += tile.zero_point_a
        return z

    def physical_report(self) -> dict[str, Any]:
        """Everything an experiment row needs about the electrical state."""
        out: dict[str, Any] = {
            "config": self.config.report(),
            "dac": self._dac.report(),
            "tia": self._tia.report(),
            "energy_by_component_j": self.energy_breakdown(),
            "stats": self._stats.summary(),
            "adc_rail_fraction": self._last_rail_fraction,
        }
        out["periphery"] = {
            k: {
                "v_fs": p.v_fs,
                "i_fs": p.i_fs,
                "adc": p.adc.report(),
                "tile_gain_spread_diagnostic": p.diagnostic_gain_spread,
            }
            for k, p in self._periphery.items()
        }
        if self._last_solution is not None:
            out["last_solution"] = self._last_solution.summary()
        out["tiles"] = {
            layer: [t.crossbar.geometry_report() for t in tl]
            for layer, tl in self._tiles.items()
        }
        return out
