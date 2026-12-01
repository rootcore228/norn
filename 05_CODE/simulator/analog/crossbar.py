"""Crossbar geometry, weight programming and the differential split.

Orientation (contract §2)
-------------------------
``W`` is ``(N, K)`` = ``(out_features, in_features)`` and the array stores
``G[k, n] = W[n, k]``, i.e. the **transpose**.  A row carries input ``k``; a
column carries output ``n``.  Exactly one function here does that transpose
(:meth:`Crossbar.program_from_weights`); nothing else re-derives it.

Signed weights
--------------
Physical conductances are non-negative, so a signed weight is stored as a pair
of devices in two *separate columns* driven by the same row, and the difference
is taken in the readout (`CrossbarConfig.differential`).  Two alternatives were
considered and rejected:

* *Two devices in series in one column* — halves the effective conductance and
  the difference is not a current, it is a resistance difference.  Not linear.
* *Single device with an offset zero-point* — the contract's §3 rationale: it
  biases the column with a large common-mode current, which costs IR drop and
  dynamic range.  The differential pair cancels that common mode in the readout,
  which is exactly why real CIM macros use it.

The split is ``u_plus = (1 + w_norm)/2``, ``u_minus = (1 - w_norm)/2`` with
``w_norm in [-1, 1]``, so both devices sit at mid-scale for ``W = 0``.  This is
deliberate: mid-scale is where a filamentary cell has the *most* linear response
and where a common-mode drift (which affects both devices equally) cancels
exactly.  Programming ``u_plus = w_norm, u_minus = 0`` would use half the
conductance window and double the drift sensitivity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from norn.core.fixedpoint import round_half_to_even
from norn.core.rng import RngStream
from norn.core.units import VDD_ANALOG

from ..device_models.noise import NoiseConfig

__all__ = ["CrossbarConfig", "Crossbar", "SolverMode"]

SolverMode = str  # "ideal" | "physical"


@dataclass(frozen=True)
class CrossbarConfig:
    """Geometry, parasitics and readout of one crossbar tile.

    Every nonideality is a named knob with a physical default, per contract §4.

    Parameters
    ----------
    rows, cols:
        ``K`` (inputs) and ``N`` (outputs) of the tile.
    r_row, r_col:
        Resistance of one wire segment, ohm.  A segment spans one device pitch.
        For a 45 nm-class BEOL with ~50 nm pitch and ~0.2 ohm/square, a segment is
        a few ohms; 1 ohm is a conservative (low) value, which makes the IR-drop
        numbers reported here *optimistic* and therefore a lower bound on the
        problem.  Swept in `experiments/a3/run_ir_drop.py`.
    device:
        A `ReRAMDevice` / `PCMDevice`.  Kept for provenance and for
        `geometry_report`; the solver reads conductances from the programmed
        arrays, never from the model.
    r_tia:
        Transimpedance (feedback resistor), ohm.
    tia_open_loop_gain:
        Finite open-loop gain ``A_ol`` of the TIA.  The sense node is not exactly
        at 0 V: its potential is ``I_in * r_tia/(1 + A_ol)``, i.e. the amplifier
        presents an input conductance ``(1 + A_ol)/r_tia`` to the column.  This is
        the physically correct way to include finite gain without a
        badly-conditioned near-singular matrix.
    v_read:
        Nominal full-scale row drive, V.  Default `VDD_ANALOG`.
    differential:
        Two columns per output, difference taken in the readout.
    mode:
        ``"physical"`` solves the mesh; ``"ideal"`` is the control (zero wire and
        driver resistance, ideal virtual ground) that must reproduce a matmul.
    driver_resistance:
        Series resistance of the row driver / DAC output stage, ohm.  ``0`` makes
        the row input node a Dirichlet boundary.  It is *not* folded into
        ``r_row`` because it is outside the array and belongs to the driver.
    read_time_s:
        Integration window of one read.  Sets the noise bandwidth
        (``B = 1/(2 t_read)``, boxcar) and the energy (``P * t``).
    noise:
        `NoiseConfig` or ``None`` (no noise modelling).  Noise is never applied
        inside the deterministic solve; see `simulator.device_models.noise`.
    temperature_k:
        Used when ``noise`` is None but a thermal estimate is wanted.
    """

    rows: int
    cols: int
    r_row: float = 1.0
    r_col: float = 1.0
    device: Any = None
    r_tia: float = 10.0e3
    tia_open_loop_gain: float = 1.0e4
    v_read: float = VDD_ANALOG
    differential: bool = True
    mode: SolverMode = "physical"
    driver_resistance: float = 0.0
    read_time_s: float = 10.0e-9
    noise: NoiseConfig | None = None
    temperature_k: float = 300.0
    name: str = "crossbar"

    def __post_init__(self) -> None:
        if self.rows < 1 or self.cols < 1:
            raise ValueError("rows and cols must be >= 1")
        if self.r_row < 0 or self.r_col < 0:
            raise ValueError("wire resistances must be >= 0 ohm")
        if self.driver_resistance < 0:
            raise ValueError("driver resistance must be >= 0 ohm")
        if self.r_tia <= 0:
            raise ValueError("r_tia must be > 0 ohm")
        if self.tia_open_loop_gain <= 0:
            raise ValueError("tia_open_loop_gain must be > 0")
        if self.v_read <= 0:
            raise ValueError("v_read must be > 0 V")
        if self.read_time_s <= 0:
            raise ValueError("read_time_s must be > 0 s")
        if self.mode not in ("ideal", "physical"):
            raise ValueError(f"unknown solver mode {self.mode!r}")

    # ------------------------------------------------------------------ #
    @property
    def n_planes(self) -> int:
        return 2 if self.differential else 1

    @property
    def device_count(self) -> int:
        return self.rows * self.cols * self.n_planes

    @property
    def tia_input_conductance(self) -> float:
        """``(1 + A_ol)/r_tia`` — the load the column sees at virtual ground, S."""
        return (1.0 + self.tia_open_loop_gain) / self.r_tia

    @property
    def noise_bandwidth_hz(self) -> float:
        """Boxcar integration of duration ``t`` has one-sided bandwidth ``1/(2t)``."""
        return 1.0 / (2.0 * self.read_time_s)

    def replace(self, **kw: Any) -> "CrossbarConfig":
        from dataclasses import replace as _replace

        return _replace(self, **kw)


class Crossbar:
    """A programmed crossbar tile: conductance planes plus geometry.

    Internal layout of the conductance planes is ``(P, K, N)`` with
    ``P = 2`` (plus, minus) when differential, else ``1``.
    """

    def __init__(self, config: CrossbarConfig) -> None:
        self.config = config
        self._g_actual: np.ndarray | None = None
        self._g_target: np.ndarray | None = None
        self._programmed_weights: np.ndarray | None = None
        self.w_max: float = 1.0
        self.n_program_ops: int = 0

    # ------------------------------------------------------------------ #
    @property
    def shape(self) -> tuple[int, int]:
        return (self.config.rows, self.config.cols)

    @property
    def g(self) -> np.ndarray:
        """Programmed conductances, ``(P, K, N)``, siemens."""
        if self._g_actual is None:
            raise RuntimeError("crossbar has not been programmed")
        return self._g_actual

    @property
    def g_target(self) -> np.ndarray | None:
        """Noise-free, nominal conductances for the last programming, ``(P,K,N)``."""
        return self._g_target

    @property
    def programmed_weights(self) -> np.ndarray | None:
        """The ``(N, K)`` weight tensor this tile was programmed from, if any."""
        return self._programmed_weights

    # ------------------------------------------------------------------ #
    def program(self, g_plus: Any, g_minus: Any = None) -> None:
        """Set absolute conductances (siemens).

        ``g_plus`` is ``(K, N)``; ``g_minus`` is required when
        ``config.differential`` and must be ``(K, N)``.  Values must be
        non-negative and finite — there is no negative conductance in Norn.
        """
        gp = np.asarray(g_plus, dtype=np.float64)
        cfg = self.config
        if gp.shape != (cfg.rows, cfg.cols):
            raise ValueError(
                f"g_plus shape {gp.shape} != {(cfg.rows, cfg.cols)} (expected (K, N))"
            )
        planes = [gp]
        if cfg.differential:
            if g_minus is None:
                raise ValueError("differential crossbar needs g_minus")
            gm = np.asarray(g_minus, dtype=np.float64)
            if gm.shape != gp.shape:
                raise ValueError(f"g_minus shape {gm.shape} != {gp.shape}")
            planes.append(gm)
        elif g_minus is not None:
            raise ValueError("single-ended crossbar takes only g_plus")
        g = np.stack(planes, axis=0)
        if not np.all(np.isfinite(g)):
            raise ValueError("conductances must be finite")
        if np.any(g < 0.0):
            raise ValueError("conductances must be >= 0 S (signed weights are differential)")
        self._g_actual = g
        self.n_program_ops += 1

    # ------------------------------------------------------------------ #
    def program_from_weights(
        self,
        w: Any,
        bits: int = 8,
        rng: RngStream | None = None,
        *,
        verify_error: np.ndarray | None = None,
        direction: str = "auto",
    ) -> np.ndarray:
        """Program from a ``(N, K)`` weight tensor and return the realised ``(N, K)``.

        Steps, in the order the hardware performs them:

        1. transpose to ``(K, N)`` (the one sanctioned transpose),
        2. symmetric ``bits``-wide quantisation of the weight value,
        3. normalise by the tensor's own max ``|w|`` to ``w_norm in [-1, 1]``,
        4. differential split to ``u_plus, u_minus in [0, 1]``,
        5. hand each plane to the device model (quantisation to *device* levels,
           static nonlinearity, variation, optional drift),
        6. store both the realised and the noise-free target conductance.

        ``bits`` is the *weight format*; ``device.levels`` is the *device*
        capability.  Conflating them is the single most common modelling error in
        the CIM literature, so they are separate parameters here.

        ``verify_error`` is an optional ``(P, K, N)`` conductance correction from a
        program-and-verify loop (`simulator.analog.calibration`).
        """
        cfg = self.config
        w = np.asarray(w, dtype=np.float64)
        if w.ndim != 2:
            raise ValueError(f"weights must be 2-D (N, K), got shape {w.shape}")
        n_out, k_in = w.shape
        if (k_in, n_out) != (cfg.rows, cfg.cols):
            raise ValueError(
                f"weight shape {w.shape} implies a {(k_in, n_out)} tile, "
                f"config is {(cfg.rows, cfg.cols)}"
            )
        if bits < 2:
            raise ValueError("weight bits must be >= 2")

        qmax = (1 << (bits - 1)) - 1
        amax = float(np.max(np.abs(w))) if w.size else 0.0
        self.w_max = amax if amax > 0.0 else 1.0
        scale = self.w_max / qmax
        codes = np.clip(round_half_to_even(w / scale), -qmax, qmax)
        w_q = codes * scale
        w_norm = (w_q / self.w_max).T  # (K, N), in [-1, 1]

        u_plus = 0.5 * (1.0 + w_norm)
        u_minus = 0.5 * (1.0 - w_norm)

        device = cfg.device
        if device is None:
            raise RuntimeError("crossbar config has no device model to program")
        planes, targets = [], []
        for p, u in enumerate((u_plus, u_minus) if cfg.differential else (u_plus,)):
            verr = None if verify_error is None else np.asarray(verify_error)[p]
            if hasattr(device, "program"):
                try:
                    g = device.program(u, rng=rng, verify_error=verr)
                except TypeError:
                    g = device.program(u, rng=rng, direction=direction)  # PCM path
            else:  # pragma: no cover - duck-typed device without program()
                raise TypeError("device model must expose program(u, rng=...)")
            planes.append(np.asarray(g, dtype=np.float64))
            gtl = np.asarray(device.ideal_conductance(u), dtype=np.float64)
            targets.append(gtl)

        self._g_actual = np.stack(planes, axis=0)
        self._g_target = np.stack(targets, axis=0)
        self._programmed_weights = w_q
        self.n_program_ops += 1
        if not cfg.differential:
            # single-ended: the stored "weight" is G - g_min, reported for symmetry
            return (self._g_actual[0] - device.g_min).T
        return (self._g_actual[0] - self._g_actual[1]).T

    # ------------------------------------------------------------------ #
    def programmed_conductance(self) -> np.ndarray:
        """Effective differential conductance ``(K, N)`` in siemens.

        For a differential pair this is ``G+ - G-`` (a signed quantity, which is
        fine: it is not a physical conductance, it is the *effective* one the
        readout sees).  For single-ended it is ``G - g_min`` so that the zero
        point is 0 S.
        """
        g = self.g
        if self.config.differential:
            return g[0] - g[1]
        dev = self.config.device
        gmin = getattr(dev, "g_min", 0.0) if dev is not None else 0.0
        return g[0] - gmin

    def column_currents(self, v_rows: np.ndarray) -> np.ndarray:
        """Ideal (no wire R) column currents, ``(N,)``.

        This is **not** the analog path — it is only used as the *control* in
        `tests/physical/test_analog_is_not_matmul.py` to state what the ideal
        answer would be, and in preconditioner construction.  The analog path
        always goes through `simulator.analog.solver.solve_nodal`.
        """
        v = np.asarray(v_rows, dtype=np.float64).reshape(-1)
        if v.shape[0] != self.config.rows:
            raise ValueError(f"v_rows must have length {self.config.rows}")
        g = self.g
        if self.config.differential:
            return (g[0] - g[1]).T @ v
        return g[0].T @ v

    # ------------------------------------------------------------------ #
    def geometry_report(self) -> dict[str, Any]:
        cfg = self.config
        dev = cfg.device
        r_row_total = cfg.r_row * max(cfg.cols - 1, 0)
        r_col_total = cfg.r_col * cfg.rows
        out: dict[str, Any] = {
            "name": cfg.name,
            "rows_K": cfg.rows,
            "cols_N": cfg.cols,
            "n_planes": cfg.n_planes,
            "device_count": cfg.device_count,
            "nodal_unknowns_physical": cfg.rows * cfg.cols
            + cfg.n_planes * (cfg.rows + 1) * cfg.cols,
            "nodal_unknowns_ideal": 0,
            "r_row_ohm_per_seg": cfg.r_row,
            "r_col_ohm_per_seg": cfg.r_col,
            "r_row_total_ohm": r_row_total,
            "r_col_total_ohm": r_col_total,
            "r_tia_ohm": cfg.r_tia,
            "tia_open_loop_gain": cfg.tia_open_loop_gain,
            "tia_input_conductance_s": cfg.tia_input_conductance,
            "v_read_v": cfg.v_read,
            "differential": cfg.differential,
            "mode": cfg.mode,
            "driver_resistance_ohm": cfg.driver_resistance,
            "read_time_s": cfg.read_time_s,
            "noise_bandwidth_hz": cfg.noise_bandwidth_hz,
            "is_programmed": self._g_actual is not None,
            "n_program_ops": self.n_program_ops,
        }
        if dev is not None and hasattr(dev, "report"):
            out["device"] = dev.report()
        if self._g_actual is not None:
            g = self._g_actual
            out["g_mean_s"] = float(g.mean())
            out["g_max_programmed_s"] = float(g.max())
            out["g_max_sum_per_column_s"] = float(g.sum(axis=1).max(axis=0).max())
        if cfg.noise is not None:
            out["noise"] = cfg.noise.report()
        return out

    def __repr__(self) -> str:  # pragma: no cover
        cfg = self.config
        return (
            f"Crossbar({cfg.rows}x{cfg.cols}, diff={cfg.differential}, "
            f"mode={cfg.mode}, programmed={self._g_actual is not None})"
        )
