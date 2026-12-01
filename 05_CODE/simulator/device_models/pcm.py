"""Phase-change memory (PCM / GST) device model.

PCM is *not* ReRAM with different constants, and Norn does not pretend it is.
The two technologies store a conductance in different physical variables, and the
differences that matter to a CIM accelerator are these:

============================  =============================  =============================
property                      ReRAM (filament)               PCM (GST phase)
============================  =============================  =============================
state variable                filament gap / radius          amorphous fraction x
write mechanism               ion migration (SET/RESET)       melt-quench (RESET) / anneal
conduction in low-G state     residual filament              Poole-Frenkel in glass
G dynamic range               10-1000x                       100-10000x
usable intermediate levels    ~16-64                         ~4-32 (nucleation is stochastic)
SET (increase G)              gradual, voltage-threshold     gradual, long low-amplitude pulse
RESET (decrease G)            gradual, opposite polarity     ABRUPT, melt-quench -> overshoot
drift exponent nu             0.03-0.1                       0.08-0.15, larger after RESET
drift restart                 weak                           strong: each write restarts drift
endurance                     ~1e6-1e9                      ~1e8-1e9
============================  =============================  =============================

Sources: Wong et al., *Proc. IEEE* 2012 ("Phase change memory", the standard
review); Sebastian et al., *J. Appl. Phys.* 2011 (PCM drift and the
`R(t) = R0 (t/t0)^nu` law with nu ~ 0.1); Ielmini et al., *IEEE TED* 2011
(structural relaxation as the drift mechanism in both technologies); Le Gallo &
Sebastian, *IEEE TED* 2020 (PCM for CIM, asymmetric programming, drift
accumulation across reset cycles).  ReRAM constants: Woo & Kim, *IEEE TED* 2016.

Asymmetry, stated precisely
---------------------------
The conductance-versus-state response is *not* the same function in the two write
directions.  Approaching a target state from below (SET, crystallising) uses a
saturating exponential in the crystallised fraction::

    G_set(u) = g_min + (g_max - g_min) * (1 - exp(-set_gain * u))
                                    / (1 - exp(-set_gain))

Approaching from above (RESET, melt-quenching) creates an amorphous cap whose
thickness is roughly linear in pulse energy, and conductance falls as the
reciprocal of the remaining crystalline cross-section::

    G_reset(u) = g_min + (g_max - g_min) / (1 + reset_gain * (1 - u))

Evaluated at the same nominal ``u`` these differ by up to ``hysteresis`` — the
programming loop is hysteretic.  A program-and-verify loop removes most of it; an
open-loop write (what a one-shot CIM write is) does not.  That asymmetry is the
single largest accuracy difference between PCM and ReRAM at matched bit precision
in `experiments/a3/run_technology_compare.py`.

Accumulation
------------
Repeated RESET cycles progressively increase the amorphous volume (incomplete
re-crystallisation), so the conductance ceiling *falls* cycle by cycle::

    ceiling(n_resets) = g_min + (g_max - g_min) * (1 + accumulation)**(-n_resets)

This is the "drift accumulation" reported by Le Gallo & Sebastian 2020 and is
modelled with an explicit `reset_cycles` counter.  It is monotone and slow; the
model reports the effective ceiling so an experiment can show the lifetime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from norn.core.rng import RngStream
from norn.core.units import T_AMBIENT

__all__ = ["PCMDevice"]

WriteDirection = Literal["set", "reset", "auto"]


@dataclass
class PCMDevice:
    """Phase-change cell with asymmetric programming, drift and accumulation.

    The dataclass is mutable only in ``reset_cycles`` (the wear counter).  Every
    other field is a physical parameter and is treated as fixed after
    construction; the model therefore has no hidden state beyond the wear counter
    and an optional cached last-programmed conductance used by the ``auto``
    write direction.
    """

    g_min: float = 1.0e-6
    g_max: float = 200.0e-6
    levels: int = 8
    sigma_rel: float = 0.0
    sigma_abs: float = 0.0
    #: SET-path exponential gain (larger = more compressive at low u).
    set_gain: float = 6.0
    #: RESET-path reciprocal gain (larger = more abrupt near u=1).
    reset_gain: float = 8.0
    #: Residual hysteresis when a target is approached from the reset side.
    hysteresis: float = 0.12
    #: Fractional ceiling loss per RESET cycle.
    accumulation: float = 2.0e-4
    drift_nu: float = 0.12
    drift_nu_spread: float = 0.25
    drift_t0: float = 1.0e-6  # drift laws in PCM are quoted from ~1 us after write
    temperature_k: float = T_AMBIENT
    name: str = "pcm"
    reset_cycles: int = 0
    _last_g: np.ndarray | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not (self.g_min > 0.0):
            raise ValueError("g_min must be > 0 S")
        if not (self.g_max > self.g_min):
            raise ValueError("g_max must exceed g_min")
        if self.levels < 2:
            raise ValueError("levels must be >= 2")
        if self.sigma_rel < 0 or self.sigma_abs < 0:
            raise ValueError("variation sigmas must be >= 0")
        if self.set_gain <= 0 or self.reset_gain <= 0:
            raise ValueError("set_gain/reset_gain must be > 0")
        if not (0.0 <= self.hysteresis < 1.0):
            raise ValueError("hysteresis must be in [0, 1)")
        if self.accumulation < 0:
            raise ValueError("accumulation must be >= 0")
        if self.drift_nu < 0 or self.drift_nu_spread < 0:
            raise ValueError("drift parameters must be >= 0")

    # ------------------------------------------------------------------ #
    @property
    def dynamic_range(self) -> float:
        return self.g_max / self.g_min

    def ceiling(self) -> float:
        """Current high-conductance ceiling after ``reset_cycles`` RESETs."""
        return self.g_min + (self.g_max - self.g_min) * (1.0 + self.accumulation) ** (
            -self.reset_cycles
        )

    def quantize_state(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64)
        q = np.clip(u, 0.0, 1.0) * (self.levels - 1)
        return np.rint(q) / (self.levels - 1)

    # ------------------------------------------------------------------ #
    # Asymmetric static maps
    # ------------------------------------------------------------------ #
    def set_map(self, u: np.ndarray) -> np.ndarray:
        """Normalised conductance when a cell is crystallised up to ``u``."""
        u = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
        k = self.set_gain
        return (1.0 - np.exp(-k * u)) / (1.0 - np.exp(-k))

    def reset_map(self, u: np.ndarray) -> np.ndarray:
        """Normalised conductance when a cell is melt-quenched down to ``u``."""
        u = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
        return 1.0 / (1.0 + self.reset_gain * (1.0 - u))

    def ideal_conductance(self, u: np.ndarray, direction: WriteDirection = "auto") -> np.ndarray:
        """Noise-free conductance for nominal state ``u`` and write direction.

        ``auto`` picks the *worse* (reset-side) branch, which is what an open-loop
        write that always overshoots and comes back does.  A calibrated
        program-and-verify loop should be configured with ``direction="set"``
        because verify loops converge monotonically from below.
        """
        u = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
        if direction == "set":
            shape = self.set_map(u)
        elif direction == "reset":
            shape = self.reset_map(u)
            shape = shape * (1.0 - self.hysteresis)
        else:  # auto: midpoint between the two branches, biased to reset side
            lo = self.set_map(u)
            hi = self.reset_map(u) * (1.0 - self.hysteresis)
            shape = 0.5 * (lo + hi)
        return self.g_min + (self.ceiling() - self.g_min) * shape

    # ------------------------------------------------------------------ #
    # Drift
    # ------------------------------------------------------------------ #
    def drift_factor(
        self, t_read: float, shape: tuple[int, ...] = (), rng: RngStream | None = None
    ) -> np.ndarray:
        """``(t/t0)**(-nu)`` with a per-device ``nu``.

        PCM drift is larger than ReRAM's and its spread is larger (nucleation
        statistics vary per cell), so this term is the dominant
        non-calibratable error for PCM.
        """
        if self.drift_nu <= 0.0:
            return np.ones(shape, dtype=np.float64)
        ratio = max(float(t_read) / self.drift_t0, 1.0)
        if self.drift_nu_spread > 0.0:
            if rng is None:
                raise ValueError(
                    "PCM drift_nu_spread > 0 requires an explicit RngStream"
                )
            nu = self.drift_nu * (1.0 + self.drift_nu_spread * rng.normal(size=shape))
        else:
            nu = np.full(shape, self.drift_nu, dtype=np.float64)
        return ratio ** (-np.maximum(nu, 1e-9))

    # ------------------------------------------------------------------ #
    def program(
        self,
        w_norm: Any,
        rng: RngStream | None = None,
        t_read: float | None = None,
        direction: WriteDirection = "auto",
    ) -> np.ndarray:
        """Program normalised targets in [0, 1] and return conductances (S).

        A RESET-branch write also increments the wear counter, because the
        accumulation model is defined per RESET event.
        """
        u = self.quantize_state(np.asarray(w_norm, dtype=np.float64))
        if direction in ("reset", "auto"):
            self.reset_cycles += 1
        g = self.ideal_conductance(u, direction)
        if self.sigma_rel > 0.0 or self.sigma_abs > 0.0:
            if rng is None:
                raise ValueError(
                    "variant PCM device requires an explicit RngStream; "
                    "Norn forbids the global numpy RNG"
                )
            if self.sigma_rel > 0.0:
                g = g * (1.0 + self.sigma_rel * rng.normal(size=g.shape))
            if self.sigma_abs > 0.0:
                g = g + self.sigma_abs * rng.normal(size=g.shape)
        g = np.maximum(g, 0.0)
        self._last_g = g.copy()
        if t_read is not None:
            g = g * self.drift_factor(t_read, g.shape, rng)
        return g

    def report(self) -> dict[str, Any]:
        return {
            "kind": self.name,
            "g_min_s": self.g_min,
            "g_max_s": self.g_max,
            "ceiling_s": self.ceiling(),
            "dynamic_range": self.dynamic_range,
            "levels": self.levels,
            "sigma_rel": self.sigma_rel,
            "set_gain": self.set_gain,
            "reset_gain": self.reset_gain,
            "hysteresis": self.hysteresis,
            "accumulation_per_reset": self.accumulation,
            "reset_cycles": self.reset_cycles,
            "drift_nu": self.drift_nu,
            "drift_nu_spread": self.drift_nu_spread,
            "drift_t0_s": self.drift_t0,
        }
