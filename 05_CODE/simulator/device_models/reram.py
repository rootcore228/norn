"""Resistive-RAM (ReRAM / valence-change memristor) device model.

Physical picture
----------------
A filamentary HfO2/OxRAM cell is a metal-insulator-metal stack whose conductance
is set by the geometry of a conductive filament bridging the oxide.  In the
low-field read regime (|V| << the ~0.5 V SET/RESET threshold) the cell is a
linear resistor to good approximation, which is exactly the regime a CIM array
reads in: `norn.core.units.VDD_ANALOG` is 0.2 V.

Model hierarchy (each knob is named, defaulted, and independently testable):

1. **Programmable range.**  ``G in [g_min, g_max]``.  ``g_min`` is the residual
   filament / leakage conductance, ``g_max`` the fully formed filament.  The
   dynamic range ``g_max/g_min`` of a real HfO2 cell is 10-1000; the *useful*
   range for CIM is much smaller because high conductance means high IR drop and
   high read current (see `docs/electrical_models.md` §IR drop).

2. **Finite programming levels.**  A write is a stochastic filament-formation
   event, not an analogue deposit, so ``levels`` is a real hardware parameter.
   ``u`` is quantised to ``levels`` uniform steps *before* the nonlinearity map.

3. **Static programming nonlinearity.**  The conductance response to the
   programmed state is compressive, not linear: the filament gap ``d`` controls
   ``G ~ exp(-d/d0)``, and identical write pulses move ``d`` by nearly constant
   increments, so ``G`` is exponential in the applied pulse count.  A power law is
   the standard phenomenological fit (Woo & Kim, *IEEE TED* 2016, "Resistive
   memory..." §II; Kim et al., *Nanotechnology* 2015).  We write::

       G_ideal(u) = g_min + (g_max - g_min) * u**nonlinearity

   ``nonlinearity > 1`` compresses the low-conductance end (the long SET tail);
   ``nonlinearity < 1`` compresses the high end.  ``nonlinearity == 1`` is the
   ideal-linear cell the contract's §4 formula describes.  This map is *static*:
   the same ``u`` always gives the same ``G_ideal``, which is what makes it
   calibratable (see `simulator/analog/calibration.py`).

4. **Variation.**  Contract §4::

       G_dev = G_ideal * (1 + eps_rel) + eps_abs,   eps_rel ~ N(0, sigma_rel)

   ``sigma_rel`` is the *total* relative variation (device-to-device spread plus
   cycle-to-cycle noise).  Both are modelled with one draw because a CIM read
   sees their sum; the drift test uses a per-device exponent spread instead
   (`drift_nu_spread`), which is the term that cannot be calibrated away.

5. **Drift.**  Structural relaxation: after programming, oxygen vacancies
   re-arrange and the filament partially dissolves, so the conductance decays as
   a power law::

       G(t) = G0 * (t/t0)**(-nu),    nu ~ 0.03..0.1 for HfO2

   (Ielmini, *IEEE TED* 2011; Ambrogio et al., *IEEE TED* 2014 measured
   nu = 0.05-0.1 for HfO2 1T1R; P. Huang et al., *IEEE TED* 2013).  ``t0`` is the
   time at which the programmed conductance is defined (end of the write pulse).
   The law is only defined for ``t >= t0`` and we clamp there, so conductance is
   non-increasing with time.

   **Why drift matters and when it does not:** a uniform ``nu`` across devices is
   a pure common-mode gain error and is removed by any per-layer read-side gain
   calibration.  Only the *spread* of ``nu`` (`drift_nu_spread`) leaves a
   device-dependent error.  `tests/physical/test_drift.py` demonstrates both
   numbers, because reporting "drift costs 3%" without saying that 99% of it is a
   calibratable gain would be misleading.

All randomness comes from an explicit `norn.core.rng.RngStream`; a model with
``sigma > 0`` and no stream raises rather than silently using a global RNG.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from norn.core.rng import RngStream
from norn.core.units import T_AMBIENT

__all__ = ["ReRAMDevice"]


@dataclass(frozen=True)
class ReRAMDevice:
    """A filamentary ReRAM cell in the low-field linear read regime.

    Parameters
    ----------
    g_min, g_max:
        Programmable conductance window, siemens.  Defaults describe a
        low-current HfO2 cell sized for CIM (R_on = 100 kOhm, R_off = 2 MOhm),
        i.e. a ~20x dynamic range.  Higher-conductance cells exist but their IR
        drop kills large arrays (measured in experiments/a3).
    levels:
        Number of distinct programmable conductances.  ``levels=2**bits`` matches
        a ``bits``-wide weight code; an 8-bit weight needs 256 levels, which no
        ReRAM cell delivers, and the resulting mismatch is a measured result.
    sigma_rel:
        Total relative programming error (device-to-device + cycle-to-cycle), 1-sigma.
    sigma_abs:
        Additive programming error, siemens, applied after the relative term
        (contract §4).
    nonlinearity:
        Static programming-map exponent, see module docstring.
    drift_nu:
        Median drift exponent.
    drift_nu_spread:
        Relative 1-sigma spread of the drift exponent across devices.  This is
        the part of drift that calibration cannot remove.
    drift_t0:
        Reference time of the drift law, seconds.
    temperature_k:
        Used by the Johnson noise model and by the (weak) temperature
        coefficient of ``g_min`` (leakage path).
    """

    g_min: float = 0.5e-6
    g_max: float = 10.0e-6
    levels: int = 16
    sigma_rel: float = 0.0
    sigma_abs: float = 0.0
    nonlinearity: float = 1.0
    drift_nu: float = 0.0
    drift_nu_spread: float = 0.0
    drift_t0: float = 1.0
    temperature_k: float = T_AMBIENT
    name: str = "reram"

    def __post_init__(self) -> None:
        if not (self.g_min > 0.0):
            raise ValueError(f"g_min must be > 0 S (got {self.g_min})")
        if not (self.g_max > self.g_min):
            raise ValueError(f"g_max ({self.g_max}) must exceed g_min ({self.g_min})")
        if self.levels < 2:
            raise ValueError("levels must be >= 2")
        if self.sigma_rel < 0 or self.sigma_abs < 0:
            raise ValueError("variation sigmas must be >= 0")
        if self.nonlinearity <= 0:
            raise ValueError("nonlinearity exponent must be > 0")
        if self.drift_nu < 0 or self.drift_nu_spread < 0:
            raise ValueError("drift parameters must be >= 0")
        if self.drift_t0 <= 0:
            raise ValueError("drift_t0 must be > 0 s")

    # ------------------------------------------------------------------ #
    # Static characteristics
    # ------------------------------------------------------------------ #
    @property
    def dynamic_range(self) -> float:
        """``g_max / g_min``."""
        return self.g_max / self.g_min

    @property
    def g_mid(self) -> float:
        """Balanced-differential common-mode conductance (arithmetic midpoint)."""
        return 0.5 * (self.g_min + self.g_max)

    def conductance_step(self) -> float:
        """Smallest resolvable conductance increment, siemens."""
        return (self.g_max - self.g_min) / (self.levels - 1)

    def quantize_state(self, u: np.ndarray) -> np.ndarray:
        """Quantise a normalised programming state to the ``levels`` grid."""
        u = np.asarray(u, dtype=np.float64)
        q = np.clip(u, 0.0, 1.0) * (self.levels - 1)
        return np.rint(q) / (self.levels - 1)

    def state_map(self, u: np.ndarray) -> np.ndarray:
        """Normalised-state -> normalised-conductance static map ``u**nl``."""
        return np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0) ** self.nonlinearity

    def ideal_conductance(self, u: np.ndarray) -> np.ndarray:
        """Noise-free, un-drifted conductance for normalised state ``u``."""
        return self.g_min + (self.g_max - self.g_min) * self.state_map(u)

    def state_from_conductance(self, g: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`ideal_conductance` (the ideal target state)."""
        x = (np.asarray(g, dtype=np.float64) - self.g_min) / (self.g_max - self.g_min)
        return np.clip(x, 0.0, 1.0) ** (1.0 / self.nonlinearity)

    # ------------------------------------------------------------------ #
    # Drift
    # ------------------------------------------------------------------ #
    def drift_factor(
        self, t_read: float, shape: tuple[int, ...] = (), rng: RngStream | None = None
    ) -> np.ndarray:
        """Multiplicative conductance factor ``(t/t0)**(-nu)``.

        ``nu`` is per-device when ``drift_nu_spread > 0``, in which case an RNG
        stream is required.  The ratio is clamped at 1 so the factor never
        exceeds 1 (the law is only physical for ``t >= t0``).
        """
        if self.drift_nu <= 0.0:
            return np.ones(shape, dtype=np.float64)
        ratio = max(float(t_read) / self.drift_t0, 1.0)
        if self.drift_nu_spread > 0.0:
            if rng is None:
                raise ValueError(
                    "drift_nu_spread > 0 requires an explicit RngStream "
                    "(Norn forbids the global numpy RNG)"
                )
            nu = self.drift_nu * (1.0 + self.drift_nu_spread * rng.normal(size=shape))
        else:
            nu = np.full(shape, self.drift_nu, dtype=np.float64)
        return ratio ** (-nu)

    # ------------------------------------------------------------------ #
    # Programming
    # ------------------------------------------------------------------ #
    def _need_rng(self, rng: RngStream | None) -> RngStream:
        if self.sigma_rel > 0.0 or self.sigma_abs > 0.0:
            if rng is None:
                raise ValueError(
                    "variant device (sigma_rel/sigma_abs > 0) requires an explicit "
                    "RngStream; Norn forbids the global numpy RNG"
                )
            return rng
        if rng is None:
            return RngStream(0, "noop")  # never drawn from
        return rng

    def program(
        self,
        w_norm: Any,
        rng: RngStream | None = None,
        t_read: float | None = None,
        *,
        verify_error: Any = None,
    ) -> np.ndarray:
        """Map normalised states ``u in [0, 1]`` to physical conductances (S).

        Pipeline: clip -> quantise to ``levels`` -> static nonlinearity ->
        multiplicative + additive variation -> drift.

        ``verify_error`` optionally supplies a per-device *conductance-domain*
        correction (siemens) produced by a program-and-verify loop
        (`simulator.analog.calibration`); it is added after variation and before
        drift, which is where a closed-loop write actually acts.
        """
        u = np.asarray(w_norm, dtype=np.float64)
        rng = self._need_rng(rng)
        g = self.ideal_conductance(self.quantize_state(u))
        if self.sigma_rel > 0.0:
            g = g * (1.0 + self.sigma_rel * rng.normal(size=g.shape))
        if self.sigma_abs > 0.0:
            g = g + self.sigma_abs * rng.normal(size=g.shape)
        if verify_error is not None:
            g = g + np.asarray(verify_error, dtype=np.float64)
        g = np.maximum(g, 0.0)
        if t_read is not None:
            g = g * self.drift_factor(t_read, g.shape, rng)
        return g

    # ------------------------------------------------------------------ #
    def report(self) -> dict[str, Any]:
        return {
            "kind": self.name,
            "g_min_s": self.g_min,
            "g_max_s": self.g_max,
            "dynamic_range": self.dynamic_range,
            "levels": self.levels,
            "conductance_step_s": self.conductance_step(),
            "sigma_rel": self.sigma_rel,
            "sigma_abs_s": self.sigma_abs,
            "nonlinearity": self.nonlinearity,
            "drift_nu": self.drift_nu,
            "drift_nu_spread": self.drift_nu_spread,
            "drift_t0_s": self.drift_t0,
            "temperature_k": self.temperature_k,
        }
