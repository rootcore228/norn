"""Noise sources in the crossbar read path, and how they are applied.

Four physically distinct mechanisms are modelled, each with a knob that can be
switched off so an ablation can name exactly which physics was active:

1. **Johnson-Nyquist thermal noise of the device.**  Every conductance ``G`` is a
   resistor ``R = 1/G`` and therefore carries a one-sided current-noise PSD

       S_I(f) = 4 k T G     [A^2/Hz]

   (Nyquist 1928; fluctuation-dissipation theorem).  This is the form for a
   *diffusive* conductor, i.e. one longer than the electron mean free path, which
   is the right description of a filamentary oxide cell in its low-resistance
   state.  Integrated over the effective noise bandwidth ``B``:
   ``var = 4 k T G B``.  It **grows** with conductance, so buying dynamic range by
   lowering the cell resistance also raises the noise floor — a real design
   tension, quantified in `experiments/a3/run_noise_drift.py`.

2. **1/f (flicker) noise.**  Hooge's empirical law, ``S_I/I^2 = alpha_H/(N f)``
   (Hooge 1969); in ReRAM the low-frequency noise is dominated by filament
   fluctuations (Ambrogio et al., *IEEE TED* 2014).  Instead of inventing
   ``alpha_H`` and ``N``, Norn parameterises it by the **corner frequency**
   ``f_c``, defined as the frequency where the 1/f PSD equals the thermal PSD of
   the same device:

       S_flicker(f) = 4 k T G * f_c / f

   Integrated over ``[f_lo, f_hi]``:  ``var = 4 k T G f_c ln(f_hi/f_lo)``.
   Measured corners for HfO2 1T1R cells are 1-30 kHz (Ambrogio 2014);
   ``f_c = 10 kHz`` is the default.  ``f_c = 0`` removes the term exactly.

3. **Shot noise.**  Only present when conduction is barrier-limited rather than
   diffusive (a thin filament, a tunnelling gap):  ``S_I = 2 q I F`` with Fano
   factor ``F <= 1``.  For a diffusive metal F -> 0 (Landauer: the thermal
   expression already contains the partition noise), so the default is
   ``fano = 0.0`` — *off*, honestly, not because it is small in every device but
   because whether it matters is a property of the filament we do not claim to
   know.  Setting ``fano = 0.5`` gives the suppressed-filament case and the knob
   is available for a sensitivity check.

4. **Read-path noise floor.**  The sense chain (column switch, TIA input pair,
   reference buffer) contributes an additive white current noise referred to the
   device node.  It is not a property of the cell and does not scale with ``G``.
   It is a single RMS parameter ``read_noise_a``.

Superposition, not a re-solve per sample
---------------------------------------
Each device is a noiseless conductance in parallel with a current source.  The
low-field network is **linear**, so the response to ``(b_det + b_noise)`` is the
sum of the responses:

    A (v_det + v_noise) = b_det + b_noise   =>   v_noise = A^{-1} b_noise.

`simulator.analog.solver` does one deterministic solve and then uses the *same*
sparse factorisation to build the exact linear map from device noise currents to
column currents (`column_noise_gain`).  This is not an approximation; it is the
superposition principle of a linear network, and
`tests/physical/test_noise.py` validates it against brute-force re-solves of
``A v = b + b_noise`` for identical noise realisations.

The one modelling choice inside that exactness is that the signal-dependent noise
amplitudes (1/f, shot) are evaluated at the *deterministic* device current,
dropping the second-order term where noise modulates the noise amplitude.  That
term is O(sigma_noise / I_det) ~ 1e-5 for the operating points we run; it is
stated here rather than hidden.  White terms need no such choice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from norn.core.rng import RngStream
from norn.core.units import K_B, Q_E, T_AMBIENT

__all__ = ["NoiseConfig", "device_noise_variance", "sample_device_noise"]


@dataclass(frozen=True)
class NoiseConfig:
    """Bandwidth, temperature and noise-floor parameters of the read path.

    Parameters
    ----------
    temperature_k:
        Physical temperature, K.
    bandwidth_hz:
        Effective one-sided noise bandwidth of the read channel, Hz.  A 1 MHz
        read corresponds to a ~1 us integration; in a real design the TIA
        settling time sets it (``B ~ 1/(4 tau)``, see `simulator.analog.tia`).
    f_lo_hz, f_hi_hz:
        Integration limits for the 1/f term.  ``f_lo`` comes from the longest
        observation interval (the refresh period), ``f_hi`` from the bandwidth.
    flicker_corner_hz:
        Corner frequency where the 1/f PSD equals the thermal PSD.  ``0`` disables.
    fano:
        Shot-noise Fano factor in ``[0, 1]``.  ``0`` disables (diffusive
        conductor); ``1`` is full Poisson shot noise.
    read_noise_a:
        RMS additive read-path current noise per device, A.  ``0`` disables.
    """

    temperature_k: float = T_AMBIENT
    bandwidth_hz: float = 1.0e6
    f_lo_hz: float = 1.0
    f_hi_hz: float = 1.0e6
    flicker_corner_hz: float = 10.0e3
    fano: float = 0.0
    read_noise_a: float = 0.0

    def __post_init__(self) -> None:
        if self.temperature_k <= 0:
            raise ValueError("temperature must be > 0 K")
        if self.bandwidth_hz <= 0:
            raise ValueError("bandwidth must be > 0 Hz")
        if self.flicker_corner_hz < 0:
            raise ValueError("flicker corner must be >= 0 Hz")
        if not (0.0 <= self.fano <= 1.0):
            raise ValueError("fano must be in [0, 1]")
        if self.read_noise_a < 0:
            raise ValueError("read noise must be >= 0 A")
        if self.flicker_corner_hz > 0 and not (0 < self.f_lo_hz < self.f_hi_hz):
            raise ValueError("need 0 < f_lo < f_hi for the 1/f integral")

    # ------------------------------------------------------------------ #
    @property
    def thermal_variance_per_siemens(self) -> float:
        """``4 k T B``: multiply by ``G`` for the thermal current variance."""
        return 4.0 * K_B * self.temperature_k * self.bandwidth_hz

    @property
    def flicker_log_span(self) -> float:
        if self.flicker_corner_hz <= 0:
            return 0.0
        return float(np.log(self.f_hi_hz / self.f_lo_hz))

    # ------------------------------------------------------------------ #
    def thermal_variance(self, g: np.ndarray) -> np.ndarray:
        """``4 k T G B``, A²."""
        return self.thermal_variance_per_siemens * np.asarray(g, dtype=np.float64)

    def flicker_variance(self, g: np.ndarray) -> np.ndarray:
        """``4 k T G f_c ln(f_hi/f_lo)``, A².  Independent of signal level."""
        if self.flicker_corner_hz <= 0:
            return np.zeros_like(np.asarray(g, dtype=np.float64))
        return (
            self.thermal_variance_per_siemens
            * self.flicker_corner_hz
            * self.flicker_log_span
            * np.asarray(g, dtype=np.float64)
        )

    def shot_variance(self, i_det: np.ndarray) -> np.ndarray:
        """``2 q F I B``, A².  Zero unless ``fano > 0``."""
        if self.fano <= 0.0:
            return np.zeros_like(np.asarray(i_det, dtype=np.float64))
        return 2.0 * Q_E * self.fano * np.abs(np.asarray(i_det, dtype=np.float64)) * self.bandwidth_hz

    def variance(self, g: np.ndarray, i_det: np.ndarray | None = None) -> np.ndarray:
        """Total current-noise variance per device, A²."""
        g = np.asarray(g, dtype=np.float64)
        out = self.thermal_variance(g) + self.flicker_variance(g) + self.read_noise_a**2
        if self.fano > 0.0:
            i = np.zeros_like(g) if i_det is None else np.asarray(i_det, dtype=np.float64)
            out = out + self.shot_variance(i)
        return out

    def sigma(self, g: np.ndarray, i_det: np.ndarray | None = None) -> np.ndarray:
        return np.sqrt(np.maximum(self.variance(g, i_det), 0.0))

    def sample(
        self,
        g: np.ndarray,
        i_det: np.ndarray | None,
        rng: RngStream,
        shape: tuple[int, ...] | None = None,
    ) -> np.ndarray:
        """Draw one realisation of total device current noise, A."""
        g = np.asarray(g, dtype=np.float64)
        shp = shape if shape is not None else g.shape
        i = None if i_det is None else np.asarray(i_det, dtype=np.float64)
        return self.sigma(g, i) * rng.normal(size=shp)

    def report(self) -> dict[str, Any]:
        return {
            "temperature_k": self.temperature_k,
            "bandwidth_hz": self.bandwidth_hz,
            "f_lo_hz": self.f_lo_hz,
            "f_hi_hz": self.f_hi_hz,
            "flicker_corner_hz": self.flicker_corner_hz,
            "fano": self.fano,
            "read_noise_a": self.read_noise_a,
            "thermal_var_per_siemens_a2": self.thermal_variance_per_siemens,
        }


def device_noise_variance(
    g: np.ndarray,
    i_det: np.ndarray | None = None,
    noise: NoiseConfig | None = None,
) -> np.ndarray:
    """Functional form of :meth:`NoiseConfig.variance` (convenience)."""
    cfg = noise if noise is not None else NoiseConfig()
    return cfg.variance(g, i_det)


def sample_device_noise(
    g: np.ndarray,
    i_det: np.ndarray | None,
    rng: RngStream,
    noise: NoiseConfig | None = None,
) -> np.ndarray:
    """Functional form of :meth:`NoiseConfig.sample` (convenience)."""
    cfg = noise if noise is not None else NoiseConfig()
    return cfg.sample(g, i_det, rng)
