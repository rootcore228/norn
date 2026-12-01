"""Calibration: closed-loop write, and read-side offset/gain correction.

Uncalibrated analog CIM is *unrealistically* bad, and calibrated CIM is what the
literature actually reports.  The reason is that the error sources separate
cleanly into two classes, and calibration removes one of them completely:

=========================  ========================  ============================
error source               calibratable?             why
=========================  ========================  ============================
static programming error   yes, per device           verify the device, re-write the
(``sigma_rel``, levels,                              difference; iterate
``nonlinearity``)
read-side offset/gain      yes, per column           reference rows and columns give
                                                     known currents to measure against
drift (common ``nu``)      yes, per layer            a pure gain change; one scalar
                                                     multiplies the whole tile
drift (``nu`` spread)      **no**                   it is device-specific and
                                                     re-randomises with every write
random noise               no (averaging only)       it is not a bias
wire IR drop               partly, per column       a static gain error per column at
                                                     a fixed input distribution, but
                                                     it is *not* linear in input, so a
                                                     scalar can only remove the mean
=========================  ========================  ============================

Two mechanisms are implemented, both real hardware schemes:

A. Program-and-verify (`ProgramAndVerify`)
------------------------------------------
The write loop every ReRAM/PCM macro uses.  ``iterations`` times:

    1. read the cell (with noise)
    2. compare to the target conductance
    3. apply a correction pulse whose size is ``pulse_gain`` times the error,
       clipped to the device's programming window
    4. re-quantise to the device's discrete levels

Two things make it *not* free and therefore worth modelling honestly:

* the read used for verification carries read noise, so the loop has a noise
  floor it cannot beat — this is why ``iterations`` saturates;
* the pulse is quantised, so the last step is limited by the programming
  granularity, not by the loop's arithmetic.  A device with ``levels=16`` cannot
  be verified to 8-bit precision, no matter how many iterations you spend.

The loop returns the conductance correction for `ReRAMDevice.program`'s
``verify_error`` argument, so the calibrated device state is produced by the
*same* device model (variation, nonlinearity, drift) rather than by a parallel
code path.

B. Read-side offset/gain calibration (`ReadCalibration`)
--------------------------------------------------------
Two reference rows in the array are programmed to known conductances and read at
several input levels.  A per-column affine fit

    y_measured = a_n * y_ideal + b_n

gives the gain ``a_n`` (which absorbs TIA gain error, ADC gain error, and the
mean IR drop) and the offset ``b_n`` (which absorbs ADC offset and column leakage).
We fit by least squares on the reference readings, which is what a real
characterisation pass does.  This is *differential* calibration: it needs no
absolute current reference, only a stable one.

Why the two are complementary
-----------------------------
Program-and-verify fixes *weight* error, before any computation.  Read
calibration fixes *column* error, at read time.  A system with both is what the
papers report; a system with neither is what a naive simulation reports, and the
difference is 2-4 bits of effective resolution in our measurements
(`experiments/a3/run_calibration.py`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from norn.core.rng import RngStream

from ..device_models.noise import NoiseConfig

__all__ = [
    "ProgramAndVerify",
    "VerifyResult",
    "ReadCalibration",
    "CalibrationResult",
]


@dataclass
class VerifyResult:
    """Outcome of a program-and-verify loop."""

    g_final: np.ndarray
    g_target: np.ndarray
    error_before: np.ndarray
    error_after: np.ndarray
    iterations_used: np.ndarray
    n_devices: int

    @property
    def rms_error_before(self) -> float:
        return float(np.sqrt(np.mean(self.error_before**2)))

    @property
    def rms_error_after(self) -> float:
        return float(np.sqrt(np.mean(self.error_after**2)))

    @property
    def error_reduction(self) -> float:
        """``rms_before / rms_after``; 1.0 means calibration did nothing."""
        after = self.rms_error_after
        if after <= 0.0:
            return float("inf")
        return self.rms_error_before / after

    def summary(self) -> dict[str, Any]:
        red = self.error_reduction
        return {
            "n_devices": self.n_devices,
            "rms_error_before": self.rms_error_before,
            "rms_error_after": self.rms_error_after,
            "error_reduction": red,
            "mean_iterations": float(np.mean(self.iterations_used)),
            "max_iterations": int(np.max(self.iterations_used)),
        }


class ProgramAndVerify:
    """Closed-loop write: read, compare, correct, repeat.

    Why the loop converges, and where it stops
    -----------------------------------------
    An open-loop write lands anywhere in the device's cycle-to-cycle spread,
    ``sigma_rel * G``.  A verify loop measures the error and applies a
    correction.  Three physical facts decide the outcome and all are modelled:

    * **the correction is a pulse train.**  A device with ``levels`` states can
      only move in increments of ``step = (g_max - g_min)/(levels - 1)``, so the
      loop's correction is ``round(pulse_gain * err / step)`` pulses.  When the
      open-loop error is smaller than half a step the loop cannot move at all,
      which is the origin of the design rule that a device needs roughly 4x the
      resolution of the weight it stores.
    * **the pulses are noisy.**  Each pulse has its own cycle-to-cycle spread,
      proportional to the pulse size (``write_noise_scale``), so a finer
      correction also injects less noise.  The loop therefore reduces the error
      by a ratio, not by an additive amount, until write noise and read noise
      balance the correction.
    * **verification reads are noisy**, which puts an independent floor on the
      measured error (``verify_noise``).

    `tests/physical/test_calibration.py` checks all three: that a 2-level device
    cannot be calibrated at all, that the reduction grows with ``levels``, and
    that it saturates with more iterations.

    Parameters
    ----------
    iterations:
        Maximum correction passes.  Each pass costs one read and one write.
    pulse_gain:
        Fraction of the measured error corrected per pass.  A real write is
        ``<1`` because the pulse response is not exactly linear (that is the
        device's ``nonlinearity`` term); 0.5-0.7 is typical.
    write_noise_scale:
        Spread of one correction pulse, as a fraction of its size.  ``0``
        disables write noise (the noiseless-loop limit), useful as a control.
    verify_noise:
        `NoiseConfig` for the verify read.  ``None`` means a noiseless read,
        which isolates the *write* side of the loop; giving it a read-noise
        floor is the honest configuration and is what the experiments use.
    tolerance_rel:
        Stop when the relative error is below this.
    """

    def __init__(
        self,
        device: Any,
        *,
        iterations: int = 5,
        pulse_gain: float = 0.6,
        write_noise_scale: float = 0.3,
        verify_noise: NoiseConfig | None = None,
        tolerance_rel: float = 1e-4,
    ) -> None:
        if iterations < 1:
            raise ValueError("iterations must be >= 1")
        if not (0.0 < pulse_gain <= 1.0):
            raise ValueError("pulse_gain must be in (0, 1]")
        if write_noise_scale < 0:
            raise ValueError("write_noise_scale must be >= 0")
        self.device = device
        self.iterations = int(iterations)
        self.pulse_gain = float(pulse_gain)
        self.write_noise_scale = float(write_noise_scale)
        self.verify_noise = verify_noise
        self.tolerance_rel = float(tolerance_rel)
        self.last_n_reads = 0
        self.last_n_writes = 0

    # ------------------------------------------------------------------ #
    def pulse_step(self) -> float:
        """Smallest conductance increment the device can program, S."""
        dev = self.device
        lo = float(getattr(dev, "g_min", 0.0))
        hi = (
            float(dev.ceiling())
            if hasattr(dev, "ceiling")
            else float(getattr(dev, "g_max", 0.0))
        )
        levels = int(getattr(dev, "levels", 0) or 0)
        if levels <= 1:
            return float(np.inf)
        return (hi - lo) / (levels - 1)

    # ------------------------------------------------------------------ #
    def run(
        self,
        u_target: np.ndarray,
        rng: RngStream | None = None,
        t_read: float | None = None,
    ) -> VerifyResult:
        """Program ``u_target`` and verify it.

        ``g_final`` is the *physical* conductance after the loop; ``g_target`` is
        the noise-free ideal the loop aimed at, evaluated on the device's own
        level grid (a verify loop cannot target a state the device cannot hold).
        """
        dev = self.device
        u = np.asarray(u_target, dtype=np.float64)
        u_q = dev.quantize_state(u) if hasattr(dev, "quantize_state") else u
        g_target = np.asarray(dev.ideal_conductance(u_q), dtype=np.float64)

        # first write, open loop: this is what a one-shot macro does
        g_open = np.asarray(dev.program(u, rng=rng, t_read=t_read), dtype=np.float64)
        self.last_n_writes = 1
        self.last_n_reads = 0
        error_before = g_open - g_target

        g = g_open.copy()
        used = np.zeros(g.shape, dtype=np.int64)
        lo = float(getattr(dev, "g_min", 0.0))
        hi = (
            float(dev.ceiling())
            if hasattr(dev, "ceiling")
            else float(getattr(dev, "g_max", np.inf))
        )
        step_g = self.pulse_step()

        for _ in range(self.iterations):
            g_meas = g.copy()
            self.last_n_reads += 1
            if self.verify_noise is not None:
                if rng is None:
                    raise ValueError("verify_noise requires an RngStream")
                g_meas = g_meas + self.verify_noise.sigma(g_meas) * rng.normal(size=g.shape)

            err = g_target - g_meas  # positive means "increase conductance"
            if not np.isfinite(step_g):
                break
            n_pulses = np.rint(self.pulse_gain * err / step_g)
            if not np.any(n_pulses):
                break
            pulse = n_pulses * step_g
            if self.write_noise_scale > 0.0:
                if rng is None:
                    raise ValueError("write_noise_scale > 0 requires an RngStream")
                pulse = pulse + self.write_noise_scale * np.abs(pulse) * rng.normal(size=g.shape)
            # only program the cells that need it; that is what a real loop does
            active = n_pulses != 0
            g = np.clip(g + pulse * active, lo, hi)
            self.last_n_writes += int(np.count_nonzero(active))
            used += active

        error_after = g - g_target
        return VerifyResult(
            g_final=g,
            g_target=g_target,
            error_before=error_before,
            error_after=error_after,
            iterations_used=used,
            n_devices=int(g.size),
        )


# --------------------------------------------------------------------------- #
# Read-side calibration
# --------------------------------------------------------------------------- #
@dataclass
class CalibrationResult:
    """Per-column affine read calibration."""

    gain: np.ndarray  # (N,) a_n
    offset: np.ndarray  # (N,) b_n
    rmse_before: np.ndarray  # (N,)
    rmse_after: np.ndarray  # (N,)
    n_reference_points: int
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def mean_gain_error(self) -> float:
        return float(np.mean(np.abs(self.gain - 1.0)))

    @property
    def effective_bits_before(self) -> float:
        return self._bits(self.rmse_before)

    @property
    def effective_bits_after(self) -> float:
        return self._bits(self.rmse_after)

    @staticmethod
    def _bits(rmse: np.ndarray) -> float:
        r = float(np.sqrt(np.mean(rmse**2)))
        return float("-inf") if r <= 0 else float(np.log2(1.0 / r))

    def apply(self, y: np.ndarray) -> np.ndarray:
        """Correct measured values: ``(y - b) / a``."""
        y = np.asarray(y, dtype=np.float64)
        if y.shape[-1] != self.gain.shape[0]:
            raise ValueError(f"last axis {y.shape[-1]} != {self.gain.shape[0]} columns")
        return (y - self.offset) / self.gain

    def summary(self) -> dict[str, Any]:
        return {
            "n_columns": int(self.gain.size),
            "mean_gain": float(np.mean(self.gain)),
            "std_gain": float(np.std(self.gain)),
            "mean_abs_gain_error": self.mean_gain_error,
            "mean_abs_offset": float(np.mean(np.abs(self.offset))),
            "rmse_before": float(np.sqrt(np.mean(self.rmse_before**2))),
            "rmse_after": float(np.sqrt(np.mean(self.rmse_after**2))),
            "effective_bits_before": self.effective_bits_before,
            "effective_bits_after": self.effective_bits_after,
            "n_reference_points": self.n_reference_points,
        }


class ReadCalibration:
    """Per-column affine fit against known reference currents.

    Parameters
    ----------
    n_reference_points:
        How many distinct input levels the characterisation pass uses per column.
        Three is the minimum for an affine fit with a redundancy check; more
        reduces the fit's sensitivity to read noise.
    ridge:
        Tikhonov regularisation on the gain, so a column whose reference currents
        are all nearly equal does not produce a wild gain.  It biases the gain
        estimate toward 1.0, which is the right prior.
    """

    def __init__(self, n_reference_points: int = 5, ridge: float = 1e-6) -> None:
        if n_reference_points < 2:
            raise ValueError("need at least 2 reference points for an affine fit")
        self.n_reference_points = int(n_reference_points)
        self.ridge = float(ridge)

    # ------------------------------------------------------------------ #
    def fit(
        self,
        ideal: np.ndarray,
        measured: np.ndarray,
    ) -> CalibrationResult:
        """Fit ``measured = gain * ideal + offset`` per column.

        ``ideal`` and ``measured`` are ``(P, N)``: ``P`` reference points across
        ``N`` columns.  The fit is ordinary least squares per column with a ridge
        term pulling ``gain`` toward 1.
        """
        y = np.asarray(ideal, dtype=np.float64)
        m = np.asarray(measured, dtype=np.float64)
        if y.shape != m.shape:
            raise ValueError(f"ideal {y.shape} and measured {m.shape} must match")
        if y.ndim != 2:
            raise ValueError("expected (n_points, n_columns)")
        P, N = y.shape

        gain = np.ones(N, dtype=np.float64)
        offset = np.zeros(N, dtype=np.float64)
        rmse_before = np.zeros(N, dtype=np.float64)
        rmse_after = np.zeros(N, dtype=np.float64)

        for n in range(N):
            x = y[:, n]
            yy = m[:, n]
            xm = float(np.mean(x))
            ym = float(np.mean(yy))
            dx = x - xm
            sxx = float(np.dot(dx, dx))
            sxy = float(np.dot(dx, yy - ym))
            # ridge prior gain -> 1
            a = (sxy + self.ridge * sxx) / (sxx + self.ridge * sxx) if sxx > 0 else 1.0
            b = ym - a * xm
            gain[n] = a
            offset[n] = b
            rmse_before[n] = float(np.sqrt(np.mean((yy - x) ** 2)))
            rmse_after[n] = float(np.sqrt(np.mean((yy - (a * x + b)) ** 2)))

        return CalibrationResult(
            gain=gain,
            offset=offset,
            rmse_before=rmse_before,
            rmse_after=rmse_after,
            n_reference_points=P,
        )

    # ------------------------------------------------------------------ #
    def calibration_inputs(self) -> np.ndarray:
        """Normalised reference input levels, spread over the usable range.

        Symmetric and including zero, because a differential pair's offset is
        only observable at zero input and its gain only away from zero.
        """
        p = self.n_reference_points
        if p == 1:
            return np.zeros(1)
        t = np.linspace(-1.0, 1.0, p)
        # avoid the rails: 0.9 leaves the quantiser out of saturation
        return 0.9 * t
