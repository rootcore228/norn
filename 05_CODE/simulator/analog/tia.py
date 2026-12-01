"""Transimpedance amplifier: the column readout front end.

The TIA is the least glamorous and most expensive block in a CIM macro.  It has
to hold a column at virtual ground while that column's devices dump tens of
microamps into it, it has to settle fast enough to serve one column per ADC
conversion, and its input-referred noise is the part of the noise floor that
does *not* shrink when you make the devices bigger.  This module models the four
things that bound it.

1. Finite open-loop gain
------------------------
For a shunt-feedback amplifier with transimpedance resistor ``R_f`` and open-loop
gain ``A``, the closed-loop transimpedance is::

    Z_t = V_out / I_in = -R_f * A / (A + 1 + R_f/Z_source)  ~  -R_f (1 - 1/A)

and the input node is not exactly at ground: its potential is ``V_in = I_in /
G_in`` where the amplifier presents an input conductance::

    G_in = (1 + A) / R_f

That is the form `simulator.analog.solver` uses (`CrossbarConfig.tia_input_conductance`),
so finite gain reduces to a **load on the column**, which is exactly right: the
sense node sits at ``I/G_in`` instead of 0 V, which biases every device in that
column by that much and distorts the sum.  For ``A = 1e4`` and
``I = 20 uA``, ``V_sense = 20 uA * 10 kOhm / 1e4 = 20 uV`` — negligible but not
zero, and free to compute from the field.

2. Input-referred noise
-----------------------
Three terms, all referred to the input current::

    S_i(f) = 4kT/R_f  (feedback resistor, the dominant one)
           + 4kT * (2/3) * g_m  (input pair, gm from the bias current)
           + (e_n * (1 + R_f/Z_s) ... ) folded into the voltage-noise term below

We use the standard compact form rather than a transistor-level derivation::

    i_n,rms^2 = 4 k T B / R_f
              + 4 k T (2/3) g_m B
              + (e_n^2 * B) / R_f^2

with ``e_n`` the input-referred voltage noise (default ``5 nV/sqrt(Hz)``, a
realistic value for a 45 nm-class OTA).  ``g_m`` defaults from a 10 uA bias
current, ``g_m = I_D/(n V_T)`` with ``n = 1.3``, ``V_T`` = 25.85 mV.

3. Bandwidth and settling
-------------------------
``tau = R_f C_f`` with ``C_f`` dominated by the column capacitance
(``K`` devices x ``C_dev`` each plus the wire).  The TIA output after ``t`` is

    V_out(t) = -R_f I_in (1 - exp(-t/tau))   =>  relative settling error exp(-t/tau).

A read must wait ``~7 tau`` for 8-bit settling, ``~9 tau`` for 10-bit.  That
latency is what the ADC throughput has to cover, and it is why the "one ADC per
column" architecture exists: sharing an ADC forces the TIA to hold its value for
``N`` conversions, which costs either hold capacitors or bandwidth.

4. The read-time budget
-----------------------
`settling_error`, `max_sample_rate_hz` and `energy_per_read` turn the above into
the numbers the backend needs.

Chosen model limits (stated, not hidden)
----------------------------------------
* No slew-rate limit: the TIA is assumed to be in its linear region.  For the
  currents here (<=50 uA) and a 10 kOhm transimpedance this holds.
* No offset: a real TIA has a DC offset of a few mV; that is a read-side gain
  and offset error, modelled in `simulator.analog.calibration`, not here, so
  that calibration can be shown to remove it.
* Noise is white in the signal band; the 1/f term of the *devices* is in
  `simulator.device_models.noise`, not here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from norn.core.units import K_B, T_AMBIENT, V_THERMAL

__all__ = ["TIAConfig", "TIA", "TIAResult"]


@dataclass(frozen=True)
class TIAConfig:
    """Parameters of one column readout amplifier.

    Parameters
    ----------
    r_f:
        Feedback (transimpedance) resistor, ohm.  Sets gain and the dominant
        noise term: ``4kT/R_f`` per Hz, so *larger* ``R_f`` is quieter in current
        terms but limits bandwidth (``tau = R_f C_f``) — the central TIA trade.
    open_loop_gain:
        DC open-loop gain ``A``.
    input_voltage_noise_v_per_rtHz:
        Input-referred voltage noise spectral density, V/sqrt(Hz).
    bias_current_a:
        Input-pair bias current, A; sets ``g_m`` and the thermal channel noise.
    feedback_capacitance_f:
        ``C_f``.  Additional column capacitance is passed separately to
        :meth:`TIA.column_capacitance`.
    device_capacitance_f:
        Per-device parasitic capacitance, F (used to build the column load).
    temperature_k:
        For the noise terms.
    output_saturation_v:
        Output clip, V.  ``R_f * I`` beyond this saturates the amplifier, which
        bounds the usable column current and therefore the array's fan-in.
    """

    r_f: float = 10.0e3
    open_loop_gain: float = 1.0e4
    input_voltage_noise_v_per_rtHz: float = 5.0e-9
    bias_current_a: float = 10.0e-6
    feedback_capacitance_f: float = 20.0e-15
    device_capacitance_f: float = 2.0e-15
    temperature_k: float = T_AMBIENT
    output_saturation_v: float = 0.8

    def __post_init__(self) -> None:
        if self.r_f <= 0:
            raise ValueError("r_f must be > 0 ohm")
        if self.open_loop_gain <= 0:
            raise ValueError("open_loop_gain must be > 0")
        if self.input_voltage_noise_v_per_rtHz < 0:
            raise ValueError("input voltage noise must be >= 0")
        if self.bias_current_a < 0:
            raise ValueError("bias current must be >= 0")
        if self.feedback_capacitance_f < 0 or self.device_capacitance_f < 0:
            raise ValueError("capacitances must be >= 0 F")
        if self.output_saturation_v <= 0:
            raise ValueError("output_saturation_v must be > 0 V")

    # ------------------------------------------------------------------ #
    @property
    def input_conductance(self) -> float:
        """``(1 + A)/R_f``, S — the load the amplifier presents to the column."""
        return (1.0 + self.open_loop_gain) / self.r_f

    @property
    def closed_loop_gain_error(self) -> float:
        """``1/(1 + A)``: fractional transimpedance shortfall."""
        return 1.0 / (1.0 + self.open_loop_gain)

    @property
    def transconductance(self) -> float:
        """Input-pair ``g_m`` from the bias current, S (strong inversion, n=1.3)."""
        if self.bias_current_a <= 0:
            return 0.0
        return self.bias_current_a / (1.3 * V_THERMAL)

    def current_noise_psd(self) -> float:
        """Input-referred current-noise PSD, A²/Hz."""
        thermal_rf = 4.0 * K_B * self.temperature_k / self.r_f
        thermal_pair = 4.0 * K_B * self.temperature_k * (2.0 / 3.0) * self.transconductance
        voltage_term = (self.input_voltage_noise_v_per_rtHz**2) / self.r_f**2
        return thermal_rf + thermal_pair + voltage_term

    def current_noise_rms(self, bandwidth_hz: float) -> float:
        """Input-referred RMS current noise in ``bandwidth_hz``, A."""
        return float(np.sqrt(self.current_noise_psd() * bandwidth_hz))


@dataclass
class TIAResult:
    """One TIA read."""

    v_out: np.ndarray
    i_in: np.ndarray
    settling_error: float
    saturated: np.ndarray
    n_channels: int
    config: TIAConfig

    @property
    def transimpedance_effective(self) -> float:
        return self.config.r_f / (1.0 + self.config.closed_loop_gain_error)


class TIA:
    """Column readout amplifier with finite gain, noise, bandwidth and settling."""

    def __init__(self, config: TIAConfig) -> None:
        self.config = config

    # ------------------------------------------------------------------ #
    def column_capacitance(self, n_devices: int, wire_capacitance_f: float = 0.0) -> float:
        """Total capacitance at the sense node, F."""
        c = self.config
        return c.feedback_capacitance_f + n_devices * c.device_capacitance_f + wire_capacitance_f

    def time_constant(self, n_devices: int, wire_capacitance_f: float = 0.0) -> float:
        """``tau = R_f C_f`` with the full column load, s."""
        return self.config.r_f * self.column_capacitance(n_devices, wire_capacitance_f)

    def settling_error(self, read_time_s: float, n_devices: int, wire_capacitance_f: float = 0.0) -> float:
        """Fractional error remaining after ``read_time_s`` of a first-order settle."""
        tau = self.time_constant(n_devices, wire_capacitance_f)
        if tau <= 0.0:
            return 0.0
        return float(np.exp(-read_time_s / tau))

    def settling_time(self, bits: int, n_devices: int, wire_capacitance_f: float = 0.0) -> float:
        """Time to settle to ``bits``-equivalent precision, s: ``tau * ln(2**bits)``."""
        tau = self.time_constant(n_devices, wire_capacitance_f)
        return float(tau * np.log(2.0**bits))

    def max_sample_rate_hz(self, bits: int, n_devices: int, wire_capacitance_f: float = 0.0) -> float:
        t = self.settling_time(bits, n_devices, wire_capacitance_f)
        return float("inf") if t <= 0.0 else 1.0 / t

    # ------------------------------------------------------------------ #
    def read(
        self,
        i_in: Any,
        *,
        read_time_s: float | None = None,
        n_devices: int = 1,
        wire_capacitance_f: float = 0.0,
        include_noise: bool = False,
        rng: Any = None,
    ) -> TIAResult:
        """Convert column current(s) to output voltage(s).

        Parameters
        ----------
        i_in:
            Column current(s) into the amplifier, A.  Positive current produces a
            negative output (inverting integrator); we return ``-R_f * I`` so a
            positive-weight column gives a positive voltage, matching Norn's sign
            convention.
        read_time_s:
            Integration window.  If given, the settling fraction
            ``1 - exp(-t/tau)`` multiplies the output and the bandwidth
            ``1/(2t)`` sets the noise integration.
        include_noise:
            Add the amplifier's own input-referred noise for the read bandwidth.
            Off by default so a deterministic call needs no RNG; when on, an
            `RngStream` is mandatory.
        """
        cfg = self.config
        i = np.asarray(i_in, dtype=np.float64)
        settling = 1.0
        if read_time_s is not None:
            settling = 1.0 - self.settling_error(read_time_s, n_devices, wire_capacitance_f)
        gain = cfg.r_f * settling
        v = -gain * i

        if include_noise:
            if rng is None:
                raise ValueError(
                    "include_noise=True requires an explicit RngStream "
                    "(Norn forbids the global numpy RNG)"
                )
            bw = 1.0 / (2.0 * read_time_s) if read_time_s else 1.0e6
            v = v + gain * (cfg.current_noise_rms(bw) * rng.normal(size=v.shape))

        sat = np.abs(v) > cfg.output_saturation_v
        v = np.clip(v, -cfg.output_saturation_v, cfg.output_saturation_v)
        return TIAResult(
            v_out=v,
            i_in=i,
            settling_error=1.0 - settling,
            saturated=sat,
            n_channels=int(i.size),
            config=cfg,
        )

    # ------------------------------------------------------------------ #
    def report(self) -> dict[str, Any]:
        cfg = self.config
        return {
            "r_f_ohm": cfg.r_f,
            "open_loop_gain": cfg.open_loop_gain,
            "gain_error": cfg.closed_loop_gain_error,
            "input_conductance_s": cfg.input_conductance,
            "input_voltage_noise_v_per_rtHz": cfg.input_voltage_noise_v_per_rtHz,
            "current_noise_psd_a2_per_hz": cfg.current_noise_psd(),
            "current_noise_rms_1mhz_a": cfg.current_noise_rms(1.0e6),
            "transconductance_s": cfg.transconductance,
            "output_saturation_v": cfg.output_saturation_v,
        }
