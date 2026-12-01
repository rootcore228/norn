"""Column-side quantiser: the ADC that turns a column current into a code.

Why this module decides the architecture
----------------------------------------
A CIM macro spends one ADC conversion per column per input vector, but does
``K`` MACs per column, so the ADC cost per MAC is ``E_adc/K``.  That is the whole
reason CIM likes tall arrays.  At the same time the ADC must span the full
column-current range, which grows with ``K``, so resolution and range fight each
other.  This module models the fight honestly:

    quantisation error  -> what the array's precision really is
    INL / DNL           -> what the capacitor array's matching allows
    kT/C                -> the sample-and-hold floor
    aperture jitter     -> sample-time error against a still-settling TIA
    area                -> why you cannot put an 8-bit ADC behind every column

Transfer function
-----------------
Uniform **mid-tread** over ``[-v_fs, +v_fs]`` with ``2**bits`` codes::

    lsb   = 2 * v_fs / 2**bits
    code  = clip(round(v / lsb), -2**(bits-1), 2**(bits-1) - 1)
    v_hat = code * lsb

Code 0 is at 0 V and the step straddling zero is a *tread*, not a *riser*, so
zero input quantises exactly to zero and the differential column current has no
dead zone.  The price is the asymmetric rail (the negative rail is reachable, the
positive one is ``lsb/2`` short), which is why a full-scale sine gets
``6.02 b + 1.76 dB`` only to within a few hundredths of a dB.

Nonidealities are applied in the order a real SAR converter applies them
-----------------------------------------------------------------------
1. **sample-and-hold** — aperture jitter adds ``slew * dt``; the sampling
   capacitor adds ``sqrt(kT/C_s)`` volts of noise.  Both happen *before* the
   comparator sees the value.
2. **static transfer curve** — capacitor mismatch moves every decision threshold.
   That is modelled directly: we build the actual threshold vector ``T[0..L]``
   from an INL polynomial plus optional per-code random DNL, and quantise with
   ``searchsorted``.  Modelling INL as a *threshold* perturbation rather than as
   an output addend is what makes DNL fall out correctly (``DNL_c = (T_{c+1} -
   T_c)/lsb - 1``) and lets a test detect a non-monotonic converter instead of
   hoping it does not appear.
3. **round and clip.**

The INL polynomial is a cubic pinned to zero at both rails::

    x = 2c/L - 1
    INL(c) = inl_lsb * (x**3 - x) / (2/(3*sqrt(3)))     [LSB]

so ``T_0 = -v_fs`` and ``T_L = +v_fs`` exactly (a converter whose end points drift
is a different, also real, defect: gain+offset error, which
`simulator.analog.calibration` handles on the read side).

Energy is never invented here: it comes from `norn.core.energy.adc_energy`, the
Walden FoM law ``E = FoM_W * 2**bits``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from norn.core.energy import EnergyLedger, adc_energy
from norn.core.rng import RngStream
from norn.core.units import K_B, T_AMBIENT

__all__ = ["ADCConfig", "ADCOutput", "ADC", "FastADC", "SlowADC", "sqnr_db"]

_SQRT3 = float(np.sqrt(3.0))


@dataclass(frozen=True)
class ADCConfig:
    """Static description of one column quantiser.

    Parameters
    ----------
    bits:
        Nominal resolution.  Effective resolution will be lower whenever
        ``inl_lsb`` or the noise terms are significant; use
        :meth:`ADCOutput.effective_bits` to get the realised number.
    v_fs:
        Full-scale magnitude (symmetric).  The ADC input is the TIA output, so
        this is coupled to ``r_f`` and the maximum column current.
    inl_lsb:
        Peak INL of the cubic map, in LSB.
    dnl_sigma_lsb:
        Per-code random threshold jitter, 1-sigma, in LSB.  Drawn once from the
        supplied `RngStream` per column and held (capacitor mismatch is static).
    aperture_jitter_s:
        RMS sampling-clock jitter.  Needs an input slew to do anything.
    sample_capacitance_f:
        Sampling capacitance for the ``kT/C`` floor.  ``0`` disables.
    conversion_time_s:
        Latency of one conversion; used by the throughput/area model.
    temperature_k:
        For ``kT/C`` and for the noise report.
    """

    bits: int = 8
    v_fs: float = 0.5
    inl_lsb: float = 0.0
    dnl_sigma_lsb: float = 0.0
    aperture_jitter_s: float = 0.0
    sample_capacitance_f: float = 100.0e-15
    conversion_time_s: float = 1.0e-9
    temperature_k: float = T_AMBIENT
    name: str = "adc"

    def __post_init__(self) -> None:
        if not 2 <= self.bits <= 12:
            raise ValueError(f"ADC bits {self.bits} outside modelled 2..12")
        if self.v_fs <= 0:
            raise ValueError("v_fs must be > 0 V")
        if self.inl_lsb < 0:
            raise ValueError("inl_lsb must be >= 0")
        if self.dnl_sigma_lsb < 0:
            raise ValueError("dnl_sigma_lsb must be >= 0")
        if self.aperture_jitter_s < 0:
            raise ValueError("jitter must be >= 0 s")
        if self.sample_capacitance_f < 0:
            raise ValueError("sample capacitance must be >= 0 F")
        if self.conversion_time_s <= 0:
            raise ValueError("conversion_time_s must be > 0")

    # ------------------------------------------------------------------ #
    @property
    def n_codes(self) -> int:
        return 1 << self.bits

    @property
    def lsb(self) -> float:
        """Volts per code."""
        return 2.0 * self.v_fs / self.n_codes

    @property
    def code_max(self) -> int:
        return (1 << (self.bits - 1)) - 1

    @property
    def code_min(self) -> int:
        return -(1 << (self.bits - 1))

    @property
    def ktc_noise_v(self) -> float:
        """RMS sample-and-hold noise, ``sqrt(kT/C_s)``, V."""
        if self.sample_capacitance_f <= 0:
            return 0.0
        return float(np.sqrt(K_B * self.temperature_k / self.sample_capacitance_f))

    @property
    def thermal_noise_lsb(self) -> float:
        return self.ktc_noise_v / self.lsb

    def energy_per_conversion(self) -> float:
        return adc_energy(self.bits)

    def expected_sqnr_db(self) -> float:
        """Ideal mid-tread quantiser SQNR for a full-scale sine, dB."""
        return 6.02 * self.bits + 1.76


@dataclass
class ADCOutput:
    """Result of one conversion (or a vector of them)."""

    codes: np.ndarray
    v_hat: np.ndarray
    error: np.ndarray  # v_hat - v_in, V
    error_quant_only: np.ndarray  # v_hat - v_in with all nonidealities off
    n_conversions: int
    energy_j: float
    clipped: np.ndarray
    config: ADCConfig
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def rmse(self) -> float:
        return float(np.sqrt(np.mean(self.error**2))) if self.error.size else 0.0

    @property
    def max_abs_error(self) -> float:
        return float(np.max(np.abs(self.error))) if self.error.size else 0.0

    def effective_bits(self, v_signal_rms: float | None = None) -> float:
        """ENOB from the measured error: ``log2(signal_rms/error_rms) - 1.76/6.02``."""
        e = self.rmse
        if e <= 0.0:
            return float(self.config.bits)
        if v_signal_rms is None:
            v_signal_rms = float(np.sqrt(np.mean(np.asarray(self.v_hat) ** 2)))
        if v_signal_rms <= 0.0:
            return 0.0
        sqnr = 20.0 * np.log10(v_signal_rms / e)
        return float((sqnr - 1.76) / 6.02)


class ADC:
    """A uniform mid-tread quantiser with the nonidealities of `ADCConfig`.

    The threshold vector is built once per instance and reused, because capacitor
    mismatch is static (it does not re-randomise per sample).  That is a modelling
    decision worth stating: a converter whose INL changes every sample is not an
    ADC, it is a random number generator.
    """

    def __init__(self, config: ADCConfig, rng: RngStream | None = None) -> None:
        self.config = config
        self._rng = rng
        self._thresholds: np.ndarray | None = None
        self._dnl: np.ndarray | None = None
        self.n_conversions = 0

    # ------------------------------------------------------------------ #
    def _build_thresholds(self, n_channels: int = 1) -> np.ndarray:
        """Decision thresholds, shape ``(n_channels, n_codes+1)``, volts.

        Entry ``c`` is the boundary *below* code ``c + code_min``.  ``T[0]`` is the
        ``-v_fs`` rail and ``T[L]`` the ``+v_fs`` rail, both exact.  The internal
        boundaries sit at half-integer LSB positions, ``(c - L/2 - 0.5)*lsb`` for
        ``c = 1..L-1``, which places a **tread** — a full code — across zero.
        """
        cfg = self.config
        L = cfg.n_codes
        lsb = cfg.lsb
        c = np.arange(L + 1, dtype=np.float64)
        base = np.empty(L + 1, dtype=np.float64)
        base[0] = -cfg.v_fs
        base[1:-1] = (c[1:-1] - 0.5 * L - 0.5) * lsb
        base[-1] = cfg.v_fs

        inl = np.zeros_like(c)
        if cfg.inl_lsb > 0:
            # cubic pinned to zero at both rails; x is the normalised code position
            x = 2.0 * c / L - 1.0
            inl = cfg.inl_lsb * (x**3 - x) / (2.0 / (3.0 * _SQRT3))
        T = base + inl * lsb
        T[0], T[-1] = -cfg.v_fs, cfg.v_fs

        if cfg.dnl_sigma_lsb > 0.0:
            if self._rng is None:
                raise ValueError(
                    "dnl_sigma_lsb > 0 requires an explicit RngStream "
                    "(Norn forbids the global numpy RNG)"
                )
            if n_channels == 1:
                jitter = cfg.dnl_sigma_lsb * self._rng.normal(size=L + 1)
                jitter[0] = jitter[-1] = 0.0
                T = T + jitter * lsb
                T[0], T[-1] = -cfg.v_fs, cfg.v_fs
                T = T[None, :]
            else:
                jitter = cfg.dnl_sigma_lsb * self._rng.normal(size=(n_channels, L + 1))
                jitter[:, 0] = jitter[:, -1] = 0.0
                T = np.broadcast_to(T, (n_channels, L + 1)).copy() + jitter * lsb
                T[:, 0], T[:, -1] = -cfg.v_fs, cfg.v_fs
        else:
            T = np.broadcast_to(T, (n_channels, L + 1)).copy()

        # Deliberately NO sort: sorting would silently repair a non-monotonic
        # converter and make the check below unreachable.  A capacitor array whose
        # mismatch reorders two thresholds is broken, and it must raise.
        d = np.diff(T, axis=-1)
        if np.any(d <= 0.0):
            raise ValueError(
                "ADC thresholds are not strictly increasing: the INL/DNL "
                "combination produces a non-monotonic converter"
            )
        # DNL is defined on the *interior* transitions only.  The two end codes are
        # half-width by construction — a mid-tread converter over [-v_fs, +v_fs]
        # has its outer bins truncated by the rails — so including them would report
        # a permanent -0.5 LSB DNL at both ends for a perfectly ideal converter.
        self._dnl = d[:, 1:-1] / lsb - 1.0
        self._thresholds = T
        return T

    @property
    def thresholds(self) -> np.ndarray:
        if self._thresholds is None:
            self._build_thresholds(1)
        return self._thresholds[0] if self._thresholds.shape[0] == 1 else self._thresholds

    @property
    def dnl(self) -> np.ndarray:
        """Measured DNL of the built threshold vector, LSB."""
        if self._dnl is None:
            self._build_thresholds(1)
        return self._dnl[0] if self._dnl.shape[0] == 1 else self._dnl

    @property
    def inl(self) -> np.ndarray:
        """Measured INL: mid-threshold deviation from the ideal grid, LSB, interior codes.

        The two end codes are excluded for the same reason as in DNL: their outer
        bin is truncated by the rail, so a mid-threshold measurement there reflects
        the truncated bin, not converter nonlinearity.
        """
        T = np.atleast_2d(self._thresholds if self._thresholds is not None else self._build_thresholds(1))
        cfg = self.config
        mid = 0.5 * (T[:, :-1] + T[:, 1:])
        c = np.arange(cfg.n_codes, dtype=np.float64) + cfg.code_min
        inl = (mid - c[None, :] * cfg.lsb) / cfg.lsb
        return inl[:, 1:-1]

    # ------------------------------------------------------------------ #
    def quantize(self, v: Any, threshold_row: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Ideal transfer: volts -> codes -> volts.  No noise, no jitter."""
        v = np.asarray(v, dtype=np.float64)
        T = self._thresholds if self._thresholds is not None else self._build_thresholds(1)
        row = T[threshold_row] if T.shape[0] > 1 else T[0]
        bins = np.searchsorted(row, v, side="right") - 1
        bins = np.clip(bins, 0, self.config.n_codes - 1)
        codes = bins + self.config.code_min
        return codes.astype(np.int64), codes.astype(np.float64) * self.config.lsb

    # ------------------------------------------------------------------ #
    def sample(
        self,
        v: Any,
        *,
        rng: RngStream | None = None,
        slew_v_per_s: Any = None,
        threshold_row: int = 0,
    ) -> ADCOutput:
        """Convert input voltage(s) to codes, applying all enabled nonidealities.

        Parameters
        ----------
        v:
            Input voltage(s), V.  Any shape.
        slew_v_per_s:
            dV/dt at the sampling instant, V/s.  Required for aperture jitter to
            have any effect (and for the settling-slope coupling from the TIA).
        """
        cfg = self.config
        vin = np.asarray(v, dtype=np.float64)
        if not np.all(np.isfinite(vin)):
            raise ValueError("ADC input must be finite")

        # 1. sample-and-hold domain errors
        v_s = vin.copy()
        jitter_err = np.zeros_like(vin)
        if cfg.aperture_jitter_s > 0.0:
            if slew_v_per_s is None:
                raise ValueError("aperture_jitter_s > 0 requires slew_v_per_s")
            if rng is None:
                raise ValueError("aperture jitter is stochastic: pass an RngStream")
            slew = np.broadcast_to(np.asarray(slew_v_per_s, dtype=np.float64), vin.shape)
            jitter_err = slew * (cfg.aperture_jitter_s * rng.normal(size=vin.shape))
            v_s = v_s + jitter_err
        ktc_err = np.zeros_like(vin)
        if cfg.sample_capacitance_f > 0.0:
            if rng is not None:
                ktc_err = cfg.ktc_noise_v * rng.normal(size=vin.shape)
                v_s = v_s + ktc_err

        # 2. static transfer curve
        T = self._thresholds if self._thresholds is not None else self._build_thresholds(1)
        row = T[threshold_row] if T.shape[0] > 1 else T[0]
        bins = np.searchsorted(row, v_s, side="right") - 1
        clipped = (v_s <= row[0]) | (v_s >= row[-1])
        codes = np.clip(bins, 0, cfg.n_codes - 1) + cfg.code_min
        v_hat = codes.astype(np.float64) * cfg.lsb

        # 3. reference: what an ideal converter would have produced
        ideal_codes = np.clip(
            np.rint(vin / cfg.lsb), cfg.code_min, cfg.code_max
        ).astype(np.int64)
        v_ideal = ideal_codes.astype(np.float64) * cfg.lsb

        n = int(vin.size)
        self.n_conversions += n
        return ADCOutput(
            codes=codes.astype(np.int64),
            v_hat=v_hat,
            error=v_hat - vin,
            error_quant_only=v_ideal - vin,
            n_conversions=n,
            energy_j=n * cfg.energy_per_conversion(),
            clipped=clipped,
            config=cfg,
            extra={
                "jitter_error_rms_v": float(np.sqrt(np.mean(jitter_err**2))) if n else 0.0,
                "ktc_error_rms_v": float(np.sqrt(np.mean(ktc_err**2))) if n else 0.0,
            },
        )

    # ------------------------------------------------------------------ #
    def add_to_ledger(self, ledger: EnergyLedger, out: ADCOutput, note: str = "") -> None:
        ledger.add(
            "adc",
            f"convert_{self.config.bits}b",
            out.energy_j,
            "estimated",
            note or f"Walden FoM, {self.config.bits}-bit, {out.n_conversions} conversions",
        )

    def report(self) -> dict[str, Any]:
        cfg = self.config
        return {
            "name": cfg.name,
            "bits": cfg.bits,
            "v_fs": cfg.v_fs,
            "lsb_v": cfg.lsb,
            "n_codes": cfg.n_codes,
            "inl_lsb_requested": cfg.inl_lsb,
            "dnl_sigma_lsb": cfg.dnl_sigma_lsb,
            "inl_lsb_measured_peak": float(np.max(np.abs(self.inl))),
            "dnl_lsb_measured_max": float(np.max(self.dnl)),
            "dnl_lsb_measured_min": float(np.min(self.dnl)),
            "ktc_noise_v": cfg.ktc_noise_v,
            "ktc_noise_lsb": cfg.thermal_noise_lsb,
            "aperture_jitter_s": cfg.aperture_jitter_s,
            "energy_per_conversion_j": cfg.energy_per_conversion(),
            "expected_sqnr_db": cfg.expected_sqnr_db(),
            "conversion_time_s": cfg.conversion_time_s,
        }


class FastADC(ADC):
    """One ADC per column: maximum throughput, ``N`` times the area.

    Area scales with the capacitor array, ``A ~ A_u * 2**bits``, so per column it
    is ``2**bits`` unit cells — the reason a wide tile cannot afford 8 bits per
    column.
    """

    area_per_converter_um2: float = 1.0

    def area_um2(self, n_columns: int) -> float:
        return n_columns * self.area_per_converter_um2 * self.config.n_codes

    def throughput_conversions_per_s(self) -> float:
        return 1.0 / self.config.conversion_time_s


class SlowADC(ADC):
    """One ADC time-shared across all columns.

    ``per_column`` serialises ``N`` conversions, so the read latency is ``N``
    times longer.  The trade is explicit and it is the *only* reason to do it:
    for the same silicon area as ``N`` fast converters you can afford
    ``bits + log2(N)`` bits of one slow converter, and
    :meth:`bits_at_equal_area` computes exactly that.
    """

    area_per_converter_um2: float = 1.0

    def area_um2(self, n_columns: int) -> float:
        return self.area_per_converter_um2 * self.config.n_codes

    def bits_at_equal_area(self, n_columns: int) -> int:
        """Bits a single shared converter can afford for the area of `n_columns` fast ones."""
        if n_columns < 1:
            raise ValueError("n_columns must be >= 1")
        bits = int(np.floor(self.config.bits + np.log2(n_columns)))
        return int(min(max(bits, 2), 12))

    def per_column(self, i_cols: Any, transimpedance_ohm: float, **kw: Any) -> ADCOutput:
        """Convert every column sequentially and report the serialised latency."""
        cfg = self.config
        i = np.asarray(i_cols, dtype=np.float64).reshape(-1)
        out = self.sample(i * transimpedance_ohm, **kw)
        out.extra["latency_s"] = i.size * cfg.conversion_time_s
        out.extra["n_columns"] = int(i.size)
        out.extra["mode"] = "shared_serial"
        return out


def sqnr_db(signal: np.ndarray, error: np.ndarray) -> float:
    """``20 log10(rms(signal)/rms(error))``, dB."""
    s = np.asarray(signal, dtype=np.float64)
    e = np.asarray(error, dtype=np.float64)
    ps = float(np.mean(s * s))
    pe = float(np.mean(e * e))
    if pe <= 0.0:
        return float("inf")
    return float(10.0 * np.log10(ps / pe))
