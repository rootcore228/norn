"""Row-side driver: the DAC that turns a digital activation into a row voltage.

Two real architectural choices are modelled, and they are *not* the same thing:

1. **Per-row DAC** (``DACDriver``).  One converter per row line, held for the
   whole read.  Area ``K * 2**bits``, and the row voltage is available
   continuously, so a batch is time-multiplexed by re-writing the DAC per input
   vector.
2. **Row sample-and-hold** (``SampleAndHoldDriver``).  One DAC plus ``K`` hold
   capacitors: the converters are time-shared, the sampled voltages are held on
   capacitors while the array integrates, and the hold droop (``I_leak/C``) plus
   the ``kT/C`` sampling noise become part of the input error.

Both are *voltage-mode* drivers and both are unipolar or differential:

* **single-ended** — the row sees ``v in [0, v_ref]`` and the weight's sign comes
  entirely from the differential device pair.
* **differential** — the row pair sees ``(v_ref/2 + v/2, v_ref/2 - v/2)``, so the
  common mode is fixed at ``v_ref/2``.  This halves the drive swing per line and
  gives the two planes complementary inputs.  Norn's default is single-ended
  drive with a differential *weight* pair, because it doubles the number of
  driven lines for the same signed weight and the current experiments show IR
  drop is the binding constraint, not common-mode rejection.

Transfer function
-----------------
Same uniform mid-tread law as the ADC, for the same reason (zero input must give
exactly zero volts so that a zero activation contributes exactly zero current).
INL is a cubic pinned at both rails; a **segmented** variant is modelled by the
``segment_mismatch_lsb`` knob, which adds a per-major-carry offset — the classic
signature of a thermometer-decoded MSB segment, and a real reason an untrimmed
8-bit current-steering DAC fails INL at mid-code.

The DAC's output resistance is not modelled here: it belongs to the driver stage
of the access transistor and appears as ``CrossbarConfig.driver_resistance``, so
that the electrical solver sees it in the same units as everything else.

Energy comes from `norn.core.energy.dac_energy` (Walden FoM).  A DAC conversion
is per *row per input vector*, which is one of the terms that makes batching
attractive: the DAC cost per MAC is ``E_dac/K``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from norn.core.energy import EnergyLedger, dac_energy
from norn.core.rng import RngStream
from norn.core.units import K_B, T_AMBIENT, V_REF_ANALOG

__all__ = ["DACConfig", "DACOutput", "DAC", "DACDriver", "SampleAndHoldDriver"]

_SQRT3 = float(np.sqrt(3.0))
Drive = Literal["single", "differential", "bipolar"]


@dataclass(frozen=True)
class DACConfig:
    """Static description of the row driver.

    Parameters
    ----------
    bits:
        Input (activation) resolution.
    v_ref:
        Full-scale *differential* swing, V.  In single-ended mode the DAC output
        range is ``[0, v_ref]``; in differential mode each of the pair swings
        ``v_ref/2`` about ``v_ref/2``.
    v_offset:
        Output offset, V (added after the transfer curve).  A single-transistor
        DAC has a systematic offset from its bias point; that is what this knob
        represents, and read-side calibration can only see it if the array is
        characterised.
    inl_lsb, segment_mismatch_lsb:
        Static linearity in LSB.  See module docstring.
    drive:
        ``"single"``, ``"differential"`` or ``"bipolar"``.  See
        :meth:`DAC.normalised_to_volts` for what each means physically.
    settling_time_s:
        Time constant of the driver's output pole.
    hold_capacitance_f:
        Only used by `SampleAndHoldDriver`: the hold cap per row.
    leakage_a:
        Only used by `SampleAndHoldDriver`: droop current, A.
    temperature_k:
        For ``kT/C``.
    """

    bits: int = 8
    v_ref: float = V_REF_ANALOG
    v_offset: float = 0.0
    inl_lsb: float = 0.0
    segment_mismatch_lsb: float = 0.0
    drive: Drive = "bipolar"
    settling_time_s: float = 0.1e-9
    hold_capacitance_f: float = 50.0e-15
    leakage_a: float = 1.0e-12
    temperature_k: float = T_AMBIENT
    name: str = "dac"

    def __post_init__(self) -> None:
        if not 2 <= self.bits <= 12:
            raise ValueError(f"DAC bits {self.bits} outside modelled 2..12")
        if self.v_ref <= 0:
            raise ValueError("v_ref must be > 0 V")
        if self.inl_lsb < 0 or self.segment_mismatch_lsb < 0:
            raise ValueError("linearity errors must be >= 0")
        if self.drive not in ("single", "differential", "bipolar"):
            raise ValueError(f"unknown drive mode {self.drive!r}")
        if self.settling_time_s <= 0:
            raise ValueError("settling_time_s must be > 0")
        if self.hold_capacitance_f < 0:
            raise ValueError("hold cap must be >= 0 F")

    # ------------------------------------------------------------------ #
    @property
    def n_codes(self) -> int:
        """Nominal code count ``2**bits`` (the *format* width)."""
        return 1 << self.bits

    @property
    def span(self) -> float:
        """Declared full-scale input range in normalised units, always ``v_ref``.

        Single-ended swings ``[0, v_ref]``; bipolar swings ``[-v_ref/2, +v_ref/2]``.
        Both represent ``2`` normalised units, so the *effective step* is
        ``v_ref/L`` single-ended and ``v_ref/(L-2)`` bipolar — see
        :attr:`DAC.lsb`, which is where the two-code cost of an exact bipolar zero
        is accounted for.
        """
        return self.v_ref

    @property
    def ktc_noise_v(self) -> float:
        if self.hold_capacitance_f <= 0:
            return 0.0
        return float(np.sqrt(K_B * self.temperature_k / self.hold_capacitance_f))

    def energy_per_conversion(self) -> float:
        return dac_energy(self.bits)

    def expected_sqnr_db(self) -> float:
        return 6.02 * self.bits + 1.76

    def normalised_to_volts(self, x_norm: np.ndarray) -> np.ndarray:
        """Map normalised codes in ``[-1, 1]`` to the ideal DAC output, V.

        The three drive modes differ in the *reference* the row is driven against,
        and that reference is what decides whether a zero activation contributes
        zero current:

        ``"single"``
            ``v = v_ref/2 * (1 + x)``, range ``[0, v_ref]``.  The array always
            sees a positive row voltage, so even ``x = 0`` drives
            ``v_ref/2`` into every device and the column carries a large
            *common-mode* current ``(v_ref/2) * sum_k G+[k,n]``.  That current is
            real and costs IR drop and ADC range; the differential device pair
            cancels it in the *difference*, which is why this mode works at all.
        ``"differential"``
            The physical pair is ``(v_cm + v/2, v_cm - v/2)`` about
            ``v_cm = v_ref/2``; the reported scalar is the differential component
            ``v = v_ref/2 * x``.  Same common-mode current as ``single``.
        ``"bipolar"``
            ``v = v_ref/2 * x``, range ``[-v_ref/2, +v_ref/2]``: the row line is
            driven about the column's own reference, so ``x = 0`` gives 0 V and
            contributes **no** current.  This needs a negative supply on the row
            driver (or an AC-coupled drive about the virtual ground), which is a
            real cost, and is the mode that makes the differential pair behave the
            way the weight maths says it should.  Norn's backend uses it, because
            a unipolar drive makes the column's common mode scale with
            ``sum_k G+`` rather than with the *signed* weight sum, and that
            common-mode term is 1-2 orders of magnitude larger than the signal
            (measured, `experiments/a3/run_ir_drop.py`).
        """
        x = np.clip(np.asarray(x_norm, dtype=np.float64), -1.0, 1.0)
        if self.drive == "single":
            return 0.5 * self.v_ref * (1.0 + x)
        return 0.5 * self.v_ref * x


@dataclass
class DACOutput:
    codes: np.ndarray
    v_out: np.ndarray
    error: np.ndarray
    n_conversions: int
    energy_j: float
    config: DACConfig
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def rmse(self) -> float:
        return float(np.sqrt(np.mean(self.error**2))) if self.error.size else 0.0


class DAC:
    """Uniform mid-tread row DAC with INL / segment mismatch / kT-C noise."""

    def __init__(self, config: DACConfig, rng: RngStream | None = None) -> None:
        self.config = config
        self._rng = rng
        self.n_conversions = 0

    # ------------------------------------------------------------------ #
    @property
    def n_levels_per_side(self) -> int:
        """Positive codes available on each side of zero, bipolar mode."""
        return max(self.config.n_codes // 2 - 1, 1)

    @property
    def lsb(self) -> float:
        """Volts per code.

        Bipolar: ``v_half / (L/2 - 1) = v_ref/(L-2)``, i.e. **one step coarser** than
        the format width suggests, because two codes are spent keeping zero exact
        and both rails symmetric.  Unipolar: ``v_ref/L``.
        """
        cfg = self.config
        if cfg.drive == "bipolar":
            return 0.5 * cfg.v_ref / self.n_levels_per_side
        return cfg.v_ref / cfg.n_codes

    @property
    def code_min(self) -> int:
        if self.config.drive == "bipolar":
            return -self.n_levels_per_side
        return -(1 << (self.config.bits - 1))

    @property
    def code_max(self) -> int:
        if self.config.drive == "bipolar":
            return self.n_levels_per_side
        return (1 << (self.config.bits - 1)) - 1

    @property
    def n_used_codes(self) -> int:
        return self.code_max - self.code_min + 1

    # ------------------------------------------------------------------ #
    def _norm_thresholds(self) -> np.ndarray:
        """Decision boundaries in *normalised* input space, ``[-1, +1]``.

        Derivation, once, because getting it wrong silently costs gain:

        The code outputs are ``v_c = midpoint + c * lsb`` for ``c`` in
        ``[code_min, code_max]``.  The boundary between code ``c-1`` and code ``c``
        is halfway between their outputs, ``midpoint + (c - 0.5) lsb``.  Converting
        to a normalised input, ``x = (v - midpoint) / (v_ref/2)`` because
        ``midpoint + x * v_ref/2`` is the declared transfer of every drive mode.
        Hence

            T[c] = (c - 0.5) * lsb / (v_ref/2)      for interior c

        and the end boundaries are the rails themselves, ``-1`` and ``+1``.

        In *bipolar* mode ``lsb * code_max == v_ref/2``, so ``T[code_max] = 1 - 0.5
        lsb / (v_ref/2) < 1`` and code_max is reached only at exactly ``x = 1``: the
        rail maps onto the top code exactly, which is what makes the gain exact.
        In *unipolar* mode ``lsb * code_max == v_ref/2 - lsb/2``, so the top code is
        one LSB short of ``v_ref`` — a unipolar DAC cannot reach its own reference,
        a real penalty that the tests pin.
        """
        cfg = self.config
        lo, hi = self.code_min, self.code_max
        interior = np.arange(lo + 1, hi + 1, dtype=np.float64) - 0.5
        half_ref = 0.5 * cfg.v_ref
        T = np.concatenate(([-1.0], interior * self.lsb / half_ref, [1.0]))

        if cfg.inl_lsb > 0:
            n = self.n_used_codes - 1
            x = np.clip(T, -1.0, 1.0)
            T = T + cfg.inl_lsb * (x**3 - x) / (2.0 / (3.0 * _SQRT3)) * (2.0 / n)
        if cfg.segment_mismatch_lsb > 0:
            n = self.n_used_codes - 1
            seg = max(1, self.n_used_codes // 4)
            seg_idx = np.floor((T + 1.0) * 0.5 * (n + 1) / seg)
            T = T + cfg.segment_mismatch_lsb * (2.0 / n) * ((-1.0) ** seg_idx)
        T[0], T[-1] = -1.0, 1.0
        return np.sort(T)

    @property
    def midpoint(self) -> float:
        """Output voltage of code 0: ``v_ref/2`` unipolar, ``0`` bipolar."""
        return 0.0 if self.config.drive == "bipolar" else 0.5 * self.config.v_ref

    @property
    def thresholds(self) -> np.ndarray:
        """Thresholds in volts."""
        return self.midpoint + 0.5 * self.config.v_ref * self._norm_thresholds()

    @property
    def inl(self) -> np.ndarray:
        """Measured INL of the realised mid-code outputs, LSB, interior codes.

        The two end codes are excluded: their outer bin is truncated by the rail, so
        a mid-threshold measurement there reflects the truncated bin rather than
        converter nonlinearity.  This is the same convention the ADC uses, and the
        reason an ideal DAC reports exactly zero rather than a permanent 0.5 LSB
        endpoint artefact.
        """
        T = self.thresholds
        mid = 0.5 * (T[:-1] + T[1:])
        codes = np.arange(self.n_used_codes, dtype=np.float64) + self.code_min
        inl = (mid - (self.midpoint + codes * self.lsb)) / self.lsb
        return inl[1:-1]

    # ------------------------------------------------------------------ #
    def _codes_for(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        Tn = self._norm_thresholds()
        bins = np.searchsorted(Tn, x, side="right") - 1
        bins = np.clip(bins, 0, self.n_used_codes - 1)
        codes = bins + self.code_min
        v_out = self.midpoint + codes.astype(np.float64) * self.lsb
        return codes, v_out

    def quantize(self, x_norm: Any) -> tuple[np.ndarray, np.ndarray]:
        """Normalised ``x in [-1, 1]`` -> integer code -> realised output volts."""
        x = np.clip(np.asarray(x_norm, dtype=np.float64), -1.0, 1.0)
        return self._codes_for(x)

    def convert(self, x_norm: Any, *, rng: RngStream | None = None) -> DACOutput:
        """Convert normalised activations to row voltages with all knobs applied."""
        cfg = self.config
        x = np.clip(np.asarray(x_norm, dtype=np.float64), -1.0, 1.0)
        if not np.all(np.isfinite(x)):
            raise ValueError("DAC input must be finite")
        codes, v_out = self._codes_for(x)

        if cfg.hold_capacitance_f > 0 and rng is not None:
            v_out = v_out + cfg.ktc_noise_v * rng.normal(size=v_out.shape)
        v_out = v_out + cfg.v_offset

        ideal = cfg.normalised_to_volts(x)
        n = int(x.size)
        self.n_conversions += n
        return DACOutput(
            codes=codes.astype(np.int64),
            v_out=v_out,
            error=v_out - ideal,
            n_conversions=n,
            energy_j=n * cfg.energy_per_conversion(),
            config=cfg,
            extra={"quantisation_step_v": self.lsb},
        )

    # ------------------------------------------------------------------ #
    def settling_error(self, read_time_s: float) -> float:
        """Fractional error still present after ``read_time_s`` of a first-order settle."""
        if self.config.settling_time_s <= 0:
            return 0.0
        return float(np.exp(-read_time_s / self.config.settling_time_s))

    def add_to_ledger(self, ledger: EnergyLedger, out: DACOutput, note: str = "") -> None:
        ledger.add(
            "dac",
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
            "drive": cfg.drive,
            "v_ref": cfg.v_ref,
            "span_v": cfg.span,
            "lsb_v": self.lsb,
            "inl_lsb_requested": cfg.inl_lsb,
            "segment_mismatch_lsb": cfg.segment_mismatch_lsb,
            "inl_lsb_measured_peak": float(np.max(np.abs(self.inl))),
            "ktc_noise_v": cfg.ktc_noise_v,
            "settling_time_s": cfg.settling_time_s,
            "energy_per_conversion_j": cfg.energy_per_conversion(),
            "expected_sqnr_db": cfg.expected_sqnr_db(),
        }


class DACDriver(DAC):
    """Per-row DAC: ``K`` converters, always powered, updated once per vector."""

    def area_um2(self, n_rows: int, area_per_converter_um2: float = 1.0) -> float:
        return n_rows * area_per_converter_um2 * self.config.n_codes

    def row_voltages(self, x_norm: Any, n_rows: int) -> np.ndarray:
        """Expand a ``(K,)`` activation vector to the physical row voltages."""
        out = self.convert(x_norm).v_out
        if out.shape[0] != n_rows:
            raise ValueError(f"expected {n_rows} row drives, got {out.shape[0]}")
        return out


class SampleAndHoldDriver(DAC):
    """One DAC time-shared over ``K`` hold capacitors.

    Serialises ``K`` conversions and then holds.  The errors it adds on top of
    the DAC's own are the hold droop and the sampling noise, both of which grow
    with the hold time — which is exactly the cost of amortising the converter.
    """

    def area_um2(self, n_rows: int, area_per_converter_um2: float = 1.0) -> float:
        cap_area = 0.5 * self.config.hold_capacitance_f / 1e-15
        return self.config.n_codes * area_per_converter_um2 + n_rows * cap_area

    def capture(self, x_norm: Any, *, rng: RngStream | None = None) -> np.ndarray:
        """Sample ``K`` activations onto the hold caps.  Returns the held volts."""
        return self.convert(x_norm, rng=rng).v_out

    def droop_voltage(self, hold_time_s: float) -> float:
        """Hold droop, V, at the given hold time (linear droop model)."""
        c = self.config.hold_capacitance_f
        if c <= 0:
            return 0.0
        return float(self.config.leakage_a * hold_time_s / c)

    def held_voltages(
        self, x_norm: Any, hold_time_s: float, *, rng: RngStream | None = None
    ) -> np.ndarray:
        """Held volts after ``hold_time_s``, including droop and kT/C noise."""
        v = self.capture(x_norm, rng=rng)
        return v - self.droop_voltage(hold_time_s)

    def serialisation_s(self, n_rows: int) -> float:
        return n_rows * self.config.settling_time_s
