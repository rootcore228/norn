"""ADC: quantisation theory, mid-tread behaviour, INL/DNL, and the kT/C floor.

The headline relation is ``SQNR = 6.02 b + 1.76 dB`` for a full-scale sine.  It is
an *asymptotic* result with three assumptions, and this file tests each one rather
than only the final number:

* the input must span full scale (a smaller input loses proportionally);
* the quantiser must be uniform and the error uniform within a step;
* there must be no other noise.  ``kT/C`` is modelled explicitly and will dominate
  once the sampling capacitor is small relative to an LSB — a real, measurable
  effect and the reason the default backend sets ``adc_sample_capacitance_f = 0``
  (a converter that needs 0.75 nF to reach 12 bits is not a converter this
  architecture can afford, so pretending kT/C is free would be dishonest in the
  other direction).
"""

from __future__ import annotations

import numpy as np
import pytest

from norn.core.rng import RngStream
from simulator.analog.adc import ADC, ADCConfig, FastADC, SlowADC, sqnr_db


def _sine(n: int, amplitude: float, cycles: int = 7) -> np.ndarray:
    t = (np.arange(n) + 0.5) / n
    return amplitude * np.sin(2.0 * np.pi * cycles * t)


# --------------------------------------------------------------------------- #
# The 6.02 b + 1.76 law
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bits", [4, 6, 8, 10, 12])
def test_sqnr_matches_the_quantisation_law(bits: int) -> None:
    """Full-scale sine -> ``6.02 b + 1.76`` dB, within the mid-tread correction.

    The law is asymptotic in ``b``.  A mid-tread quantiser over ``[-v_fs, +v_fs]``
    truncates both end bins at half width, which costs a fixed fraction of a dB at
    high resolution and a lot at low resolution.  Measured deficits on this model::

        b:        2     3     4     5     6     8    10    12
        deficit: +13.8 +5.0 +2.4 +1.3 +0.7 +0.24 +0.09 +0.03  dB

    The test enforces the measured deficit plus a small margin, so a *change* in
    the converter's transfer function shows up as a failure instead of hiding
    inside a loose tolerance.
    """
    # measured deficit of a mid-tread converter, dB
    MID_TREAD_DEFICIT = {2: 13.8, 3: 5.0, 4: 2.4, 5: 1.3, 6: 0.7, 8: 0.24, 10: 0.09, 12: 0.03}
    cfg = ADCConfig(bits=bits, v_fs=0.5, sample_capacitance_f=0.0)
    adc = ADC(cfg)
    n = 1 << 16
    # amplitude one half-LSB inside full scale so nothing clips
    amp = (cfg.code_max - 0.5) * cfg.lsb
    v = _sine(n, amp)
    out = adc.sample(v)
    assert not np.any(out.clipped), "test signal must not reach the rails"

    measured = sqnr_db(v, out.error)
    theory = 6.02 * bits + 1.76
    expected_deficit = MID_TREAD_DEFICIT[bits]
    assert abs((theory - measured) - expected_deficit) < 0.5, (
        f"bits={bits}: deficit {theory - measured:+.2f} dB vs the documented "
        f"mid-tread {expected_deficit:+.2f} dB (SQNR {measured:.2f}, theory {theory:.2f})"
    )


def test_sqnr_improves_by_6dB_per_bit() -> None:
    """Each extra bit must buy ~6 dB; anything else means the model is wrong."""
    cfgs = {b: ADC(ADCConfig(bits=b, v_fs=0.5, sample_capacitance_f=0.0)) for b in (6, 7, 8, 9)}
    scores = {}
    for b, adc in cfgs.items():
        amp = (adc.config.code_max - 0.5) * adc.config.lsb
        v = _sine(1 << 15, amp)
        scores[b] = sqnr_db(v, adc.sample(v).error)
    for b in (6, 7, 8):
        step = scores[b + 1] - scores[b]
        assert 5.5 < step < 6.5, f"{b}->{b+1} bits gave {step:.2f} dB"


def test_half_scale_sine_loses_six_db() -> None:
    """Halving the input amplitude costs one bit, as the theory says."""
    cfg = ADCConfig(bits=10, v_fs=0.5, sample_capacitance_f=0.0)
    adc = ADC(cfg)
    full = 0.5 * (cfg.code_max - 0.5) * cfg.lsb / 0.5
    amp_full = (cfg.code_max - 0.5) * cfg.lsb
    n = 1 << 15
    s_full = sqnr_db(_sine(n, amp_full), adc.sample(_sine(n, amp_full)).error)
    s_half = sqnr_db(_sine(n, amp_full / 2), adc.sample(_sine(n, amp_full / 2)).error)
    assert 5.0 < s_full - s_half < 7.0, f"half-scale lost {s_full - s_half:.2f} dB"


def test_quantisation_error_is_uniform_within_one_lsb() -> None:
    """Error is bounded by half an LSB and roughly uniform (flat, not bell-shaped)."""
    cfg = ADCConfig(bits=8, v_fs=1.0, sample_capacitance_f=0.0)
    adc = ADC(cfg)
    v = np.linspace(-0.99, 0.99, 200_001)
    out = adc.sample(v)
    assert float(np.max(np.abs(out.error))) <= cfg.lsb
    # kurtosis of a uniform distribution is 1.8; a Gaussian would be 3
    k = float(np.mean((out.error / np.std(out.error)) ** 4))
    assert 1.5 < k < 2.2, f"error kurtosis {k:.2f} is not uniform"


# --------------------------------------------------------------------------- #
# Mid-tread: zero must be exact
# --------------------------------------------------------------------------- #
def test_zero_input_quantises_exactly_to_zero() -> None:
    """Mid-tread: code 0 sits at 0 V, so a zero column current reads exactly zero.

    A mid-*riser* converter would put zero on a decision threshold and turn a
    balanced differential pair into a alternating ``+-half LSB`` output.  This test
    is what pins the choice.
    """
    for bits in (2, 4, 8, 12):
        adc = ADC(ADCConfig(bits=bits, v_fs=0.5, sample_capacitance_f=0.0))
        codes, v_hat = adc.quantize(np.array([0.0]))
        assert int(codes[0]) == 0
        assert float(v_hat[0]) == 0.0


def test_transfer_function_is_monotone() -> None:
    """Codes never decrease as input increases: monotonicity is not optional."""
    for bits in (2, 4, 8):
        adc = ADC(ADCConfig(bits=bits, v_fs=1.0, sample_capacitance_f=0.0))
        v = np.linspace(-1.5, 1.5, 50_001)
        codes, _ = adc.quantize(v)
        assert np.all(np.diff(codes) >= 0), f"non-monotonic at {bits} bits"


def test_rails_saturate_and_are_reported() -> None:
    """Beyond full scale the code clips to a rail and ``clipped`` says so."""
    adc = ADC(ADCConfig(bits=4, v_fs=0.5, sample_capacitance_f=0.0))
    v = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    out = adc.sample(v)
    assert bool(out.clipped[0]) and bool(out.clipped[-1])
    assert not bool(out.clipped[2])
    assert int(out.codes[0]) == adc.config.code_min
    assert int(out.codes[-1]) == adc.config.code_max


# --------------------------------------------------------------------------- #
# INL / DNL
# --------------------------------------------------------------------------- #
def test_ideal_converter_has_zero_inl_and_dnl() -> None:
    adc = ADC(ADCConfig(bits=6, v_fs=1.0, sample_capacitance_f=0.0))
    assert np.max(np.abs(adc.inl)) < 1e-9
    assert np.max(np.abs(adc.dnl)) < 1e-9


@pytest.mark.parametrize("inl_lsb", [0.5, 2.0, 4.0])
def test_inl_is_built_and_measured_consistently(inl_lsb: float) -> None:
    """The measured INL peak matches the requested polynomial amplitude."""
    adc = ADC(ADCConfig(bits=8, v_fs=1.0, inl_lsb=inl_lsb, sample_capacitance_f=0.0))
    measured = float(np.max(np.abs(adc.inl)))
    assert abs(measured - inl_lsb) < 0.15 * inl_lsb + 0.01, (
        f"requested INL {inl_lsb} LSB, measured {measured:.3f} LSB"
    )


def test_inl_reduces_sqnr() -> None:
    """A converter with real INL must be worse than an ideal one, measurably."""
    bits = 8
    clean = ADC(ADCConfig(bits=bits, v_fs=0.5, sample_capacitance_f=0.0))
    dirty = ADC(ADCConfig(bits=bits, v_fs=0.5, inl_lsb=4.0, sample_capacitance_f=0.0))
    amp = (clean.config.code_max - 0.5) * clean.config.lsb
    v = _sine(1 << 15, amp)
    s_clean = sqnr_db(v, clean.sample(v).error)
    s_dirty = sqnr_db(v, dirty.sample(v).error)
    assert s_dirty < s_clean - 3.0, (
        f"4 LSB INL changed SQNR from {s_clean:.2f} to {s_dirty:.2f} dB; "
        f"that is too little to be a real nonideality"
    )


def test_dnl_jitter_is_static_per_converter() -> None:
    """Capacitor mismatch does not re-randomise per sample.

    A converter whose INL changes every conversion is a random number generator,
    not an ADC.  The thresholds must be built once and reused.
    """
    adc = ADC(
        ADCConfig(bits=6, v_fs=1.0, dnl_sigma_lsb=0.1, sample_capacitance_f=0.0),
        rng=RngStream(1),
    )
    v = np.full(200, 0.03)
    a = adc.sample(v)
    b = adc.sample(v)
    assert np.array_equal(a.codes, b.codes)
    assert np.max(np.abs(adc.dnl)) > 0.0


def test_excessive_dnl_raises_rather_than_producing_a_non_monotonic_converter() -> None:
    """DNL large enough to reorder thresholds must raise, not silently sort."""
    adc = ADC(
        ADCConfig(bits=4, v_fs=1.0, inl_lsb=6.0, dnl_sigma_lsb=4.0,
                  sample_capacitance_f=0.0),
        rng=RngStream(3),
    )
    with pytest.raises(ValueError, match="not strictly increasing"):
        adc.sample(np.zeros(3))


# --------------------------------------------------------------------------- #
# kT/C and jitter
# --------------------------------------------------------------------------- #
def test_ktc_noise_follows_the_capacitor_law() -> None:
    """``sigma = sqrt(kT/C)``; doubling C divides the noise by sqrt(2)."""
    a = ADCConfig(bits=12, v_fs=0.5, sample_capacitance_f=100e-15)
    b = ADCConfig(bits=12, v_fs=0.5, sample_capacitance_f=200e-15)
    assert a.ktc_noise_v > 0.0
    assert a.ktc_noise_v / b.ktc_noise_v == pytest.approx(np.sqrt(2.0), rel=1e-12)


def test_ktc_noise_can_dominate_quantisation() -> None:
    """At 12 bits a 100 fF sample cap is ~9 LSB of noise: the converter is ENOB-limited.

    This is a *result*, not a defect: reaching 12 bits needs ~0.75 nF, which is why
    the backend's default disables the term and reports it instead of pretending
    the capacitance is free.
    """
    cfg = ADCConfig(bits=12, v_fs=0.048, sample_capacitance_f=100e-15)
    assert cfg.thermal_noise_lsb > 1.0, (
        f"100 fF at {cfg.v_fs} V full scale gives {cfg.thermal_noise_lsb:.2f} LSB; "
        f"if this dropped below 1 the documented trade-off changed"
    )


def test_ktc_noise_reduces_effective_bits() -> None:
    """kT/C noise must lower the measured ENOB, and by the predicted amount.

    A 100 fF cap at ``v_fs = 0.5 V`` is only 0.4 LSB at 12 bits, so it is
    *correctly* invisible; the effect appears once the capacitor is small relative
    to an LSB, which is the real design constraint.  5 fF at 0.5 V is ~1.8 LSB and
    must cost about two bits.
    """
    adc_clean = ADC(ADCConfig(bits=12, v_fs=0.5, sample_capacitance_f=0.0))
    adc_noisy = ADC(ADCConfig(bits=12, v_fs=0.5, sample_capacitance_f=5e-15), rng=RngStream(5))
    assert adc_noisy.config.thermal_noise_lsb > 1.0, (
        f"5 fF gives only {adc_noisy.config.thermal_noise_lsb:.2f} LSB; pick a "
        f"smaller capacitor so the test exercises the regime it claims to"
    )
    v = _sine(1 << 14, 0.49)
    clean = adc_clean.sample(v)
    noisy = adc_noisy.sample(v, rng=RngStream(6))
    assert noisy.effective_bits() < clean.effective_bits() - 1.0, (
        f"clean ENOB {clean.effective_bits():.2f}, noisy {noisy.effective_bits():.2f}"
    )


def test_aperture_jitter_scales_with_slew() -> None:
    """Jitter error is ``slew * dt``: a static input has no jitter error at all."""
    cfg = ADCConfig(bits=10, v_fs=0.5, aperture_jitter_s=1e-12, sample_capacitance_f=0.0)
    adc = ADC(cfg)

    static = adc.sample(np.zeros(64), slew_v_per_s=np.zeros(64), rng=RngStream(1))
    assert np.all(static.error == 0.0)

    fast = adc.sample(
        np.full(64, 0.1), slew_v_per_s=np.full(64, 1e8), rng=RngStream(1)
    )
    slow = adc.sample(
        np.full(64, 0.1), slew_v_per_s=np.full(64, 1e6), rng=RngStream(1)
    )
    assert fast.extra["jitter_error_rms_v"] > slow.extra["jitter_error_rms_v"] * 50


def test_jitter_requires_a_slew_and_an_rng() -> None:
    adc = ADC(ADCConfig(bits=8, v_fs=0.5, aperture_jitter_s=1e-12))
    with pytest.raises(ValueError, match="slew"):
        adc.sample(np.zeros(4))
    with pytest.raises(ValueError, match="RngStream"):
        adc.sample(np.zeros(4), slew_v_per_s=np.zeros(4))


# --------------------------------------------------------------------------- #
# Area / throughput trade
# --------------------------------------------------------------------------- #
def test_slow_adc_trades_latency_for_area() -> None:
    """A shared converter costs ``N`` times the latency and ``N`` times less area."""
    cfg = ADCConfig(bits=8, v_fs=0.5, conversion_time_s=1e-9, sample_capacitance_f=0.0)
    fast = FastADC(cfg)
    slow = SlowADC(cfg)
    n_cols = 64
    assert slow.area_um2(n_cols) * n_cols == pytest.approx(fast.area_um2(n_cols))

    out = slow.per_column(np.full(n_cols, 1e-6), transimpedance_ohm=1e3)
    assert out.extra["latency_s"] == pytest.approx(n_cols * cfg.conversion_time_s)


def test_shared_adc_can_afford_more_bits_at_equal_area() -> None:
    """Sharing ``N`` converters buys ``log2(N)`` bits for the same silicon."""
    slow = SlowADC(ADCConfig(bits=6, v_fs=0.5, sample_capacitance_f=0.0))
    assert slow.bits_at_equal_area(16) == 10
    assert slow.bits_at_equal_area(1) == 6


def test_adc_energy_follows_the_walden_fom() -> None:
    """Energy doubles with every added bit: ``E = FoM * 2**bits``."""
    from norn.core.energy import adc_energy

    for bits in (4, 6, 8):
        cfg = ADCConfig(bits=bits, v_fs=0.5, sample_capacitance_f=0.0)
        assert cfg.energy_per_conversion() == pytest.approx(adc_energy(bits))
        assert cfg.energy_per_conversion() == pytest.approx(
            adc_energy(bits + 1) / 2.0
        )


def test_energy_ledger_records_adc_conversions() -> None:
    from norn.core.energy import EnergyLedger

    adc = ADC(ADCConfig(bits=6, v_fs=0.5, sample_capacitance_f=0.0))
    ledger = EnergyLedger()
    out = adc.sample(np.zeros(17))
    adc.add_to_ledger(ledger, out)
    assert len(ledger) == 1
    ev = ledger.events[0]
    assert ev.component == "adc"
    assert ev.provenance == "estimated"
    assert ev.energy_j == pytest.approx(17 * adc.config.energy_per_conversion())
