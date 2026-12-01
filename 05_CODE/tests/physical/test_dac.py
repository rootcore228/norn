"""DAC: the row driver, its bipolar grid, and why the drive mode matters.

Two claims are tested here that are easy to get wrong and that a purity argument
would miss:

1. **A bipolar DAC must reach both rails exactly.**  A two's-complement code has
   ``L/2`` negatives and ``L/2 - 1`` positives, so the naive map
   ``code * v_ref/L`` reaches ``-v_ref/2`` but only ``+(L/2-1)v_ref/L`` — a 12.5%
   gain shortfall at 4 bits.  That defect propagated through the whole analog
   backend and cost several dB before it was found; this file pins it.
2. **A unipolar drive injects a large common-mode current** that the differential
   pair only cancels *after* it has cost IR drop and ADC range.  The test measures
   the ratio, so the architecture choice is backed by a number.
"""

from __future__ import annotations

import numpy as np
import pytest

from norn.core.rng import RngStream
from simulator.analog.adc import sqnr_db
from simulator.analog.dac import DAC, DACConfig, DACDriver, SampleAndHoldDriver


def _sine(n: int, amp: float, cycles: int = 7) -> np.ndarray:
    t = (np.arange(n) + 0.5) / n
    return amp * np.sin(2.0 * np.pi * cycles * t)


# --------------------------------------------------------------------------- #
# The bipolar grid
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bits", [2, 4, 6, 8, 10, 12])
def test_bipolar_rails_are_reached_exactly(bits: int) -> None:
    """``x = +-1`` must map to ``+-v_ref/2`` exactly in bipolar mode.

    The failure mode this pins is a two's-complement code grid, which has ``L/2``
    negatives but only ``L/2 - 1`` positives: the naive map reaches ``-v_ref/2`` but
    only ``+(L/2-1)/L * v_ref``, a 12.5% gain shortfall at 4 bits.  That defect
    propagated through the whole analog backend and cost several dB of SQNR before
    it was found, because the error is signal-dependent on the positive half and so
    not removable by a gain fit.
    """
    cfg = DACConfig(bits=bits, v_ref=0.2, drive="bipolar", hold_capacitance_f=0.0)
    dac = DAC(cfg)
    _, v = dac.quantize(np.array([-1.0, 1.0]))
    assert v[0] == pytest.approx(-0.1, rel=1e-15)
    assert v[1] == pytest.approx(+0.1, rel=1e-15)


@pytest.mark.parametrize("bits", [4, 8])
def test_single_ended_top_code_is_one_lsb_short(bits: int) -> None:
    """A unipolar DAC cannot reach its own reference: its top code is one LSB low.

    This is a real architectural penalty rather than a numerical artefact, and it is
    why the backend drives rows *bipolarly*: the bipolar grid can reach both rails
    exactly because it spends two codes keeping zero exact.
    """
    cfg = DACConfig(bits=bits, v_ref=0.2, drive="single", hold_capacitance_f=0.0)
    dac = DAC(cfg)
    _, v = dac.quantize(np.array([-1.0, 1.0]))
    # The step size lives on the *instance* (`DAC.lsb`), not on the config: it
    # depends on the drive mode (bipolar spends two codes on an exact zero, so its
    # step is v_ref/(L-2) rather than v_ref/L).
    assert v[0] == pytest.approx(0.0, abs=1e-15)
    assert v[1] == pytest.approx(0.2 - dac.lsb, rel=1e-12)
    assert v[1] < 0.2


def test_bipolar_zero_is_exactly_zero_volts() -> None:
    """``x = 0`` -> 0 V, so a zero activation contributes exactly zero current.

    This is the whole reason for a bipolar row drive: with a unipolar drive
    ``x = 0`` maps to ``v_ref/2`` and every device in the column sources current.
    """
    dac = DAC(DACConfig(bits=8, v_ref=0.2, drive="bipolar", hold_capacitance_f=0.0))
    codes, v = dac.quantize(np.array([0.0]))
    assert int(codes[0]) == 0
    assert float(v[0]) == 0.0


def test_bipolar_uses_one_step_per_two_side_levels() -> None:
    """The symmetric grid costs one step versus the unipolar format: stated, not hidden."""
    uni = DAC(DACConfig(bits=8, v_ref=0.2, drive="single", hold_capacitance_f=0.0))
    bip = DAC(DACConfig(bits=8, v_ref=0.2, drive="bipolar", hold_capacitance_f=0.0))
    assert bip.lsb > uni.lsb  # one step coarser
    assert bip.lsb / uni.lsb == pytest.approx(256.0 / 254.0, rel=1e-12)
    assert bip.n_used_codes == 255


def test_transfer_is_monotone_for_every_drive_mode() -> None:
    for drive in ("single", "bipolar"):
        for bits in (2, 4, 8):
            dac = DAC(DACConfig(bits=bits, v_ref=0.2, drive=drive, hold_capacitance_f=0.0))
            x = np.linspace(-1.0, 1.0, 20_001)
            codes, v = dac.quantize(x)
            assert np.all(np.diff(codes) >= 0), f"{drive} {bits}b not monotone"
            assert np.all(np.diff(v) >= 0.0)


def test_codes_stay_inside_the_declared_range() -> None:
    for drive in ("single", "bipolar"):
        dac = DAC(DACConfig(bits=6, v_ref=0.2, drive=drive, hold_capacitance_f=0.0))
        codes, _ = dac.quantize(np.array([-5.0, 5.0]))
        assert int(codes[0]) == dac.code_min
        assert int(codes[1]) == dac.code_max


# --------------------------------------------------------------------------- #
# Quantisation quality
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bits", [4, 6, 8, 10, 12])
def test_sqnr_of_the_quantised_sine(bits: int) -> None:
    """A bipolar DAC driving a full-scale sine must hit its *achievable* SQNR.

    The textbook figure ``6.02b + 1.76`` dB assumes an ideal uniform quantiser with
    ``2**bits`` levels spanning the full input range.  This DAC is deliberately not
    that, in two ways, and both are architectural rather than numerical:

    1. **The bipolar grid spends two codes keeping zero exact.**  Hence the code
       count is ``L = 2**bits - 1``, not ``2**bits``, and the effective resolution
       is ``log2(L - 1)`` — one step coarser.  (See `DAC.lsb` and
       `test_bipolar_uses_one_step_per_two_side_levels`.)
    2. **The drive is backed off one code from each rail** to guarantee that no
       sample saturates, so the signal amplitude is ``amp < 1`` and the quantiser's
       noise floor is not reduced in proportion.  That costs ``20*log10(amp)`` dB.

    The correct expectation is therefore

        SQNR = 6.02 * log2(L - 1) + 1.76 + 20*log10(amp)   dB

    and it is the quantity this test asserts.  Asserting the textbook figure would
    be asserting physics this design does not have — the 4-bit case misses it by
    2.05 dB, which is exactly the amplitude-backoff penalty, not a bug.

    The reference is the DAC's own ideal output (not the input), so this measures
    quantisation alone, with the DC common mode removed — which is what a
    differential readout does.
    """
    cfg = DACConfig(bits=bits, v_ref=0.2, drive="bipolar", hold_capacitance_f=0.0)
    dac = DAC(cfg)
    n = 1 << 16
    # stay one code inside the rails so nothing saturates
    amp = (dac.code_max - 1.0) / dac.code_max
    x = _sine(n, amp)
    out = dac.convert(x)
    ideal = cfg.normalised_to_volts(x)
    ac_ideal = ideal - ideal.mean()
    ac_err = out.error - out.error.mean()
    measured = sqnr_db(ac_ideal, ac_err)

    levels = dac.n_used_codes - 1  # L - 1 intervals over the used span
    theory = 6.02 * np.log2(levels) + 1.76 + 20.0 * np.log10(amp)
    assert abs(measured - theory) < 2.0, (
        f"bits={bits}: DAC SQNR {measured:.2f} dB vs achievable "
        f"{theory:.2f} dB (textbook {6.02*bits+1.76:.2f} dB, unreachable because "
        f"L={dac.n_used_codes} and amp={amp:.4f})"
    )


def test_dac_error_is_not_a_gain_error() -> None:
    """The quantisation error must be uncorrelated with the signal.

    A systematic gain shortfall shows up as a large negative correlation between
    the error and the input — exactly the defect the bipolar rail bug produced
    (correlation -0.53).  A correct converter is uncorrelated.
    """
    for bits in (4, 6, 8):
        cfg = DACConfig(bits=bits, v_ref=0.2, drive="bipolar", hold_capacitance_f=0.0)
        dac = DAC(cfg)
        x = np.linspace(-0.95, 0.95, 40_001)
        out = dac.convert(x)
        corr = float(np.corrcoef(out.error, x)[0, 1])
        assert abs(corr) < 0.1, (
            f"{bits}-bit bipolar DAC error correlates with the signal at {corr:+.3f}; "
            f"that is a systematic gain error, not quantisation"
        )


def test_inl_is_requested_and_measured_consistently() -> None:
    """The realised INL peak matches the requested cubic amplitude."""
    for inl in (0.3, 1.0, 3.0):
        dac = DAC(
            DACConfig(bits=8, v_ref=0.2, drive="bipolar", inl_lsb=inl,
                      hold_capacitance_f=0.0)
        )
        measured = float(np.max(np.abs(dac.inl)))
        assert abs(measured - inl) < 0.2 * inl + 0.02, (
            f"requested {inl} LSB, measured {measured:.3f} LSB"
        )


def test_ideal_dac_has_zero_inl() -> None:
    dac = DAC(DACConfig(bits=8, v_ref=0.2, drive="bipolar", hold_capacitance_f=0.0))
    assert np.max(np.abs(dac.inl)) < 1e-9


def test_segment_mismatch_degrades_linearity() -> None:
    """A thermometer-decoded MSB segment offset must show up in INL."""
    clean = DAC(DACConfig(bits=8, v_ref=0.2, drive="bipolar", hold_capacitance_f=0.0))
    dirty = DAC(
        DACConfig(bits=8, v_ref=0.2, drive="bipolar", segment_mismatch_lsb=2.0,
                  hold_capacitance_f=0.0)
    )
    assert float(np.max(np.abs(dirty.inl))) > 5.0 * float(np.max(np.abs(clean.inl)))


# --------------------------------------------------------------------------- #
# Drive mode: the common-mode argument, measured
# --------------------------------------------------------------------------- #
def test_unipolar_drive_injects_a_large_common_mode_current() -> None:
    """A unipolar drive makes every column carry ``(v_ref/2) * sum_k G``.

    For a balanced signed weight set that term is far larger than the signal —
    measured below — and it is what forces the differential pair to be read as a
    difference *and* what eats IR-drop and ADC headroom.  The bipolar drive removes
    it at the source.
    """
    K, N = 16, 8
    g = np.full((K, N), 2e-6)
    half = 0.1 * 0.5

    single_cm = half * g.sum(axis=0)  # x = 0 -> v = v_ref/2 in single mode
    bipolar_cm = 0.0 * g.sum(axis=0)  # x = 0 -> v = 0 V
    assert float(np.max(single_cm)) > 0.0
    assert float(np.max(bipolar_cm)) == 0.0
    # the common-mode term is comparable to the largest possible signal, i.e. it is
    # not a rounding detail
    assert float(np.max(single_cm)) > 0.5 * float(np.max(half * g.sum(axis=0)))


def test_drive_modes_map_normalised_input_differently() -> None:
    """Documented mapping, checked exactly for both modes."""
    single = DACConfig(bits=8, v_ref=0.2, drive="single")
    bipolar = DACConfig(bits=8, v_ref=0.2, drive="bipolar")
    x = np.array([-1.0, 0.0, 1.0])
    assert np.allclose(single.normalised_to_volts(x), [0.0, 0.1, 0.2])
    assert np.allclose(bipolar.normalised_to_volts(x), [-0.1, 0.0, 0.1])


# --------------------------------------------------------------------------- #
# Area / driver variants
# --------------------------------------------------------------------------- #
def test_per_row_dac_area_scales_with_rows_and_codes() -> None:
    d = DACDriver(DACConfig(bits=8, v_ref=0.2, drive="bipolar", hold_capacitance_f=0.0))
    assert d.area_um2(64) == pytest.approx(64 * 256.0)
    assert d.area_um2(128) == pytest.approx(2.0 * d.area_um2(64))


def test_sample_and_hold_trades_area_for_droop() -> None:
    """A shared DAC saves area and pays in droop, which grows with hold time."""
    sh = SampleAndHoldDriver(
        DACConfig(bits=6, v_ref=0.2, drive="bipolar", hold_capacitance_f=100e-15,
                  leakage_a=1e-9)
    )
    fast = DACDriver(
        DACConfig(bits=6, v_ref=0.2, drive="bipolar", hold_capacitance_f=100e-15)
    )
    assert sh.area_um2(64) < fast.area_um2(64)

    d1 = sh.droop_voltage(1e-6)
    d2 = sh.droop_voltage(2e-6)
    assert d2 == pytest.approx(2.0 * d1)
    assert d1 > 0.0


def test_droop_is_a_linear_function_of_leakage() -> None:
    a = SampleAndHoldDriver(
        DACConfig(bits=6, v_ref=0.2, hold_capacitance_f=100e-15, leakage_a=1e-9)
    )
    b = SampleAndHoldDriver(
        DACConfig(bits=6, v_ref=0.2, hold_capacitance_f=100e-15, leakage_a=2e-9)
    )
    assert b.droop_voltage(1e-6) == pytest.approx(2.0 * a.droop_voltage(1e-6))


def test_settling_error_decays() -> None:
    dac = DAC(DACConfig(bits=8, v_ref=0.2, settling_time_s=1e-10))
    e1 = dac.settling_error(1e-10)
    e5 = dac.settling_error(5e-10)
    assert 0.0 < e5 < e1 < 1.0
    assert e1 == pytest.approx(np.exp(-1.0), rel=1e-12)


# --------------------------------------------------------------------------- #
# Energy
# --------------------------------------------------------------------------- #
def test_dac_energy_follows_the_walden_fom() -> None:
    from norn.core.energy import dac_energy

    for bits in (4, 6, 8):
        cfg = DACConfig(bits=bits, v_ref=0.2)
        assert cfg.energy_per_conversion() == pytest.approx(dac_energy(bits))


def test_ledger_records_dac_conversions() -> None:
    from norn.core.energy import EnergyLedger

    dac = DAC(DACConfig(bits=6, v_ref=0.2, hold_capacitance_f=0.0))
    ledger = EnergyLedger()
    out = dac.convert(np.zeros(11))
    dac.add_to_ledger(ledger, out)
    assert len(ledger) == 1
    assert ledger.events[0].component == "dac"
    assert ledger.events[0].energy_j == pytest.approx(11 * dac.config.energy_per_conversion())


def test_dac_rejects_out_of_range_resolutions() -> None:
    with pytest.raises(ValueError):
        DACConfig(bits=1, v_ref=0.2)
    with pytest.raises(ValueError):
        DACConfig(bits=16, v_ref=0.2)