"""Core contract, units, energy and fixed-point invariants.

These tests belong to the coordinator: they guard the interfaces every other
module depends on, so they must pass before any subsystem result is trusted.
"""

from __future__ import annotations

import numpy as np
import pytest

from norn.core.contracts import LayerShape, MatVecRequest, QuantSpec, QuantTensor
from norn.core.energy import (
    DEFAULT_TECH,
    EnergyLedger,
    adc_energy,
    dac_energy,
    dram_read_energy,
    mac_energy,
    sram_read_energy,
)
from norn.core.fixedpoint import (
    accumulate_int,
    clamp_int,
    int32_saturating_add,
    round_half_to_even,
    saturate_int,
    two_complement_value,
)
from norn.core.rng import RngStream
from norn.core.units import (
    K_B,
    Q_E,
    T_AMBIENT,
    thermal_noise_psd,
)


# --------------------------------------------------------------------------- #
# QuantSpec
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bits", [2, 4, 8, 16])
def test_quant_spec_ranges(bits: int) -> None:
    q = QuantSpec(bits)
    assert q.qmax == 2 ** (bits - 1) - 1
    assert q.qmin == -(2 ** (bits - 1))
    assert q.levels == 2**bits


def test_quant_spec_rejects_asymmetric() -> None:
    with pytest.raises(NotImplementedError):
        QuantSpec(8, symmetric=False)


@pytest.mark.parametrize("bits", [0, 1, 33])
def test_quant_spec_rejects_bad_width(bits: int) -> None:
    with pytest.raises(ValueError):
        QuantSpec(bits)


def test_quant_tensor_rejects_out_of_range_codes() -> None:
    spec = QuantSpec(4)  # qmax = 7
    with pytest.raises(ValueError):
        QuantTensor(np.array([8], dtype=np.int32), 1.0, spec)
    with pytest.raises(ValueError):
        QuantTensor(np.array([-9], dtype=np.int32), 1.0, spec)


def test_quant_tensor_rejects_float_codes() -> None:
    with pytest.raises(TypeError):
        QuantTensor(np.array([1.0]), 1.0, QuantSpec(8))


def test_quant_tensor_dequantize_per_tensor() -> None:
    spec = QuantSpec(8)
    codes = np.array([[1, -2], [3, 0]], dtype=np.int32)
    qt = QuantTensor(codes, 0.5, spec)
    np.testing.assert_allclose(qt.dequantize(), codes * 0.5)


def test_quant_tensor_dequantize_per_channel_axis0() -> None:
    spec = QuantSpec(8, axis=0)
    codes = np.array([[2, 4], [1, 1]], dtype=np.int32)
    scale = np.array([0.25, 0.5])
    qt = QuantTensor(codes, scale, spec)
    np.testing.assert_allclose(qt.dequantize(), codes * scale[:, None])


# --------------------------------------------------------------------------- #
# Rounding and saturation
# --------------------------------------------------------------------------- #
def test_round_half_to_even_matches_rint() -> None:
    x = np.array([0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 0.4999, -0.5001])
    got = round_half_to_even(x)
    np.testing.assert_array_equal(got, np.array([0.0, 2.0, 2.0, -0.0, -2.0, -2.0, 0.0, -1.0]))


def test_round_half_to_even_rejects_nonfinite() -> None:
    with pytest.raises(ValueError):
        round_half_to_even(np.array([1.0, np.nan]))


def test_saturate_int_clamps_not_wraps() -> None:
    # 4-bit symmetric range is [-7, 7]; 8 must become 7, not -8.
    got = saturate_int(np.array([8.0, -8.0, 6.6, -6.6]), 4)
    np.testing.assert_array_equal(got, np.array([7, -7, 7, -7]))
    assert got.dtype == np.int32


def test_saturate_int_boundary_values() -> None:
    assert saturate_int(np.array([7.0]), 4)[0] == 7
    assert saturate_int(np.array([-7.0]), 4)[0] == -7
    assert saturate_int(np.array([7.4999]), 4)[0] == 7


def test_clamp_int_no_rounding() -> None:
    np.testing.assert_array_equal(
        clamp_int(np.array([100, -100, 3]), 4), np.array([7, -7, 3], dtype=np.int32)
    )


def test_int32_saturating_add_saturates() -> None:
    hi = np.int64(2**31 - 1)
    got = int32_saturating_add(np.array([hi], dtype=np.int64), np.array([10], dtype=np.int64))
    assert got[0] == 2**31 - 1


def test_int32_saturating_add_normal() -> None:
    got = int32_saturating_add(np.array([5, -5]), np.array([3, 3]))
    np.testing.assert_array_equal(got, np.array([8, -2], dtype=np.int32))


def test_two_complement_value() -> None:
    assert two_complement_value(0b0111, 4) == 7
    assert two_complement_value(0b1000, 4) == -8
    assert two_complement_value(0b1111, 4) == -1
    assert two_complement_value(0xFFFFFFFF, 32) == -1


# --------------------------------------------------------------------------- #
# Integer accumulation
# --------------------------------------------------------------------------- #
def test_accumulate_int_matches_reference() -> None:
    rng = np.random.default_rng(0)
    x = rng.integers(-7, 8, size=(3, 5)).astype(np.int32)
    w = rng.integers(-7, 8, size=(4, 5)).astype(np.int32)
    got = accumulate_int(x, w)
    np.testing.assert_array_equal(got, x.astype(np.int64) @ w.astype(np.int64).T)


def test_accumulate_int_no_overflow_at_int32_scale() -> None:
    # worst case: K=4096, all products = 127*127
    k = 4096
    x = np.full((1, k), 127, dtype=np.int32)
    w = np.full((1, k), 127, dtype=np.int32)
    acc = accumulate_int(x, w)
    assert acc[0, 0] == 127 * 127 * k
    assert acc[0, 0] < 2**31  # must fit int32 accumulator


# --------------------------------------------------------------------------- #
# RNG determinism — reproducibility is a hard project requirement
# --------------------------------------------------------------------------- #
def test_rng_streams_are_reproducible() -> None:
    a = RngStream(1234).child("device").normal(size=5)
    b = RngStream(1234).child("device").normal(size=5)
    np.testing.assert_array_equal(a, b)


def test_rng_children_are_independent() -> None:
    root = RngStream(1234)
    a = root.child("a").normal(size=8)
    b = root.child("b").normal(size=8)
    assert not np.allclose(a, b)
    assert np.corrcoef(a, b)[0, 1] < 0.9


def test_rng_reseed_is_deterministic() -> None:
    s = RngStream(7)
    s.reseed(3)
    a = s.normal(size=4)
    s.reseed(3)
    b = s.normal(size=4)
    np.testing.assert_array_equal(a, b)
    s.reseed(4)
    assert not np.allclose(a, s.normal(size=4))


# --------------------------------------------------------------------------- #
# Energy ledger: provenance discipline
# --------------------------------------------------------------------------- #
def test_ledger_sums_events() -> None:
    led = EnergyLedger()
    led.add("dac", "sample", 1e-12, "estimated")
    led.add("adc", "sample", 2e-12, "estimated", count=3)
    assert led.total_j == pytest.approx(1e-12 + 6e-12)
    assert led.by_component()["adc"] == pytest.approx(6e-12)


def test_ledger_blocks_fake_measured_energy() -> None:
    led = EnergyLedger()
    with pytest.raises(PermissionError):
        led.add("gpu", "inference", 1.0, "measured")


def test_ledger_allows_measured_only_with_capability() -> None:
    led = EnergyLedger(measured_capability=True)
    led.add("psu", "inference", 1.0, "measured")
    assert led.total_j == pytest.approx(1.0)


def test_ledger_rejects_negative_and_nonfinite() -> None:
    led = EnergyLedger()
    with pytest.raises(ValueError):
        led.add("x", "y", -1e-12, "estimated")
    with pytest.raises(ValueError):
        led.add("x", "y", float("inf"), "estimated")


def test_ledger_merge_preserves_events() -> None:
    a, b = EnergyLedger(), EnergyLedger()
    a.add("dac", "s", 1e-12, "estimated")
    b.add("adc", "s", 2e-12, "estimated")
    a.merge(b)
    assert len(a) == 2
    assert a.total_j == pytest.approx(3e-12)


# --------------------------------------------------------------------------- #
# Energy model monotonicity — the architectural conclusions depend on these
# --------------------------------------------------------------------------- #
def test_adc_energy_scales_with_2_to_the_bits() -> None:
    assert adc_energy(8) == pytest.approx(2 * adc_energy(7))
    assert adc_energy(10) / adc_energy(4) == pytest.approx(2**6)


def test_dac_cheaper_than_adc_per_step() -> None:
    # DACs are structurally cheaper than ADCs at the same resolution; if this
    # ever flips, the technology table has been corrupted.
    assert dac_energy(8) < adc_energy(8)


def test_dram_read_dominates_sram_read() -> None:
    assert dram_read_energy(32) > 100 * sram_read_energy(32)


def test_a_weight_fetch_from_dram_costs_more_than_the_mac() -> None:
    """This single inequality is Norn's entire motivation.

    Reading one INT4 weight from DRAM (~80 pJ) must dwarf one INT4 MAC
    (~0.16 pJ).  If this is false, compute-in-memory has no case at all and the
    project should stop.
    """
    assert dram_read_energy(4) > 100 * mac_energy(4)
    # ...but reading it from on-chip SRAM must NOT, otherwise even a purely
    # digital accelerator with weights resident on chip would be pointless.
    assert sram_read_energy(4) < 10 * mac_energy(4)


def test_tech_table_is_internally_consistent() -> None:
    t = DEFAULT_TECH
    assert t.e_mac_int4 < t.e_mac_int8 < t.e_mul_fp32
    assert t.e_add_int32 < t.e_add_fp32
    assert t.fom_dac < t.fom_adc
    assert t.e_sram_bit < t.e_dram_bit


# --------------------------------------------------------------------------- #
# Physics constants
# --------------------------------------------------------------------------- #
def test_thermal_noise_psd_matches_4kt_over_r() -> None:
    r = 1e6
    assert thermal_noise_psd(r) == pytest.approx(4 * K_B * T_AMBIENT / r)


def test_thermal_noise_current_for_1mohm_at_300k() -> None:
    # sqrt(4kT/R) with R=1e6 at 300K ~ 128.7 fA/sqrt(Hz); sanity-check physics.
    psd = thermal_noise_psd(1e6, 300.0)
    assert np.sqrt(psd) == pytest.approx(1.287e-13, rel=2e-3)


def test_boltzmann_and_charge_are_exact_si() -> None:
    assert K_B == 1.380649e-23
    assert Q_E == 1.602176634e-19


# --------------------------------------------------------------------------- #
# Shape conventions — the single most common source of transposition bugs
# --------------------------------------------------------------------------- #
def test_layer_shape_crossbar_is_transposed() -> None:
    s = LayerShape("q_proj", out_features=8, in_features=4)
    assert s.crossbar_shape == (4, 8)  # (K rows, N cols)
    assert s.macs == 32


def test_matvec_request_batch_and_in_features() -> None:
    x = np.zeros((3, 7))
    r = MatVecRequest("w", x=x)
    assert r.batch == 3
    assert r.in_features == 7
    r1 = MatVecRequest("w", x=np.zeros(7))
    assert r1.batch == 1
    assert r1.in_features == 7
