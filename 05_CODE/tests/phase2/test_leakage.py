"""Unit tests for `norn.energy.leakage`.

The point of this file is to make four classes of error impossible to introduce
without a failing test:

1. **Unit slip.**  A watt must never be added to a joule.  ``1 W * 1 s == 1 J``
   exactly, and ``WorkloadEnergy`` refuses to exist when ``static_j`` does not
   equal ``leakage_w * duration_s``.
2. **Additivity.**  Every term in ``breakdown()`` sums to ``total_j``; nothing is
   double counted and nothing is dropped.
3. **Monotonicity.**  Static energy and static power are non-decreasing in area
   and in duration, with the degenerate endpoints checked exactly.
4. **Labelling.**  No API returns a bare number that mixes the two quantities,
   and no field name is ambiguous about its unit.

No test in this file asserts anything about measured hardware.  There is no
power meter and no silicon; that constraint is tested directly
(`test_no_measured_label_possible`).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from norn.energy.leakage import (
    ENERGY_FIELDS,
    LEAKAGE_DENSITY_BAND_W_PER_MM2,
    LEAKAGE_DENSITY_NOMINAL_W_PER_MM2,
    STATIC_PROVENANCE_NOTE,
    UNIT_BY_KEY,
    LeakageConfig,
    StaticPower,
    WorkloadEnergy,
    converter_static_power_w,
    leakage_power_w,
    static_energy_j,
    static_power_w,
)

# --------------------------------------------------------------------------- #
# 1. Unit correctness
# --------------------------------------------------------------------------- #
def test_unit_identity_one_watt_one_second():
    """1 W for 1 s is exactly 1 J.  The baseline unit test for the whole module.

    Exact equality, not ``approx``: this is pure multiplication by one, and any
    need for a tolerance here would mean a factor has crept in.
    """
    assert static_energy_j(1.0, 1.0) == 1.0
    assert static_energy_j(1.0, 2.5) == 2.5
    assert static_energy_j(2.0, 0.5) == 1.0


def test_leakage_power_is_density_times_area():
    """W/mm^2 * mm^2 = W, checked against hand arithmetic."""
    cfg = LeakageConfig(density_w_per_mm2=0.05)
    assert leakage_power_w(100.0, cfg) == pytest.approx(5.0, rel=1e-15)
    assert leakage_power_w(0.0, cfg) == 0.0
    # A 3373 mm^2 system at 0.05 W/mm^2: the figure quoted in docs/limitations L1.
    assert leakage_power_w(3373.0, cfg) == pytest.approx(168.65, rel=1e-12)


def test_duration_scales_energy_not_power():
    """Power is independent of duration; energy is linear in it."""
    sp = static_power_w(100.0, LeakageConfig(density_w_per_mm2=0.05))
    assert sp.total_w == pytest.approx(5.0, rel=1e-15)
    e1 = WorkloadEnergy.compose(duration_s=1e-6, static=sp)
    e2 = WorkloadEnergy.compose(duration_s=2e-6, static=sp)
    assert e1.leakage_w == e2.leakage_w
    assert e2.static_j == pytest.approx(2.0 * e1.static_j, rel=1e-15)


def test_static_j_equals_leakage_w_times_duration():
    """The identity the dataclass enforces, verified from the outside too."""
    sp = static_power_w(250.0, LeakageConfig(density_w_per_mm2=0.03),
                        n_converters=1000)
    for t in (0.0, 1e-9, 1e-6, 1.0, 3.7):
        w = WorkloadEnergy.compose(duration_s=t, static=sp)
        assert w.static_j == pytest.approx(w.leakage_w * t, rel=1e-15, abs=0.0)


def test_workload_energy_rejects_broken_unit_identity():
    """A ``static_j`` that is not ``P*T`` must be rejected, not silently accepted."""
    with pytest.raises(ValueError, match="does not equal leakage_w"):
        WorkloadEnergy(
            dynamic_j=1e-3,
            static_j=1e-3,          # wrong: this is the power, not the energy
            leakage_w=1.0,
            converter_j=0.0,
            memory_read_j=0.0,
            memory_write_j=0.0,
            interconnect_j=0.0,
            duration_s=1e-6,
        )


def test_zero_duration_has_zero_static_energy():
    """Zero duration is exactly zero J, not a small number and not an error."""
    sp = static_power_w(500.0, LeakageConfig(density_w_per_mm2=0.2))
    w = WorkloadEnergy.compose(duration_s=0.0, static=sp, logic_dynamic_j=1e-9)
    assert w.static_j == 0.0
    assert w.converter_j == 0.0
    assert w.dynamic_j == 1e-9
    assert w.total_j == 1e-9


def test_dynamic_only_constructor_has_explicit_zero_static():
    """"Dynamic only" is a value with static == 0, not an absent concept."""
    w = WorkloadEnergy.dynamic_only(duration_s=1e-6, logic_dynamic_j=5e-9)
    assert w.static_j == 0.0
    assert w.leakage_w == 0.0
    assert w.converter_j == 0.0
    assert w.total_j == 5e-9
    assert w.breakdown()["static_j"]["value"] == 0.0


# --------------------------------------------------------------------------- #
# 2. Additivity
# --------------------------------------------------------------------------- #
def test_breakdown_terms_sum_to_total():
    sp = static_power_w(300.0, LeakageConfig(density_w_per_mm2=0.05),
                        n_converters=2000)
    w = WorkloadEnergy.compose(
        duration_s=2e-6, static=sp,
        conversion_dynamic_j=1e-9, memory_read_j=2e-9, memory_write_j=3e-9,
        interconnect_j=4e-9, logic_dynamic_j=5e-9,
    )
    b = w.breakdown()
    dynamic_sum = sum(b[k]["value"] for k in (
        "conversion_dynamic_j", "memory_read_j", "memory_write_j",
        "interconnect_j", "logic_dynamic_j"))
    assert dynamic_sum == pytest.approx(w.dynamic_j, rel=1e-15)
    static_sum = b["converter_j"]["value"] + b["logic_static_j"]["value"]
    assert static_sum == pytest.approx(w.static_j, rel=1e-15)
    assert b["total_j"]["value"] == pytest.approx(w.dynamic_j + w.static_j, rel=1e-15)


def test_static_power_decomposition_is_additive():
    """logic + converter == total, and neither is counted twice."""
    sp = static_power_w(200.0, LeakageConfig(density_w_per_mm2=0.05),
                        n_converters=10_000)
    assert sp.logic_leakage_w + sp.converter_leakage_w == pytest.approx(
        sp.total_w, rel=1e-15)
    assert sp.logic_area_mm2 == pytest.approx(sp.area_mm2 - sp.converter_area_mm2)


def test_area_model_and_total_power_agree():
    """In 'area' mode, ``total_w`` must equal ``density * area`` exactly."""
    cfg = LeakageConfig(density_w_per_mm2=0.05, converter_model="area")
    sp = static_power_w(210.84, cfg, n_converters=204_800)
    assert sp.total_w == pytest.approx(sp.area_only_w, rel=1e-15)


def test_per_block_and_area_models_agree_at_nominal_density():
    """The two converter parameterisations describe the same silicon.

    At 0.05 W/mm^2 the per-converter 50 uW over 1000 um^2 *is* 0.05 W/mm^2, so
    the two models must coincide.  This ties the two constants together: if one
    drifts, this fails.
    """
    cfg_area = LeakageConfig(density_w_per_mm2=0.05, converter_model="area")
    cfg_block = LeakageConfig(density_w_per_mm2=0.05, converter_model="per_block")
    a = static_power_w(210.84, cfg_area, n_converters=204_800).total_w
    b = static_power_w(210.84, cfg_block, n_converters=204_800).total_w
    assert b == pytest.approx(a, rel=1e-9)


def test_no_double_counting_when_converters_are_zero():
    cfg = LeakageConfig(density_w_per_mm2=0.05)
    with_c = static_power_w(200.0, cfg, n_converters=1000).total_w
    without_c = static_power_w(200.0, cfg, n_converters=0).total_w
    assert with_c == pytest.approx(without_c, rel=1e-15)


# --------------------------------------------------------------------------- #
# 3. Monotonicity
# --------------------------------------------------------------------------- #
def test_leakage_power_increases_in_area():
    cfg = LeakageConfig(density_w_per_mm2=0.05)
    areas = [0.0, 1.0, 10.0, 100.0, 3373.0]
    powers = [leakage_power_w(a, cfg) for a in areas]
    assert all(b >= a for a, b in zip(powers, powers[1:]))
    assert powers[0] == 0.0


def test_static_energy_increases_in_duration():
    sp = static_power_w(100.0, LeakageConfig(density_w_per_mm2=0.05))
    durs = [0.0, 1e-9, 1e-6, 1e-3, 1.0]
    energies = [static_energy_j(sp.total_w, t) for t in durs]
    assert all(b >= a for a, b in zip(energies, energies[1:]))
    assert energies[0] == 0.0


def test_static_energy_increases_in_density():
    energies = [static_energy_j(leakage_power_w(100.0,
                                                LeakageConfig(density_w_per_mm2=r)),
                                1e-6)
                for r in LEAKAGE_DENSITY_BAND_W_PER_MM2]
    assert energies[1] > energies[0]


def test_static_fraction_increases_with_duration():
    """The longer the interval, the larger the static share of total energy."""
    sp = static_power_w(100.0, LeakageConfig(density_w_per_mm2=0.05))
    fracs = [WorkloadEnergy.compose(duration_s=t, static=sp,
                                    logic_dynamic_j=1e-6).static_fraction
             for t in (1e-9, 1e-7, 1e-5)]
    assert all(b > a for a, b in zip(fracs, fracs[1:]))
    assert 0.0 <= fracs[0] and fracs[-1] <= 1.0


def test_band_edges_bracket_the_nominal_density():
    lo, hi = LEAKAGE_DENSITY_BAND_W_PER_MM2
    assert lo < LEAKAGE_DENSITY_NOMINAL_W_PER_MM2 < hi
    # A config must lie inside its own declared band.
    LeakageConfig(density_w_per_mm2=lo)
    LeakageConfig(density_w_per_mm2=hi)
    with pytest.raises(ValueError, match="outside its own declared band"):
        LeakageConfig(density_w_per_mm2=hi * 10)


# --------------------------------------------------------------------------- #
# 4. Labelling: no bare mixed number
# --------------------------------------------------------------------------- #
def test_breakdown_labels_every_field_with_its_unit():
    sp = static_power_w(100.0, LeakageConfig(density_w_per_mm2=0.05))
    w = WorkloadEnergy.compose(duration_s=1e-6, static=sp, logic_dynamic_j=1e-9)
    b = w.breakdown()
    for key, entry in b.items():
        assert set(entry) == {"value", "unit", "label"}, key
        assert entry["unit"] == UNIT_BY_KEY[key], key
        assert entry["label"] == "estimated", key
    # watts and joules never share a key
    assert UNIT_BY_KEY["leakage_w"] == "W"
    assert UNIT_BY_KEY["static_j"] == "J"
    assert UNIT_BY_KEY["dynamic_j"] == "J"


def test_every_watt_field_ends_in_w_and_every_joule_field_in_j():
    """Naming discipline, checked mechanically over the declared field list."""
    for name in ENERGY_FIELDS:
        assert name.endswith(("_j", "_w")), name
    assert UNIT_BY_KEY["leakage_w"] == "W"
    for name in ENERGY_FIELDS:
        if name != "leakage_w":
            assert UNIT_BY_KEY[name] == "J", name


def test_static_and_dynamic_are_never_merged_in_a_single_unlabelled_field():
    """The two quantities must be separately reachable in every view."""
    sp = static_power_w(100.0, LeakageConfig(density_w_per_mm2=0.05))
    w = WorkloadEnergy.compose(duration_s=1.0, static=sp, logic_dynamic_j=1.0)
    # separate attributes exist
    assert w.dynamic_j == 1.0
    assert w.static_j == pytest.approx(5.0, rel=1e-15)
    assert w.total_j == pytest.approx(6.0, rel=1e-15)
    # and the flat view keeps the same separation
    flat = w.as_flat_dict()
    assert flat["dynamic_j"] == 1.0
    assert flat["static_j"] == pytest.approx(5.0, rel=1e-15)
    assert "total_j" in flat and flat["total_j"] == pytest.approx(6.0, rel=1e-15)


def test_no_measured_label_possible():
    """This environment has no power meter; nothing may claim to be measured."""
    sp = static_power_w(100.0, LeakageConfig(density_w_per_mm2=0.05))
    w = WorkloadEnergy.compose(duration_s=1e-6, static=sp)
    assert w.label != "measured"
    assert w.label == "estimated"
    assert "measured" in STATIC_PROVENANCE_NOTE or "no power meter" in STATIC_PROVENANCE_NOTE.lower()
    for entry in w.breakdown().values():
        assert entry["label"] != "measured"


# --------------------------------------------------------------------------- #
# 5. Input validation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_static_energy_rejects_bad_inputs(bad):
    with pytest.raises(ValueError):
        static_energy_j(bad, 1.0)
    with pytest.raises(ValueError):
        static_energy_j(1.0, bad)


@pytest.mark.parametrize("bad", [-1.0, float("nan")])
def test_leakage_power_rejects_bad_area(bad):
    with pytest.raises(ValueError):
        leakage_power_w(bad, LeakageConfig())


def test_negative_duration_is_rejected():
    with pytest.raises(ValueError):
        static_energy_j(1.0, -1e-9)


def test_converter_subset_cannot_exceed_static():
    sp = static_power_w(10.0, LeakageConfig(density_w_per_mm2=0.05), n_converters=10)
    w = WorkloadEnergy.compose(duration_s=1e-6, static=sp)
    with pytest.raises(ValueError, match="exceeds static_j"):
        WorkloadEnergy(
            dynamic_j=0.0, static_j=w.static_j, leakage_w=w.leakage_w,
            converter_j=w.static_j * 2, memory_read_j=0.0, memory_write_j=0.0,
            interconnect_j=0.0, duration_s=1e-6,
        )


def test_dynamic_subterms_cannot_exceed_dynamic_total():
    with pytest.raises(ValueError, match="dynamic sub-terms"):
        WorkloadEnergy(
            dynamic_j=1e-9, static_j=0.0, leakage_w=0.0, converter_j=0.0,
            memory_read_j=1e-9, memory_write_j=1e-9, interconnect_j=0.0,
            duration_s=1e-6,
        )


def test_converter_area_cannot_exceed_die_area():
    with pytest.raises(ValueError, match="exceeds total area"):
        StaticPower(area_mm2=1.0, converter_area_mm2=2.0, n_converters=1,
                    density_w_per_mm2=0.05, converter_w=0.0)


def test_converter_static_power_scales_with_resolution():
    """SAR bias goes as 2**bits, matching the project's converter scaling law."""
    p6 = converter_static_power_w(1000, LeakageConfig(adc_bits=6))
    p8 = converter_static_power_w(1000, LeakageConfig(adc_bits=8))
    assert p8 == pytest.approx(4.0 * p6, rel=1e-15)


def test_powered_fraction_scales_power_linearly():
    full = static_power_w(100.0, LeakageConfig(powered_fraction=1.0)).total_w
    half = static_power_w(100.0, LeakageConfig(powered_fraction=0.5)).total_w
    zero = static_power_w(100.0, LeakageConfig(powered_fraction=0.0)).total_w
    assert half == pytest.approx(0.5 * full, rel=1e-15)
    assert zero == 0.0


def test_config_is_frozen_and_immutable():
    cfg = LeakageConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.density_w_per_mm2 = 0.1


def test_workload_energy_is_frozen():
    w = WorkloadEnergy.dynamic_only(duration_s=1.0, logic_dynamic_j=1.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        w.dynamic_j = 2.0


def test_with_density_preserves_other_settings():
    cfg = LeakageConfig(adc_bits=8, converter_model="per_block")
    other = cfg.with_density(0.2)
    assert other.density_w_per_mm2 == 0.2
    assert other.adc_bits == 8
    assert other.converter_model == "per_block"
    assert cfg.density_w_per_mm2 == LEAKAGE_DENSITY_NOMINAL_W_PER_MM2
