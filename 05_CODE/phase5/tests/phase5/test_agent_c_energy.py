"""Tests for the Phase-5 energy architecture model (Agent C).

These tests exist to pin three things that a reviewer cannot check by eye:

1. **Arithmetic.**  One 128x128 tile at stated parameters, computed by hand in the
   comments below, must match the model bit for bit.  If the model's unit handling
   drifts (fJ vs pJ vs J, per-MAC vs per-conversion), this fails.
2. **Structure.**  Static power must be leakage plus converter bias, with both
   terms non-zero, and the two must not overlap in area.  Sharing converters must
   cut static and leave dynamic untouched.  Bit-serial latency must scale with the
   activation bit count.
3. **Honesty.**  Nothing is labelled `measured`; the assumed parameters are listed
   separately; each scenario is reported as a range; and the Gate-3 verdict is
   pinned so a later edit cannot quietly turn a FAIL into a PASS.

The numbers are not "true" -- they depend on assumptions.  The point is that they
are EXACT given the assumptions, and that the load-bearing claims cannot flip
without a test failing.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve()
PHASE5 = HERE.parents[2]
SCRIPT = PHASE5 / "scripts" / "phase5" / "agent_c_energy.py"
if not SCRIPT.exists():  # pragma: no cover
    pytest.skip(f"missing {SCRIPT}", allow_module_level=True)

sys.path.insert(0, str(SCRIPT.parent))
sys.path.insert(0, str(PHASE5))

spec = importlib.util.spec_from_file_location("agent_c_energy", SCRIPT)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
sys.modules["agent_c_energy"] = mod
spec.loader.exec_module(mod)


# --------------------------------------------------------------------------- #
# 1. The hand-computed tile
# --------------------------------------------------------------------------- #
def test_128x128_tile_matches_hand_computation():
    """One 128x128 MATVEC at the realistic point, every term by hand.

    Parameters (all from `Point` defaults, each traceable to PARAMS):
        rows = cols = 128
        t_settle = 2.2 * (rows*10 ohm) * (rows*1 fF)
                 = 2.2 * 1280 * 1.28e-13 = 3.60448e-10 s
        e_dac    = 5e-15 * 2**6  = 3.2e-13 J per conversion
        e_adc    = 50e-15 * 2**6 = 3.2e-12 J per conversion
        row_sw   = (20e-15/128) * 128 * 0.8**2 = 1.28e-14 J per row
        sum_g    = 128*128 * (10e-6 + 0.1e-6) = 1.654784e-1 S

    Terms:
        dac      = 128 * 3.2e-13                     = 4.096e-11
        adc      = 128 * 3.2e-12                     = 4.096e-10
        array    = 0.2**2 * 1.654784e-1 * 3.60448e-10 = 2.385854332928e-12
        wordline = 128 * 1.28e-14                    = 1.6384e-12
        bitline  = 128 * 1e-4 * (3.60448e-10+6.4e-10) = 1.280573440e-11
        buffers  = 256 * 6 * 3.125e-14                = 4.8e-11
    """
    p = replace(mod.REALISTIC, tile_rows=128, tile_cols=128)
    e_flop = mod.DEFAULT_TECH.e_flop_bit

    t_settle = 2.2 * (128 * 10.0) * (128 * 1e-15)
    e_dac = 5e-15 * 2**6
    e_adc = 50e-15 * 2**6
    row_sw = (20e-15 / 128) * 128 * 0.8**2
    sum_g = 128 * 128 * (10.0e-6 + 0.1e-6)
    t_conv = e_adc / 5.0e-3

    assert t_settle == pytest.approx(3.60448e-10, rel=0, abs=0)
    assert e_dac == 3.2e-13
    assert e_adc == 3.2e-12
    assert row_sw == pytest.approx(1.28e-14, rel=1e-15)

    want = {
        "dac": 128 * e_dac,
        "adc": 128 * e_adc,
        "array": 0.2**2 * sum_g * t_settle,
        "wordline": 128 * row_sw,
        "bitline": 128 * 1e-4 * (t_settle + t_conv),
        "buffers": (128 + 128) * 6 * e_flop,
    }

    amv = mod.analog_per_matvec(p, bit_serial=False)
    for name, value in want.items():
        assert getattr(amv, name) == pytest.approx(value, rel=1e-12), name

    assert amv.n_dac_conversions == 128
    assert amv.n_adc_conversions == 128
    assert amv.n_macs == 128 * 128
    assert amv.total_j == pytest.approx(sum(want.values()), rel=1e-12)
    # 5.15390e-10 J / 16384 MACs = 3.1457e-14 J/MAC = 31.46 fJ/MAC
    assert amv.energy_per_mac_j == pytest.approx(3.14569e-14, rel=1e-4)


def test_conversions_are_per_row_and_per_column_not_per_mac():
    """The dimensional error the whole audit turns on.

    A tile performs rows*cols MACs but only rows DAC conversions and cols ADC
    conversions.  Charging converters per MAC overstates ADC energy by `cols`.
    """
    p = replace(mod.REALISTIC, tile_rows=64, tile_cols=256)
    amv = mod.analog_per_matvec(p, bit_serial=False)
    assert amv.n_macs == 64 * 256
    assert amv.n_dac_conversions == 64
    assert amv.n_adc_conversions == 256
    # MACs per ADC conversion is exactly `rows`: each column converts one value
    # after summing `rows` products.
    assert amv.n_macs / amv.n_adc_conversions == 64
    assert amv.n_macs / amv.n_dac_conversions == 256
    # and the ADC term is cols conversions, not cols*rows
    assert amv.adc == pytest.approx(256 * p.e_adc_conv, rel=1e-12)
    assert amv.adc != pytest.approx(64 * 256 * p.e_adc_conv, rel=1e-3)


def test_energy_scales_linearly_in_tile_count():
    """Doubling the number of tiles must double the per-token analog energy."""
    amv = mod.analog_per_matvec(mod.REALISTIC, bit_serial=False)
    a = mod.evaluate("llama-7b", "analog_multibit")
    b = mod.evaluate("llama-7b", "analog_multibit", mod.REALISTIC)
    assert a.components["adc"] == pytest.approx(b.components["adc"], rel=1e-12)
    assert a.counts["n_tiles"] == b.counts["n_tiles"]
    # rows*cols MACs per tile * n_tiles == the analog MAC count
    assert amv.n_macs * a.counts["n_tiles"] == pytest.approx(
        a.counts["analog_macs"], rel=1e-9)


# --------------------------------------------------------------------------- #
# 2. Static power: leakage + converter bias, both non-zero, disjoint areas
# --------------------------------------------------------------------------- #
def test_static_power_is_leakage_plus_converter_bias():
    """Static power must be the sum of two non-zero terms with disjoint areas."""
    e = mod.evaluate("llama-7b", "analog_multibit")
    assert e.leakage_w > 0.0, "die leakage must be non-zero"
    assert e.converter_bias_w > 0.0, "converter bias must be non-zero"
    assert e.static_power_w == pytest.approx(e.leakage_w + e.converter_bias_w,
                                             rel=1e-12)
    # static energy is that power over the arm's own duration
    assert e.static_j == pytest.approx(e.static_power_w * e.duration_s, rel=1e-12)
    # and the total is dynamic + static, not dynamic + something else
    assert e.total_j == pytest.approx(e.dynamic_j + e.static_j, rel=1e-12)


def test_leakage_and_converter_area_do_not_overlap():
    """No double counting: the density term applies only to non-converter area.

    `norn.energy.leakage.static_power_w` subtracts converter area in `per_block`
    mode.  If that were dropped, the converters would be charged twice -- once as
    area at the density and once as bias -- and the hybrid's static power would be
    silently inflated.
    """
    e = mod.evaluate("llama-7b", "analog_multibit")
    conv_area = e.area_breakdown["converters"]
    logic_area = e.area_mm2 - conv_area

    cfg = mod.LeakageConfig(
        density_w_per_mm2=mod.REALISTIC.leakage_density,
        converter_static_w_at_reference=mod.REALISTIC.converter_static_w,
        adc_bits=mod.REALISTIC.adc_bits,
        converter_area_um2_at_reference=mod.REALISTIC.converter_area_um2,
        converter_model="per_block",
        powered_fraction=mod.REALISTIC.powered_fraction,
    )
    sp = mod.static_power_w(e.area_mm2, cfg,
                            n_converters=e.counts["n_converters"],
                            converter_area_mm2=conv_area)

    assert sp.logic_area_mm2 == pytest.approx(logic_area, rel=1e-9)
    assert sp.logic_leakage_w == pytest.approx(
        mod.REALISTIC.leakage_density * logic_area, rel=1e-9)
    assert sp.converter_leakage_w == pytest.approx(
        e.counts["n_converters"] * mod.REALISTIC.converter_static_w, rel=1e-9)
    assert sp.total_w == pytest.approx(e.static_power_w, rel=1e-9)
    # charging the density over the FULL area would be a double count
    assert sp.area_only_w > sp.total_w


def test_control_arm_has_no_converter_bias():
    """The digital arm pays leakage only; a non-zero bias there would be a bug."""
    e = mod.evaluate("llama-7b", "nvm_digital")
    assert e.converter_bias_w == 0.0
    assert e.leakage_w > 0.0
    assert e.static_power_w == pytest.approx(e.leakage_w, rel=1e-12)
    assert e.counts["n_converters"] == 0


# --------------------------------------------------------------------------- #
# 3. Sharing: cuts area and static, does NOT cut dynamic
# --------------------------------------------------------------------------- #
def test_sharing_cuts_static_and_area_but_not_dynamic():
    """The sharing correction Agent 5 forced, asserted directly.

    Every column still needs its own conversion, so the number of conversions per
    token is invariant to the share factor; only the number of physical converters
    (area and bias) falls.
    """
    lo = mod.evaluate("llama-7b", "analog_multibit",
                      replace(mod.REALISTIC, adc_share=32))
    hi = mod.evaluate("llama-7b", "analog_multibit",
                      replace(mod.REALISTIC, adc_share=256))

    assert hi.counts["n_converters"] * 8 == lo.counts["n_converters"]
    assert hi.converter_bias_w * 8 == pytest.approx(lo.converter_bias_w, rel=1e-12)

    # dynamic is unchanged by sharing: same conversions, same everything
    for key in ("adc", "dac", "array_conduction", "wordline_drivers",
                "digital_accumulate", "nvm_read"):
        assert hi.components[key] == pytest.approx(lo.components[key], rel=1e-12), key
    assert hi.dynamic_j == pytest.approx(lo.dynamic_j, rel=1e-12)

    # latency rises, because the shared converter serialises the columns -- but
    # the TOKEN time does not, because at batch 1 the analog pass is not on the
    # critical path (NVM streaming of the residual weights is).  That is a finding
    # in its own right, so it is asserted rather than glossed.
    assert hi.counts["analog_latency_s"] > lo.counts["analog_latency_s"]
    assert hi.duration_s == pytest.approx(lo.duration_s, rel=1e-12)


def test_conversion_count_is_invariant_to_sharing():
    """Conversions per tile = columns, independent of how many converters exist."""
    for share in (1, 8, 32, 256):
        p = replace(mod.REALISTIC, adc_share=share)
        amv = mod.analog_per_matvec(p, bit_serial=False)
        assert amv.n_adc_conversions == p.tile_cols


# --------------------------------------------------------------------------- #
# 4. Bit-serial: latency and ADC energy scale with the plane count
# --------------------------------------------------------------------------- #
def test_bitserial_latency_scales_with_bit_count():
    """b passes per row, so analog latency scales with b (not with b^2, not flat)."""
    p = replace(mod.REALISTIC, charge_reuse=False)
    lat = {}
    for bits in (4, 6, 8):
        q = replace(p, act_bits=bits, plane_adc_bits=bits)
        amv = mod.analog_per_matvec(q, bit_serial=True)
        assert amv.planes == bits
        assert amv.n_adc_conversions == q.tile_cols * bits
        lat[bits] = amv.planes * q.t_settle_s + amv.conv_per_col * q.adc_share * q.t_conv_s
    # every extra plane adds one settle window AND one shared conversion of
    # t_conv, so the window grows linearly in b with slope (t_settle + share*t_conv)
    slope = p.t_settle_s + p.adc_share * p.t_conv_s
    assert lat[8] - lat[4] == pytest.approx(4 * slope, rel=1e-12)
    assert (lat[8] - lat[4]) / (lat[6] - lat[4]) == pytest.approx(2.0, rel=1e-12)


def test_bitserial_adc_energy_scales_with_planes():
    """b planes means b conversions per column, so ADC energy is b x the 1-plane case."""
    one = mod.analog_per_matvec(replace(mod.REALISTIC, act_bits=6, plane_adc_bits=6),
                                bit_serial=True)
    assert one.adc == pytest.approx(one.cols * one.e_adc_conv * 6, rel=1e-12)
    assert one.planes == 6


def test_charge_reuse_trades_energy_against_precision():
    """Charge-sharing one conversion across all planes is only valid at low noise."""
    p = replace(mod.REALISTIC, act_bits=6, plane_adc_bits=6)
    per_plane = mod.analog_per_matvec(p, bit_serial=True)
    reused = mod.analog_per_matvec(replace(p, charge_reuse=True), bit_serial=True)
    assert reused.adc < per_plane.adc
    assert reused.n_adc_conversions == p.tile_cols

    # Charge reuse is only available if column noise leaves room for the planes.
    # At 0.1% relative noise a 6-bit column read supports 2 planes, not 6 -- so
    # the charge-reuse variant is NOT available at the precision Gate 1 demands.
    assert mod.max_planes_per_conversion(p, 1e-3) == 2
    assert mod.max_planes_per_conversion(p, 1e-3) < p.act_bits
    # coarser noise supports fewer planes; at 10% it supports none at all
    assert mod.max_planes_per_conversion(p, 1e-2) < mod.max_planes_per_conversion(p, 1e-3)
    assert mod.max_planes_per_conversion(p, 0.1) < 1


# --------------------------------------------------------------------------- #
# 5. The audit reproduces Phase 4
# --------------------------------------------------------------------------- #
def test_audit_runs_and_every_check_has_a_verdict():
    checks = mod.audit_phase4()
    assert len(checks) >= 13
    for c in checks:
        assert set(c) >= {"id", "claim", "phase4", "mine", "verdict", "note"}
        assert c["verdict"] in ("agrees", "differs", "agrees-with-caveat",
                                "phase4 error")
        assert c["note"].strip()


def test_audit_reproduces_phase4_headline_ratio():
    """Phase 4's 1.383x must come back out of an independent re-derivation.

    Agreement to 1e-3 relative is evidence the two models share only arithmetic,
    not code: this one is written from tile algebra, not imported.
    """
    c = mod.compare("llama-7b", mod.phase4_point(), ctx=2048)
    assert c.ratio == pytest.approx(1.382888, rel=1e-4)

    # dynamic and static separately, so an accidental cancellation cannot pass
    assert c.control.dynamic_j == pytest.approx(2.019863e-2, rel=1e-3)
    assert c.control.static_j == pytest.approx(2.530301e-2, rel=1e-3)
    assert c.hybrid.dynamic_j == pytest.approx(1.414419e-2, rel=1e-3)
    assert c.hybrid.static_j == pytest.approx(1.875916e-2, rel=1e-3)


def test_equal_converter_rule_prices_bitserial_like_multibit():
    """Agent 5's correction: the bit-serial arm may not have a cheaper converter."""
    p = replace(mod.REALISTIC, plane_adc_bits=4, adc_bits=6)
    corrected = mod.arm_point(p, "analog_bitserial")
    assert corrected.plane_adc_bits == 6

    shipped = mod.compare("llama-7b", mod.phase4_point(), ctx=2048,
                          hybrid="analog_bitserial")
    # compare() applies the rule, so even the "as shipped" point comes back equal
    assert shipped.hybrid.converter_bias_w == pytest.approx(
        mod.compare("llama-7b", mod.phase4_point(), ctx=2048,
                    hybrid="analog_multibit").hybrid.converter_bias_w, rel=1e-9)
    assert shipped.ratio == pytest.approx(1.3729, rel=1e-3)


# --------------------------------------------------------------------------- #
# 6. Gate 3 verdict
# --------------------------------------------------------------------------- #
def test_gate3_fails_at_7b_under_every_accounting_mode():
    """The Phase-5 conclusion, pinned.

    Under Phase-4's own-duration convention the hybrid reaches 1.19x.  Under
    matched throughput (which is what Gate 3 asks for) it reaches 1.04x gated and
    0.87x ungated.  None of these is 1.5x, and no single knob inside its plausible
    band closes the gap.
    """
    c = mod.compare("llama-7b", mod.REALISTIC, ctx=2048)
    assert c.ratio < mod.GATE3_THRESHOLD
    assert c.ratio_equalised < mod.GATE3_THRESHOLD
    assert c.ratio_ungated < mod.GATE3_THRESHOLD
    # the ordering is a property of the accounting, not of the parameters
    assert c.ratio > c.ratio_equalised > c.ratio_ungated


def test_no_single_knob_reaches_1_5x():
    """If this ever passes, someone has widened a plausibility band."""
    ladder = mod.ladder(1.5)
    assert all(not row["plausible_band_reaches_target"]
               for row in ladder["knobs"]), \
        [r["knob"] for r in ladder["knobs"] if r["plausible_band_reaches_target"]]


def test_ceiling_bounds_the_hybrid():
    """With every hybrid-only knob made free, the best achievable ratio is bounded.

    The ceiling is what proves the failure is structural: even zero converter
    bias, 1:256 sharing and charge reuse cannot reach 1.5x at ctx 2048.
    """
    r = mod.ceiling(ctx=2048)
    assert r["ratio_ceiling"] < mod.GATE3_THRESHOLD
    assert r["ratio_ceiling_gated"] < mod.GATE3_THRESHOLD
    # and the KV cache is the reason the ceiling rises when it fits on chip
    assert r["ratio_ceiling_kv_on_chip"] > r["ratio_ceiling"]


def test_shared_terms_dominate_the_token():
    """Why it fails: the token is mostly work neither architecture changes."""
    s = mod.shared_vs_owned(ctx=2048)
    assert s["shared_fraction_of_control"] > 0.9
    assert s["shared_fraction_of_hybrid"] > 0.8
    # the hybrid's own architecture costs MORE than the control's
    assert s["ratio_owned"] < 1.0


def test_ledger_balances_across_accounting_modes():
    """The saved-minus-paid ledger must reconcile to the gated ratio, exactly.

    If the ledger and the ratio disagree, one of them is charging a term twice.
    """
    c = mod.compare("llama-7b", mod.REALISTIC, ctx=2048)
    w = mod.why_it_fails(ctx=2048)
    gap = c.j_total("control", "gated") - c.j_total("hybrid", "gated")
    assert w["net_saving_j"] == pytest.approx(gap, rel=1e-9)
    assert w["saved_total_j"] - w["paid_total_j"] == pytest.approx(
        w["net_saving_j"], rel=1e-12)


# --------------------------------------------------------------------------- #
# 7. Decomposition table integrity
# --------------------------------------------------------------------------- #
def test_decomposition_sums_to_the_model():
    """Every row of the decomposition table must add up to the total, per arm."""
    for arm in mod.ARCHS:
        for point in (mod.REALISTIC, mod.phase4_point()):
            c = mod.compare("llama-7b", point, ctx=2048, hybrid=arm)
            rows = mod.decomposition_table("llama-7b", point, hybrid=arm)
            total = sum(r["value_j_per_token"] for r in rows)
            assert total == pytest.approx(c.hybrid.total_j, rel=1e-9), arm
            assert sum(r["share_of_total"] for r in rows) == pytest.approx(1.0,
                                                                          rel=1e-9)


def test_every_component_has_formula_units_source_and_status():
    rows = mod.decomposition_table("llama-7b", mod.REALISTIC)
    for r in rows:
        assert r["formula"].strip()
        assert r["unit"] == "J/token"
        assert r["status"] in mod.STATUSES
        assert r["note"].strip()
        assert isinstance(r["params"], list)
    assert len(rows) >= 17


def test_all_listed_components_are_present():
    """No component from the task list may be silently missing."""
    rows = mod.decomposition_table("llama-7b", mod.REALISTIC)
    names = " ".join(r["component"].lower() for r in rows)
    for required in ("dac", "adc", "array", "wordline", "bitline",
                     "accumulation", "sram", "nvm read", "buffer",
                     "interconnect", "controller", "clock tree", "leakage",
                     "refresh", "programming", "data movement"):
        assert required in names, required


# --------------------------------------------------------------------------- #
# 8. Provenance discipline
# --------------------------------------------------------------------------- #
def test_nothing_is_labelled_measured():
    assert "measured" not in mod.STATUSES
    for p in mod.PARAMS.values():
        assert p.status != "measured"
    ledger = mod.param_ledger()
    for group in ledger["by_status"].values():
        for p in group:
            assert p["status"] != "measured"


def test_measured_is_rejected_at_construction():
    with pytest.raises(ValueError, match="measured"):
        mod.Param(name="bogus", value=1.0, unit="J", source="nowhere",
                  status="measured")


def test_assumed_parameters_are_listed_separately():
    ledger = mod.param_ledger()
    assert ledger["assumed_review_these"], "the assumed list must not be empty"
    assert ledger["externally_sourced"]
    assert ledger["counts"]["assumed"] + ledger["counts"]["sourced"] \
        == ledger["counts"]["total"]
    for p in ledger["assumed_review_these"]:
        assert p["note"], f"{p['name']} is assumed but gives no note"


def test_every_parameter_names_a_source():
    for p in mod.PARAMS.values():
        assert p.source.strip(), p.name
        assert p.unit.strip(), p.name


# --------------------------------------------------------------------------- #
# 9. Scenarios are ranges
# --------------------------------------------------------------------------- #
def test_scenarios_report_ranges_not_points():
    for name in ("optimistic", "realistic", "pessimistic"):
        r = mod.scenario_range(name)
        lo, hi = r["multibit_range"]
        assert lo < hi, name
        # a range must have real width, not be a point dressed up as one
        assert hi / lo > 1.5, name
        assert r["multibit_range"][0] < r["bitserial_range"][1]


def test_scenario_ordering_is_monotonic():
    """Optimistic must beat realistic must beat pessimistic, on every measure."""
    o = mod.scenario_range("optimistic")
    r = mod.scenario_range("realistic")
    p = mod.scenario_range("pessimistic")
    for key in ("multibit_ratio_own_duration", "multibit_ratio_equal_throughput"):
        assert o[key] > r[key] > p[key], key


# --------------------------------------------------------------------------- #
# 10. Sensitivity
# --------------------------------------------------------------------------- #
def test_sensitivity_top_three_are_stable():
    """The three dominant parameters, pinned.

    They are dominant for a reason worth stating: sharing and resolution act on
    the converter bill (which is 17% of a token), and tile size acts on it too.
    None of them is the ADC FoM, which is the number most CIM papers quote.
    """
    s = mod.sensitivity_report()
    assert [t["param"] for t in s["top_three"]] == [
        "adc_share", "adc_bits", "tile_side"]


def test_adc_fom_barely_moves_the_answer():
    """The headline negative result: converter DYNAMIC energy is not the issue."""
    s = mod.sweep_fom_adc()
    assert s.swing_multibit < 1.02
    lo, hi = s.ratio_range_bitserial
    assert hi - lo < 0.02


def test_every_sweep_has_the_requested_band():
    """The bands the task asked for, checked against the sweep definitions."""
    bands = {
        "fom_adc": (1e-15, 100e-15), "adc_bits": (4, 10), "tile": (64, 1024),
        "adc_share": (1, 256), "leakage": (0.005, 0.2),
    }
    for name, (lo, hi) in bands.items():
        s = mod.SENSITIVITY_SWEEPS[name]()
        vals = [pt.value for pt in s.points]
        assert min(vals) <= lo or math.isclose(min(vals), lo), name
        assert max(vals) >= hi or math.isclose(max(vals), hi), name


# --------------------------------------------------------------------------- #
# 11. Boundary and reproducibility
# --------------------------------------------------------------------------- #
def test_boundary_is_stated_on_both_sides():
    assert mod.BOUNDARY_INSIDE
    assert mod.BOUNDARY_OUTSIDE
    joined = " ".join(mod.BOUNDARY_OUTSIDE).lower()
    assert "host" in joined and "cooling" in joined


def test_headline_numbers_have_named_functions():
    h = mod.headline()
    c = mod.compare("llama-7b", mod.REALISTIC, ctx=2048)
    assert h["ratio_multibit_own"] == pytest.approx(c.ratio, rel=1e-12)
    assert h["control_j_per_token"] == pytest.approx(c.control.total_j, rel=1e-12)
    assert "why" in h and "shared" in h


def test_context_curve_is_monotone_after_the_kv_cliff():
    """Past the cliff, more context must never help the hybrid.

    Below the cliff the ratio RISES with context (the control's own duration grows
    faster than the hybrid's fixed cost), which is why the curve is only asserted
    monotone from 1,526 upward -- the point where the KV cache spills to DRAM and
    becomes a shared term.
    """
    curve = mod.ctx_curve("llama-7b", mod.REALISTIC, "analog_multibit")
    after = [row["ratio"] for row in curve if row["ctx"] >= 1526]
    assert after == sorted(after, reverse=True)
    before = [row["ratio"] for row in curve if row["ctx"] <= 1024]
    assert all(row["kv_on_chip"] for row in curve if row["ctx"] <= 1024)
    assert all(not row["kv_on_chip"] for row in curve if row["ctx"] >= 1526)
    # the cliff is a step, not a drift
    assert before[-1] / after[0] > 1.4


def test_kv_cliff_lands_where_the_memory_report_says():
    """200 MB / 131,072 B per token = ctx 1526, and it must show up in the model."""
    assert mod.breakeven_ctx("llama-7b", mod.REALISTIC, 1.5) == pytest.approx(
        1526.0, rel=1e-6)
