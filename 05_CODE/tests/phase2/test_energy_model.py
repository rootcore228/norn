"""Regression tests for the phase-2 energy audit (AGENT D).

Three jobs:

1. **Pin the leakage module's behaviour** in the context of a real system, not
   just in isolation (that is `tests/phase2/test_leakage.py`).
2. **Pin the break-even results.**  The conclusions of
   `reports/phase2/energy_audit.md` are stated as numbers.  If a later change to
   the energy model moves those numbers, the report becomes wrong and these tests
   must fail loudly rather than let a stale claim survive.
3. **Pin the baseline-fairness properties.**  Whatever the verdict, the three
   architectures must be compared on equal MAC counts, with the same NVM read
   cost, and with no dataflow applied to one machine and not the other.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO, "experiments", "phase2", "d"))

import model as D  # noqa: E402
from norn.core.architecture import DEFAULT_SYSTEM, MODEL_PRESETS  # noqa: E402
from norn.energy.leakage import (  # noqa: E402
    LEAKAGE_DENSITY_BAND_W_PER_MM2,
    LeakageConfig,
    WorkloadEnergy,
    static_power_w,
)

RAW_D = os.path.join(_REPO, "experiments", "phase2", "d", "raw_data")


# --------------------------------------------------------------------------- #
# 1. Leakage in a real system context
# --------------------------------------------------------------------------- #
def test_reference_system_leakage_matches_the_documented_figure():
    """The 16-chip reference system at 0.05 W/mm^2 leaks ~169 W.

    This is the number `docs/limitations.md` L1 quotes and that
    `reports/final_report.md` §13.3 repeats.  It must stay true.
    """
    area = 16 * DEFAULT_SYSTEM.chips[0].total_area_mm2
    assert area == pytest.approx(3373.4, abs=1.0)
    w = static_power_w(area, LeakageConfig(density_w_per_mm2=0.05)).total_w
    assert w == pytest.approx(168.7, abs=0.5)


def test_converter_bank_dominates_reference_die_area():
    """97% of the reference die is ADC bank; the static term must reflect that."""
    chip = DEFAULT_SYSTEM.chips[0]
    share = chip.adc_area_mm2 / chip.total_area_mm2
    assert share > 0.95
    sp = static_power_w(chip.total_area_mm2,
                        LeakageConfig(density_w_per_mm2=0.05),
                        n_converters=chip.n_adcs)
    assert sp.converter_leakage_w / sp.total_w > 0.95


def test_static_energy_dominates_a_microsecond_decode_interval_at_plausible_density():
    """At batch 1 the decode interval is microseconds; leakage is not negligible.

    The dynamic energy of a 7B hybrid token is ~6e-4 J.  At 0.05 W/mm^2 over
    1.48e4 mm^2 for 1.44e-5 s the static term is ~1e-5 J, i.e. a few percent.
    The test asserts the *order* (0.1% to 100%), not a specific ratio, because
    the ratio is what the report measures and this test only guards the ceiling.
    """
    preset = PRESET_7B
    ev = D.evaluate(preset, 1, "norn-hybrid", 2.0)
    sp = static_power_w(ev.area_mm2, LeakageConfig(density_w_per_mm2=0.05),
                        n_converters=ev.n_converters)
    w = WorkloadEnergy.compose(duration_s=ev.duration_s, static=sp,
                               logic_dynamic_j=ev.dynamic_j)
    assert 1e-4 < w.static_fraction < 1.0


PRESET_7B = MODEL_PRESETS["llama-7b"]


# --------------------------------------------------------------------------- #
# 2. Baseline fairness invariants
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("model", ["gpt2-125m", "llama-1.3b", "llama-7b"])
@pytest.mark.parametrize("batch", [1, 8, 32, 128])
def test_mac_counts_are_identical_across_architectures(model, batch):
    """Same model + same batch must mean the same integer MAC count.

    This is the comparison protocol's first requirement.  A1 violated it: its
    hybrid omitted attention projections for layers 2..L.
    """
    preset = MODEL_PRESETS[model]
    macs = {a: D.evaluate(preset, batch, a, 2.0).macs_per_step for a in D.ARCHS}
    values = set(macs.values())
    assert len(values) == 1, f"MAC counts differ across architectures: {macs}"
    w = D.decompose(preset)
    assert values.pop() == pytest.approx((w.weight_macs + w.score_macs) * batch)


@pytest.mark.parametrize("model", ["gpt2-125m", "llama-1.3b", "llama-7b"])
def test_nvm_read_cost_is_shared_by_both_nvm_architectures(model):
    """The hybrid and the digital control must see the same NVM bit cost.

    Tested on the NVM term alone: scaling the multiple from 1x to 11x must add
    exactly ``10 * e_sram * 8 * nvm_bytes``, with no other term perturbed.
    """
    preset = MODEL_PRESETS[model]
    for arch in ("norn-hybrid", "nvm-resident-digital"):
        lo = D.evaluate(preset, 1, arch, 1.0)
        hi = D.evaluate(preset, 1, arch, 11.0)
        assert hi.nvm_bytes == lo.nvm_bytes
        assert 0 < lo.nvm_bytes
        # isolate the NVM component: total delta minus the unchanged remainder
        delta = (hi.dynamic_j - lo.dynamic_j)
        expected = 10.0 * D.ACC["sram_energy_j_per_bit"] * 8 * lo.nvm_bytes
        assert delta == pytest.approx(expected, rel=1e-12)
        assert delta > 0


@pytest.mark.parametrize("model", ["gpt2-125m", "llama-1.3b", "llama-7b"])
def test_dram_baseline_is_bracketed_by_two_bit_costs(model):
    """Both a 20 pJ/bit and a 5 pJ/bit DRAM variant must exist and be ordered."""
    preset = MODEL_PRESETS[model]
    a = D.evaluate(preset, 1, "dram-fed-digital", 2.0)
    b = D.evaluate(preset, 1, "dram-fed-digital-hbm3", 2.0)
    assert a.dynamic_j > b.dynamic_j
    # same MACs, same latency model: only the bit cost differs
    assert a.macs_per_step == b.macs_per_step
    assert a.duration_s == pytest.approx(b.duration_s, rel=1e-12)


@pytest.mark.parametrize("model", ["gpt2-125m", "llama-1.3b", "llama-7b"])
def test_dram_fed_memory_energy_is_the_dominant_term(model):
    """The memory wall is real: DRAM traffic exceeds the MAC energy for decode."""
    preset = MODEL_PRESETS[model]
    ev = D.evaluate(preset, 1, "dram-fed-digital", 2.0)
    assert ev.memory_read_j > ev.digital_mac_j


def test_weight_read_is_per_step_not_per_token_in_the_default_convention():
    """Both NVM architectures must broadcast one read across the batch."""
    preset = MODEL_PRESETS["llama-1.3b"]
    for arch in ("norn-hybrid", "nvm-resident-digital"):
        e1 = D.evaluate(preset, 1, arch, 2.0, convention="per_step")
        e8 = D.evaluate(preset, 8, arch, 2.0, convention="per_step")
        e8t = D.evaluate(preset, 8, arch, 2.0, convention="per_token")
        assert e8.weight_read_bytes == e1.weight_read_bytes
        assert e8t.weight_read_bytes == pytest.approx(8 * e1.weight_read_bytes)
        # per-token reads are strictly more expensive
        assert e8t.dynamic_j > e8.dynamic_j


def test_same_weight_read_bits_for_both_nvm_architectures_at_full_residency():
    """At a given model the digital control reads all weights; the hybrid less."""
    for name in ("gpt2-125m", "llama-1.3b", "llama-7b"):
        preset = MODEL_PRESETS[name]
        w = D.decompose(preset)
        hybrid = D.evaluate(preset, 1, "norn-hybrid", 2.0)
        digital = D.evaluate(preset, 1, "nvm-resident-digital", 2.0)
        assert digital.weight_read_bytes == pytest.approx(w.read_bytes)
        assert hybrid.weight_read_bytes == pytest.approx(
            w.digital_weight_macs * D.WEIGHT_BITS / 8.0)
        assert hybrid.weight_read_bytes < digital.weight_read_bytes


# --------------------------------------------------------------------------- #
# 3. Pinned break-even results
# --------------------------------------------------------------------------- #
#: The reference NVM multiple of the prior study (A1's ASSUMPTION-11).
NVM_REFERENCE = 2.0


def _gain(model: str, batch: int, arch: str = "norn-hybrid",
          base: str = "nvm-resident-digital", mult: float = NVM_REFERENCE) -> float:
    preset = MODEL_PRESETS[model]
    a = D.evaluate(preset, batch, arch, mult)
    b = D.evaluate(preset, batch, base, mult)
    return b.energy_j_per_step / a.energy_j_per_step


@pytest.mark.parametrize(
    "model,batch,expected_gain",
    [
        ("gpt2-125m", 1, 1.54),
        ("gpt2-125m", 8, 1.18),
        ("gpt2-125m", 32, 1.09),
        ("gpt2-125m", 128, 1.06),
        ("llama-1.3b", 1, 2.30),
        ("llama-1.3b", 8, 1.62),
        ("llama-1.3b", 32, 1.41),
        ("llama-1.3b", 128, 1.35),
        ("llama-7b", 1, 4.22),
        ("llama-7b", 8, 3.01),
        ("llama-7b", 32, 2.53),
        ("llama-7b", 128, 2.36),
    ],
)
def test_crossbar_gain_pinned_at_reference_nvm_cost(model, batch, expected_gain):
    """Pinned crossbar-vs-digital gain at 2x SRAM, per_step convention, batch 1..128."""
    assert _gain(model, batch) == pytest.approx(expected_gain, rel=0.02)


@pytest.mark.parametrize("model", ["gpt2-125m", "llama-1.3b", "llama-7b"])
@pytest.mark.parametrize("batch", [1, 8, 32, 128])
def test_no_nvm_multiple_up_to_20x_reverses_the_crossbar_ordering(model, batch):
    """The head-line robustness result: the hybrid reads *fewer* NVM bits.

    Because both machines are charged the same NVM bit cost and the hybrid reads
    fewer of them, increasing that cost penalises the digital control more.  So
    the ratio is monotonically *increasing* in the multiple, and if the hybrid
    wins at 1x it wins at every multiple.  This test pins that structural claim.
    """
    gains = [_gain(model, batch, mult=m) for m in D.NVM_MULTIPLES]
    assert all(g > 1.0 for g in gains), gains
    assert all(b >= a - 1e-12 for a, b in zip(gains, gains[1:])), gains


@pytest.mark.parametrize("model", ["gpt2-125m", "llama-1.3b", "llama-7b"])
def test_nvm_resident_digital_beats_dram_at_every_multiple_up_to_20x(model):
    """Residency, not the crossbar, is the robust advantage."""
    preset = MODEL_PRESETS[model]
    for batch in (1, 8, 32, 128):
        for mult in D.NVM_MULTIPLES:
            dram = D.evaluate(preset, batch, "dram-fed-digital", mult)
            nvm = D.evaluate(preset, batch, "nvm-resident-digital", mult)
            assert nvm.dynamic_j < dram.dynamic_j, (model, batch, mult)


@pytest.mark.parametrize(
    "model,min_advantage_vs_dram_at_20x",
    [("gpt2-125m", 8.0), ("llama-1.3b", 7.0), ("llama-7b", 6.0)],
)
def test_residency_advantage_vs_dram_at_20x_is_pinned(model, min_advantage_vs_dram_at_20x):
    """Even at 20x SRAM read cost, residency beats DRAM by the pinned factor."""
    preset = MODEL_PRESETS[model]
    dram = D.evaluate(preset, 1, "dram-fed-digital", 20.0)
    nvm = D.evaluate(preset, 1, "nvm-resident-digital", 20.0)
    advantage = dram.dynamic_j / nvm.dynamic_j
    # pinned to a 10% band around the computed value
    assert advantage == pytest.approx(min_advantage_vs_dram_at_20x, rel=0.10)


def test_leakage_cannot_reverse_the_crossbar_ordering_under_compute_exposure():
    """Why: under compute exposure the hybrid has both less area *and* less time.

    The hybrid's die area equals the digital control's (same NVM capacity) but its
    modelled latency is shorter, so its static energy is strictly lower.  Adding
    leakage to both therefore only widens the gap.
    """
    preset = PRESET_7B
    h = D.evaluate(preset, 1, "norn-hybrid", 2.0)
    d = D.evaluate(preset, 1, "nvm-resident-digital", 2.0)
    assert h.area_mm2 == pytest.approx(d.area_mm2)
    assert h.duration_s < d.duration_s
    for rho in LEAKAGE_DENSITY_BAND_W_PER_MM2:
        cfg = LeakageConfig(density_w_per_mm2=rho)
        wh = WorkloadEnergy.compose(
            duration_s=h.duration_s,
            static=static_power_w(h.area_mm2, cfg, n_converters=h.n_converters),
            logic_dynamic_j=h.dynamic_j)
        wd = WorkloadEnergy.compose(
            duration_s=d.duration_s,
            static=static_power_w(d.area_mm2, cfg),
            logic_dynamic_j=d.dynamic_j)
        assert wh.total_j < wd.total_j


def test_leakage_area_asymmetry_can_reverse_residency_under_service_exposure():
    """And the opposite: over a long interval, area alone decides.

    Under service exposure both machines are powered for the same interval, so
    ``E_static -> rho * A * T`` and the machine with more silicon loses at high
    enough density.  This is the vulnerability the report names.
    """
    preset = PRESET_7B
    h = D.evaluate(preset, 1, "norn-hybrid", 2.0)
    dram_area = 420.0
    assert h.area_mm2 > dram_area
    t = 1.0
    rho_hi = LEAKAGE_DENSITY_BAND_W_PER_MM2[1]
    cfg = LeakageConfig(density_w_per_mm2=rho_hi)
    wh = WorkloadEnergy.compose(
        duration_s=t,
        static=static_power_w(h.area_mm2, cfg, n_converters=h.n_converters),
        logic_dynamic_j=h.dynamic_j)
    wd = WorkloadEnergy.compose(
        duration_s=t, static=static_power_w(dram_area, cfg),
        logic_dynamic_j=D.evaluate(preset, 1, "dram-fed-digital", 2.0).dynamic_j)
    assert wd.total_j < wh.total_j


def test_converter_bias_alone_is_the_dominant_static_term():
    """14.3 M converters at 50 uW is 716.8 W before any process leakage.

    This is the arithmetic behind §6.4a of the report and the reason the
    service-exposure inversion is about converter count, not leakage density.
    """
    chip = DEFAULT_SYSTEM.chips[0]
    n_chips_7b = D.chips_needed(D.decompose(PRESET_7B).stored_bytes)
    assert n_chips_7b == 70
    n_conv = n_chips_7b * chip.n_adcs
    assert n_conv == 14_336_000
    p_bias = n_conv * 50e-6
    assert p_bias == pytest.approx(716.8, rel=1e-12)
    # and it exceeds a whole second of the DRAM-fed per-token energy at 1 tok/s
    dram_j = D.evaluate(PRESET_7B, 1, "dram-fed-digital", 2.0).dynamic_j
    assert p_bias * 1.0 > dram_j


def test_gating_duty_cycle_required_for_parity_is_below_three_percent_for_7b():
    """At 1 tok/s the 7B die must be powered <3% of the interval to beat DRAM.

    Recomputes the `powered_fraction_for_parity` figure from the JSON's own
    formula so the report's headline cannot drift.
    """
    h = D.evaluate(PRESET_7B, 1, "norn-hybrid", 2.0)
    d = D.evaluate(PRESET_7B, 1, "dram-fed-digital", 2.0)
    cfg = LeakageConfig(density_w_per_mm2=0.05)
    p_h = static_power_w(h.area_mm2, cfg, n_converters=h.n_converters).total_w
    p_b = static_power_w(420.0, cfg).total_w
    t = 1.0
    u = (d.dynamic_j - h.dynamic_j + p_b * t) / (p_h * t)
    assert u == pytest.approx(0.0293, abs=5e-4)
    assert 0.0 < u < 0.03


def test_prior_roofline_json_still_reproduces_the_quoted_batch1_figures():
    """Guard against the A1 file changing under the audit's feet."""
    path = os.path.join(_REPO, "experiments", "a1", "raw_data", "roofline.json")
    rows = json.load(open(path))["rows"]
    expected = {
        ("llama-7b", "norn-hybrid"): 5.932910171472496e-04,
        ("llama-7b", "nvm-resident-digital"): 1.0419472302079999e-02,
        ("llama-7b", "dram-fed-digital"): 5.9133844062208e-01,
        ("llama-1.3b", "norn-hybrid"): 3.275317517018716e-04,
        ("gpt2-125m", "norn-hybrid"): 9.792541219107924e-05,
    }
    for (model, arch), value in expected.items():
        r = next(x for x in rows
                 if x["model"] == model and x["batch"] == 1 and x["arch"] == arch)
        assert r["energy_j_per_token"] == pytest.approx(value, rel=1e-12)
        assert r["provenance"] == "estimated"


# --------------------------------------------------------------------------- #
# 4. Output files, if present, must be self-consistent
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fname", ["nvm_sensitivity.json", "leakage_impact.json",
                                   "baseline_audit.json"])
def test_raw_data_files_are_labelled_estimated(fname):
    path = os.path.join(RAW_D, fname)
    if not os.path.exists(path):
        pytest.skip(f"{fname} not generated yet; run experiments/phase2/d/*.py")
    payload = json.load(open(path))
    prov = payload["provenance"]
    assert prov["provenance"] == "estimated"
    assert prov["measured_energy_j"] == 0.0
    assert "no power meter" in prov["note"].lower() or "no measured" in prov["note"].lower()


def test_leakage_impact_json_band_edge_verdicts_are_present_and_classified():
    """The service-exposure inversion must be classified by evaluated ratios, not roots."""
    path = os.path.join(RAW_D, "leakage_impact.json")
    if not os.path.exists(path):
        pytest.skip("run_leakage_impact.py has not been run")
    payload = json.load(open(path))
    allowed = {"subject_wins_across_band", "subject_loses_across_band",
               "verdict_flips_inside_band"}
    seen = 0
    for row in payload["residency_inversion_converter_models"]:
        for rate, entry in row["per_rate"].items():
            for model_name, verdict in entry["band_edge_verdicts"].items():
                assert verdict["verdict"] in allowed, (row["model"], rate, model_name)
                assert 0.0 <= verdict["ratio_at_band_low"] < float("inf")
                assert verdict["subject_wins_at_band_low"] == (
                    verdict["ratio_at_band_low"] > 1.0)
                seen += 1
    assert seen > 0


def test_nvm_sensitivity_json_breakevens_are_all_infinite():
    """The structural result: no finite NVM multiple reverses hybrid vs digital."""
    path = os.path.join(RAW_D, "nvm_sensitivity.json")
    if not os.path.exists(path):
        pytest.skip("run_nvm_sensitivity.py has not been run")
    payload = json.load(open(path))
    for row in payload["headline"]["breakeven_table"]:
        assert row["breakeven_nvm_multiple"] is None, row
        assert row["finite"] is False, row
        # and the margin must grow monotonically with the multiple
        assert row["gain_at_20x"] > row["gain_at_2x"] >= row["gain_at_1x"]


def test_nvm_sensitivity_json_has_no_crossover_batch():
    """No crossover anywhere in the swept batch range, at any model or multiple."""
    path = os.path.join(RAW_D, "nvm_sensitivity.json")
    if not os.path.exists(path):
        pytest.skip("run_nvm_sensitivity.py has not been run")
    payload = json.load(open(path))
    for row in payload["headline"]["crossover_table"]:
        assert row["first_batch_where_crossbar_loses"] is None, row


def test_baseline_audit_reproduction_is_exact():
    """If A1's file changes and the audit stops reproducing it, everything is stale."""
    path = os.path.join(RAW_D, "baseline_audit.json")
    if not os.path.exists(path):
        pytest.skip("run_baseline_audit.py has not been run")
    payload = json.load(open(path))
    repro = payload["reproduction_of_a1"]
    assert repro["reproduces_a1"] is True
    assert repro["max_relative_error_energy"] < 1e-12
    assert repro["n_checks"] == 48


def test_leakage_impact_json_static_identity_holds_in_every_row():
    """``static_j == leakage_w * duration`` must hold in the emitted JSON too."""
    path = os.path.join(RAW_D, "leakage_impact.json")
    if not os.path.exists(path):
        pytest.skip("run_leakage_impact.py has not been run")
    payload = json.load(open(path))
    n_checked = 0
    for row in payload["compute_exposure_prior_roofline"]:
        if not row.get("available"):
            continue
        for density, entry in row["per_density"].items():
            b = entry["breakdown"]
            duration = b["duration_s"]["value"]
            assert entry["static_j_per_token"] == pytest.approx(
                entry["leakage_w"] * duration, rel=1e-9), (row["model"], density)
            assert b["leakage_w"]["unit"] == "W"
            assert b["static_j"]["unit"] == "J"
            n_checked += 1
    assert n_checked > 0
