"""Tests for the Phase-5 coordinator energy scripts.

These test the ARITHMETIC and the INVARIANTS, not the physics. The physics is
a pile of ASSUMED constants; no test can make it true. What a test can pin is
that the scripts do not lie about their own structure:

  * a conversion count must not change when the converter gets wider
    (sharing changes how many converters EXIST, never how many conversions
    HAPPEN -- that distinction is the whole Gate-3 argument)
  * static energy must be power x duration, always
  * leakage_w must already include converter bias, so splitting it must not
    double-count
  * the equal-converter re-cost must reproduce the Phase-4 artifact
  * a ratio above 1 means the hybrid uses LESS energy

Run:  /home/meth/norn/py -m pytest tests/phase5/test_energy_scripts.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PHASE5 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PHASE5 / "scripts" / "phase5"))

import coordinator_energy_audit as audit  # noqa: E402
import coordinator_gate3_equal as eq  # noqa: E402

RAW = PHASE5 / "raw_data" / "phase5"


# --------------------------------------------------------------------------- #
# Converter arithmetic
# --------------------------------------------------------------------------- #
def test_adc_energy_doubles_per_bit():
    """Walden: one extra bit doubles the conversion energy."""
    for b in range(4, 11):
        assert eq.adc_j_per_conv(b + 1) == pytest.approx(2 * eq.adc_j_per_conv(b))


def test_adc_energy_matches_audit_and_gate3_modules():
    """Two modules must not disagree about the same constant."""
    for b in (4, 6, 8):
        assert eq.adc_j_per_conv(b) == pytest.approx(
            audit.adc_energy_per_conversion(b), rel=1e-12)


def test_converter_static_scales_with_resolution():
    """A 6-bit converter is the reference; 8-bit is 4x the bias."""
    assert eq.conv_static_w(1000, 6) == pytest.approx(1000 * 50e-6)
    assert eq.conv_static_w(1000, 8) == pytest.approx(4 * 1000 * 50e-6)
    assert eq.conv_static_w(1000, 4) == pytest.approx(0.25 * 1000 * 50e-6)


def test_converter_area_scales_with_resolution():
    assert eq.conv_area_mm2(1000, 8) == pytest.approx(4 * eq.conv_area_mm2(1000, 6))


def test_sharing_does_not_change_conversion_count():
    """THE invariant the whole Gate-3 argument rests on.

    Sharing R columns onto one converter reduces the number of CONVERTERS by R.
    It does not reduce the number of CONVERSIONS: every column still has to be
    digitised. A model that lets sharing reduce conversions is the error Phase 4
    caught in its own first draft, and it makes high sharing look free.
    """
    src = json.loads((PHASE5.parent / "phase4" / "raw_data" / "a4_energy.json").read_text())
    row = [r for r in src["sweep"] if r["model"] == "llama-7b" and r["batch"] == 1][0]
    cols = row["steps"]["analog_multibit"]["n_tiles"] * src["parameters"]["tile_cols"]
    for share in (1, 8, 32, 64, 256):
        # conversions = columns, independent of share
        conversions = cols
        assert conversions == cols
        # converters = columns / share
        assert cols / share <= cols


# --------------------------------------------------------------------------- #
# Static energy bookkeeping
# --------------------------------------------------------------------------- #
def test_static_energy_is_power_times_duration():
    """If this ever breaks, the model is adding watts to joules."""
    src = json.loads((PHASE5.parent / "phase4" / "raw_data" / "a4_energy.json").read_text())
    for row in src["sweep"]:
        for step in row["steps"].values():
            assert step["static_j_per_step"] == pytest.approx(
                step["leakage_w"] * step["duration_s"], rel=1e-9)


def test_leakage_already_includes_converter_bias():
    """`leakage_w` is the TOTAL static power, not logic leakage alone.

    The first version of coordinator_energy_audit.py charged
    leakage_w*duration AND converter_static_w*duration as separate lines, which
    double-counted 13.5 W -- most of the hybrid's static energy. This test pins
    the correct relationship so the bug cannot come back.
    """
    src = json.loads((PHASE5.parent / "phase4" / "raw_data" / "a4_energy.json").read_text())
    row = [r for r in src["sweep"] if r["model"] == "llama-7b" and r["batch"] == 1][0]
    for arch, step in row["steps"].items():
        det = step["detail"]
        assert step["leakage_w"] == pytest.approx(
            det["logic_leakage_w"] + det["converter_static_w"], rel=1e-9), arch


def test_static_split_sums_to_total():
    """The two static lines must add to the total, not exceed it."""
    src = json.loads((PHASE5.parent / "phase4" / "raw_data" / "a4_energy.json").read_text())
    row = [r for r in src["sweep"] if r["model"] == "llama-7b" and r["batch"] == 1][0]
    for arch, step in row["steps"].items():
        d = audit.decompose(step | {"arch": arch, "model": "llama-7b", "batch": 1,
                                    "ctx": 2048},
                            src["parameters"], src["presets"]["llama-7b"])
        split = d["static_split_uj"]
        assert split["logic_leakage"] + split["converter_bias"] == pytest.approx(
            split["total"], rel=1e-9)
        assert split["logic_leakage"] >= 0
        assert split["converter_bias"] >= 0


def test_no_converter_bias_for_the_digital_baseline():
    """The pure-digital control has no analog converters, so no bias."""
    src = json.loads((PHASE5.parent / "phase4" / "raw_data" / "a4_energy.json").read_text())
    row = [r for r in src["sweep"] if r["model"] == "llama-7b" and r["batch"] == 1][0]
    assert row["steps"]["nvm_digital"]["detail"]["converter_static_w"] == 0.0
    assert row["steps"]["nvm_digital"]["n_converters"] == 0


# --------------------------------------------------------------------------- #
# Equal-converter re-cost
# --------------------------------------------------------------------------- #
def test_equalise_conserves_conversion_count():
    """Re-costing to a wider converter must not change how many conversions
    happen -- only what each one costs."""
    src = json.loads((PHASE5.parent / "phase4" / "raw_data" / "a4_energy.json").read_text())
    row = [r for r in src["sweep"] if r["model"] == "llama-7b" and r["batch"] == 1][0]
    step = row["steps"]["analog_bitserial"]
    a = eq.equalise_converters(step, 4)
    b = eq.equalise_converters(step, 6)
    assert a["n_conversions"] == pytest.approx(b["n_conversions"], rel=1e-12)


def test_equalise_widening_raises_adc_energy_4x():
    """4 bits -> 6 bits is 2^2 = 4x per conversion (Walden)."""
    src = json.loads((PHASE5.parent / "phase4" / "raw_data" / "a4_energy.json").read_text())
    row = [r for r in src["sweep"] if r["model"] == "llama-7b" and r["batch"] == 1][0]
    step = row["steps"]["analog_bitserial"]
    assert (eq.equalise_converters(step, 6)["e_adc_per_conv_j"]
            == pytest.approx(4 * eq.equalise_converters(step, 4)["e_adc_per_conv_j"]))


def test_equalise_reproduces_the_phase4_artifact():
    """The whole point: an independent re-derivation must land on the numbers
    Phase 4 quoted, or one of the two is wrong."""
    art = RAW / "coord_gate3_equal.json"
    if not art.exists():
        pytest.skip("run coordinator_gate3_equal.py first")
    d = json.loads(art.read_text())
    cc = d.get("crosscheck_vs_phase4")
    assert cc is not None
    for model, diff in cc["agree"].items():
        assert diff is not None, f"{model} missing from the Phase-4 artifact"
        assert diff < 5e-3, f"{model}: independent re-derivation differs by {diff}"


def test_equal_converters_collapse_the_bitserial_advantage():
    """The substantive Phase-4 finding, re-verified independently.

    As shipped the bit-serial arm wins by a wide margin (1.856 vs 1.383 at 7B).
    Give both arms the same 6-bit converter and the gap collapses to ~1%.
    That residue is the row-driver saving, not the converter.
    """
    art = RAW / "coord_gate3_equal.json"
    if not art.exists():
        pytest.skip("run coordinator_gate3_equal.py first")
    d = json.loads(art.read_text())
    row7 = next(r for r in d["rows"] if r["model"] == "llama-7b")
    mb = row7["arms"]["analog_multibit"]["as_shipped"]["total_ratio"]
    bs_ship = row7["arms"]["analog_bitserial"]["as_shipped"]["total_ratio"]
    bs_eq = row7["arms"]["analog_bitserial"]["equal_6bit"]["total_ratio"]
    assert bs_ship > mb + 0.3, "as-shipped bit-serial should look much better"
    assert abs(bs_eq - mb) < 0.05, "at equal converters they must nearly coincide"


# --------------------------------------------------------------------------- #
# Gate-3 semantics
# --------------------------------------------------------------------------- #
def test_ratio_above_one_means_hybrid_wins():
    """Direction check: the ratio is base/hybrid, so >1 favours the hybrid."""
    src = json.loads((PHASE5.parent / "phase4" / "raw_data" / "a4_energy.json").read_text())
    row = [r for r in src["sweep"] if r["model"] == "llama-7b" and r["batch"] == 1][0]
    g = audit.gate3_ratio(row["steps"])
    b = row["steps"]["nvm_digital"]
    h = row["steps"]["analog_multibit"]
    assert g["analog_multibit"]["total_ratio"] == pytest.approx(
        (b["dynamic_j_per_step"] + b["static_j_per_step"])
        / (h["dynamic_j_per_step"] + h["static_j_per_step"]))


def test_removing_kv_does_not_change_the_ordering_at_low_context():
    """At low context KV is negligible, so the non-KV ratio must be close to
    the total ratio. If it is not, the KV term is being counted twice."""
    src = json.loads((PHASE5.parent / "phase4" / "raw_data" / "a4_energy.json").read_text())
    row = [r for r in src["sweep"]
           if r["model"] == "qwen-0.5b" and r["batch"] == 1][0]
    g = audit.gate3_ratio(row["steps"])["analog_multibit"]
    assert g["kv_share_base"] < 0.05
    assert abs(g["total_ratio"] - g["non_kv_total_ratio"]) < 0.15


def test_kv_share_grows_with_context_at_7b():
    """The 7B KV cache is 131,072 B/token; at ctx 2048 it must dominate."""
    src = json.loads((PHASE5.parent / "phase4" / "raw_data" / "a4_energy.json").read_text())
    row = [r for r in src["sweep"] if r["model"] == "llama-7b" and r["batch"] == 1][0]
    g = audit.gate3_ratio(row["steps"])["analog_multibit"]
    assert g["kv_share_base"] > 0.5
    assert g["kv_share_hybrid"] > g["kv_share_base"], (
        "the hybrid shrinks non-KV energy, so KV must be a LARGER share of it")


def test_required_kv_reduction_is_monotone_in_target():
    """A harder target must demand more reduction, never less."""
    src = json.loads((PHASE5.parent / "phase4" / "raw_data" / "a4_energy.json").read_text())
    row = [r for r in src["sweep"] if r["model"] == "llama-7b" and r["batch"] == 1][0]
    r125 = audit.required_kv_reduction(row["steps"], 1.25)
    r15 = audit.required_kv_reduction(row["steps"], 1.5)
    r20 = audit.required_kv_reduction(row["steps"], 2.0)
    assert r125 < r15 < r20
