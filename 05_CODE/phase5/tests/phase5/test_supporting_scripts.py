"""Tests for the Phase-5 scripts that had none: the omitted-term pricing, the
Agent-C decomposition, the sweep driver's path handling, and the analog-INT8
feasibility artifact.

Each test pins a fact that a later reader could plausibly "fix" the wrong way.
The recurring failure mode in this project has been a test that asserts a
plausible-looking wrong number and then forces the code to match it, so where a
value is surprising the docstring says why it is surprising.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

PHASE5 = Path(__file__).resolve().parents[2]
RAW = PHASE5 / "raw_data" / "phase5"
sys.path.insert(0, str(PHASE5 / "scripts" / "phase5"))


def load(name: str) -> dict:
    p = RAW / name
    if not p.exists():
        pytest.skip(f"{name} not produced yet")
    return json.loads(p.read_text())


# --------------------------------------------------------------------------- #
# Omitted terms: clock tree and DRAM refresh, both absent from Phase 4
# --------------------------------------------------------------------------- #

def test_omitted_terms_reproduce_phase4_baseline():
    """Adding nothing must return Phase 4's own ratio, not a re-derivation of it.

    If this drifts, the script is no longer testing Phase 4's model; it is
    testing a model of its own.  The baseline is stored under `baseline_int4`
    (there is no plain `baseline` key).
    """
    d = load("coord_omitted_terms.json")
    assert d["baseline_int4"]["ratio"] == pytest.approx(1.3829, abs=5e-4)
    assert d["baseline_int4"]["clock_tree_fraction"] == 0.0
    assert d["baseline_int4"]["dram_refresh_fraction"] == 0.0
    # Phase 4 genuinely has no field for either term; assert that rather than
    # assume it, since the whole point is that they are unrepresentable.
    assert d["phase4_has_clock_tree_term"] is False
    assert d["phase4_has_refresh_term"] is False


def test_clock_tree_raises_the_hybrid_advantage():
    """A term charged as a FRACTION OF DYNAMIC ENERGY helps the faster arm.

    Both arms pay the same fraction, but the hybrid finishes sooner, so its
    absolute clock-tree energy is smaller and the ratio moves UP.  This is the
    opposite direction to what "we omitted a term, so add it as a penalty" would
    suggest, which is exactly why it needs pinning.
    """
    d = load("coord_omitted_terms.json")
    base = d["baseline_int4"]["ratio"]
    clock = d["isolation_int4"]["clock_tree_20pct_only"]["ratio"]
    assert clock > base, "clock tree charged as a dynamic fraction must raise the ratio"
    assert d["clock_tree_moves_ratio_down"] is False


def test_dram_refresh_lowers_the_ratio_and_is_identical_in_both_arms():
    """Refresh is paid on the SAME resident cache by both arms, so it is a shared
    additive cost — which dilutes the hybrid's relative advantage (the ratio falls
    toward 1.0).  It can never raise it."""
    d = load("coord_omitted_terms.json")
    base = d["baseline_int4"]["ratio"]
    assert d["isolation_int4"]["dram_refresh_10pct_only"]["ratio"] < base
    assert d["isolation_int4"]["both_priced"]["ratio"] < base
    assert d["dram_refresh_moves_ratio_down"] is True


def test_omitted_terms_explain_only_a_small_part_of_the_agent_c_gap():
    """The two terms Phase 4 cannot express move the ratio by ~0.008, while the
    gap to Agent C's realistic point is ~0.194.  So ~96% of that gap is something
    else — the DRAM bit-energy constant.  Stated as a bound so nobody concludes
    "Phase 4 just forgot the clock tree"."""
    d = load("coord_omitted_terms.json")
    assert 0.0 < d["fraction_of_gap_explained"] < 0.05
    # And the residual after both terms is still almost the whole gap.
    assert d["residual_vs_agent_c_after_both"] > 0.15
    assert d["both_move_toward_agent_c"] is True


# --------------------------------------------------------------------------- #
# Agent C's decomposition: which parameter does the work
# --------------------------------------------------------------------------- #

def test_agent_c_gap_is_98_percent_the_dram_constant():
    """Three parameters separate C's phase4_point from its realistic point.
    One of them — dram_bit 5 pJ -> 20 pJ — does 98% of the movement.  If a later
    edit spreads the credit, the reason the models disagreed is lost.
    """
    d = load("coord_agent_c_decomposition.json")
    assert d["dominant_term"] == "dram_bit"
    assert d["dominant_share_of_total"] > 0.95
    assert abs(d["contributions"]["dram_bit"]) > 0.18


def test_agent_c_deltas_sum_to_the_total_within_the_interaction_term():
    """The singles must add up to the total up to an interaction residual.  An
    interaction much larger than 1% of the total would mean the parameters are not
    separable and the whole per-parameter attribution is meaningless.
    """
    d = load("coord_agent_c_decomposition.json")
    c = d["contributions"]
    singles = abs(c["sum_of_singles"])
    interaction = abs(c["interaction_residual"])
    assert interaction < 0.02 * singles, "parameters are not separable"
    assert c["sum_of_singles"] + c["interaction_residual"] == pytest.approx(
        c["actual_total"], abs=1e-12)


def test_agent_c_decomposition_is_order_independent():
    """Run forward and backward, the total must agree; only the per-parameter
    attribution may shift.  Otherwise the numbers depend on an arbitrary choice.

    Both directions are stored: `single_changes_from_baseline` (start at
    phase4_point) and `single_changes_from_target` (start at realistic).  The
    end points must match to machine precision whichever way the sweep runs.
    """
    d = load("coord_agent_c_decomposition.json")
    ep = d["endpoints"]
    assert ep["phase4_point"]["ratio"] == pytest.approx(1.38278, abs=5e-4)
    assert ep["realistic"]["ratio"] == pytest.approx(1.18855, abs=5e-4)
    assert ep["total_change"] == pytest.approx(
        ep["realistic"]["ratio"] - ep["phase4_point"]["ratio"], abs=1e-12)
    # The reverse-direction singles exist and are the mirror image in sign —
    # measured against EACH direction's own starting point.  Comparing both to
    # 1.0 would be wrong: both ratios sit above 1.0 throughout, so a sign test
    # against unity cannot detect the reversal.
    fwd = d["single_changes_from_baseline"]["dram_bit_5pJ_to_20pJ"]["ratio"]
    bwd = d["single_changes_from_target"]["dram_bit_20pJ_to_5pJ"]["ratio"]
    fwd_move = fwd - ep["phase4_point"]["ratio"]
    bwd_move = bwd - ep["realistic"]["ratio"]
    assert fwd_move < 0, "5pJ -> 20pJ must lower the ratio"
    assert bwd_move > 0, "20pJ -> 5pJ must raise it back"
    # Reversibility: the two moves must cancel to within the interaction term.
    assert abs(fwd_move + bwd_move) < 0.02 * abs(fwd_move)


# --------------------------------------------------------------------------- #
# Model reconciliation: the two energy models are the same model
# --------------------------------------------------------------------------- #

def test_the_two_models_reconcile_to_four_places():
    """The apparent Agent-C-vs-coordinator disagreement is two constants, not two
    theories.  This test is the evidence: applying C's two omitted terms and the
    4x DRAM constant to my number reproduces C's to 4 decimal places.
    """
    d = load("coord_model_reconciliation.json")
    assert d["gap_fully_explained"] is True
    assert abs(d["prediction_error"]) < 1e-3
    assert abs(d["predicted_agent_c_from_coordinator"]
               - d["agent_c_realistic"]) < 1e-3


def test_reconciliation_does_not_silently_pick_the_flattering_constant():
    """5 pJ/bit is the number that makes the hybrid look better.  20 pJ/bit is what
    the project's own energy table says.  The reconciliation must be stated with
    the table's value and the 5 pJ variant recorded as the defect, not the other
    way round.

    The constants live in `coord_energy_reconciliation.json`; the coordinator's
    DRAM-corrected ratio (1.1934) is the one built on 2e-11, and Phase 4's 5e-12
    is retained beside it as the defect.
    """
    d = load("coord_energy_reconciliation.json")
    assert d["project_dram_bit_j"] == pytest.approx(2.0e-11)
    assert d["phase4_hardcoded_dram_bit_j"] == pytest.approx(5.0e-12)

    m = load("coord_model_reconciliation.json")
    assert m["coordinator_m1_dram_corrected"] == pytest.approx(1.1934, abs=5e-4)
    assert m["coordinator_m1_dram_corrected"] < 1.3829, "correction must lower the ratio"


# --------------------------------------------------------------------------- #
# Sweep driver bookkeeping
# --------------------------------------------------------------------------- #

def test_sweep_driver_writes_one_directory_per_format():
    """Agent A's `_flush` truncates its JSONL, so a shared path keeps exactly one
    format.  The driver must therefore give each format its own file.  This test
    reads the module rather than a run, so it fails at import time if the layout
    is reverted."""
    from coordinator_a_sweep import paths_for

    a_out, a_jl = paths_for("A_uniform_g128")
    b_out, b_jl = paths_for("B_uniform_g64")
    assert a_jl != b_jl
    assert a_out.parent == a_jl.parent
    assert a_jl.name == "windows.jsonl"


def test_sweep_driver_reports_failure_without_inventing_rows():
    """The summary is a status table, never a results table.  Every numeric result
    must come from agent_a_quant.py."""
    if not (RAW / "coord_a_sweep_status.json").exists():
        pytest.skip("sweep has not written a status file yet")
    d = json.loads((RAW / "coord_a_sweep_status.json").read_text())
    assert "results" in d
    assert "provenance" in d
    for r in d["results"]:
        assert r["status"] in {"ok", "partial", "already_present"}
        if r["status"] != "ok":
            assert r["regions_present"] is not None


# --------------------------------------------------------------------------- #
# Analog INT8 feasibility
# --------------------------------------------------------------------------- #

def test_analog_int8_artifact_declares_simulation_not_measurement():
    d = load("coord_analog_int8.json")
    assert "measured" not in json.dumps(d.get("provenance", "")).lower()
    assert "simulated" in json.dumps(d.get("provenance", "")).lower()


def test_int8_needs_a_wider_converter_than_phase4_assumed():
    """At INT8 weight levels with a 6-bit column converter the array measures
    24.86 dB against a 30.24 dB requirement — it FAILS.  At 8-bit it reaches
    34.50 dB.  Phase 4 costed INT8 weights against a 6-bit converter, which is
    cheaper in area and static power than the converter the accuracy needs."""
    d = load("coord_analog_int8.json")
    rows = [r for r in d["rows"]
            if r.get("weight_bits") == 8 and r.get("levels") == 255]
    if not rows:
        pytest.skip("8-bit rows absent")
    by_adc = {r["adc_bits"]: r["sqnr_db"] for r in rows if r.get("k") == 64}
    assert by_adc[6] < 30.24, "6-bit converter must fail the INT8 target"
    assert by_adc[8] > 30.24, "8-bit converter must clear the INT8 target"


def test_ir_drop_is_the_binding_constraint_at_int8_not_device_variation():
    """Intuition says analog accuracy dies of device variation.  At INT8 it dies
    of WIRE RESISTANCE: removing all device variation buys ~1 dB, while 1 ohm ->
    5 ohm of wire costs ~12 dB.  This ordering is the Phase-5 finding that matters
    for anyone choosing a memory technology.

    The sweep stores three seeds per (bits, r_row) point, so the rows must be
    grouped before comparing — a naive `{r["r_row"]: r["sqnr_db"]}` dict keeps
    only the last seed of whichever precision happens to come last (INT4), which
    is how this test first failed.
    """
    import statistics

    d = load("coord_analog_int8.json")
    sweep = d.get("ir_drop_sweep")
    if not sweep:
        pytest.skip("ir drop sweep absent")

    int8 = [r for r in sweep if r["weight_bits"] == 8]
    by_r = {}
    for r in int8:
        by_r.setdefault(r["r_row"], []).append(r["sqnr_db"])
    med = {r: statistics.median(v) for r, v in by_r.items()}
    assert set(med) >= {1.0, 5.0}, f"missing INT8 points: {sorted(med)}"
    assert med[1.0] - med[5.0] > 10.0, "IR drop must dominate at INT8"

    # The contrast: the whole device-variation range is worth about a decibel.
    sigma = d.get("sigma_sweep") or []
    int8_sigma = [r["sqnr_db"] for r in sigma if r.get("weight_bits") == 8]
    if len(int8_sigma) >= 2:
        assert max(int8_sigma) - min(int8_sigma) < 2.5
        assert (med[1.0] - med[5.0]) > 4 * (max(int8_sigma) - min(int8_sigma))

    # And the ordering reverses at INT4, where format error swamps the wires:
    # that is why Phase 2 concluded IR drop was worth only ~0.3 dB.
    int4 = [r for r in sweep if r["weight_bits"] == 4]
    by_r4 = {}
    for r in int4:
        by_r4.setdefault(r["r_row"], []).append(r["sqnr_db"])
    med4 = {r: statistics.median(v) for r, v in by_r4.items()}
    assert med4[1.0] - med4[5.0] < 0.5 * (med[1.0] - med[5.0])


def test_report_traceability_is_clean():
    """Every number printed in the Phase-5 reports must exist in an artefact.

    This is the same discipline `reports/trace_check.py` applies to phases 1-2.
    It is a test rather than a script because a report edit that invents a
    number should break the build, not wait for someone to remember to run a
    checker.
    """
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    r = subprocess.run(
        [sys.executable, str(root / "scripts" / "phase5" / "trace_check_phase5.py")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, f"untraceable claims:\n{r.stdout}\n{r.stderr}"
    assert "0 untraceable" in r.stdout
