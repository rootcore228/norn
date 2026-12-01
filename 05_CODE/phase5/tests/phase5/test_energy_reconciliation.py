"""Tests for the Phase-5 energy reconciliation artifacts.

These do not re-run either energy model — that costs minutes.  They assert the
INVARIANTS that the reconciliation established, against the artifacts those runs
wrote.  A test that recomputes what the script already computed proves only that
the script is deterministic; what matters is that the recorded conclusions are
internally consistent and that the defects stay fixed.

Every test names the defect or finding it guards, because a test whose purpose
is not written down gets deleted the first time it is inconvenient.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

PHASE5 = Path(__file__).resolve().parents[2]
RAW = PHASE5 / "raw_data" / "phase5"


@pytest.fixture(scope="module")
def recon() -> dict:
    path = RAW / "coord_energy_reconciliation.json"
    if not path.exists():
        pytest.skip(f"{path} not present; run coordinator_energy_reconciliation.py")
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- #
# The DRAM constant
# --------------------------------------------------------------------------- #
def test_project_dram_bit_is_20_picoseconds(recon):
    """Guards: Phase 4 hard-coded 5 pJ where the table says 20 pJ.

    If someone "fixes" this by changing the table instead of the constant, this
    fails — the table value is the Horowitz 640 pJ / 32-bit word figure and it is
    the project's single source of truth for DRAM energy.
    """
    assert recon["project_dram_bit_j"] == pytest.approx(2.0e-11, rel=1e-12)
    assert recon["phase4_hardcoded_dram_bit_j"] == pytest.approx(5.0e-12)


def test_kv_read_is_identical_across_architectures(recon):
    """Guards: Agent D's DRAM correction applied to the control only.

    Every architecture streams the same KV cache from the same DRAM, so
    kv_read_j cannot differ between arms.  If it ever does, one arm is being
    charged for a cache the other is not reading, and the ratio is meaningless.
    """
    spilling = recon["agent_d_dram_claim_reproduction"]["symmetric_rerun_spilling"]
    for key, row in spilling.items():
        assert row["kv_read_identical_across_arms"] is True, key
        assert row["control_kv_read_mj"] == pytest.approx(
            row["hybrid_kv_read_mj"], rel=1e-12)


def test_dram_correction_moves_the_spilling_ratio_down(recon):
    """Guards: the DIRECTION of Agent D's claim, which was stated backwards.

    Quadrupling a shared DRAM term penalises the arm that already spends more
    total energy less, so the ratio falls.  D claimed it rose to 2.3622x.
    """
    c = recon["agent_d_dram_claim_reproduction"]
    assert c["direction_measured"] == "down"
    assert c["direction_agrees"] is False
    assert c["ratio_20pJ"] < c["ratio_5pJ"]
    assert c["relative_change"] < 0
    # and the claimed figure is far from the measured one
    assert abs(c["ratio_20pJ"] - 2.3622) > 1.0


def test_agent_d_control_figure_reproduces(recon):
    """The part of D's finding that IS right must not be lost with the rest.

    D's control total at 20 pJ/bit is 7.7731e-2 J and it reproduces exactly.
    A refutation that also discards the genuine defect would be wrong.
    """
    assert recon["agent_d_dram_claim_reproduction"]["D_control_figure_reproduces"] is True


def test_kv_on_chip_makes_the_ratio_dram_invariant(recon):
    """Why the INT8 headline survives the constant correction.

    A resident KV cache is read from SRAM, never DRAM, so the 4x constant error
    cannot move the ratio.  This is a mechanism check, not a tolerance check.
    """
    inv = recon["dram_constant_invariance_when_kv_on_chip"]
    assert inv["rows_all_identical_across_the_two_constants"] is True
    assert inv["min_ratio"] >= 2.0


# --------------------------------------------------------------------------- #
# The accounting convention — the finding that decides the verdict
# --------------------------------------------------------------------------- #
def test_both_accounting_conventions_are_recorded(recon):
    """Guards: quoting one Gate-3 number and hiding the other.

    The contract names equal quality, not equal throughput, so both conventions
    are defensible and the report must carry both.
    """
    a = recon["accounting_convention"]
    for row in a["rows"]:
        assert "ratio_own_duration" in row
        assert "ratio_matched_throughput" in row
        assert "ratio_matched_no_bias_gating" in row


def test_own_duration_always_favours_the_faster_arm(recon):
    """A monotonicity law, not a coincidence.

    Own-duration accounting credits the arm that finishes sooner, and the hybrid
    is faster in every row here, so its own-duration ratio must exceed its
    matched-throughput ratio.  A row that violates this means the hybrid is
    SLOWER than the control, which would be a different finding entirely and
    must not pass silently.
    """
    for row in recon["accounting_convention"]["rows"]:
        assert row["ratio_own_duration"] >= row["ratio_matched_throughput"] - 1e-12, row
        assert row["hybrid_duration_us"] <= row["control_duration_us"] + 1e-9, row


def test_matched_throughput_ratio_is_bounded_by_own_duration(recon):
    a = recon["accounting_convention"]
    assert a["best_matched_throughput_ratio"] <= a["best_own_duration_ratio"]


def test_harsh_accounting_is_the_lowest_of_the_three(recon):
    """Ordering law: own >= matched (bias gated) >= matched (no gating).

    Charging more static energy to both arms cannot raise the ratio, since the
    hybrid has the larger static power in every configuration here.
    """
    for row in recon["accounting_convention"]["rows"]:
        assert (row["ratio_matched_no_bias_gating"]
                <= row["ratio_matched_throughput"] + 1e-12), row


def test_gate3_margin_under_matched_throughput_is_thin(recon):
    """The number that must never be rounded up to a comfortable pass.

    Exactly one configuration clears 1.5x in matched-throughput accounting, and
    it clears by ~0.5%.  If this ever jumps, a constant changed.
    """
    a = recon["accounting_convention"]
    assert a["verdict_matched"] == "PASS"
    assert 1.5 <= a["best_matched_throughput_ratio"] < 1.55
    passing = [r for r in a["rows"] if r["ratio_matched_throughput"] >= 1.5]
    assert len(passing) == 1
    assert passing[0]["weight_bits"] == 8
    assert passing[0]["adc_share"] == 128
    assert passing[0]["fits_one_die"] is True


def test_only_a_buildable_configuration_may_be_quoted(recon):
    """A ratio from a cell that cannot be laid out is not a result.

    Every configuration whose area exceeds the 858 mm2 reticle must be excluded
    from the 'best' figures, or a 1.4-die design gets reported as a win.
    """
    rows = recon["accounting_convention"]["rows"]
    fits = [r for r in rows if r["fits_one_die"]]
    assert fits, "no configuration fits one die"
    best = max(fits, key=lambda r: r["ratio_matched_throughput"])
    assert best["hybrid_area_mm2"] <= 858.0


# --------------------------------------------------------------------------- #
# Cross-model agreement
# --------------------------------------------------------------------------- #
def test_int8_beats_int4_in_both_models(recon):
    """The one finding where accuracy and energy point the same way.

    If this inverts, the whole 'INT8 is both required and better' argument
    collapses and the Phase-5 recommendation has to be rewritten.
    """
    m1 = recon["models"]["M1_agent4_energy"]
    m2 = recon["models"]["M2_agent_c_energy"]

    def at(rows, wb, key, **match):
        cand = [r for r in rows if r["weight_bits"] == wb
                and all(r[k] == v for k, v in match.items())]
        assert cand, (wb, match)
        return cand[0][key]

    # M1 at share 32, 5 pJ (its shipped point)
    assert at(m1, 8, "ratio", share=32, dram_bit_j=5.0e-12) > \
           at(m1, 4, "ratio", share=32, dram_bit_j=5.0e-12)
    # M2 at 5 pJ, own-duration
    assert at(m2, 8, "ratio_own", dram_bit=5.0e-12) > \
           at(m2, 4, "ratio_own", dram_bit=5.0e-12)


def test_both_models_agree_on_the_phase4_spilling_point(recon):
    """Two independently written models must reproduce the same 1.38x.

    M1 gives 1.383x and M2 gives 1.379x at the same nominal point.  That
    agreement is why the ratio is credible even though neither is a measurement.
    """
    m1 = [r for r in recon["models"]["M1_agent4_energy"]
          if r["weight_bits"] == 4 and r["share"] == 32
          and r["dram_bit_j"] == 5.0e-12][0]
    m2 = [r for r in recon["models"]["M2_agent_c_energy"]
          if r["weight_bits"] == 4 and r["dram_bit"] == 5.0e-12][0]
    assert m1["ratio"] == pytest.approx(1.383, abs=2e-3)
    assert m2["ratio_own"] == pytest.approx(1.379, abs=2e-3)
    assert abs(m1["ratio"] - m2["ratio_own"]) < 5e-3


def test_spread_across_models_is_reported_not_hidden(recon):
    """A single number would be a fiction. The spread is the honest output."""
    assert recon["verdict"]["ratio_max"] > recon["verdict"]["ratio_min"]
    assert recon["verdict"]["spread_factor"] > 2.0
    assert "not a single number" in recon["verdict"]["statement"]


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
def test_provenance_is_not_measured(recon):
    """No energy was measured. There is no power meter on this machine.

    A result file that claims 'measured' energy is fabrication; the premise test
    suite forbids the literal project-wide, and this pins it at the artifact.
    """
    assert recon["provenance"].startswith("ESTIMATED")
    assert "measured" not in recon["provenance"].lower().replace("no measured", "")
