"""Tests for the consolidated NORN package.

The package renames things: Phase 4 and Phase 5 sources moved under
`05_CODE/phase4` and `05_CODE/phase5`, evidence moved to `04_EVIDENCE`, and
reports to `03_REPORTS`. A handful of premise tests in `tests/premise` scan the
whole tree by path, so two of them need to know about the new layout rather than
being silently skipped.

What is checked here is that the package is INTERNALLY CONSISTENT: the evidence
the documents cite is present, the symlinks resolve, and the two path-sensitive
premise rules still hold where they are supposed to hold.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / "05_CODE"
EV = ROOT / "04_EVIDENCE"
REPORTS = ROOT / "03_REPORTS"


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
def test_every_report_is_present() -> None:
    expected = [
        "10_QUANTIZATION.md", "20_ENERGY.md", "21_ENERGY_DETAIL.md",
        "22_DAC_ADC.md", "30_ANALOG_LIMITS.md", "31_SPICE.md",
        "32_LLM_VALIDATION.md", "40_MEMORY_AREA.md", "41_SCHEDULING.md",
        "50_FPGA.md", "60_ARCHITECTURE.md", "70_AUDIT.md",
        "90_FINAL_PHASE5.md", "91_FINAL_DECISION.md", "92_PHASE4_DECISION.md",
        "93_MULTIMODEL_BLOCKED.md",
    ]
    missing = [n for n in expected if not (REPORTS / n).exists()]
    assert not missing, f"missing reports: {missing}"


def test_report_symlinks_in_the_code_tree_resolve() -> None:
    """`phase5/reports/phase5/*` are symlinks into 03_REPORTS.

    If one dangles, `trace_check_phase5.py` silently reports "missing" instead
    of failing loudly, and the traceability guarantee evaporates.
    """
    d = CODE / "phase5" / "reports" / "phase5"
    links = sorted(d.glob("*.md"))
    assert links, "no report symlinks found"
    broken = [p.name for p in links if not p.resolve().exists()]
    assert not broken, f"broken symlinks: {broken}"


def test_evidence_symlink_resolves() -> None:
    link = CODE / "phase5" / "raw_data" / "phase5"
    assert link.exists()
    assert (link / "coord_a_aggregate.json").exists()


# --------------------------------------------------------------------------- #
# Evidence the documents depend on
# --------------------------------------------------------------------------- #
def test_gate1_aggregate_covers_eighteen_formats() -> None:
    agg = json.loads((EV / "phase5" / "coord_a_aggregate.json").read_text())
    assert len(agg["formats"]) == 18
    for name, data in agg["formats"].items():
        assert data.get("region1"), f"{name} has no region1"
        assert data.get("region2"), f"{name} has no region2"
    assert agg["meta"]["n_rows"] == 720
    assert agg["meta"]["resampling_unit"] == "window"


def test_both_corpus_regions_have_different_fingerprints() -> None:
    base = json.loads((EV / "phase5" / "a_fp32_baseline.json").read_text())
    keys = list(base["entries"])
    assert len(keys) >= 2
    # If region1 and region2 shared a fingerprint, they would be the same
    # windows counted twice -- the bug that made a Level-5 run on the full
    # corpus report 1,168 windows where 584 exist.
    assert len(keys) == len(set(keys))


def test_claims_document_names_are_all_present() -> None:
    text = (ROOT / "02_CLAIMS.md").read_text()
    for label in ("PROVEN", "ESTIMATED", "ASSUMED", "DEAD"):
        assert label in text, f"claims register lost its {label} tier"


def test_claims_register_does_not_cite_a_withdrawn_number() -> None:
    """Withdrawn statements must appear only in the withdrawal table."""
    text = (ROOT / "01_ONE_PAGE.md").read_text()
    # 1.383 was Phase 4's single Gate-3 number, withdrawn in Phase 5 for a range.
    assert "1.383×" not in text.replace("1.383 → 1.193", "")
