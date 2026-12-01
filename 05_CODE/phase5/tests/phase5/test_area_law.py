#!/usr/bin/env python3
"""Tests for the area-law reconciliation (audit D01).

The finding under test is semantic, not numerical: "periphery multiple" meant a
direct multiplier in two files and a fraction added in a third, so numbers
computed under one convention were compared against numbers computed under
another.  These tests pin both the arithmetic and the vocabulary, so a future
edit cannot silently switch conventions again.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PHASE5 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PHASE5 / "scripts" / "phase5"))

import coordinator_area_law as law  # noqa: E402

JSON_PATH = PHASE5 / "raw_data" / "phase5" / "coord_area_law.json"


@pytest.fixture(scope="module")
def artifact() -> dict:
    if not JSON_PATH.exists():
        pytest.skip(f"run coordinator_area_law.py first ({JSON_PATH} missing)")
    return json.loads(JSON_PATH.read_text())


def test_the_three_legacy_laws_are_all_reproduced(artifact: dict) -> None:
    """A fix that cannot reproduce the buggy numbers cannot prove it understood them."""
    legacy = artifact["legacy_reproduction"]
    assert legacy["agent4_energy_mm2"] == pytest.approx(517.5, abs=0.5)
    assert legacy["architecture_py_mm2"] == pytest.approx(1552.5, abs=1.0)
    assert legacy["memory_area_reram_mm2"] == pytest.approx(912.9, abs=0.5)


def test_legacy_gap_is_the_additive_convention(artifact: dict) -> None:
    """912.9 / 517.5 is not a cell-density disagreement; it is 3.2/2.0 * ECC."""
    legacy = artifact["legacy_reproduction"]
    ratio = legacy["memory_area_reram_mm2"] / legacy["agent4_energy_mm2"]
    assert ratio == pytest.approx(1.765, abs=0.01)


def test_additive_and_multiplicative_conventions_differ(artifact: dict) -> None:
    """p=2.2 additive means total=3.2x; the same 2.2 as a multiplier means 2.2x."""
    tech = law.TECHNOLOGIES["reram_1T1R_6F2_28nm"]
    arr = law.array_mm2(law.PARAMS_7B, law.BITS_8, tech)
    additive = arr * (1.0 + 2.2)
    multiplicative = arr * 2.2
    assert additive / multiplicative == pytest.approx(3.2 / 2.2, rel=1e-12)
    assert additive > multiplicative


def test_standardised_rows_use_total_multiple(artifact: dict) -> None:
    """Every standardised row must equal array * M for some M in its own range."""
    for row in artifact["standardised"]["rows"]:
        lo, hi = row["m_total_range"]
        assert row["total_mm2_range"][0] == pytest.approx(row["array_mm2"] * lo, rel=0.01)
        assert row["total_mm2_range"][1] == pytest.approx(row["array_mm2"] * hi, rel=0.01)


def test_storage_periphery_excludes_converters(artifact: dict) -> None:
    """The energy model charges converters separately; storage must not include them."""
    assert "excluded" in artifact["standardised"]["convention"]
    for row in artifact["standardised"]["rows"]:
        # A memory macro with decoders/sense amps is 1.2-2.2x its array.  Anything
        # above that would be smuggling the converter bank in.
        assert row["m_total_range"][1] <= 2.2 + 1e-9


def test_writable_reram_6f2_fits_one_reticle(artifact: dict) -> None:
    """The corrected verdict.  The old 'does not fit' applied (1+p) with p=2.2."""
    row = next(r for r in artifact["standardised"]["rows"]
               if r["technology"] == "reram_1T1R_6F2_28nm")
    assert row["writable"] is True
    assert row["fits_one_die"] is True
    assert row["total_mm2_range"][1] <= 858.0


def test_reram_10f2_is_marginal_not_clean(artifact: dict) -> None:
    """A tighter cell is not universally better; 10 F^2 is best-case-only."""
    row = next(r for r in artifact["standardised"]["rows"]
               if r["technology"] == "reram_1T1R_10F2_28nm")
    assert row["fits_one_die"] is False
    assert row["fits_best_case_only"] is True


def test_advanced_node_is_dramatically_smaller(artifact: dict) -> None:
    """7 nm mask ROM must be under a tenth of the 28 nm equivalent, not merely smaller."""
    rows = {r["technology"]: r for r in artifact["standardised"]["rows"]}
    n7 = rows["mask_rom_4F2_7nm"]["total_mm2_range"][1]
    n28 = rows["mask_rom_4F2_28nm"]["total_mm2_range"][1]
    assert n28 / n7 > 10.0


def test_consequence_is_stated_and_mentions_both_readings(artifact: dict) -> None:
    text = artifact["consequence"]
    assert "energy-model area units" in text
    assert "double-counted" in text


def test_cross_check_agrees_after_the_convention_fix(artifact: dict) -> None:
    """The decisive check. Before the fix the two laws disagreed by 76%.

    The energy model's cell (12 F^2 at 20 nm = 4.80e-3 um^2) and a real 28 nm
    1T1R cell (6 F^2 = 4.704e-3 um^2) are 2% apart as *products*, so once the
    periphery convention matches, the two models must agree to ~10%.
    """
    x = artifact["cross_check"]
    assert x["agree_within_10pct"] is True
    assert 0.95 < x["ratio"] < 1.10


def test_cross_check_records_the_2pct_cell_area_coincidence(artifact: dict) -> None:
    """The agreement is not luck; it is two cell-area products landing together."""
    products = artifact["cross_check"]["cell_area_product_um2"]
    e = products["energy_model_12F2_20nm"]
    m = products["memory_model_6F2_28nm"]
    assert m / e == pytest.approx(0.98, abs=0.02)


def test_the_legacy_gap_was_76_percent(artifact: dict) -> None:
    """The pre-fix memory law disagreed with the energy law by ~76%."""
    legacy = artifact["legacy_reproduction"]["memory_area_reram_mm2"]
    energy = artifact["cross_check"]["energy_model_mm2"]
    assert legacy / energy == pytest.approx(1.76, abs=0.02)
    # and the fixed law does not.
    fixed = artifact["cross_check"]["memory_model_mm2"]
    assert abs(fixed / energy - 1.0) < 0.10


def test_provenance_is_analytic_not_measured(artifact: dict) -> None:
    assert artifact["provenance"] == "ANALYTIC"
