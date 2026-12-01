"""Tests for the memory/die-area arithmetic.

The point of these tests is not that the numbers are "right" — they depend on
assumptions. The point is that the arithmetic is EXACT and that the script cannot
silently drift into contradicting itself, and that the load-bearing qualitative
claims (which technologies fit one die) are pinned so a later edit cannot flip them
without the test failing.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve()
SCRIPT = HERE.parents[2] / "scripts" / "phase5" / "coordinator_memory_area.py"

if not SCRIPT.exists():  # pragma: no cover
    pytest.skip(f"missing {SCRIPT}", allow_module_level=True)

spec = importlib.util.spec_from_file_location("coordinator_memory_area", SCRIPT)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
sys.modules["coordinator_memory_area"] = mod
spec.loader.exec_module(mod)


def test_storage_volume_is_exact_arithmetic():
    # 7e9 params at INT8 is exactly 7e9 bytes. No modelling involved.
    assert mod.storage_bytes(7.0e9, 8) == 7.0e9
    assert mod.storage_bytes(7.0e9, 4) == 3.5e9
    assert mod.storage_bytes(100.0e9, 8) == 100.0e9


def test_cell_area_matches_hand_computation():
    # 6F^2 at F = 0.028 um: 6 * 0.028^2 = 0.004704 um^2
    tech = mod.TECHNOLOGIES["mask_rom_6F2_28nm"]
    assert mod.cell_area_um2(tech) == pytest.approx(0.004704, rel=1e-12)
    # 4F^2: 4 * 0.028^2 = 0.003136
    tech4 = mod.TECHNOLOGIES["mask_rom_4F2_28nm"]
    assert mod.cell_area_um2(tech4) == pytest.approx(0.003136, rel=1e-12)


def test_one_gbit_matches_the_28nm_reference_point():
    """1 Gbit at 6F^2 / F=0.028 um must come out at ~4.70 mm^2.

    This is the sanity anchor used in the Phase-3 reports; if the cell arithmetic
    drifts, every area number below is wrong.

    Note: 1 Gbit = 1e9 bits, NOT 2^30. Using 2^30 gives 5.05 mm^2 and would silently
    shift every area figure by 7.4%.
    """
    tech = mod.TECHNOLOGIES["mask_rom_6F2_28nm"]
    area = mod.array_area_mm2(params=1.0e9, bits=1, tech=tech, ecc=0.0)
    assert area == pytest.approx(4.70, abs=0.02)
    # Guard the definition itself so this cannot be "fixed" the wrong way.
    assert mod.array_area_mm2(2.0 ** 30, 1, tech, 0.0) == pytest.approx(5.05, abs=0.02)


def test_total_area_is_array_times_a_total_multiple():
    """AUDIT D01: ``periphery_mult`` is a DIRECT MULTIPLE, not a fraction added.

    This used to assert ``array * 2.9`` for ``periphery_mult=1.9`` because the
    code computed ``array * (1 + 1.9)``. That made the same number mean 1.9x in
    ``phase4/scripts/agent4_energy.py`` and 2.9x here, which is the entire
    517.5 vs 912.9 mm2 disagreement in audit D01. The convention is now
    total-multiple, so 1.9 means 1.9x.
    """
    r = mod.total_area_mm2(7.0e9, 8, "mask_rom_4F2_28nm", periphery_mult=1.9)
    assert r["total_area_mm2"] == pytest.approx(r["array_area_mm2"] * 1.9, abs=0.2)
    # And the two conventions must be distinguishable, or the test proves nothing.
    assert r["array_area_mm2"] * 2.9 != pytest.approx(r["total_area_mm2"], abs=1.0)


def test_ecc_is_included_in_array_area():
    tech = mod.TECHNOLOGIES["reram_1T1R_6F2_28nm"]
    bare = mod.array_area_mm2(7.0e9, 8, tech, ecc=0.0)
    with_ecc = mod.array_area_mm2(7.0e9, 8, tech, ecc=mod.ECC["reram"])
    assert with_ecc / bare == pytest.approx(1.125, rel=1e-12)


def test_more_f2_means_more_area():
    a4 = mod.array_area_mm2(7.0e9, 8, mod.TECHNOLOGIES["mask_rom_4F2_28nm"], 0.0)
    a6 = mod.array_area_mm2(7.0e9, 8, mod.TECHNOLOGIES["mask_rom_6F2_28nm"], 0.0)
    assert a6 / a4 == pytest.approx(1.5, rel=1e-12)


def test_less_precision_halves_area():
    a8 = mod.array_area_mm2(7.0e9, 8, mod.TECHNOLOGIES["mask_rom_4F2_28nm"], 0.0)
    a4 = mod.array_area_mm2(7.0e9, 4, mod.TECHNOLOGIES["mask_rom_4F2_28nm"], 0.0)
    assert a8 / a4 == pytest.approx(2.0, rel=1e-12)


# --------------------------------------------------------------------------- #
# The qualitative claims the report leans on, pinned so an edit cannot flip the
# narrative without a test failure.
# --------------------------------------------------------------------------- #
def test_7b_int8_fits_one_die_on_mask_rom():
    for tech in ("mask_rom_4F2_28nm", "mask_rom_6F2_28nm"):
        r = mod.total_area_mm2(7.0e9, 8, tech)
        assert r["fits_one_die"], (tech, r["dies"])


def test_7b_int8_fits_one_die_even_on_1t1r_reram():
    """AUDIT D01 CORRECTION: writable ReRAM DOES fit at 6F^2 / 28 nm.

    The earlier version of this test asserted ``not fits_one_die`` and 1.11 dies.
    That figure came from ``array * (1 + 2.2) = 3.2x``, which inflated a storage
    macro by a periphery fraction large enough to have already contained the
    converter bank — and the energy model charges converters separately. Under
    the total-multiple convention the same cell gives 0.64 dies.

    The load-bearing conclusion survives and is stronger: at INT8/7B/28 nm every
    named storage technology except 10 F^2 ReRAM fits one reticle.
    """
    r = mod.total_area_mm2(7.0e9, 8, "reram_1T1R_6F2_28nm")
    assert r["fits_one_die"]
    assert 0.4 < r["dies"] < 0.9


def test_10f2_reram_is_the_one_class_that_does_not_fit():
    """The honest remainder of D01: a tighter cell is not free.

    10 F^2 covers contacts and margins; at INT8/7B it is 1.06 dies, i.e. it
    misses by 6 %, so it is the single storage class where the one-die claim
    fails and it fails narrowly.
    """
    r = mod.total_area_mm2(7.0e9, 8, "reram_1T1R_10F2_28nm")
    assert not r["fits_one_die"]
    assert 1.0 < r["dies"] < 1.15


def test_7b_int4_fits_one_die_on_every_28nm_technology():
    for tech in ("mask_rom_4F2_28nm", "mask_rom_6F2_28nm",
                 "reram_1T1R_6F2_28nm", "reram_1T1R_10F2_28nm"):
        assert mod.total_area_mm2(7.0e9, 4, tech)["fits_one_die"], tech


def test_100b_never_fits_one_die():
    for tech in mod.TECHNOLOGIES:
        if "7nm" in tech:
            continue
        r = mod.total_area_mm2(100.0e9, 8, tech)
        assert not r["fits_one_die"], tech
        assert r["dies"] > 4.0, (tech, r["dies"])


def test_reticle_limit_value():
    assert mod.RETICLE_MM2 == pytest.approx(858.0, abs=0.1)
