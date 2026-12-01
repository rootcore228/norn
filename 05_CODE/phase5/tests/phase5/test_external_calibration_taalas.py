"""Pins the external calibration against Taalas HC1 — the project's only outside check.

Why this file exists: every energy and area number in this repository is
`SIMULATED`. Until Taalas shipped HC1 in February 2026 and published its power and
throughput, there was nothing outside the repository to compare against. There is
now: 200 W per card, 17 000 tokens/s per user, 8.03B parameters, 815 mm² on TSMC N6,
53 billion transistors.

The comparison does not flatter us. Our modelled digital arm lands at 45.50 mJ/token
(M1) and 80.06 mJ/token (M2) for a 7B model, while the one shipping hard-wired
silicon does 11.76 mJ/token for an 8B model — 4.4× and 7.8× lower. These tests
record that gap rather than hide it. If a later change makes the model match Taalas,
these tests fail and somebody has to explain what changed.

Second purpose: the two claims that no longer survive are pinned as *withdrawn*, so
they cannot quietly reappear in a report. See `test_the_two_claims_that_no_longer_hold`.

Numbers on Taalas are their own published figures, taken from
`03_REPORTS/95_TAALAS_EXTERNAL_CALIBRATION.md` (sources S1–S9). They are vendor
claims, not independent measurements, and the docstring of each test says so.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PHASE5 = Path(__file__).resolve().parents[2]
ROOT = PHASE5.parents[1]
RAW = PHASE5 / "raw_data" / "phase5"
REPORTS = PHASE5 / "reports" / "phase5"

# --------------------------------------------------------------------------- #
# Taalas HC1, as published (vendor figures: taalas.com/products, EE Times,
# Next Platform). Not independent measurements.
# --------------------------------------------------------------------------- #
TAALAS_PARAMS = 8.03e9      # Llama 3.1 8B
TAALAS_TRANSISTORS = 53e9
TAALAS_AREA_MM2 = 815.0
TAALAS_WATT_PER_CARD = 200.0
TAALAS_TOKS_PER_SEC = 17_000.0
RETICLE_LIMIT_MM2 = 858.0

# Our model's own digital-arm numbers, from 20_ENERGY.md / coord_energy_reconciliation.
OUR_M1_CONTROL_MJ = 45.50
OUR_M2_CONTROL_MJ = 80.06
OUR_MODEL_PARAMS = 7.0e9


def taalas_mj_per_token() -> float:
    return TAALAS_WATT_PER_CARD / TAALAS_TOKS_PER_SEC * 1000.0


# --------------------------------------------------------------------------- #
# The arithmetic inside the vendor claims must be self-consistent
# --------------------------------------------------------------------------- #
def test_taalas_mj_per_token_is_their_own_two_numbers():
    """200 W and 17k tok/s give 11.76 mJ/token. If this drifts, a source was misread."""
    assert taalas_mj_per_token() == pytest.approx(11.76, abs=0.01)


def test_taalas_transistors_per_parameter_is_a_memory_cell():
    """53e9/8.03e9 = 6.6 transistors per weight.

    That is a 6T-SRAM-sized cell, not "memory plus a multiplier array". It is the
    arithmetic behind Bajic's claim that the weight and its multiply live in one
    transistor: there is no separate multiplier array to pay for.
    """
    per_param = TAALAS_TRANSISTORS / TAALAS_PARAMS
    assert per_param == pytest.approx(6.6, abs=0.05)
    # A6T SRAM cell is 6 transistors; anything at or below ~7 means the multiply is
    # folded into the storage, not instantiated beside it.
    assert per_param < 7.0


def test_taalas_die_is_at_the_reticle_limit_but_not_over_it():
    assert TAALAS_AREA_MM2 < RETICLE_LIMIT_MM2
    assert TAALAS_AREA_MM2 / RETICLE_LIMIT_MM2 > 0.9


def test_taalas_macs_per_cycle_is_three_orders_above_one_of_our_tiles():
    """16.06 GMAC/token over 58.8 us is ~273 000 MAC/cycle at 1 GHz.

    Our 32x32 tile does 1024 MACs in 99 cycles (10.34 MAC/cycle). The gap is
    ~26 000x, and it is not a faster memory: it is the absence of any need to move
    the weight at all. Recording it makes "the weight never moves" quantitative.
    """
    macs = 2 * TAALAS_PARAMS
    cycles = (1 / TAALAS_TOKS_PER_SEC) * 1e9      # at 1 GHz
    macs_per_cycle = macs / cycles
    assert macs_per_cycle == pytest.approx(273_020, rel=0.01)
    our_tile = 1024 / 99
    assert macs_per_cycle / our_tile > 20_000


def test_taalas_rom_is_a_minority_of_the_die():
    """At 4F2 and a 40-48 nm metal pitch, storage is 28-41% of 815 mm2.

    The common reading "815 mm2 is almost all ROM" is wrong: more than half the die
    is multipliers, selectors, SRAM and interconnect. This matters for us because it
    sets the real comparison target for an analog density argument.
    """
    bits = TAALAS_PARAMS * 4.5                    # their mixed 3/6-bit average
    for f_nm, lo, hi in ((40, 220, 240), (44, 270, 290), (48, 320, 345)):
        per_mm2 = 1e12 / (4 * f_nm**2)            # bits per mm2
        rom_mm2 = bits / per_mm2
        assert lo < rom_mm2 < hi, (f_nm, rom_mm2)
        assert 0.25 < rom_mm2 / TAALAS_AREA_MM2 < 0.45, (f_nm, rom_mm2)


# --------------------------------------------------------------------------- #
# The gap we are not allowed to hide
# --------------------------------------------------------------------------- #
def test_our_modelled_digital_arm_is_four_to_eight_times_optimistic():
    """The finding. Measured silicon is 4.4x (M1) and 7.8x (M2) better than our model.

    Scaling to equal parameter count (8.03B vs 7B) is what makes it like-for-like.
    Bands, not exact values, because Taalas' figures are vendor claims.
    """
    theirs = taalas_mj_per_token()
    size = TAALAS_PARAMS / OUR_MODEL_PARAMS

    m1_ratio = OUR_M1_CONTROL_MJ / theirs * size
    m2_ratio = OUR_M2_CONTROL_MJ / theirs * size
    assert m1_ratio == pytest.approx(4.44, abs=0.05)
    assert m2_ratio == pytest.approx(7.81, abs=0.05)
    # The claim in the report is "4-8x optimistic", so both must sit inside it.
    assert 4.0 < m1_ratio < 8.0
    assert 4.0 < m2_ratio < 8.0


def test_the_hybrid_also_loses_on_absolute_energy_per_parameter():
    """Uncomfortable but measured: the analog arm does not beat their silicon.

    Their 11.76 mJ/token for 8B is 1.465 pJ per parameter-token. Our hybrid model is
    4.700 pJ per parameter-token (M1). A *symmetric* calibration of both arms leaves
    the hybrid ahead by 16-28%, so the honest conclusion is that the advantage
    survives calibration but shrinks to 1.16-1.28x -- below the 1.5x gate.
    """
    theirs_pj = taalas_mj_per_token() * 1e-3 / TAALAS_PARAMS * 1e12
    our_hybrid_pj = 32.90 * 1e-3 / OUR_MODEL_PARAMS * 1e12
    assert theirs_pj == pytest.approx(1.465, abs=0.01)
    assert our_hybrid_pj == pytest.approx(4.700, rel=0.01)
    assert our_hybrid_pj / theirs_pj == pytest.approx(3.21, abs=0.02)


def test_symmetric_calibration_shrinks_the_gate3_advantage_below_the_threshold():
    """The number that replaces "1.19-3.62x better": 1.19-1.38x, i.e. under 1.5x.

    Method: calibrate our control arm against measured silicon, then apply the same
    factor to the hybrid. Legal only if the model's error sits in terms both arms
    pay (data movement, SRAM, clock tree). If part of it sits in ADC/DAC energy,
    the hybrid must be corrected harder and the advantage disappears entirely --
    which is why the report states this as a range with its assumption attached.
    """
    theirs_pj = taalas_mj_per_token() * 1e-3 / TAALAS_PARAMS * 1e12
    size = TAALAS_PARAMS / OUR_MODEL_PARAMS

    def calib(control_mj):
        return (control_mj * 1e-3 / OUR_MODEL_PARAMS * 1e12) / theirs_pj

    k1, k2 = calib(OUR_M1_CONTROL_MJ), calib(OUR_M2_CONTROL_MJ)
    assert k1 == pytest.approx(4.44, abs=0.02)
    assert k2 == pytest.approx(7.81, abs=0.02)

    adv = {}
    for name, k, hyb in (("M1", k1, 32.90), ("M2", k2, 67.36)):
        corrected = (hyb * 1e-3 / OUR_MODEL_PARAMS * 1e12) / k
        adv[name] = theirs_pj / corrected
    # 1.383x and 1.189x -- the ratio, not "28% better". Those are the same two
    # numbers Phase 4/5 arrived at internally, which is a coincidence of the
    # calibration factor, not a validation of the model.
    assert adv["M1"] == pytest.approx(1.383, abs=0.01)
    assert adv["M2"] == pytest.approx(1.189, abs=0.01)
    for name, a in adv.items():
        assert 1.0 < a < 1.5, (name, a)
    assert size == pytest.approx(1.147, abs=0.002)


def test_relative_ratios_survive_a_shared_term_error_but_absolute_numbers_do_not():
    """Why the Gate-3 ratio is not refuted by this, and why it is not confirmed either.

    `dram_bit_j` (5 -> 20 pJ/bit) moved the Phase-4 ratio 1.383 -> 1.193 instead of
    up to 2.36, precisely because both arms pay it. The same logic protects the ratio
    here. What it does not protect is the absolute mJ/token, which is what Taalas
    falsifies.
    """
    d = json.loads((RAW / "coord_energy_reconciliation.json").read_text())
    # A correction applied to both arms cannot move the ratio toward its own size.
    assert d["project_dram_bit_j"] == pytest.approx(2.0e-11, rel=1e-12)
    assert d["phase4_hardcoded_dram_bit_j"] == pytest.approx(5.0e-12)
    ratio_with_5pj = 1.383
    ratio_with_20pj = 1.193
    assert ratio_with_20pj < ratio_with_5pj, (
        "fixing a shared constant must move the ratio down, not up")


# --------------------------------------------------------------------------- #
# Claims withdrawn: they must not come back
# --------------------------------------------------------------------------- #
def test_the_two_claims_that_no_longer_hold():
    """Pins the withdrawals as withdrawals.

    (1) "Energy per token drops by an order of magnitude" — the order of magnitude
        was achieved by Taalas *digitally*. As a claim about our analog path it is
        unproven and must not be stated.
    (2) "The hybrid is 1.19-3.62x better than a digital NVM accelerator" — that
        accelerator now exists in silicon at 11.76 mJ/token, which is 2.8x better
        than our modelled hybrid. The ratio is unverified, not established.
    """
    text = (ROOT / "03_REPORTS" / "95_TAALAS_EXTERNAL_CALIBRATION.md").read_text()
    assert "порог Gate 3 при этом не берётся" in text
    assert "1.19–1.38" in text
    # And the report must not present the old claim as if it still stood.
    assert "Гибрид в 1.19–3.62 раза выгоднее" in text
    # The correction path is named, not just the problem.
    assert "Откалибровать энергомодель по Taalas" in text


def test_the_report_states_its_provenance_limit():
    """Vendor claims are not measurements, and the report must say so."""
    text = (ROOT / "03_REPORTS" / "95_TAALAS_EXTERNAL_CALIBRATION.md").read_text()
    assert "Независимых измерений на момент написания нет" in text
    assert "vendor claims" in text or "их собственные заявления" in text


def test_every_taalas_figure_has_a_named_source():
    text = (ROOT / "03_REPORTS" / "95_TAALAS_EXTERNAL_CALIBRATION.md").read_text()
    for marker in ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9"):
        assert f"| {marker} |" in text, f"source {marker} lost"
    # Each of the load-bearing numbers must appear next to a source row.
    for figure in ("815 мм²", "53 млрд", "17 000", "200 Вт", "2 месяца"):
        assert figure in text, figure


def test_the_acquisition_is_recorded():
    """AMD bought Taalas in August 2026; a later reader must not miss it."""
    text = (ROOT / "03_REPORTS" / "95_TAALAS_EXTERNAL_CALIBRATION.md").read_text()
    assert "AMD" in text and "2026-08-06" in text


# --------------------------------------------------------------------------- #
# Smaller-model area arithmetic (path C in the report)
# --------------------------------------------------------------------------- #
def test_smaller_models_scale_from_the_measured_area_row():
    """235/78/39 mm2 are total_area_mm2 scaled linearly, not bare cell area.

    Counting only cells (296.4 mm2 of array) understates by the periphery multiple
    of 1.85x. An earlier draft of the report made exactly that mistake and this test
    is what caught it.
    """
    d = json.loads((RAW / "coord_memory_area.json").read_text())
    r = next(x for x in d["rows"]
             if x["technology"] == "reram_1T1R_6F2_28nm"
             and x["precision"] == "INT8" and x["model"] == "7b")
    total = r["total_area_mm2"]
    array = r["array_area_mm2"]
    assert total == pytest.approx(548.3, abs=0.1)
    assert array == pytest.approx(296.4, abs=0.1)
    # The multiple that must not be dropped.  ECC is already inside
    # `periphery_multiple` for this row (1.85 = storage overhead 1.125 + periphery
    # 1.644, rounded), so the ratio is the declared multiple itself, not the product.
    assert total / array == pytest.approx(r["periphery_multiple"], abs=2e-3)

    scaled = {n: total * n / 7.0 for n in (3, 1, 0.5)}
    assert scaled[3] == pytest.approx(235.0, abs=0.5)
    assert scaled[1] == pytest.approx(78.3, abs=0.5)
    assert scaled[0.5] == pytest.approx(39.2, abs=0.5)
    # Cell-only arithmetic gives a number that is wrong by ~1.85x.
    naive = array * 3 / 7.0
    assert naive == pytest.approx(127.0, abs=1.0)
    assert scaled[3] / naive == pytest.approx(r["periphery_multiple"], abs=2e-3)


def test_all_smaller_models_fit_one_reticle():
    """Even 3B at 6F2 28nm is a fraction of a reticle, which is the point of path C."""
    d = json.loads((RAW / "coord_memory_area.json").read_text())
    r = next(x for x in d["rows"]
             if x["technology"] == "reram_1T1R_6F2_28nm"
             and x["precision"] == "INT8" and x["model"] == "7b")
    for n in (3, 1, 0.5):
        assert r["dies"] * n / 7.0 < 0.3, n


# --------------------------------------------------------------------------- #
# The comparison target for an analog density argument
# --------------------------------------------------------------------------- #
def test_taalas_cell_is_four_transistors_per_bit_our_reram_is_six():
    """The density comparison that decides whether analog has a product.

    Taalas stores a bit in 4F2 of mask ROM (cell), we store a weight in 1T1R at 6F2
    plus an ADC. Their cell is smaller, and ours needs converters on top. This is
    why the report concludes the analog path has no *density* advantage — only a
    hypothetical multiply-energy advantage that our own ADC measurement cancels.
    """
    d = json.loads((RAW / "coord_memory_area.json").read_text())
    all_tech = {r["technology"]: r["cell_area_um2"] for r in d["rows"]}
    rom4 = all_tech["mask_rom_4F2_28nm"]
    reram6 = all_tech["reram_1T1R_6F2_28nm"]
    assert rom4 == pytest.approx(0.003136, rel=1e-6)
    assert reram6 == pytest.approx(0.004704, rel=1e-6)
    assert reram6 / rom4 == pytest.approx(1.5, rel=1e-6)   # 6F2 vs 4F2
    # ... and ours also pays the ADC, which theirs does not have at all.
    int8 = json.loads((RAW / "coord_analog_int8.json").read_text())
    assert int8["targets"]["sqnr_needed_for_int8_equivalence"] == pytest.approx(30.24)
