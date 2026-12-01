"""Pins the INT5 analog conclusion: 31 levels do NOT hold 26.4 dB.

Why this file exists: Gate 1 moved to 5-bit weights, so the analog question
became "does a 31-level differential pair deliver the 26.4 dB the format needs?"
The answer recorded in `coord_analog_int5.json` is no, and it is the kind of
answer that is tempting to soften later ("31 levels, 24 dB, close enough"). These
tests make the verdict and its mechanism expensive to soften by accident.

Every number asserted here is read back out of the artefact, never retyped from
this docstring. If the solver changes, the artefact changes, and these tests fail
loudly instead of quietly agreeing with a stale claim.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import pytest

PHASE5 = Path(__file__).resolve().parents[2]
RAW = PHASE5 / "raw_data" / "phase5"
EXPERIMENTS = PHASE5.parent / "experiments" / "phase5"
sys.path.insert(0, str(EXPERIMENTS))


@pytest.fixture(scope="module")
def art() -> dict:
    p = RAW / "coord_analog_int5.json"
    if not p.exists():
        pytest.skip("coord_analog_int5.json not produced yet")
    return json.loads(p.read_text())


def med(rows: list[dict], **match) -> float:
    vals = [r["sqnr_db"] for r in rows
            if all(r[k] == v for k, v in match.items())]
    assert vals, f"no rows matching {match}"
    return round(statistics.median(vals), 3)


def test_artifact_lives_in_the_evidence_tree(art):
    """A result written outside `04_EVIDENCE/` cannot be cited by a report.

    The INT8 script's output path still points at the old `norn_chip` layout; the
    INT5 script deliberately writes through `phase5/raw_data/phase5`, which is a
    symlink into the evidence tree. Reading it through that symlink is the check.
    """
    p = (RAW / "coord_analog_int5.json").resolve()
    assert p.name == "coord_analog_int5.json"
    assert p.parent.name == "phase5"
    assert "04_EVIDENCE" in str(p), f"artefact resolved outside evidence: {p}"


def test_provenance_is_simulated_not_measured(art):
    prov = art["provenance"].lower()
    assert "simulated" in prov
    assert "measured" not in prov, "nothing in this experiment measures silicon"


def test_exactness_law_is_five_bit_levels_31_and_61(art):
    """`(L-1) % (2**b - 2) == 0` is the whole reason 31 and 61 are on the ladder.

    Both are exact for b=5. 30 and 32 are deliberately on the artefact as
    controls; a reader who "rounds to a power of two" needs to see the bill.
    """
    law = art["exactness_law"]
    assert law["condition"] == "(L - 1) % (2**b - 2) == 0"
    assert law["b5_levels_exact"][:2] == [31, 61]
    assert law["b5_levels_inexact_controls"] == [30, 32]
    for L in (31, 61):
        assert (L - 1) % (2**5 - 2) == 0
    for L in (30, 32):
        assert (L - 1) % (2**5 - 2) != 0

    exact = {r["device_levels"]: r["levels_exact_for_bits"] for r in art["ladder"]}
    assert exact[31] is True and exact[61] is True
    assert exact[30] is False and exact[32] is False


def test_31_levels_do_not_hold_the_int5_requirement(art):
    """The headline: 24.09 dB against a 26.4 dB requirement, i.e. it FAILS.

    This is the finding, not an accident of seed choice: the ladder is the median
    of five weight realisations, and the deficit is 2.3 dB.
    """
    target = art["targets"]["sqnr_needed_for_int5_equivalence"]
    assert target == 26.4
    got = med(art["ladder"], weight_bits=5, device_levels=31, adc_bits=8)
    assert got < target, f"L=31 reached {got} dB, which would overturn the verdict"
    assert target - got > 2.0, "the miss must be larger than seed noise"


def test_sixty_one_levels_buy_less_than_a_decibel(art):
    """L=61 is the next exact level count and it still fails.

    Buying more levels therefore cannot rescue the format; that is the point of
    sweeping it. The gain is bounded so a future edit cannot claim 61 "fixes" it.
    """
    target = art["targets"]["sqnr_needed_for_int5_equivalence"]
    l31 = med(art["ladder"], weight_bits=5, device_levels=31, adc_bits=8)
    l61 = med(art["ladder"], weight_bits=5, device_levels=61, adc_bits=8)
    assert l61 > l31, "more levels must be worth something"
    assert l61 - l31 < 1.0, f"L=61 gained {l61 - l31:.2f} dB"
    assert l61 < target, f"L=61 reached {l61} dB and would flip the verdict"


def test_wrong_level_counts_cost_about_four_decibels(art):
    """Getting `(L-1) % 30 == 0` wrong is not cosmetic.

    30 and 32 are one level either side of 31 and lose ~3.2 and ~3.9 dB. Any
    device library that offers "about 32 levels" must be treated as a different
    format, not an approximation of this one.
    """
    l31 = med(art["ladder"], weight_bits=5, device_levels=31, adc_bits=8)
    for L in (30, 32):
        bad = med(art["ladder"], weight_bits=5, device_levels=L, adc_bits=8)
        assert l31 - bad > 3.0, f"L={L} lost only {l31 - bad:.2f} dB"


def test_eight_bit_weights_clear_their_own_target_at_adc8(art):
    """The 8-bit control passes at 35.05 dB vs 30.24 dB, so the harness is not
    simply pessimistic — the 5-bit failure is about the 5-bit code."""
    got = med(art["ladder"], weight_bits=8, device_levels=255, adc_bits=8)
    assert got > art["targets"]["sqnr_needed_for_int8_equivalence"]
    assert got > 34.0


def test_wire_drop_decays_monotonically_at_64_by_64(art):
    """The primary grid is 64x64 because 32x32 was non-monotonic in R.

    A non-monotonic sweep cannot bracket a wall. Assert the ordering that makes
    the wall meaningful: SQNR at 10 ohm is strictly below SQNR at 0 ohm, and the
    8-bit array loses more than 15 dB across that range.
    """
    sweep = art["wire_sweep"]
    assert art["config"]["shape"] == [64, 64]
    for bits, levels, adc in ((5, 31, 8), (5, 61, 8), (8, 255, 8)):
        r0 = med(sweep, weight_bits=bits, device_levels=levels, adc_bits=adc, r_row=0.0)
        r10 = med(sweep, weight_bits=bits, device_levels=levels, adc_bits=adc, r_row=10.0)
        assert r0 > r10, f"{bits}b L={levels}: SQNR rose with wire resistance"
    r1 = med(sweep, weight_bits=8, device_levels=255, adc_bits=8, r_row=1.0)
    r5 = med(sweep, weight_bits=8, device_levels=255, adc_bits=8, r_row=5.0)
    assert r1 - r5 > 10.0, "IR drop must dominate at 8 bits"


def test_int5_has_no_wire_wall_but_int8_stops_between_2_and_5_ohm(art):
    """The comparison the task asks for, stated as bracketing rather than
    interpolation: no tested resistance clears 26.4 dB for 5-bit weights, while
    the 8-bit array clears 30.24 dB at 2 ohm and fails at 5 ohm."""
    assert set(art["wire_walls"]) >= {
        "int5_L31_adc6", "int5_L31_adc8", "int5_L61_adc8", "int8_L255_adc8"}
    for key, wall in art["wire_walls"].items():
        if key.startswith("int5"):
            assert wall["max_ohm"] is None, f"{key} claims a wall it did not test"
            assert wall["next_fail_ohm"] == 0.0
    int8 = art["wire_walls"]["int8_L255_adc8"]
    assert int8["max_ohm"] == 2.0
    assert int8["next_fail_ohm"] == 5.0
    assert int8["at_ohm"] > art["targets"]["sqnr_needed_for_int8_equivalence"]


def test_ideal_converter_ceiling_is_five_decibels_under_the_textbook_law(art):
    """With 12-bit converters, no spread and no INL, 5-bit still tops out at
    26.75 dB, 5.11 dB below 6.02*5+1.76 = 31.86 dB.

    The gap is the Gaussian crest factor: a single scale per tensor spends the
    code range on the tails. That is the mechanism behind the 31-level failure,
    and it is why the ideal case is only 0.36 dB above the requirement.
    """
    ceil = art["ideal_ceiling_db"]
    assert ceil["wb5_L31_R0"] == 26.755
    assert ceil["wb5_L61_R0"] == 26.755, "L=61 adds nothing once the converter is ideal"
    textbook = art["targets"]["textbook_law_db"]["5"]
    assert abs(textbook - 31.86) < 0.01
    assert textbook - ceil["wb5_L31_R0"] > 5.0
    assert ceil["wb8_L255_R0"] - textbook > -7.0


def test_ideal_five_bit_array_fails_its_target_at_one_ohm(art):
    """Even with a perfect converter the 5-bit wall is at 0 ohm: 26.178 dB at
    1 ohm is already below 26.4 dB. That rules out "just use a better ADC"."""
    ideal = art["ideal_wire_sweep"]
    r0 = med(ideal, weight_bits=5, device_levels=31, r_row=0.0)
    r1 = med(ideal, weight_bits=5, device_levels=31, r_row=1.0)
    assert r0 > art["targets"]["sqnr_needed_for_int5_equivalence"] > r1
    wall = art["ideal_wire_walls"]["wb5_L31"]
    assert wall["max_ohm"] == 0.0 and wall["next_fail_ohm"] == 1.0


def test_programming_spread_costs_more_than_two_decibels_at_five_bits(art):
    """3 % spread costs 2.5 dB at L=31 and only 1.0 dB at L=61.

    So the 31-level format is not merely short of the target; it is also more
    fragile to the one device parameter a fab cannot hold tightly.
    """
    sweep = art["sigma_sweep"]
    l31 = [med(sweep, weight_bits=5, device_levels=31, sigma_rel=s)
           for s in (0.0, 0.03)]
    l61 = [med(sweep, weight_bits=5, device_levels=61, sigma_rel=s)
           for s in (0.0, 0.03)]
    assert l31[0] - l31[1] > 2.0
    assert l61[0] - l61[1] < l31[0] - l31[1]


def test_margin_table_agrees_with_the_wire_sweep(art):
    """`margins_db` is derived, so it must be checkable against the raw medians.

    A derived table that drifts from its source is how a report starts quoting a
    number no solver ever produced.
    """
    sweep = art["wire_sweep"]
    t5 = art["targets"]["sqnr_needed_for_int5_equivalence"]
    t8 = art["targets"]["sqnr_needed_for_int8_equivalence"]
    for key, (bits, levels, adc, r, ref) in {
        "wb5_L31_adc8_R0": (5, 31, 8, 0.0, t5),
        "wb5_L31_adc8_R10": (5, 31, 8, 10.0, t5),
        "wb5_L61_adc8_R2": (5, 61, 8, 2.0, t5),
        "wb8_L255_adc8_R0": (8, 255, 8, 0.0, t8),
    }.items():
        want = med(sweep, weight_bits=bits, device_levels=levels, adc_bits=adc, r_row=r)
        assert abs(art["margins_db"][key] - (want - ref)) < 0.002


def test_wire_wall_helper_refuses_to_extrapolate():
    """The helper must not invent a resistance between tested points.

    Imported directly so the rule is tested even if the artefact is stale.
    """
    import can_analog_hold_int5 as mod

    rows = [
        {"weight_bits": 5, "device_levels": 31, "adc_bits": 8, "r_row": r,
         "sqnr_db": v}
        for r, v in ((0.0, 30.0), (1.0, 28.0), (2.0, 20.0), (5.0, 10.0))
    ]
    wall = mod.wire_wall(rows, 26.4, weight_bits=5, device_levels=31, adc_bits=8)
    assert wall["max_ohm"] == 1.0
    assert wall["next_fail_ohm"] == 2.0

    none = [
        {"weight_bits": 5, "device_levels": 31, "adc_bits": 8, "r_row": r,
         "sqnr_db": v} for r, v in ((0.0, 20.0), (1.0, 19.0))]
    wall = mod.wire_wall(none, 26.4, weight_bits=5, device_levels=31, adc_bits=8)
    assert wall["max_ohm"] is None
    assert "no tested wire resistance" in wall["note"]


def test_med_helper_ignores_non_finite_rows():
    import can_analog_hold_int5 as mod

    rows = [{"a": 1, "sqnr_db": 10.0}, {"a": 1, "sqnr_db": float("inf")},
            {"a": 1, "sqnr_db": 12.0}, {"a": 2, "sqnr_db": 99.0}]
    assert mod.med(rows, a=1) == 11.0
    assert mod.med([{"a": 3, "sqnr_db": 1.0}], a=3) == 1.0
    import math
    assert math.isnan(mod.med(rows, a=7))


def test_script_declares_the_targets_it_tests_against():
    """The 26.4 dB requirement is not invented in the experiment; it comes from
    the Gate-1 row (`P_uniform_g32_i5`, 26.414 dB, PPL 1.0324)."""
    import can_analog_hold_int5 as mod

    assert mod.SQNR_TARGET_INT5 == 26.4
    assert mod.SQNR_TARGET_INT8 == 30.24
    assert mod.PRIMARY == (64, 64)
    assert mod.CODECS == [(5, 31), (5, 61), (8, 255)]
    assert mod.CONTROLS == [(5, 30), (5, 32)]
    assert mod.WIRES == (0.0, 1.0, 2.0, 5.0, 10.0)
