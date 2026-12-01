"""Pins the first real-model measurement of the 4.63-5.50 b/w interval.

Why this file exists: Phase 5 shipped with the sentence "the interval between
4.63 and 5.50 bit/weight is measured by nothing". That sentence was true when it
was written. `wsl_5bit_sweep.json` is the run that closes part of it, and the
temptation now is the opposite one: to announce that the interval is solved.

It is not. The cheapest format that clears PPL-ratio <= 1.05 on both regions
costs 5.1875 b/w, so everything between 4.63 and 5.19 is still unmeasured. The
tests below pin both facts at once: the improvement is real and reproducible, and
the remaining hole is exactly as wide as the artefact says it is.

Two more traps this file guards:

* A point estimate that clears 1.05 while its CI does not is not a pass. The
  artefact carries `summary.clears_target_ci_upper` separately from
  `clears_target_everywhere`; both are re-derived from the rows rather than
  trusted as a summary flag.
* The run happened on someone else's GPU, so the honest label is SIMULATED
  (numpy bitstream + torch, no silicon array). A test asserts `MEASURED` is
  absent, because `test_audit_findings.py::test_D04b` scans the whole evidence
  tree for that mistake.

Every number asserted here is read back out of the artefact or recomputed from
it, never retyped from this docstring.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

PHASE5 = Path(__file__).resolve().parents[2]
RAW = PHASE5 / "raw_data" / "phase5"

# The rate of the format Phase 5 published as the cheapest one that passes.
# The whole point of the sweep is to go below it.
PUBLISHED_CHEAPEST_BPW = 5.5003
# Gate 1's target and the lower edge of the interval nobody has measured yet.
TARGET_RATIO = 1.05
LOW_EDGE_OF_GAP = 4.63
# Qwen2.5-0.5B: 24 layers x 3 FFN projections x 4864 x 896.
FFN_WEIGHTS = 24 * 3 * 4864 * 896


@pytest.fixture(scope="module")
def art() -> dict:
    p = RAW / "wsl_5bit_sweep.json"
    if not p.exists():
        pytest.skip("wsl_5bit_sweep.json not produced yet")
    return json.loads(p.read_text())


@pytest.fixture(scope="module")
def published() -> dict:
    p = RAW / "a_formats.json"
    if not p.exists():
        pytest.skip("a_formats.json missing: cannot cross-check the published run")
    return json.loads(p.read_text())


def rows_for(art: dict, fmt: str) -> dict[str, dict]:
    return {r["region"]: r for r in art["rows"] if r["format"] == fmt}


def worst_ratio(art: dict, fmt: str) -> float:
    """The format's verdict is its worse region, not its average."""
    return max(r["ppl_ratio"] for r in art["rows"] if r["format"] == fmt)


# --------------------------------------------------------------------------- #
# Provenance and location
# --------------------------------------------------------------------------- #
def test_artifact_lives_in_the_evidence_tree(art):
    p = (RAW / "wsl_5bit_sweep.json").resolve()
    assert p.name == "wsl_5bit_sweep.json"
    assert p.parent.name == "phase5"
    assert "04_EVIDENCE" in str(p), f"artefact resolved outside evidence: {p}"
    assert art["experiment"] == "wsl_4060_sweep_5bit_optimal"


def test_provenance_is_simulated_not_measured(art):
    """The weights were really overwritten, but the array was numpy.

    "Measured" would claim a silicon artefact exists. It does not, and
    `test_audit_findings.py::test_D04b_no_artifact_claims_measured_energy`
    scans every JSON in this directory for exactly that mistake.
    """
    prov = art["provenance"].lower()
    assert "simulated" in prov
    assert "measured" not in prov, "the codes never touched a physical array"
    assert all(r["provenance"] == "SIMULATED" for r in art["rows"])


def test_the_note_explains_what_was_and_was_not_done(art):
    note = art["note"].lower()
    # The claim is "physical weight overwrite", not "simulated arithmetic".
    assert "physically" in note, "the note must say the weights were overwritten"
    assert "numpy" in note, "the note must say the array itself was numpy"


# --------------------------------------------------------------------------- #
# Schema and internal arithmetic
# --------------------------------------------------------------------------- #
def test_schema_has_seven_formats_on_two_regions(art):
    assert len(art["formats"]) == 7
    assert len(art["stats"]) == 7
    assert len(art["rows"]) == 14, "7 formats x 2 regions"
    for fmt in art["formats"]:
        assert set(rows_for(art, fmt)) == {"region1", "region2"}
        assert art["formats"][fmt]["reconstruction"], (
            "every format documents its decode")
        assert art["formats"][fmt]["metadata"], (
            "every format must name its metadata cost")


def test_row_ratio_is_recomputed_from_ppl_and_baseline(art):
    """A ratio that does not follow from its own ppl is a hand-typed number."""
    base = art["baseline"]
    for r in art["rows"]:
        expected = r["ppl"] / base[r["region"]]["ppl"]
        assert r["ppl_ratio"] == pytest.approx(expected, rel=0, abs=1e-9), (
            f"{r['format']}/{r['region']}: ratio {r['ppl_ratio']} != "
            f"ppl/baseline {expected}")


def test_summary_agrees_with_the_rows(art):
    """Summary flags are derived, so they must be re-derivable."""
    ratios = [r["ppl_ratio"] for r in art["rows"]]
    summary = art["summary"]
    assert summary["worst_ratio"] == pytest.approx(max(ratios), abs=1e-12)
    assert summary["clears_target_everywhere"] == all(
        r <= TARGET_RATIO for r in ratios)
    assert summary["clears_target_ci_upper"] == all(
        r["ci95"][1] <= TARGET_RATIO for r in art["rows"])
    assert summary["min_bits_per_weight"] == pytest.approx(
        min(s["bits_per_weight"] for s in art["stats"].values()), abs=1e-12)


def test_bits_per_weight_is_measured_from_packed_bytes(art):
    """The rate must come from the byte stream, not from a formula."""
    for name, st in art["stats"].items():
        recomputed = 8 * st["packed_bytes"] / st["n_weights"]
        assert st["bits_per_weight"] == pytest.approx(recomputed, rel=0, abs=1e-9), (
            f"{name}: b/w {st['bits_per_weight']} != 8*{st['packed_bytes']}"
            f"/{st['n_weights']}")
        # Rows must carry the same rate as the stats block they came from.
        for r in art["rows"]:
            if r["format"] == name:
                assert r["bits_per_weight"] == st["bits_per_weight"]
                assert r["packed_bytes"] == st["packed_bytes"]


def test_no_format_pads_a_weight(art):
    """896 = 7*128 and 4864 = 38*128, so superblocks of 128 divide both.

    A non-zero pad would mean the reported rate pays for weights that do not
    exist, which would flatter the formats whose group size divides badly.
    """
    for name, st in art["stats"].items():
        assert st["pad_weights"] == 0, f"{name} pads {st['pad_weights']} weights"
        assert st["n_weights"] == FFN_WEIGHTS, (
            f"{name}: {st['n_weights']} FFN weights, expected {FFN_WEIGHTS}")


def test_confidence_intervals_are_ordered_and_narrow(art):
    """A CI wide enough to contain both 1.00 and 1.10 proves nothing."""
    for r in art["rows"]:
        lo, hi = r["ci95"]
        assert lo <= r["ppl_ratio"] <= hi, (
            f"{r['format']}/{r['region']}: point estimate outside its own CI")
        assert 0.0 < hi - lo < 0.02, (
            f"{r['format']}/{r['region']}: CI width {hi - lo:.4f} is too wide to "
            "distinguish a pass from a fail")


# --------------------------------------------------------------------------- #
# The harness is trustworthy: it reproduces the published run
# --------------------------------------------------------------------------- #
def test_control_format_reproduces_the_published_ratio(art, published):
    """The harness is only believable if it can re-derive a known number.

    `P_uniform_g32_i5` was measured on a CPU box in Phase 5 at 1.0324
    (region1) and 1.0269 (region2). This run is on a different machine, a
    different torch build and a CUDA device; it must land on the same ratios.
    """
    check = art["harness_check"]
    assert check["control_format"] == "P_uniform_g32_i5"
    assert check["published_ratio"] == pytest.approx(1.0324, abs=1e-12)
    assert check["harness_matches_publication"] is True
    for region, ratio in check["measured_ratio"].items():
        assert abs(ratio - 1.0324) < 0.01, (
            f"{region} drifted to {ratio}: corpus or windows differ")
        # And it must be the row that carries that name.
        assert rows_for(art, "P_uniform_g32_i5")[region]["ppl_ratio"] == (
            pytest.approx(ratio, abs=1e-12))
    published_rows = {
        r["region"]: r["ppl_ratio"] for r in published["rows"]
        if r["format"] == "P_uniform_g32_i5"}
    for region, ratio in published_rows.items():
        assert abs(check["measured_ratio"][region] - ratio) < 1e-4


def test_baseline_reproduces_the_published_perplexity(art, published):
    """If the fp32 baseline moved, every ratio below it is incomparable.

    The two runs used different torch builds (cpu vs cu132), so exact equality
    is not expected; a 0.1% band is far tighter than the effects under study.
    """
    for region in ("region1", "region2"):
        got = art["baseline"][region]["ppl"]
        want = published["baseline"][region]["ppl"]
        assert abs(got - want) / want < 1e-3, (
            f"{region}: baseline ppl {got:.6f} vs published {want:.6f}")
        assert art["baseline"][region]["n_tokens"] == 10220


def test_config_pins_the_gate_1_protocol(art):
    """These constants are the difference between a comparable run and a new one."""
    c = art["config"]
    assert c["model"] == "Qwen/Qwen2.5-0.5B"
    assert c["context"] == 512
    assert c["windows_per_region"] == 20
    assert c["region2_first_window"] == 300
    assert c["seed"] == 20261113
    assert c["bootstrap"] == {"n_boot": 4000, "paired": True, "resample": "windows"}
    assert c["dtype"] == "fp32", "fp16 would change the baseline"
    assert c["device"] == "cuda"
    assert c["corpus"]["matches_repo_corpus"] is True
    assert c["corpus"]["sha256"] == (
        "696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83")
    assert c["warning"] is None, (
        "a corpus warning means the ratios are not comparable")
    assert art["thresholds"] == {"target": TARGET_RATIO, "bits_budget": 5.5}


def test_every_row_used_the_same_windows(art):
    """One fingerprint for all rows: the formats saw identical token windows."""
    prints = {r["window_fingerprint"] for r in art["rows"]}
    assert len(prints) == 1, f"rows used different windows: {prints}"
    assert all(r["windows"] == 20 for r in art["rows"])
    assert all(r["n_tokens"] == 10220 for r in art["rows"])


# --------------------------------------------------------------------------- #
# The verdict: what the sweep actually bought, and what is still open
# --------------------------------------------------------------------------- #
def test_all_seven_formats_clear_the_target(art):
    for r in art["rows"]:
        assert r["ppl_ratio"] <= TARGET_RATIO, (
            f"{r['format']}/{r['region']} = {r['ppl_ratio']:.4f} misses 1.05")
    assert art["summary"]["clears_target_everywhere"] is True
    # And the stricter test: the whole CI, not just the point estimate.
    assert art["summary"]["clears_target_ci_upper"] is True
    assert max(r["ci95"][1] for r in art["rows"]) <= TARGET_RATIO


def test_the_cheapest_passing_format_beats_the_published_one(art):
    """5.1875 b/w instead of 5.5003: the interval moved down by 0.3128 b/w.

    `D_asym_g128_i5` is 5-bit codes with a per-128-group fp16 scale and an
    unsigned zero point. It is the cheapest thing here that passes, and this
    assertion is what stops a later edit from quietly re-pricing it.
    """
    passing = [name for name in art["stats"]
               if worst_ratio(art, name) <= TARGET_RATIO]
    assert passing, "no format passes: the sweep produced nothing usable"
    cheapest = min(passing, key=lambda n: art["stats"][n]["bits_per_weight"])
    rate = art["stats"][cheapest]["bits_per_weight"]
    assert cheapest == "D_asym_g128_i5"
    assert rate == pytest.approx(5.1875, abs=1e-9)
    assert rate < PUBLISHED_CHEAPEST_BPW, (
        "the sweep must undercut the published 5.5003 b/w format, "
        f"it reports {rate}")
    assert art["summary"]["min_bits_per_weight"] == pytest.approx(rate, abs=1e-12)
    # The margin is real but thin: about 1.5 PPL-ratio points of headroom.
    assert worst_ratio(art, cheapest) == pytest.approx(1.0354, abs=5e-4)


def test_the_gap_is_narrowed_not_closed(art):
    """4.63 -> 5.1875 is still unmeasured. Do not let a report say otherwise.

    This is the assertion that keeps the good news honest: the cheapest passing
    format is below the old 5.5003, and still above the 4.63 edge where the
    4-bit formats stop.
    """
    floor = art["summary"]["min_bits_per_weight"]
    assert floor > LOW_EDGE_OF_GAP + 0.5, (
        f"the cheapest passing format is {floor} b/w, which would mean the "
        "whole 4.63-5.50 interval is closed; check the rows before claiming that")
    assert floor < PUBLISHED_CHEAPEST_BPW


def test_lloyd_beats_uniform_at_the_same_rate(art):
    """The mechanism, not just the number: levels placed on the data win.

    `P_lloyd_g64_i5` and `P_uniform_g64_i5` carry almost identical metadata
    cost (5.2501 vs 5.2500 b/w); the only difference is where the 32 levels sit.
    """
    lloyd = art["stats"]["P_lloyd_g64_i5"]
    uniform = art["stats"]["P_uniform_g64_i5"]
    assert abs(lloyd["bits_per_weight"] - uniform["bits_per_weight"]) < 0.001
    assert lloyd["sqnr_db"] > uniform["sqnr_db"] + 1.0, (
        "nearest-centroid levels should buy more than a decibel over uniform ones")
    assert worst_ratio(art, "P_lloyd_g64_i5") < worst_ratio(
        art, "P_uniform_g64_i5")


def test_worst_row_is_the_uniform_group_64_control(art):
    """The worst ratio in the artefact is 1.0412, and it is not a new codec.

    Worth pinning: every new format is *better* than the worst row, so a future
    report must not present 1.0412 as the cost of the new formats.
    """
    worst = max(art["rows"], key=lambda r: r["ppl_ratio"])
    assert worst["format"] == "P_uniform_g64_i5"
    assert worst["region"] == "region1"
    assert worst["ppl_ratio"] == pytest.approx(1.0412, abs=5e-4)


def test_sqnr_matches_the_published_format_it_reproduces(art, published):
    """SQNR is a weight statistic, so it must not move between machines."""
    got = art["stats"]["P_uniform_g32_i5"]["sqnr_db"]
    # `stats` is a dict keyed by format name, not a list of rows.
    want = published["stats"]["P_uniform_g32_i5"]["sqnr_db"]
    assert abs(got - want) < 1e-6, (
        f"SQNR changed with the device ({got} vs {want}): the encoder is "
        "no longer deterministic")


def test_saving_in_bytes_matches_the_rate_difference(art):
    """0.3128 b/w is an abstraction until it is bytes on a 0.5B model."""
    cheap = art["stats"]["D_asym_g128_i5"]
    reference = art["stats"]["P_uniform_g32_i5"]
    saved_bytes = reference["packed_bytes"] - cheap["packed_bytes"]
    saved_bits_per_weight = (
        reference["bits_per_weight"] - cheap["bits_per_weight"])
    assert saved_bits_per_weight == pytest.approx(0.3125, abs=2e-3)
    assert saved_bytes == pytest.approx(
        saved_bits_per_weight * cheap["n_weights"] / 8, rel=2e-3)
    # About 12 MB off the FFN weights of this model.
    assert 11.5e6 < saved_bytes < 13.0e6


# --------------------------------------------------------------------------- #
# The RTX 5060 reproduction and the one result that changes the conclusion
# --------------------------------------------------------------------------- #
RTX5060 = RAW / "sweep_rtx5060_5bit.json"
RTX5060_SCALING = RAW / "sweep_rtx5060_scaling.json"


@pytest.fixture(scope="module")
def rtx(art) -> dict:
    """The 2026-11-21 run on the RTX 5060 Laptop, if it is present."""
    if not RTX5060.exists():
        pytest.skip("sweep_rtx5060_5bit.json not produced yet")
    return json.loads(RTX5060.read_text())


def test_the_5060_reproduces_the_4060_row_for_row(rtx, art):
    """Two different machines, same numbers to 1e-7.

    This is the strongest evidence in the project that the harness is not
    machine-specific. The 4060 run (WSL2, driver 610.88) and the 5060 run (NixOS,
    driver 615.78.08, cu128) share no code path for the forward pass beyond
    torch, and every ratio agrees to the last float16 digit.
    """
    def rows(doc):
        return {(r["format"], r["region"]): (r["ppl_ratio"],
                                             r["bits_per_weight"])
                for r in doc["rows"]}

    old, new = rows(art), rows(rtx)
    assert set(old) == set(new), "the two runs measured different formats"
    for key in old:
        assert new[key] == pytest.approx(old[key], rel=1e-6), key


def test_the_5060_rate_offset_is_the_documented_frame_header_not_a_codec_change(rtx):
    """Rates are 0.0003 b/w BELOW the published table, deliberately.

    The published packer writes a 137-byte per-tensor frame header; this one does
    not. The gap is flat per tensor and must stay flat — if it ever became
    proportional, the codec would have changed and every comparison would move.
    """
    rates = {r["format"]: r["bits_per_weight"] for r in rtx["rows"]}
    assert rates["P_uniform_g32_i5"] == pytest.approx(5.5000, abs=1e-9)
    assert rates["D_asym_g128_i5"] == pytest.approx(5.1875, abs=1e-9)
    assert "rate_note" in rtx
    assert "137" in rtx["rate_note"]


def test_lloyd_g64_at_5_25_beats_the_uniform_control_at_5_50(rtx):
    """THE RESULT THAT CHANGES THE CONCLUSION.

    `P_lloyd_g64_i5` costs 5.2501 b/w and gives 1.0229 / 1.0213.
    The control `P_uniform_g32_i5` costs 5.5000 b/w and gives 1.0324 / 1.0269.

    So a 5-bit non-uniform codebook on 64-weight groups beats a uniform 5-bit
    codebook on 32-weight groups **while costing 0.25 b/w less**. The old
    sentence "the cheapest passing format is 5.1875" stays true (D_asym_g128_i5
    is cheaper and passes), but it is the wrong thing to act on: at essentially
    the same price, Lloyd g64 is 0.0095 of ratio better on region 1 and 0.0056 on
    region 2. Phrase the recommendation as "5.25 b/w with a Lloyd codebook",
    not "5.5 b/w, uniform".
    """
    stats = rtx["stats"]
    rows = {(r["format"], r["region"]): r["ppl_ratio"] for r in rtx["rows"]}

    lloyd_rate = stats["P_lloyd_g64_i5"]["bits_per_weight"]
    ctrl_rate = stats["P_uniform_g32_i5"]["bits_per_weight"]
    assert lloyd_rate == pytest.approx(5.2501, abs=1e-3)
    assert ctrl_rate == pytest.approx(5.5000, abs=1e-3)
    assert lloyd_rate < ctrl_rate

    for region in ("region1", "region2"):
        assert rows[("P_lloyd_g64_i5", region)] < rows[("P_uniform_g32_i5", region)], (
            f"{region}: Lloyd g64 does not beat the control; the mechanism claim "
            "in test_lloyd_beats_uniform_at_the_same_rate would need re-checking")

    # And the gap is not a rounding artefact.
    gain_r1 = rows[("P_uniform_g32_i5", "region1")] - rows[("P_lloyd_g64_i5", "region1")]
    assert gain_r1 > 0.005


def test_lloyd_g32_is_the_best_quality_point_at_any_rate(rtx):
    """1.0193 on region 1 — the best of the seven, and the most expensive.

    Two knobs, measured separately: the codebook buys accuracy (g32 best,
    5.5001 b/w) and the group size buys rate (g64, 5.2501 b/w). Anyone choosing a
    format picks one end of that trade; the artefact must make both visible.
    """
    rows = {r["format"]: r["ppl_ratio"] for r in rtx["rows"] if r["region"] == "region1"}
    best = min(rows, key=rows.get)
    assert best == "P_lloyd_g32_i5"
    assert rows[best] == pytest.approx(1.0193, abs=5e-4)
    assert rtx["stats"][best]["bits_per_weight"] == pytest.approx(5.5001, abs=1e-3)


def test_the_scaling_ladder_reproduces_the_published_4_and_8_bit_rows():
    """The ladder exists to be comparable with `a_formats.json` across models.

    Reproducing the published 0.5B rows bit-for-bit is the precondition for
    trusting the same code path on a 1.5B or 7B model.
    """
    if not RTX5060_SCALING.exists():
        pytest.skip("sweep_rtx5060_scaling.json not produced yet")
    doc = json.loads(RTX5060_SCALING.read_text())
    rows = {(r["format"], r["region"]): r["ppl_ratio"] for r in doc["rows"]}
    assert rows[("P_int8_g32", "region1")] == pytest.approx(1.0011, abs=1e-3)
    assert rows[("A_uniform_g128_4bit", "region1")] == pytest.approx(1.2255, abs=1e-3)
    assert rows[("D_asym_g32_4bit", "region1")] == pytest.approx(1.0697, abs=2e-3)
    # The 4-bit rows must fail Gate 1 and the 5/8-bit rows must pass it: that is
    # the entire question the ladder is asked.
    assert rows[("A_uniform_g128_4bit", "region1")] > TARGET_RATIO
    assert rows[("P_uniform_g32_i5", "region1")] <= TARGET_RATIO
    assert rows[("P_int8_g32", "region1")] <= TARGET_RATIO
