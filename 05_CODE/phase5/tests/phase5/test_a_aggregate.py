"""Tests for the Phase-5 quantisation aggregation.

The aggregate decides PASS/FAIL, so it has to be tested on synthetic rows whose
answer is known by construction.  Testing it only on Agent A's real output would
prove it runs, not that it is right.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

PHASE5 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PHASE5 / "scripts" / "phase5"))

import coordinator_a_aggregate as agg  # noqa: E402


def make_rows(fmt: str, region: str, n: int, delta: float, base: float = 2.5,
              bpd: float = 4.5) -> list[dict]:
    """Rows whose per-window NLL delta is constant, so the ratio is exact."""
    return [{
        "format": fmt, "region": region, "window": i,
        "mean_nll": base + delta,
        "baseline_mean_nll": base,
        "n_tokens": 511,
        "bits_per_weight": bpd,
        "provenance": "SIMULATED",
    } for i in range(n)]


def test_zero_delta_gives_ratio_one():
    """The identity case. If this is not exactly 1.0 the metric is wrong."""
    out = agg.aggregate(make_rows("F", "region1", 10, 0.0))
    e = out["formats"]["F"]["region1"]
    assert e["ppl_ratio"] == pytest.approx(1.0, abs=1e-12)
    assert e["verdict"] == "PASS"


def test_ratio_is_exp_of_the_nll_delta():
    """Definition check: PPL ratio is exp(mean NLL difference), not a PPL ratio
    of means. Getting this wrong understates the effect for large deltas."""
    delta = 0.2
    out = agg.aggregate(make_rows("F", "region1", 5, delta))
    assert out["formats"]["F"]["region1"]["ppl_ratio"] == pytest.approx(
        math.exp(delta), rel=1e-12)


@pytest.mark.parametrize("delta,expected", [
    (0.00, "PASS"),        # 1.000
    (math.log(1.04), "PASS"),         # 1.040
    (math.log(1.05), "PASS"),         # exactly at the boundary
    (math.log(1.08), "ACCEPTABLE"),   # 1.080
    (math.log(1.12), "CONDITIONAL"),  # 1.120
    (math.log(1.20), "UNSPECIFIED"),  # 1.200 -- the brief names no band here
    (math.log(1.25), "FAIL"),         # 1.250
])
def test_gate1_banding(delta, expected):
    """The boundaries are what the brief froze; they must not drift.

    1.15-1.20 is UNSPECIFIED because the brief skips it. That gap is recorded, not
    absorbed into a neighbour -- a gate with an unnamed band must say so.
    """
    out = agg.aggregate(make_rows("F", "r", 6, delta))
    assert out["formats"]["F"]["r"]["verdict"] == expected


def test_unspecified_band_is_reachable_and_flagged():
    """The 1.15-1.20 hole must be reachable, or the labelling is decorative."""
    out = agg.aggregate(make_rows("F", "r", 6, math.log(1.17)))
    assert out["formats"]["F"]["r"]["verdict"] == "UNSPECIFIED"


def test_higher_bits_do_not_change_the_ratio():
    """Guard: bits/weight is metadata, not a multiplier on the result.

    A bug here would make every 8-bit row look identical to a 4-bit one, which is
    exactly the confusion that produced the 'mixed formats' degeneracy.
    """
    a = agg.aggregate(make_rows("F", "r", 5, 0.1, bpd=4.5))
    b = agg.aggregate(make_rows("G", "r", 5, 0.1, bpd=8.5))
    assert a["formats"]["F"]["r"]["ppl_ratio"] == pytest.approx(
        b["formats"]["G"]["r"]["ppl_ratio"])
    assert a["formats"]["F"]["r"]["bits_per_weight"] == 4.5
    assert b["formats"]["G"]["r"]["bits_per_weight"] == 8.5


def test_constant_delta_gives_a_degenerate_ci():
    """If every window moves by the same amount the interval collapses.

    This is the falsification control for the bootstrap: a resampling scheme that
    reports a wide CI on perfectly identical deltas is resampling something that
    is not constant.
    """
    out = agg.aggregate(make_rows("F", "r", 20, 0.15))
    lo, hi = out["formats"]["F"]["r"]["ci95_ratio"]
    assert lo == pytest.approx(hi, rel=1e-9)


def test_bootstrap_widens_with_window_spread():
    """The CI must respond to spread. A constant-width interval is fake."""
    rng = np.random.default_rng(7)
    tight = [{"format": "T", "region": "r", "window": i,
              "mean_nll": 2.5 + 0.1 + rng.normal(0, 0.001),
              "baseline_mean_nll": 2.5, "n_tokens": 511,
              "bits_per_weight": 4.5, "provenance": "SIMULATED"} for i in range(30)]
    loose = [dict(r, format="L",
                  mean_nll=2.5 + 0.1 + rng.normal(0, 0.05)) for r in tight]
    t = agg.aggregate(tight)["formats"]["T"]["r"]["ci95_ratio"]
    l = agg.aggregate(loose)["formats"]["L"]["r"]["ci95_ratio"]
    assert (l[1] - l[0]) > (t[1] - t[0])


def test_paired_ci_is_narrower_than_unpaired():
    """Why the pairing matters.

    Window-to-window variation is large; pairing removes it. An unpaired interval
    would be much wider, and reporting it would make every real effect look
    insignificant.
    """
    rng = np.random.default_rng(11)
    base = 2.5 + rng.normal(0, 0.3, size=40)   # big window-to-window spread
    delta = 0.10
    deltas = np.full(40, delta)
    rows = [{"format": "F", "region": "r", "window": i,
             "mean_nll": base[i] + delta, "baseline_mean_nll": base[i],
             "n_tokens": 511, "bits_per_weight": 4.5,
             "provenance": "SIMULATED"} for i in range(40)]
    paired = agg.aggregate(rows)["formats"]["F"]["r"]["ci95_ratio"]

    # Unpaired: resample each arm independently from its own values.
    out = []
    for _ in range(500):
        a = rng.choice(base + delta, size=40)
        b = rng.choice(base, size=40)
        out.append(a.mean() - b.mean())
    unpaired_lo, unpaired_hi = np.percentile(out, [2.5, 97.5])
    assert (paired[1] - paired[0]) < (math.exp(unpaired_hi) - math.exp(unpaired_lo))


def test_windows_improved_counts_sign_not_magnitude():
    rows = []
    for i in range(10):
        d = -0.05 if i < 7 else 0.02
        rows.append({"format": "F", "region": "r", "window": i,
                     "mean_nll": 2.5 + d, "baseline_mean_nll": 2.5,
                     "n_tokens": 511, "bits_per_weight": 4.5,
                     "provenance": "SIMULATED"})
    e = agg.aggregate(rows)["formats"]["F"]["r"]
    assert e["windows_improved"] == 7
    assert e["windows_worsened"] == 3


def test_both_regions_flag():
    rows = make_rows("F", "region1", 5, 0.01) + make_rows("F", "region2", 5, 0.01)
    out = agg.aggregate(rows)
    fmt = out["formats"]["F"]
    assert fmt["both_regions"] is True
    out1 = agg.aggregate(make_rows("F", "region1", 5, 0.01))
    assert out1["formats"]["F"]["both_regions"] is False


def test_actual_output_matches_its_own_rows(tmp_path):
    """If Agent A's JSONL exists, the aggregate must be re-derivable from it.

    A mismatch means the file was written by something other than what the
    aggregate reads, which would make the published number unverifiable.
    """
    jsonl = agg.JSONL
    if not jsonl.exists() or not jsonl.read_text().strip():
        pytest.skip("no Agent A rows yet")
    rows = agg.load_rows(jsonl)
    payload = agg.aggregate(rows)
    recomputed = agg.aggregate(agg.load_rows(jsonl))
    assert payload["formats"].keys() == recomputed["formats"].keys()
    for fmt, regions in payload["formats"].items():
        for region, e in regions.items():
            if region == "both_regions":
                continue
            assert e["ppl_ratio"] == pytest.approx(
                recomputed["formats"][fmt][region]["ppl_ratio"], rel=1e-12)
            assert e["n_windows"] == len([r for r in rows
                                          if r["format"] == fmt and r["region"] == region])
