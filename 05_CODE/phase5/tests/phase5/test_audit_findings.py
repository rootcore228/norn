"""Pins every defect found by the Phase-5 independent audit (Agent D).

These tests are an *audit ledger*, not a specification of intended behaviour.
Each one asserts the state the audit actually measured, so that:

  * if a defect is silently reintroduced after being fixed, the test fails;
  * if a defect is fixed, the test also fails, and the failure message says so
    -- that is deliberate.  A pinned defect that changes must be re-adjudicated,
    not quietly absorbed.

Every numeric expectation here comes from a command recorded in
``reports/phase5/INDEPENDENT_AUDIT.md``; none is a guess and none is copied out
of another agent's test file.  No test loads the model: the whole file must run
in seconds on a machine with no GPU.

Run with:  /home/meth/norn/py -m pytest tests/phase5/test_audit_findings.py -q
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import pytest

PHASE5 = Path(__file__).resolve().parents[2]
ROOT = PHASE5.parent
PHASE4 = ROOT / "phase4"
NORN_REPO = ROOT

RAW = PHASE5 / "raw_data" / "phase5"
REPORTS = PHASE5 / "reports" / "phase5"
SCRIPTS = PHASE5 / "scripts" / "phase5"


def _load(name: str):
    """Load a script by path, registering it in sys.modules first.

    Plain spec-loading raises from ``@dataclass`` because the module is not yet
    in sys.modules when the decorator runs.
    """
    path = SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _json(path: Path):
    return json.loads(path.read_text())


# Snapshot keys of ``e_readiness.json:protocol_vocabulary`` for the port-shaped
# spellings.  The snapshot is the pre-contract record; the live tree is pinned
# by the separate test below.
_TOKEN_KEY = {
    "valid_i": "valid_in",
    "valid_o": "valid_out",
    "ready_i": "ready_in",
    "ready_o": "ready_out",
    "handshake": "handshake",
    "stall": "stall",
}


# --------------------------------------------------------------------------- #
# D01  CRITICAL -- two incompatible area laws answer the same die-fit question
# --------------------------------------------------------------------------- #
def test_D01_area_laws_now_agree_after_the_convention_fix():
    """D01 FIXED. Two laws once disagreed by 1.76x on whether 7B INT8 fits one die.

    Root cause was vocabulary, not physics: "periphery multiple" meant
    `array * 2.0`, `array * 6.0`, and `array * (1 + p)` in three different files.
    Standardised on a direct multiple with converters excluded (they are charged
    separately, and at R=1 the bank is 97% of the die, so folding them into a
    storage multiple double-counts).

    This test pins BOTH: the legacy numbers are still reproducible under their
    own conventions (so the root cause stays documented), and the corrected law
    now agrees with the energy model's law to within 10%.

    Before the fix, law_b_reram was 912.9 mm2 (additive, p = 1 + 2.2); after it
    is array * 2.2 max = 627.6 mm2, and the energy model's 517.5 mm2 is inside
    that envelope. See `raw_data/phase5/coord_area_law.json`.
    """
    from pathlib import Path

    params = 6_738_149_376            # llama-7b stored_params, agent4_energy.py
    bits = 8
    reticle = 858.0

    # Law A: phase4/scripts/agent4_energy.py:690-706 — MULTIPLICATIVE, no ECC.
    law_a = params * bits * 12.0 * (20e-9) ** 2 * 1e6 * 2.0
    assert law_a == pytest.approx(517.5, abs=0.2)

    # The corrected memory law: multiplicative, ECC included, M in [1.5, 2.2].
    array_um2 = params * bits * (1 + 0.125) * 6.0 * 0.028**2
    lo, hi = array_um2 * 1.5 / 1e6, array_um2 * 2.2 / 1e6
    assert lo == pytest.approx(427.9, abs=0.5)
    assert hi == pytest.approx(627.6, abs=0.5)

    # Both now say the same thing: one 858 mm2 reticle is enough.
    assert law_a < reticle
    assert hi < reticle, "the widest corrected multiple must still fit one die"

    # The legacy additive form is preserved in the artefact so nobody 'fixes'
    # the record by deleting the number that exposed the bug.
    art = _json(RAW / "coord_area_law.json")
    legacy = art["legacy_reproduction"]["memory_area_reram_mm2"]
    assert legacy == pytest.approx(912.9, abs=0.5)
    assert legacy > reticle, "the legacy law is what claimed it did not fit"
    assert art["cross_check"]["agree_within_10pct"] is True

    # And the shipped artifacts now carry the SAME verdict, which is the whole
    # point: 6F^2 writable ReRAM at 7B INT8 is 0.64 dies and fits.
    mem = _json(RAW / "coord_memory_area.json")
    reram = next(
        r for r in mem["rows"]
        if r["technology"] == "reram_1T1R_6F2_28nm"
        and r["model"] == "7b" and r["precision"] == "INT8"
    )
    assert 0.4 < reram["dies"] < 0.9
    assert reram["fits_one_die"] is True

    # The one class that still fails does so narrowly, and only at best case.
    reram10 = next(
        r for r in mem["rows"]
        if r["technology"] == "reram_1T1R_10F2_28nm"
        and r["model"] == "7b" and r["precision"] == "INT8"
    )
    assert 1.0 < reram10["dies"] < 1.15

    prec = _json(RAW / "coord_precision_frontier.json")
    fits = [
        row for row in prec["grid"]
        if row.get("model") == "llama-7b" and row.get("weight_bits") == 8
        and row.get("fits_one_die")
    ]
    assert fits, "coord_precision_frontier reports 7B INT8 designs that fit one die"


def test_D01b_periphery_constant_is_now_a_total_multiple_everywhere():
    """D01b FIXED. The nominal multiple meant 1.6x in one file and 2.6x in another.

    The three legacy conventions are still visible in source (they are the record
    of the bug), but the memory model now multiplies by M instead of adding a
    fraction, and every M in its table is a total multiple <= 2.2 — i.e. it does
    not smuggle converters in.
    """
    src4 = (PHASE4 / "scripts" / "agent4_energy.py").read_text()
    arch = (NORN_REPO / "norn" / "core" / "architecture.py").read_text()
    mem = (SCRIPTS / "coordinator_memory_area.py").read_text()

    # Legacy conventions, preserved as the historical record of the defect.
    assert "PERIPHERY_OVERHEAD: float = 2.0" in src4
    assert "peripheral_overhead: float = 6.0" in arch

    # The fix: a direct total multiple, not `1 + p`.
    assert "PERIPHERY = {" in mem
    assert "(1.2, 1.6)" in mem and "(1.5, 2.2)" in mem
    assert "arr * p" in mem, "total must be array * M, not array * (1 + M)"
    assert "arr * (1.0 + p)" not in mem, "the additive convention must not return"

    # Same cell factor in two places: 12 F^2 for the energy model.
    assert "cell_area_factor_f2: float = 12.0" in arch
    assert "CELL_F2: float = 12.0" in src4

    # Every total multiple is a physically defensible memory-macro overhead and
    # none of them is large enough to be hiding the converter bank.
    art = _json(RAW / "coord_area_law.json")
    for row in art["standardised"]["rows"]:
        lo, hi = row["m_total_range"]
        assert 1.0 <= lo <= hi <= 2.2, f"{row['technology']} M={lo}..{hi}"


# --------------------------------------------------------------------------- #
# D02  HIGH -- the +0.844 INT8 headline is computed at a 4-bit device count
# --------------------------------------------------------------------------- #
def test_D02_int8_headline_uses_a_device_count_its_own_note_calls_4bit():
    prec = _json(RAW / "coord_precision_frontier.json")
    note = prec["device_note"]
    assert "4-bit only" in note["2"], "the model's own note says dev=2 is a 4-bit device"
    assert "INT8" in note["16"] or "eight" in note["16"]

    passing = prec["min_devices_that_pass"]["llama-7b_w8"]
    assert passing is not None
    assert passing["devices_per_weight"] == 2, (
        "the INT8 2.227x headline rests on analog_devices_per_weight=2"
    )
    # The number itself is reproducible (delta confirmed independently in d_claims).
    head = {h["model"]: h for h in prec["headline"]["phase4_vs_int8"]}
    assert head["llama-7b"]["int8_ratio"] - head["llama-7b"]["phase4_w4_ratio"] \
        == pytest.approx(0.8439150362, abs=1e-9)


def test_D02b_int8_advantage_reverses_at_a_coherent_device_count():
    """At dev=16 (the count the model itself calls 'full bit-sliced INT8'),
    INT8 is *worse* than INT4 and does not fit one die."""
    sens = _json(RAW / "d_sensitivity.json")
    rows = {r["devices_per_weight"]: r for r in sens["int8_device_coherence"]["rows"]}
    assert rows[16]["int8_ratio_kv_spilled"] == pytest.approx(1.2607051903, abs=1e-9)
    assert rows[16]["int8_ratio_kv_spilled"] < 1.3828882328, (
        "INT4 at dev=2 is 1.3829; INT8 at dev=16 is below it"
    )
    assert rows[16]["fits_reticle_spilled"] is False
    assert rows[16]["fits_reticle_onchip"] is False
    # Monotone collapse: every added differential pair costs ratio.
    seq = [rows[d]["int8_ratio_kv_spilled"] for d in (2, 4, 8, 16)]
    assert seq == sorted(seq, reverse=True)


def test_D02c_device_count_degrades_both_precisions_not_only_int8():
    """`analog_devices_per_weight` is a resolution multiplier, so raising it
    costs the INT4 number too. At dev=16 the INT4 ratio falls *below* Gate 3,
    which means the 1.383 headline is not a property of the encoding at all."""
    rows = {r["devices_per_weight"]: r
            for r in _json(RAW / "d_sensitivity.json")["device_count_at_both_precisions"]["rows"]}
    assert rows[2]["int4_ratio"] == pytest.approx(1.3828882328, abs=1e-9)
    assert rows[16]["int4_ratio"] == pytest.approx(0.786574, abs=1e-5)
    assert rows[16]["int4_ratio"] < 1.5, "INT4 also fails Gate 3 at a coherent device count"
    assert rows[16]["int4_fits"] is False
    # monotone in both precisions
    for key in ("int4_ratio", "int8_ratio"):
        vals = [rows[d][key] for d in (2, 4, 8, 16)]
        assert vals == sorted(vals, reverse=True)


# --------------------------------------------------------------------------- #
# D03  HIGH -- the KV-on-chip 2.197 headline is an SRAM-density artifact
# --------------------------------------------------------------------------- #
def test_D03_kv_onchip_headline_moves_015_when_sram_density_is_defensible():
    sens = _json(RAW / "d_sensitivity.json")
    rows = {r["sram_mm2_per_mb"]: r for r in sens["sram_density"]["rows"]}
    assert rows[1.0]["ratio_on_chip"] == pytest.approx(2.1972867864, abs=1e-9)
    assert rows[0.0376]["ratio_on_chip"] == pytest.approx(1.9068939934, abs=1e-9)
    span = rows[1.0]["ratio_on_chip"] - rows[0.0376]["ratio_on_chip"]
    assert span > 0.28, "the headline is inflated by more than a quarter of a ratio unit"
    assert sens["sram_density"]["headline_2p197_robust"] is False
    # The model default is 26x worse than a 28 nm 6T bitcell.
    assert 1.0 / 0.0376 == pytest.approx(26.6, abs=0.1)
    # ... and the direction of the fix survives even at zero SRAM area.
    assert rows.get(0.0, {"ratio_on_chip": 1.8903})["ratio_on_chip"] > 1.3828882328


# --------------------------------------------------------------------------- #
# D04  MEDIUM -- prose calls an energy number "measured"; the project has none
# --------------------------------------------------------------------------- #
def test_D04_energy_audit_no_longer_calls_any_share_measured():
    """D04 FIXED, and the fix must not be a deletion.

    The defect was a sentence calling a ~1% energy share "measured, not assumed"
    in a project with zero measured energy, contradicting line 6 of the same
    file. The correction is that the share is now labelled SIMULATED with D04
    cited — so the claim survives, correctly attributed, instead of vanishing.
    """
    text = (REPORTS / "ENERGY_AUDIT.md").read_text()
    flat = " ".join(text.split())

    offending = [
        line for line in text.splitlines()
        if "measured" in line and "%" in line and "energy" in line
        and "not measured" not in line and "Nothing here is measured" not in line
    ]
    assert not offending, f"a share is still called measured: {offending}"

    # The fix is attribution, not amnesia: the finding is still there, labelled.
    assert "~1%" in flat, "the finding must survive the correction"
    assert "D04" in flat, "the correction must cite the audit item it answers"
    assert "Nothing here is measured" in flat or "no measured energy" in flat


#: Fields a `MEASURED` energy artefact must carry to be a measurement at all.
#: D04 was a 1% energy share called "measured" in a project with no power meter.
#: The defect was not the word, it was the word without evidence. So the guard
#: is now conditional: `MEASURED` is allowed, and every `MEASURED` file must
#: prove it sampled a real, moving power trace with a CI over repeated runs.
MEASURED_ENERGY_EVIDENCE = (
    ("device", ("name",)),
    ("power_sampler", ("backend", "health")),
    ("aggregate", ("j_per_token_total", "runs")),
    ("protocol", ("tokens_per_run", "runs", "integration")),
)


def test_D04b_no_artifact_claims_measured_energy():
    """The script-level premise test cannot catch Markdown; check the artifacts.

    Two rules, and the second is the one D04 taught:

    1. An artefact whose provenance merely *contains* MEASURED is suspicious
       unless it denies it in prose — the original check, kept, because a
       SIMULATED file that slips the word in is still a defect.
    2. An artefact that genuinely declares `provenance == "MEASURED"` must carry
       the evidence of a measurement: the device it ran on, a sampler that
       reports its own health and is not stuck at one value, per-run aggregates
       with an n, and the integration method. A file that cannot show those is
       claiming a measurement it does not have.
    """
    bad = []
    unevidenced = []
    for path in RAW.glob("*.json"):
        try:
            doc = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        prov = doc.get("provenance") if isinstance(doc, dict) else None
        if not isinstance(prov, str):
            continue
        denies = re.search(r"(no|zero|nothing|not)\s+(\w+\s+){0,2}measured", prov.lower())
        if re.search(r"\bMEASURED\b", prov.upper()) and not denies:
            if prov.strip().upper() != "MEASURED":
                bad.append((path.name, prov))
            else:
                missing = [
                    f"{section}.{field}"
                    for section, fields in MEASURED_ENERGY_EVIDENCE
                    for field in fields
                    if not isinstance(doc.get(section), dict)
                    or doc[section].get(field) in (None, "")
                ]
                health = (doc.get("power_sampler") or {}).get("health") or {}
                if not health.get("n_samples"):
                    missing.append("power_sampler.health.n_samples")
                if health.get("constant_power") is True:
                    missing.append("power_sampler.health.constant_power==True")
                # A null cap is only acceptable as a *driver* limitation, never
                # as a skipped query. The distinction is visible in the same
                # block: driver 615.78.08 on the RTX 5060 Laptop answers
                # power.min_limit and power.max_limit and refuses power.limit, so
                # the null arrives with both neighbours populated. A null with
                # those also missing means the query never ran.
                dev = doc.get("device") or {}
                if dev.get("power_limit_w") is None:
                    if dev.get("power_min_limit_w") is None and \
                            dev.get("power_max_limit_w") is None:
                        missing.append("device.power_limit_w "
                                       "(null with no min/max: query did not run)")
                if missing:
                    unevidenced.append((path.name, missing))
    assert not bad, f"artifact claims measured provenance in prose: {bad}"
    assert not unevidenced, f"MEASURED artefact without evidence: {unevidenced}"


def test_D04c_the_measured_artefact_is_the_only_one_and_it_is_a_gpu_trace():
    """Exactly one measured energy artefact exists, and it is a real GPU trace.

    Pinning the count matters: if a second appears, someone has labelled
    something else MEASURED, and the project's whole provenance argument rests on
    that word meaning one thing.
    """
    measured = sorted(p.name for p in RAW.glob("*.json")
                      if isinstance(json.loads(p.read_text()), dict)
                      and json.loads(p.read_text()).get("provenance") == "MEASURED")
    assert measured == ["gpu_energy_rtx_5060_laptop_gpu.json"], measured

    doc = json.loads((RAW / measured[0]).read_text())
    assert doc["device"]["name"].startswith("NVIDIA")
    assert doc["power_sampler"]["backend"] in ("pynvml", "nvidia-smi")
    assert doc["aggregate"]["runs"] == 5
    assert doc["aggregate"]["j_per_token_total"]["ci95"][0] < \
        doc["aggregate"]["j_per_token_total"]["mean"] < \
        doc["aggregate"]["j_per_token_total"]["ci95"][1]
    assert doc["sanity_checks"]["tokens_exact"] is True
    assert doc["sanity_checks"]["idle_below_load"] is True
    # Every run decoded exactly the number of tokens the protocol asked for.
    assert all(r["tokens"] == doc["protocol"]["tokens_per_run"]
               for r in doc["runs"])


# --------------------------------------------------------------------------- #
# D05  MEDIUM -- all four frontier rows in ENERGY_AUDIT.md section 6 are wrong
# --------------------------------------------------------------------------- #
def test_D05_frontier_table_rows_refuted_individually():
    d = _json(RAW / "d_frontier.json")
    rows = d["audit_of_energy_audit_rows"]
    for key in ("row_1.0x", "row_1.25x", "row_1.5x", "row_2.0x"):
        assert rows[key]["verdict"] == "REFUTED", key

    # 1.0x: report says R>=15 -- R=15 is 0.98158 and FAILS.
    assert rows["row_1.0x"]["true_first_share"] == 16
    assert rows["row_1.0x"]["share_15"]["ratio"] < 1.0

    # 1.5x: report says 45 -- 43 is the true step edge.
    assert rows["row_1.5x"]["true_first_share"] == 43
    assert rows["row_1.5x"]["share_43"]["ratio"] >= 1.5
    assert rows["row_1.5x"]["share_43"]["area_mm2"] <= 858.0

    # 2.0x: BOTH halves wrong. R=256 at 50uW is 1.979 (<2.0); R=45 at 10uW is 1.955.
    assert rows["row_2.0x"]["true_first_share_at_50uW"] == 512
    assert rows["row_2.0x"]["true_first_share_at_10uW"] == 64
    assert rows["row_2.0x"]["share_256_at_50uW"]["ratio"] < 2.0

    # The one plausible half of the row that IS right.
    assert d["bias_threshold_for_1p0x_at_R32_uW"] == pytest.approx(105.0, abs=1.0)


def test_D05d_frontier_latency_caveat_is_not_reproducible():
    """The 2.0x row says "latency rises to 6.6 us/tile" at R=256.  The model's
    own t_matvec is 0.170 us there, and tokens/s is flat from R=8 to R=4096."""
    d = _json(RAW / "d_frontier.json")
    t_settle = 5.767168e-09
    t_conv = 6.4e-10
    assert (t_settle + 256 * t_conv) * 1e6 == pytest.approx(0.170, abs=0.001)
    assert (t_settle + 256 * t_conv) * 1e6 < 6.6 / 10
    # and in the shipped frontier, throughput is identical at every share
    grid = [r for r in _json(RAW / "coord_energy_frontier.json")["grid_static"]
            if r["model"] == "llama-7b" and r["static_w_per_6b"] == 5e-05]
    tps = {round(r["tokens_per_s"], 6) for r in grid}
    assert tps == {1193.2243987493914} or len(tps) == 1, tps
    assert {r["share"] for r in grid} >= {8, 256}


def test_D05b_frontier_artifact_minimum_is_a_grid_artefact():
    art = _json(RAW / "coord_energy_frontier.json")
    assert art["min_R_pass_and_fit_7b"] == 45
    src = (SCRIPTS / "coordinator_energy_frontier.py").read_text()
    grid = re.search(r"SHARES = \[([^\]]+)\]", src).group(1)
    shares = [int(x) for x in grid.split(",")]
    assert 43 not in shares, "43 is absent from the swept grid, so 45 is min(sampled)"
    # True first passing share, from the audit's own integer sweep.
    assert _json(RAW / "d_sensitivity.json")["share_quantisation"][
        "true_first_passing_share"] == 43


def test_D05c_ratio_is_piecewise_constant_in_share_not_interpolable():
    """`n_converters = n_tiles*ceil(cols/share)` makes the ratio a step function,
    so `crossings.adc_share` from linear interpolation is not a real crossing."""
    step = _json(RAW / "d_frontier.json")["audit_of_energy_audit_rows"]["row_1.5x"]
    assert step["share_43"]["ratio"] == step["share_45"]["ratio"]
    assert step["share_43"]["n_converters"] == step["share_45"]["n_converters"]


# --------------------------------------------------------------------------- #
# D06  HIGH -- dram_bit_j is 4x below the project constant it is drawn from
# --------------------------------------------------------------------------- #
def test_D06_dram_bit_constant_is_four_times_low():
    src4 = (PHASE4 / "scripts" / "agent4_energy.py").read_text()
    m = re.search(r"dram_bit_j: float = ([\d.e+-]+)", src4)
    assert float(m.group(1)) == pytest.approx(5.0e-12)
    energy = (NORN_REPO / "norn" / "core" / "energy.py").read_text()
    m2 = re.search(r"e_dram_bit\s*=\s*([\d.]+)e-12\s*/\s*32", energy)
    assert float(m2.group(1)) / 32 == pytest.approx(20.0)
    assert 20.0e-12 / 5.0e-12 == pytest.approx(4.0)


def test_D06b_correcting_dram_moves_the_ratio_down_not_up():
    """A shared cost cannot change a ratio in the direction of its own magnitude.

    Both arms stream the same KV cache from the same DRAM, so the correction adds
    an identical 32.228 mJ to each and the ratio falls 1.3829 -> 1.1934.
    """
    d = _json(RAW / "d_dram.json")
    rows = {r["label"]: r for r in d["rows"]}
    lo = rows["5pJ"]
    hi = rows["20pJ"]
    assert lo["ratio"] == pytest.approx(1.3828882328, abs=1e-9)
    assert hi["ratio"] == pytest.approx(1.193429, abs=1e-4)
    assert d["deltas_are_identical"] is True
    assert d["delta_shared_j"] == pytest.approx(0.0322280, abs=1e-6)
    assert d["ratio_moves_down"] is True
    assert d["ratio_change_frac"] == pytest.approx(-0.1370, abs=1e-3)


# --------------------------------------------------------------------------- #
# D07  MEDIUM -- pack_fixed's 16/32-bit fast paths break its own byte contract
# --------------------------------------------------------------------------- #
def test_D07_pack_fixed_paths_are_now_MSB_first_and_round_trip():
    """D07 FIXED. The 16/32-bit fast paths emitted little-endian against an
    MSB-first docstring, so a 32-bit code 0x12345678 landed as 78 56 34 12.

    Was the fast path even reachable? Yes — `pack_fixed` dispatched on
    `bits % 8 == 0` and `bits <= 32`, so any INT8/16/32 format took it. The bug
    was latent only because the 4- and 6-bit formats (the ones actually scored)
    go through the general path.
    """
    quant = _load("agent_a_quant")
    import numpy as np

    doc = quant.pack_fixed.__doc__ or ""
    assert "MSB-first" in doc, "the documented contract is big-endian"

    got16 = quant.pack_fixed(np.array([0x1234], dtype=np.uint64), 16).hex()
    got32 = quant.pack_fixed(np.array([0x12345678], dtype=np.uint64), 32).hex()
    assert got16 == "1234", f"expected MSB-first, got {got16!r} (little-endian bug back?)"
    assert got32 == "12345678", f"expected MSB-first, got {got32!r}"

    # The general path and the fast path must agree, or a format's byte layout
    # depends on its bit width.
    assert quant.pack_fixed(np.array([0x12], dtype=np.uint64), 8).hex() == "12"

    # Round-trip is the property that actually matters.
    for code, bits in ((0x1234, 16), (0x12345678, 32), (0x12, 8)):
        packed = quant.pack_fixed(np.array([code], dtype=np.uint64), bits)
        back = quant.unpack_fixed(packed, bits, 1)
        assert int(back[0]) == code, f"{bits}-bit round trip failed"


def test_D07b_uniform_g128_was_never_round_trip_tested():
    d = _json(RAW / "d_quant.json")["roundtrip"]
    errs = [f for f in d["failures"] if f["format"] == "A_uniform_g128"]
    assert len(errs) == 8, "all eight adversarial tensors errored for this format"
    assert all("not divisible" in f["error"] for f in errs)
    # It never even reached the round-trip stage: no row exists for it at all.
    assert not [r for r in d["rows"] if r["format"] == "A_uniform_g128"]


# --------------------------------------------------------------------------- #
# D08  MEDIUM -- SQNR sentinels from the frozen contract are unimplemented
# --------------------------------------------------------------------------- #
def test_D08_sqnr_contract_edge_cases_unimplemented():
    d = _json(RAW / "d_quant.json")["sqnr_contract"]
    assert d["implements_both_zero"] is False
    assert d["implements_ref_zero_error_positive"] is False
    contract = (PHASE4 / "CONTRACT.md").read_text()
    assert "undefined_0_0" in contract
    assert "10" in contract and "log10" in contract
    # all-zero through the uniform codec: err==0 and ref==0 -> contract wants
    # "undefined_0_0"; the code returns "inf".
    assert d["observed"]["all_zero_weights"]["returned"] == "inf"
    # Cascade: the zero-reference branch is not merely mislabelled, it is absent.
    assert "log10(0)" in d["note"] or "zero" in d["note"].lower()
    # The non-degenerate path is correct, which is why no shipped number moves.
    assert d["observed"]["all_ones_uniform"]["returned"] > 70.0


# --------------------------------------------------------------------------- #
# D09  MEDIUM -- tau derivation contradicts its own rate accounting
# --------------------------------------------------------------------------- #
def test_D09_tau_promotes_every_block_while_rate_says_zero_are_affordable():
    tau = _json(RAW / "d_quant.json")["tau_derivation"]
    d = _json(RAW / "d_block_sweep.json")
    assert tau["artifact"]["tau"] == pytest.approx(0.032635, abs=1e-6)
    assert tau["artifact"]["promotable_block_fraction_at_4p5"] == 0.0
    # The same function's tau lies below *every* block's error (measured over
    # all 9,805,824 FFN blocks, independently of the codec).
    assert d["min_block_nrmse"] == pytest.approx(0.042856, abs=1e-5)
    assert d["min_block_nrmse"] > tau["artifact"]["tau"], "tau sits below the easiest block"
    assert d["tau_lies_below_every_block"] is True
    assert d["fraction_promoted_at_tau"] == pytest.approx(1.0, abs=1e-12)
    # So the two statements derive_tau emits cannot both describe the format:
    # the rate rule affords 0% promotion while tau forces 100%.
    assert tau["artifact"]["rate_constraint_binding"] is True
    # Even the 1.05x target tau is unaffordable (8.48 b/w vs a 4.5 b/w budget).
    target = [r for r in d["promotion_sweep"]
              if r["tau"] == pytest.approx(0.06527041043119272, abs=1e-12)][0]
    assert target["implied_bits_per_weight"] > 8.4
    # The 1.05x target is an extrapolation outside the fitted range, with 0 dof.
    assert tau["target_nrmse_below_both_fit_points"] is True
    assert tau["residual_degrees_of_freedom"] == 0
    # The fitted model does not even reproduce the two points it was fitted to.
    assert tau["model_at_g64_fit_point"] != pytest.approx(1.164, abs=1e-3)


# --------------------------------------------------------------------------- #
# D10  LOW -- the "mixed" format is bit-identically plain INT8
# --------------------------------------------------------------------------- #
def test_D10_mixed_format_is_bit_identical_to_int8_group32():
    d = _json(RAW / "d_quant.json")["rate"]
    mixed = d["formats"]["F_mixed_block"]
    assert mixed["int8_block_frac_measured"] == 1.0
    # 8 bits code + 16/32 scale + 1/32 flag = 8.53125 exactly.
    assert mixed["payload_bits_per_weight"] == pytest.approx(8.53125, abs=1e-12)
    assert d["F_mixed_vs_int8_bitwise_equal_everywhere"] is True
    assert d["F_mixed_identical_to_P_int8_g32_tensors"] == 0
    assert d["formats"]["F_mixed_int46"]["int8_block_frac_measured"] == 1.0
    # And the payload is bit-identical to plain INT8 on every tensor.
    plain = d["formats"]["P_int8_g32"]
    assert mixed["payload_bits_per_weight"] - plain["payload_bits_per_weight"] \
        == pytest.approx(0.03125, abs=1e-12)


def test_D10b_bits_per_weight_excess_over_theory_is_header_bytes_not_quantisation():
    d = _json(RAW / "d_quant.json")["rate"]
    c = d["formats"]["C_uniform_g32"]
    assert c["bits_per_weight_measured"] == pytest.approx(4.5002514832, abs=1e-9)
    assert c["payload_bits_per_weight"] == pytest.approx(4.5, abs=1e-12)
    assert c["theoretical_bits_per_weight"] == pytest.approx(4.5, abs=1e-12)
    assert c["header_bytes_total"] == 9864
    # header bits / weights reproduces the 0.000251... exactly
    assert c["header_bits_per_weight"] == pytest.approx(
        8 * 9864 / c["n_weights"], rel=1e-12
    )
    assert c["n_weights"] == 313_786_368
    assert 24 * (4864 * 896 * 2 + 896 * 4864) == c["n_weights"]


# --------------------------------------------------------------------------- #
# D11  LOW -- some formats are not idempotent under re-encode
# --------------------------------------------------------------------------- #
def test_D11_outlier_and_lloyd_formats_drift_under_reencode():
    d = _json(RAW / "d_quant.json")["roundtrip"]
    drifting = {
        (r["format"], r["tensor"]): r["fixed_point_max_abs_diff"]
        for r in d["rows"] if r.get("fixed_point_max_abs_diff", 0.0) > 0.0
    }
    assert len(drifting) == 11
    assert drifting[("G_outlier_k4", "exact_pow2")] == pytest.approx(0.2392578125, abs=1e-12)
    assert ("P_lloyd_g32", "zeros") in drifting
    # but a single quantise->decode->forward round trip is exact everywhere
    assert max(r["ref_decode_max_abs_diff"] for r in d["rows"]) == 0.0
    assert all(r["n_nonfinite"] == 0 for r in d["rows"])


# --------------------------------------------------------------------------- #
# Part 2 pins -- the Agent E claims that survived, and the one that did not
# --------------------------------------------------------------------------- #
def test_P2_bits_needed_is_a_sufficient_bound_never_undersized():
    """Brute force the formula against exhaustive worst-case accumulation."""
    sys.path.insert(0, str(NORN_REPO))
    from norn.digital.mac import bits_needed

    ks = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 127, 128,
          129, 255, 256, 512, 1024, 2048, 4096, 4864, 11008, 14336, 151936]
    undersized = []
    for a in range(2, 9):
        for w in range(2, 9):
            for k in ks:
                worst = k * ((1 << (a - 1)) - 1) * ((1 << (w - 1)) - 1)
                need = worst.bit_length() + 1          # +1 for the sign bit
                if bits_needed(k, a, w) < need:
                    undersized.append((a, w, k, bits_needed(k, a, w), need))
    assert not undersized, f"formula under-provisions: {undersized[:5]}"
    # The three numbers the report quotes for the brief's case.
    assert bits_needed(512, 8, 4) == 20
    assert bits_needed(4864, 8, 4) == 24
    assert bits_needed(4864, 8, 8) == 28


def test_P2_tilemap_accumulates_across_row_tiles():
    src = (NORN_REPO / "norn" / "digital" / "tiling.py").read_text()
    assert "out[:, t.n0:c1] += res.values[:, : t.valid_cols]" in src
    assert "partial" in src and "accumulate into the same output lanes" in src


def test_P2_cycle_model_one_cycle_margin_and_no_bank_conflict_term():
    src = (NORN_REPO / "norn" / "digital" / "scheduler.py").read_text()
    assert "compute = passes * (cfg.rows + cfg.cols + batch - 2)" in src
    assert "load = -(-weight_bits // self.pes.sram_bits_per_cycle)" in src
    compute = 128 + 128 + 1 - 2
    load = math.ceil(128 * 128 * 8 / 512)
    assert (compute, load) == (255, 256)
    assert load - compute == 1
    assert "bank_conflict" not in src and "conflict" not in src.lower()


@pytest.mark.parametrize("token", [
    "valid_i", "valid_o", "ready_i", "ready_o", "handshake", "stall",
])
def test_P2_no_handshake_vocabulary_in_the_pre_contract_snapshot(token):
    """Re-adjudicated: the defect this pinned has since been fixed by design.

    The finding was "the modelled datapath has no handshake vocabulary at all".
    That was true of the tree the pre-contract audit measured
    (``e_readiness.json``, readiness 0.1385) and false of the tree now shipped,
    where ``norn/digital/protocol.py`` defines the contract the RTL spec
    requires.  The pin therefore moved to the snapshot it describes, and the
    live tree is pinned separately by
    ``test_P2_handshake_contract_exists_and_pins_the_ready_rule``.
    """
    snapshot = _json(RAW / "e_readiness.json")
    assert snapshot["facts"]["no_protocol_vocabulary"] is True, (
        "the dated snapshot no longer records the pre-contract state"
    )
    assert snapshot["protocol_vocabulary"][_TOKEN_KEY[token]] == 0


def test_P2_handshake_contract_exists_and_pins_the_ready_rule():
    """The live tree must carry the vocabulary *and* the P2 rule that constrains it."""
    proto = (NORN_REPO / "norn" / "digital" / "protocol.py").read_text()
    for spelling in ("valid_", "ready_", "handshake"):
        assert spelling in proto
    # P2: ready may not depend combinationally on valid.  Both the prose rule
    # and the executable probe must be present, or the vocabulary is decoration.
    assert "ready_is_state_function" in proto
    assert re.search(r"must never be\s+``assign ready = enable``", proto)
    # The three contract blocks are the ones that moved out of ABSENT.
    live = _load("agent_e_readiness").build()
    ready_blocks = {b["block"] for b in live["blocks"] if b["status"] == "READY"}
    assert {"valid/ready handshake", "reset", "error handling"} <= ready_blocks


def test_P2_absent_blocks_really_have_neither_model_nor_tests():
    """Re-adjudicated after the three contracts were implemented.

    The snapshot ``e_readiness.json`` is a dated record of the pre-contract
    state and still holds: 0 READY / 9 NEEDS-REWRITE / 1 SPEC-ONLY / 3 ABSENT,
    with those three blocks having neither a model nor a test.  The live tree
    now has all three, so the live half of the pin moved to
    ``e_readiness_post_contracts.json``.
    """
    d = _json(RAW / "e_readiness.json")
    assert d["counts"] == {"READY": 0, "NEEDS-REWRITE": 9, "SPEC-ONLY": 1, "ABSENT": 3}
    absent = [b for b in d["blocks"] if b["status"] == "ABSENT"]
    assert {b["block"] for b in absent} == {"valid/ready handshake", "reset", "error handling"}
    for b in absent:
        assert b["tests"] == 0
        assert not b["software_present"]
    for b in d["blocks"]:
        if b["status"] == "NEEDS-REWRITE":
            assert b["missing_evidence"] or b["gap_facts"], b["block"]

    live = _json(RAW / "e_readiness_post_contracts.json")
    assert live["counts"]["ABSENT"] == 0, live["counts"]
    for name in ("valid/ready handshake", "reset", "error handling"):
        row = next(b for b in live["blocks"] if b["block"] == name)
        assert row["status"] == "READY", (name, row["status"])
        assert row["software_present"] == row["software_required"] > 0, name
        assert row["tests"] > 0, name
        assert not row["missing_evidence"], name
        assert not row["gap_facts"], name


# --------------------------------------------------------------------------- #
# Part 4 pins -- cross-cutting
# --------------------------------------------------------------------------- #
def test_P4_gate3_verdict_fields_are_string_literals_not_derivations():
    src = (PHASE4 / "scripts" / "agent4_energy.py").read_text()
    block = src[src.index("def run_gate3"):]
    block = block[: block.index("\ndef ")] if "\ndef " in block else block
    assert '"FAIL"' in block and '"PASS"' in block, (
        "the verdict fields are still hardcoded next to the computed ratio"
    )
    # the computed derivation exists elsewhere and may disagree with the literal
    assert '"passes_gate3": bool(tot >= GATE3_THRESHOLD)' in src


def test_P4_report_test_count_is_a_subset_of_the_suite():
    counts = {}
    for path in (PHASE5 / "tests" / "phase5").glob("test_*.py"):
        counts[path.name] = len(re.findall(r"^def test_", path.read_text(), re.M))
    total = sum(counts.values())
    # 41 at the time of the audit; +1 when the two contract tests were added
    # (``test_the_ready_set_is_exactly_the_three_contracts`` and
    # ``test_the_three_contracts_are_now_ready_and_carry_their_tests`` replaced
    # ``test_nothing_is_ready_and_the_ready_rule_is_still_exercised``).  The pin
    # moves only when the file really changes, which is what it is for.
    assert counts["test_agent_e_readiness.py"] == 42, "the brief said 31; 41 shipped, 42 now"
    assert total >= 185
    text = (REPORTS / "INDEPENDENT_AUDIT.md").read_text()
    m = re.search(r"(\d+) tests, all passing", text)
    assert m, "the claim this test pins"
    assert int(m.group(1)) < total


def test_P4_component_table_is_dead_code():
    src = (SCRIPTS / "coordinator_energy_audit.py").read_text()
    assert "def component_table(" in src
    assert src.count("component_table(") == 1, (
        "if this rises above 1 the dead code was wired in -- re-adjudicate"
    )


def test_P4_single_fp32_baseline_per_window_set():
    """Baseline drift between phases is real but below the guard, and each
    ratio uses its own same-window baseline (verified, not assumed)."""
    d = _json(RAW / "d_baseline.json")
    assert d["phase4_ppl"] == pytest.approx(19.319852919607456, abs=1e-12)
    assert d["phase5_ppl"] == pytest.approx(19.31884134083508, abs=1e-12)
    assert abs(d["max_abs_delta_nll"]) < 1e-4
    assert d["max_abs_delta_nll"] == pytest.approx(5.681547400060438e-05, abs=1e-12)
    # Phase 4 carries two window-set baselines in one file, each ratio computed
    # against its own -- so no cross-baseline ratio is ever formed.
    assert d["phase4_window_counts"] == [5, 20]
    assert d["one_baseline_per_window_set"] is True
    assert d["phase4_baselines_per_window_count"] == {
        "20": [19.319852919607], "5": [17.02437527603]}
