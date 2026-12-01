"""Tests for `05_CODE/scripts/generate_golden_vectors_32x32.py`.

The generator is the artefact a future Verilator testbench will diff against, so
the tests do not just check "it ran": they recompute the arithmetic from the
project's integer model, re-parse the emitted `.hex`, and require bit-exact
agreement. A packing or transposition bug that made the golden vectors agree with
a wrong RTL would make the whole ladder worthless.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import generate_golden_vectors_32x32 as g  # noqa: E402

from norn.digital.mac import mac_array_full  # noqa: E402
from norn.digital.reset import (  # noqa: E402
    TILE_REGISTER_MAP,
    TileRegisterFile,
    check_reset_invariants,
)


@pytest.fixture(scope="module")
def payload() -> dict:
    return g.build()


@pytest.fixture(scope="module")
def written(tmp_path_factory) -> tuple[dict, Path]:
    out = tmp_path_factory.mktemp("golden")
    manifest = g.write_all(g.build(), out)
    return manifest, out


def _by_name(payload: dict, name: str) -> dict:
    return next(r for r in payload["scenarios"] if r["scenario"] == name)


# --------------------------------------------------------------------------- #
# The arithmetic is the model's arithmetic
# --------------------------------------------------------------------------- #
def test_scenarios_cover_the_required_cases(payload):
    names = [r["scenario"] for r in payload["scenarios"]]
    for required in ("zeros", "max_positive", "max_negative",
                     "alternating_signs", "checkerboard", "single_one",
                     "gaussian", "saturation_ratio_one"):
        assert required in names, f"missing edge case {required}"


def test_zero_case_is_all_zero(payload):
    zeros = _by_name(payload, "zeros")
    assert zeros["acc"] == [0] * g.COLS
    assert zeros["out_codes"] == [0] * g.COLS
    assert zeros["out_ovf_any"] is False
    assert zeros["acc_overflow"] is False


def test_max_positive_is_k_times_qmax_squared(payload):
    row = _by_name(payload, "max_positive")
    expected = g.ROWS * 127 * 127
    assert row["acc"] == [expected] * g.COLS
    assert row["acc_max_abs"] == expected
    assert row["acc_overflow"] is False


def test_max_negative_product_is_positive(payload):
    row = _by_name(payload, "max_negative")
    assert row["acc"] == [g.ROWS * 127 * 127] * g.COLS


def test_adc_twos_complement_min_is_legal_and_sized(payload):
    row = _by_name(payload, "min_twos_complement")
    assert row["acc"] == [g.ROWS * 128 * 128] * g.COLS
    # The declared 32-bit accumulator must hold it with room to spare.
    assert row["acc_max_abs"] < 2**31
    assert row["acc_max_abs"] > g.ROWS * 127 * 127


def test_alternating_signs_cancel(payload):
    row = _by_name(payload, "alternating_signs")
    assert row["acc"] == [0] * g.COLS


def test_checkerboard_is_plus_or_minus_full_scale(payload):
    row = _by_name(payload, "checkerboard")
    full = g.ROWS * 127 * 127
    assert set(row["acc"]) == {full, -full}


def test_single_one_touches_one_row(payload):
    row = _by_name(payload, "single_one")
    assert row["acc"] == [127 * 127] * g.COLS


def test_gaussian_is_deterministic_and_bounded(payload):
    row = _by_name(payload, "gaussian")
    assert max(row["acc"]) < g.ROWS * 127 * 127
    again = _by_name(g.build(), "gaussian")
    assert again["acc"] == row["acc"], "seed must make the vector reproducible"
    assert again["w_codes"] == row["w_codes"]


@pytest.mark.parametrize("name", ["max_positive", "gaussian", "checkerboard",
                                 "alternating_signs", "zeros"])
def test_accumulator_matches_mac_array_directly(payload, name):
    """Recompute from mac_array_full, bypassing tiling/prepare_tiles.

    If `tile_matvec_full` ever transposes or scales on the way to the MAC array,
    this test is what catches it.
    """
    row = _by_name(payload, name)
    x = np.asarray(row["x_codes"], dtype=np.int64)
    w = np.asarray(row["w_codes"], dtype=np.int64)  # (out, in)
    # mac_array_full takes (N, K) weights and computes x @ w.T, which is exactly
    # the orientation `w_codes` already has; passing w.T here would silently
    # transpose a square matrix and pass.
    result = mac_array_full(x[None, :], w, acc_bits=g.ACC_BITS,
                            act_bits=g.ACT_BITS, weight_bits=g.WEIGHT_BITS)
    assert result.values[0].tolist() == row["acc"]


def test_output_codes_respect_int8_range(payload):
    for row in payload["scenarios"]:
        codes = np.asarray(row["out_codes"])
        assert codes.shape == (g.COLS,)
        assert codes.max() <= 127 and codes.min() >= -127


def test_saturation_case_flags_and_clips(payload):
    row = _by_name(payload, "saturation_ratio_one")
    assert row["output_ratio"] == 1.0
    assert row["out_ovf_any"] is True
    codes = np.asarray(row["out_codes"])
    assert codes.tolist() == [127] * g.COLS
    neg = _by_name(payload, "saturation_negative_ratio_one")
    assert np.asarray(neg["out_codes"]).tolist() == [-127] * g.COLS


def test_analytic_ratio_maps_full_scale_to_qmax(payload):
    row = _by_name(payload, "max_positive")
    assert row["output_ratio"] == pytest.approx(127 / (g.ROWS * 127 * 127))
    assert np.asarray(row["out_codes"]).max() == 127


# --------------------------------------------------------------------------- #
# Register cases
# --------------------------------------------------------------------------- #
def test_accumulator_saturation_is_a_flag_not_an_error(payload):
    case = next(c for c in payload["register_cases"]
                if c["scenario"] == "acc_saturation_register")
    assert case["clipped_acc"][0] == 2**31 - 1
    assert case["clipped_acc"][1] == -(2**31)
    assert case["clipped_acc"][2] == 2**31 - 1
    assert case["error_code"] == 0
    assert case["error_o"] is False
    assert case["status_ovf"] != 0


def test_reset_case_leaves_a_clean_tile(payload):
    case = next(c for c in payload["register_cases"]
                if c["scenario"] == "reset_mid_transaction")
    assert case["accumulator_after"] == [0] * g.ROWS
    assert case["output_reg_after"] == [0] * g.COLS
    assert case["out_valid_after"] == 0
    assert case["busy_after"] == 0
    assert case["error_code_after"] == 0
    assert case["weight_store_preserved"] is True
    assert case["cycles_to_running"] == 2


def test_reset_case_table_covers_every_register(payload):
    problem_free = TileRegisterFile.reset_state()
    assert check_reset_invariants(problem_free) == []
    names = {spec.name for spec in TILE_REGISTER_MAP}
    assert names == set(problem_free.values)


def test_handshake_case_transfers_every_beat_in_order(payload):
    case = next(c for c in payload["register_cases"]
                if c["scenario"] == "output_backpressure")
    for key in ("steady", "stalled"):
        sub = case[key]
        assert sub["transfers"] == 4
        assert sub["idle_cycles"] >= 0
        assert sub["transfers"] + sub["stall_cycles"] + sub["idle_cycles"] \
            == sub["cycles"]


def test_stall_case_actually_stalls(payload):
    case = next(c for c in payload["register_cases"]
                if c["scenario"] == "output_backpressure")
    assert case["stalled"]["stall_cycles"] > 0
    assert case["stalled"]["max_stall_run"] >= 1
    # A beat never moves while valid && !ready: the simulator fingerprints it.
    for step in case["stalled"]["trace"]:
        if step["stall"]:
            assert step["valid"] is True and step["ready"] is False
            assert step["transfer"] is False


def test_handshake_ports_match_the_rtl_contract(payload):
    case = next(c for c in payload["register_cases"]
                if c["scenario"] == "output_backpressure")
    ports = {p["name"]: p for p in case["ports"]}
    assert set(ports) == {"act", "w", "out", "adc", "dbg_acc"}
    for name in ("act", "w", "out", "adc"):
        assert ports[name]["data_bits"] == 256
    assert ports["dbg_acc"]["data_bits"] == 32
    for name, spec in ports.items():
        assert spec["valid"] == f"{name}_valid"
        assert spec["ready"] == f"{name}_ready"
        assert spec["data"] == f"{name}_data"
        assert spec["last"] == f"{name}_last"


def test_boundary_case_rejects_out_of_range_codes(payload):
    case = next(c for c in payload["register_cases"]
                if c["scenario"] == "boundary_rejection")
    assert case["activation_ok"] is False
    assert case["activation_error_code"] == 8  # INVALID_DATA
    assert case["activation_n_out_of_range"] == 3
    assert case["adc_ok"] is True
    assert case["adc_rejects_minus_129"] is True
    assert case["latched_error_code"] == 8


# --------------------------------------------------------------------------- #
# Files: content, layout, checksums
# --------------------------------------------------------------------------- #
def test_all_files_written(written):
    manifest, out = written
    for name in ("golden_32x32.jsonl", "act.hex", "act.mem", "w.hex", "w.mem",
                 "acc.hex", "acc.mem", "out.hex", "out.mem", "handshake.hex",
                 "manifest.json"):
        assert (out / name).is_file(), f"{name} not written"
    assert set(manifest["files"]) == {
        "acc.hex", "acc.mem", "act.hex", "act.mem", "golden_32x32.jsonl",
        "handshake.hex", "out.hex", "out.mem", "w.hex", "w.mem"}


def test_manifest_checksums_match_the_files(written):
    manifest, out = written
    for name, meta in manifest["files"].items():
        digest = hashlib.sha256((out / name).read_bytes()).hexdigest()
        assert digest == meta["sha256"], f"{name} sha256 mismatch"
        assert (out / name).stat().st_size == meta["bytes"]


def test_hex_lines_are_fixed_width_and_reparse(written):
    manifest, out = written
    n = len(manifest["scenario_order"])
    # One bus word per line, matching the RTL's 256-bit data ports.
    acc = (out / "acc.hex").read_text().splitlines()
    assert len(acc) == n
    for line in acc:
        assert len(line) == g.COLS * 8
        for i in range(g.COLS):
            word = int(line[i * 8:(i + 1) * 8], 16)
            if word >= 2**31:
                word -= 2**32
            assert -(2**31) <= word < 2**31
    act = (out / "act.hex").read_text().splitlines()
    assert len(act) == n
    assert all(len(line) == g.ROWS * 2 for line in act)
    out_lines = (out / "out.hex").read_text().splitlines()
    assert len(out_lines) == n
    assert all(len(line) == g.COLS * 2 for line in out_lines)
    # The weight tile is 32 words of 32 int8: one tile row per line.
    w = (out / "w.hex").read_text().splitlines()
    assert len(w) == n * g.COLS
    assert all(len(line) == g.ROWS * 2 for line in w)


def test_hex_blocks_reconstruct_every_scenario(written, payload):
    """The line-range map in the manifest must address the right lines."""
    manifest, out = written
    acc = (out / "acc.hex").read_text().splitlines()
    act = (out / "act.hex").read_text().splitlines()
    w = (out / "w.hex").read_text().splitlines()
    outl = (out / "out.hex").read_text().splitlines()
    for row in payload["scenarios"]:
        blk = manifest["blocks"][row["scenario"]]
        lo, hi = blk["acc_lines"]
        assert hi - lo == 1
        words = []
        for i in range(g.COLS):
            v = int(acc[lo][i * 8:(i + 1) * 8], 16)
            if v >= 2**31:
                v -= 2**32
            words.append(v)
        assert words == row["acc"], f"{row['scenario']} acc block misplaced"

        lo, hi = blk["act_lines"]
        acts = [int(act[lo][i * 2:(i + 1) * 2], 16) for i in range(g.ROWS)]
        assert acts == [v & 0xFF for v in row["x_codes"]], \
            f"{row['scenario']} act block misplaced"

        lo, hi = blk["out_lines"]
        outs = [int(outl[lo][i * 2:(i + 1) * 2], 16) for i in range(g.COLS)]
        assert outs == [v & 0xFF for v in row["out_codes"]], \
            f"{row['scenario']} out block misplaced"

        # Weight rows are the tile's rows: w.codes is (out, in), so a tile line
        # holds one output channel's 32 input codes.
        lo, hi = blk["w_lines"]
        assert hi - lo == g.COLS
        recon = [[int(w[lo + c][k * 2:(k + 1) * 2], 16) for k in range(g.ROWS)]
                 for c in range(g.COLS)]
        assert recon == [[v & 0xFF for v in row_w] for row_w in row["w_codes"]], \
            f"{row['scenario']} weight block misplaced"


def test_mem_files_have_explicit_addresses(written):
    _, out = written
    mem = (out / "acc.mem").read_text().splitlines()
    assert mem[0].startswith("@")
    addresses = [line for line in mem if line.startswith("@")]
    n_hex = len((out / "acc.hex").read_text().splitlines())
    # One address per bus word, then one line per 32-bit element.
    assert len(addresses) == n_hex
    assert len(mem) == n_hex * (1 + g.COLS)
    # Addresses are monotone, so $readmemh loads blocks in file order.
    vals = [int(a[1:], 16) for a in addresses]
    assert vals == sorted(vals)


def test_handshake_hex_encodes_three_bits(written):
    _, out = written
    lines = (out / "handshake.hex").read_text().splitlines()
    assert lines
    for line in lines:
        assert int(line, 16) <= 0b111


def test_jsonl_round_trips(written, payload):
    _, out = written
    rows = [json.loads(line) for line in
            (out / "golden_32x32.jsonl").read_text().splitlines()]
    assert len(rows) == len(payload["scenarios"]) + len(payload["register_cases"])
    assert [r["scenario"] for r in rows] == (
        [r["scenario"] for r in payload["scenarios"]]
        + [c["scenario"] for c in payload["register_cases"]])
    assert all(json.dumps(r) for r in rows)


def test_check_mode_passes_on_fresh_output(written, capsys):
    _, out = written
    assert g.main(["--check", "--out", str(out)]) == 0
    assert "check OK" in capsys.readouterr().out


def test_check_mode_detects_tampering(written, capsys):
    _, out = written
    path = out / "acc.hex"
    original = path.read_text()
    path.write_text(original.replace("0", "1", 1))
    try:
        assert g.main(["--check", "--out", str(out)]) == 1
        assert "sha256 changed" in capsys.readouterr().out
    finally:
        path.write_text(original)
    assert g.main(["--check", "--out", str(out)]) == 0


def test_check_mode_without_manifest_fails(tmp_path, capsys):
    assert g.main(["--check", "--out", str(tmp_path / "nope")]) == 1
    assert "missing" in capsys.readouterr().err


def test_config_is_the_rtl_contract(payload):
    cfg = payload["config"]
    assert cfg["rows"] == 32 and cfg["cols"] == 32
    assert cfg["act_bits"] == 8 and cfg["weight_bits"] == 8
    assert cfg["acc_bits"] == 32 and cfg["out_bits"] == 8
    assert cfg["seed"] == 20261113
    # 50_FPGA.md §2.3: max(compute 63, load 16) + requant 32 + drain 4 = 99.
    assert cfg["cycles_batch1"] == 99
    assert cfg["cycles_source"].startswith("50_FPGA.md §2.3")
    # 8+8-2+ceil(log2 32)+1 = 20 bits, not 21: the tile sees K=32, not K=4864.
    assert cfg["acc_bits_required_exact"] == 20


def test_provenance_is_simulated(payload, written):
    assert payload["provenance"] == "SIMULATED"
    manifest, _ = written
    assert manifest["provenance"] == "SIMULATED"
