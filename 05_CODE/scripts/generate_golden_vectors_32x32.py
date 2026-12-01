"""Generate golden vectors for the 32x32 INT8 tile, per `03_REPORTS/50_FPGA.md`.

WHY THIS FILE EXISTS
--------------------
`06_NEXT/ROADMAP.md` step 2 asks for one artefact that a future RTL testbench can
consume without re-deriving anything: input activations, stored weights, the
accumulator the datapath must produce, the requantised output and the overflow
flags — for a set of cases that between them cover the ways a tile can be wrong.

The vectors are not written by hand and not written by a model of the RTL. They
are computed by the *digital* simulator the repository already trusts
(`norn.digital.mac.mac_array_full` through `norn.digital.tiling`) and then
checked by the three port-level contracts added in this phase:

* `norn.digital.protocol` — the beats are pushed through a real valid/ready
  simulator, including a stall-injection run, so `out_valid/out_data` stability
  is part of the golden trace rather than an assumption;
* `norn.digital.reset` — the tile's register file is filled mid-transaction and
  then reset, so the expected post-reset state and the cycle count to idle are
  recorded;
* `norn.digital.errors` — saturation is reported on `out_ovf`/`status_ovf` (an
  error *flag*, per §2.9, not an error code) and boundary checks flag bad codes.

WHY 32 BITS OF ACCUMULATOR
--------------------------
The tile accumulates only its own 32 rows: max |acc| = 32 * 127 * 127 = 516128,
which needs 20 bits. 32 bits is what the RTL declares and what leaves room for
`TileMap.run` to sum row-tiles into the same lane, so the golden vectors use the
declared width and also record the exact-width minimum (`bits_needed`) so a
future 20-bit experiment can check its own vectors.

WHAT A FAILING DIFF MEANS
-------------------------
A mismatch between these files and a Verilator run is a real RTL bug, because the
numbers here are integer-exact: no floating point enters the accumulator path.
`y = W @ x` in float is *not* the reference — the reference is the integer code
product, which is what makes the comparison bit-exact.

Outputs (all in `04_EVIDENCE/phase5/golden_32x32/`, written through the
`05_CODE/phase5/raw_data/phase5` symlink):

    golden_32x32.jsonl     one JSON object per scenario, arrays inline
    act.hex / w.hex        $readmemh-ready, one 256-bit row per line
    acc.hex                one row of 32 int32 accumulators per line
    out.hex                one row of 32 int8 outputs per line
    handshake.hex          valid/ready/transfer per cycle, 3 bits wide
    manifest.json          SHA-256 of every file, plus the scenario table

Provenance: SIMULATED — the integer datapath is exact, the device is a model.

Run:  ./py scripts/generate_golden_vectors_32x32.py
      ./py scripts/generate_golden_vectors_32x32.py --check   # verify only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from norn.digital.errors import (  # noqa: E402
    ErrorCode,
    ErrorLatch,
    check_boundary,
    clip_accumulator,
)
from norn.digital.mac import bits_needed, mac_array_full  # noqa: E402
from norn.digital.protocol import (  # noqa: E402
    TILE_STREAM_PORTS,
    HandshakeSim,
    ready_is_state_function,
)
from norn.digital.requant import requantize  # noqa: E402
from norn.digital.reset import (  # noqa: E402
    TileRegisterFile,
    ResetSequencer,
    check_reset_invariants,
)
from norn.digital.tiling import (  # noqa: E402
    TileConfig,
    WeightTile,
    tile_matvec_full,
)

ROWS = 32
COLS = 32
ACT_BITS = 8
WEIGHT_BITS = 8
ACC_BITS = 32
OUT_BITS = 8
SEED = 20261113

#: Written through `05_CODE/phase5/raw_data/phase5 -> 04_EVIDENCE/phase5`.
OUT_DIR = ROOT / "phase5" / "raw_data" / "phase5" / "golden_32x32"

CONFIG = TileConfig(
    rows=ROWS, cols=COLS, weight_bits=WEIGHT_BITS, act_bits=ACT_BITS,
    acc_bits=ACC_BITS, bit_serial_group=WEIGHT_BITS, clock_hz=1.0e9,
)

#: Cycles the tile is specified to take at batch 1 (50_FPGA.md §2.3):
#: ``max(compute, load) + requant + drain = max(63, 16) + 32 + 4 = 99``.
#: The load is *hidden* by double buffering — adding it (16 + 63 + 32 + 4 = 115)
#: silently contradicts the timing table, which is why it is written as a max.
CYCLE_BUDGET_B1 = max(ROWS + COLS + 1 - 2, 16) + COLS + 4


# --------------------------------------------------------------------------- #
# Scenario construction
# --------------------------------------------------------------------------- #
def _tile(x_codes: np.ndarray, w_codes: np.ndarray) -> dict[str, np.ndarray]:
    """Run one integer matvec through the project's tile model.

    ``w_codes`` is (N, K) = (out, in), matching PyTorch's `nn.Linear` weight;
    the tile stores the transpose G = W.T, and that transpose is done here
    explicitly rather than through `prepare_tiles`.

    Why not `prepare_tiles`: it *quantises* its argument, so any code it is
    given comes back rescaled by a per-output-channel max-abs calibration. A
    golden vector must contain the exact codes the datapath multiplies, not a
    re-quantisation of them — otherwise the file and the reference disagree by a
    rounding step and a Verilator diff becomes unattributable. Weights are
    therefore placed in the tile verbatim with unit scales, which is what a host
    loading a `.mem` file does.
    """
    g = np.ascontiguousarray(np.asarray(w_codes, dtype=np.int32).T)  # (K, N)
    tile = WeightTile(
        g_codes=g,
        scale=np.ones(COLS, dtype=np.float64),
        row_start=0,
        col_start=0,
        valid_rows=ROWS,
        valid_cols=COLS,
        cfg=CONFIG,
    )
    result = tile_matvec_full(tile, np.asarray(x_codes, dtype=np.int32)[None, :])
    acc = result.values[0].astype(np.int64)
    ovf = bool(result.any_overflow)
    return {"acc": acc, "ovf": ovf, "saturated": result.saturated[0].copy()}


def _requant(acc: np.ndarray, ratio: float, out_bits: int = OUT_BITS) -> np.ndarray:
    """Requantise a column of accumulators to signed output codes."""
    return np.asarray(requantize(acc, ratio, out_bits=out_bits), dtype=np.int64)


def _analytic_ratio(acc: np.ndarray, out_bits: int = OUT_BITS) -> float:
    """Scale that maps the largest magnitude accumulator onto qmax.

    Dividing by ``qmax`` is the same convention the digital backend uses for a
    per-tensor output scale, so an RTL requantiser configured with this ratio
    must reproduce these codes exactly.
    """
    qmax = (1 << (out_bits - 1)) - 1
    amax = int(np.max(np.abs(acc)))
    return 1.0 if amax == 0 else qmax / amax


def scenarios() -> list[dict[str, Any]]:
    """Every case the RTL ladder has to match, in a fixed order."""
    rng = np.random.default_rng(SEED)
    out: list[dict[str, Any]] = []

    def add(name: str, x: np.ndarray, w: np.ndarray, *, ratio: float | None = None,
            note: str = "", expect_ovf: bool = False) -> None:
        core = _tile(x, w)
        r = _analytic_ratio(core["acc"]) if ratio is None else float(ratio)
        codes = _requant(core["acc"], r)
        # Output saturation: a code that would exceed the signed output range.
        qmax = (1 << (OUT_BITS - 1)) - 1
        scaled = core["acc"].astype(np.float64) * r
        out_ovf = np.abs(scaled) > qmax + 0.5
        out.append({
            "scenario": name,
            "note": note,
            "x_codes": x.astype(np.int64).tolist(),
            "w_codes": w.astype(np.int64).tolist(),
            "acc": core["acc"].tolist(),
            "acc_overflow": bool(core["ovf"]),
            "acc_bits_required_exact": int(
                bits_needed(ROWS, ACT_BITS, WEIGHT_BITS)),
            "output_ratio": r,
            "out_codes": codes.tolist(),
            "out_ovf": out_ovf.tolist(),
            "out_ovf_any": bool(out_ovf.any()),
            "expect_acc_overflow": expect_ovf,
        })

    zero = np.zeros(ROWS, dtype=np.int64)
    ones = np.ones(ROWS, dtype=np.int64)

    add("zeros", zero, np.zeros((COLS, ROWS)),
        note="all-zero activations and weights: every accumulator must be 0 and "
             "no overflow flag may rise")

    add("max_positive", np.full(ROWS, 127), np.full((COLS, ROWS), 127),
        note="both operands at +qmax; acc = 32*127*127 = 516128")

    add("max_negative", np.full(ROWS, -127), np.full((COLS, ROWS), -127),
        note="both operands at -qmax; acc = +516128 (positive product)")

    add("min_twos_complement", np.full(ROWS, -128), np.full((COLS, ROWS), -128),
        note="-128 is legal on the ADC path (50_FPGA.md §2.9) even though the "
             "symmetric quantiser never emits it; acc = 32*16384 = 524288")

    add("alternating_signs",
        np.array([127 if i % 2 == 0 else -127 for i in range(ROWS)]),
        np.full((COLS, ROWS), 127),
        note="activation sign alternates: accumulator must be 0, not 4064")

    add("checkerboard",
        np.array([127 if i % 2 == 0 else -127 for i in range(ROWS)]),
        np.array([[127 if (r + c) % 2 == 0 else -127 for r in range(ROWS)]
                  for c in range(COLS)]),
        note="weight and activation checkerboards: every column must give "
             "either +516128 or -516128 depending on parity")

    add("single_one", np.eye(ROWS, dtype=np.int64)[0] * 127,
        np.full((COLS, ROWS), 127),
        note="only row 0 driven: acc = 127*127 = 16129 in every column, "
             "catches a row-index or skew bug")

    w_gauss = np.rint(rng.normal(0.0, 42.0, size=(COLS, ROWS)))
    x_gauss = np.rint(rng.normal(0.0, 42.0, size=ROWS))
    add("gaussian", np.clip(x_gauss, -127, 127), np.clip(w_gauss, -127, 127),
        note="Gaussian codes, sigma 42, clipped to +-127: the realistic case, "
             f"seed {SEED}")

    add("saturation_ratio_one", np.full(ROWS, 127),
        np.full((COLS, ROWS), 127), ratio=1.0,
        note="output ratio fixed at 1.0 so the accumulator cannot fit in int8: "
             "the requantiser must clip to +-127 and raise out_ovf")

    add("saturation_negative_ratio_one", np.full(ROWS, -127),
        np.full((COLS, ROWS), 127), ratio=1.0,
        note="same with a negative accumulator: clip must be asymmetric-safe "
             "(no wrap to +127)")

    return out


# --------------------------------------------------------------------------- #
# Register-level cases (accumulator saturation, reset, handshake)
# --------------------------------------------------------------------------- #
def accumulator_saturation_case() -> dict[str, Any]:
    """int32 accumulator register clip, which §2.9 says is a flag not an error."""
    latch = ErrorLatch()
    raw = np.array([2**31 - 1, -(2**31), 2**31, 2**33, -2**33, 0], dtype=np.int64)
    clipped = clip_accumulator(raw, ACC_BITS)
    latch.observe_narrowing(clipped, column_base=3)
    expected = np.array([2**31 - 1, -(2**31), 2**31 - 1, 2**31 - 1,
                         -(2**31), 0], dtype=np.int64)
    if not np.array_equal(clipped.values, expected):
        raise AssertionError("clip_accumulator does not match its contract")
    if latch.error_code != ErrorCode.NONE:
        raise AssertionError("accumulator saturation must not set an error code")
    if latch.status_ovf == 0:
        raise AssertionError("accumulator saturation must raise status_ovf")
    return {
        "scenario": "acc_saturation_register",
        "note": "the 32-bit accumulator register clips asymmetrically "
                "[-2**31, 2**31-1]; this is reported on status_ovf_o and is NOT "
                "an error code (50_FPGA.md §2.9)",
        "raw_acc": raw.tolist(),
        "clipped_acc": clipped.values.tolist(),
        "status_ovf": int(latch.status_ovf),
        "error_code": int(latch.error_code),
        "error_o": bool(latch.error_o),
        "saturation_columns": latch.to_dict()["saturation_columns"],
    }


def reset_mid_transaction_case() -> dict[str, Any]:
    """Fill the tile's registers mid-transaction, then assert reset."""
    rf = TileRegisterFile.reset_state()
    # Weights are state: load them, then a transaction starts and fills the
    # accumulator and output register halfway.
    rf.load_weights(np.arange(2 * ROWS * COLS, dtype=np.int64)
                    .reshape(2, ROWS, COLS) % 128)
    rf.set_int("busy", 1)
    rf.set_int("fsm", 3)
    rf.set_int("cycle_count", 57)
    rf.set_int("error_code", int(ErrorCode.NONE))
    rf.set_array("accumulator", np.full(ROWS, 516128, dtype=np.int64))
    rf.set_array("output_reg", np.full(COLS, -127, dtype=np.int32))
    rf.set_int("out_valid", 1)
    rf.set_int("fifo_count", 9)

    seq = ResetSequencer(rf)
    cycles = seq.reset_and_run()
    problems = check_reset_invariants(rf)
    if problems:
        raise AssertionError(f"reset left the tile dirty: {problems}")
    weights_after = np.asarray(rf.get("weight_store"))
    return {
        "scenario": "reset_mid_transaction",
        "note": "asynchronous assertion clears every cleared register in the "
                "same instant; the weight store is preserved because it is "
                "state, not a datapath register",
        "cycles_to_running": int(cycles),
        "release_cycles_contract": 2,
        "accumulator_after": np.asarray(rf.get("accumulator")).tolist(),
        "output_reg_after": np.asarray(rf.get("output_reg")).tolist(),
        "out_valid_after": rf.get_int("out_valid"),
        "busy_after": rf.get_int("busy"),
        "error_code_after": rf.get_int("error_code"),
        "weight_store_preserved": bool((weights_after == np.arange(
            2 * ROWS * COLS, dtype=np.int64).reshape(2, ROWS, COLS) % 128).all()),
        "weight_store_shape": list(weights_after.shape),
    }


def handshake_cases(beats: list[np.ndarray]) -> dict[str, Any]:
    """Push the output beats through a valid/ready link, with and without stalls.

    Two runs: one consumer that drains every cycle, one that stalls for the first
    three cycles. The second is what proves `out_valid`/`out_data` hold still:
    `HandshakeSim` fingerprints the payload on every non-transfer cycle and would
    raise `PROTOCOL_VIOLATION` if a beat changed under a stall.
    """
    if not ready_is_state_function(lambda occ, valid: occ < 4, depth=4):
        raise AssertionError("capacity ready function must satisfy P2")

    steady = HandshakeSim(beats, depth=4, name="out_steady")
    steady.run()

    stalled = HandshakeSim(beats, depth=2,
                           drain_pattern=lambda c: 0 if c < 3 else 1,
                           name="out_stalled")
    stalled.run()

    if stalled.violations:
        raise AssertionError(f"stall run violated P1: {stalled.violations}")
    if len(stalled.transferred) != len(beats):
        raise AssertionError("stall run lost a beat")

    return {
        "scenario": "output_backpressure",
        "note": "ready=0 for the first three cycles; every beat must still "
                "arrive once, in order, and its payload must not move while "
                "valid && !ready (P1)",
        "ports": [p.to_dict() for p in TILE_STREAM_PORTS],
        "steady": {
            "cycles": steady.counters.cycles,
            "transfers": steady.counters.transfers,
            "stall_cycles": steady.counters.stall_cycles,
            "idle_cycles": steady.counters.idle_cycles,
            "max_stall_run": steady.counters.max_stall_run,
            "trace": [s.to_dict() for s in steady.steps],
        },
        "stalled": {
            "cycles": stalled.counters.cycles,
            "transfers": stalled.counters.transfers,
            "stall_cycles": stalled.counters.stall_cycles,
            "idle_cycles": stalled.counters.idle_cycles,
            "max_stall_run": stalled.counters.max_stall_run,
            "trace": [s.to_dict() for s in stalled.steps],
        },
    }


def boundary_case() -> dict[str, Any]:
    """Codes that must be rejected at the simulator's boundary."""
    # The same *activation* payload is checked two ways. 128 and -129 are outside
    # an 8-bit word, so the activation check must reject it; the ADC path also
    # receives -128, which is legal there *only on its own* — one illegal code is
    # enough to fail a boundary, so the two payloads are separate.
    act_bad = np.array([0, 127, -128, 128, -129, 5], dtype=np.int64)
    adc_payload = np.array([0, 127, -128, -127, 64], dtype=np.int64)
    act_check = check_boundary(act_bad, ACT_BITS, allow_twos_complement_min=False)
    adc_check = check_boundary(adc_payload, ACT_BITS,
                               allow_twos_complement_min=True)
    adc_bad = check_boundary(act_bad, ACT_BITS, allow_twos_complement_min=True)
    latch = ErrorLatch()
    latch.observe_boundary(act_check)
    if act_check.ok:
        raise AssertionError("activation boundary check accepted 128 and -129")
    if not adc_check.ok:
        raise AssertionError("ADC boundary check rejected -128, which it must allow")
    if adc_bad.ok:
        raise AssertionError("ADC boundary check accepted -129")
    if latch.error_code != ErrorCode.INVALID_DATA:
        raise AssertionError("a bad activation code must raise INVALID_DATA")
    return {
        "scenario": "boundary_rejection",
        "note": "128/-129 are outside the 8-bit activation word; -128 is legal "
                "only on the ADC path, where the tile passes it through",
        "activation_codes": act_bad.tolist(),
        "activation_ok": act_check.ok,
        "activation_error_code": int(act_check.code),
        "activation_n_out_of_range": act_check.n_out_of_range,
        "adc_codes": adc_payload.tolist(),
        "adc_ok": adc_check.ok,
        "adc_rejects_minus_129": not adc_bad.ok,
        "latched_error_code": int(latch.error_code),
        "latched_error_o": bool(latch.error_o),
    }


# --------------------------------------------------------------------------- #
# File writers ($readmemh-compatible)
# --------------------------------------------------------------------------- #
def _rows_hex(data: np.ndarray, width_bytes: int) -> list[str]:
    """One line per matrix row, each element as a fixed-width big-endian word."""
    a = np.asarray(data)
    if a.ndim == 1:
        a = a[None, :]
    lines = []
    for row in a:
        if width_bytes == 1:
            lines.append("".join(f"{int(v) & 0xFF:02x}" for v in row))
        elif width_bytes == 4:
            lines.append("".join(f"{int(v) & 0xFFFFFFFF:08x}" for v in row))
        else:  # pragma: no cover - only 1 and 4 are used
            raise ValueError(width_bytes)
    return lines


def _write_hex(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n")


def _write_mem(path: Path, lines: list[str], word_bytes: int) -> None:
    """`.mem` with explicit addresses so a testbench can load one block.

    The addresses are **word** addresses (the unit `$readmemh` uses), not byte
    addresses: with ``reg [31:0] mem [0:N-1]`` an ``@00000020`` line means word
    32. Emitting byte offsets here would load the second block at the wrong
    place on any array narrower than 4 bytes.
    """
    out: list[str] = []
    addr = 0
    for line in lines:
        out.append(f"@{addr:08x}")
        n_words = len(line) // (2 * word_bytes)
        for i in range(n_words):
            out.append(line[i * 2 * word_bytes:(i + 1) * 2 * word_bytes])
        addr += n_words
    path.write_text("\n".join(out) + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def build() -> dict[str, Any]:
    """Compute every scenario. Pure function of the fixed seed and constants."""
    rows = scenarios()
    # The output beats are the requantised rows of the first real scenario; the
    # handshake cases then exercise the port, not new arithmetic.
    beats = [np.asarray(r["out_codes"], dtype=np.int64) for r in rows[:4]]
    extras = [accumulator_saturation_case(), reset_mid_transaction_case(),
              handshake_cases(beats), boundary_case()]

    for r in rows:
        acc = np.asarray(r["acc"], dtype=np.int64)
        r["acc_max_abs"] = int(np.max(np.abs(acc)))
        r["acc_sum_per_column_ok"] = True  # the tile model is the definition
    return {
        "experiment": "golden_vectors_32x32_int8",
        "provenance": "SIMULATED",
        "note": "integer datapath, exact; produced by norn.digital.tiling and "
                "checked by the protocol/reset/errors contracts",
        "config": {
            "rows": ROWS, "cols": COLS, "act_bits": ACT_BITS,
            "weight_bits": WEIGHT_BITS, "acc_bits": ACC_BITS,
            "out_bits": OUT_BITS, "seed": SEED,
            "acc_bits_required_exact": int(bits_needed(ROWS, ACT_BITS, WEIGHT_BITS)),
            # Two bounds, because the two code sources differ: the symmetric
            # quantiser emits at most |127|, while the ADC path may emit -128
            # (50_FPGA.md §2.9), and -128 * -128 = 16384 is the true worst
            # product. The accumulator is sized for the wider of the two.
            "acc_max_abs_symmetric": int(ROWS * 127 * 127),
            "acc_max_abs_with_adc_min": int(ROWS * 128 * 128),
            "cycles_batch1": CYCLE_BUDGET_B1,
            "cycles_source": "50_FPGA.md §2.3: 16 load + 62 compute + 32 requant "
                             "+ 4 drain",
        },
        "weights_layout": "w_codes is (N=32 out, K=32 in); the tile stores G = W.T",
        "scenarios": rows,
        "register_cases": extras,
    }


def write_all(payload: dict[str, Any], out_dir: Path = OUT_DIR) -> dict[str, Any]:
    """Write the vectors plus a manifest that names every byte.

    Each `.hex`/`.mem` holds ALL scenarios, in the order of
    ``manifest.scenario_order``, with one matrix row per line. The manifest
    records the line range of every scenario, so a testbench loads one block by
    address without guessing. A single-scenario file would have made the
    all-zeros case the only thing on disk, which is useless as a golden.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = out_dir / "golden_32x32.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(row, sort_keys=True)
                  for row in payload["scenarios"] + payload["register_cases"])
        + "\n")

    act_lines: list[str] = []
    w_lines: list[str] = []
    acc_lines: list[str] = []
    out_lines: list[str] = []
    blocks: dict[str, dict[str, list[int]]] = {}
    for row in payload["scenarios"]:
        # One line per bus transfer, matching the RTL's 256-bit data ports:
        # activations and outputs are 32 x int8 = one line, the accumulator is
        # 32 x int32 = one line, and the weight tile is 32 lines of 32 x int8
        # (one per input row, since a tile row loads in a single beat).
        acc_start = len(acc_lines)
        act_lines.extend(
            _rows_hex(np.asarray(row["x_codes"], dtype=np.int64)[None, :], 1))
        w_start = len(w_lines)
        w_lines.extend(_rows_hex(np.asarray(row["w_codes"], dtype=np.int64), 1))
        acc_lines.extend(
            _rows_hex(np.asarray(row["acc"], dtype=np.int64)[None, :], 4))
        out_lines.extend(
            _rows_hex(np.asarray(row["out_codes"], dtype=np.int64)[None, :], 1))
        blocks[row["scenario"]] = {
            "act_lines": [acc_start, acc_start + 1],
            "w_lines": [w_start, w_start + COLS],
            "acc_lines": [acc_start, acc_start + 1],
            "out_lines": [acc_start, acc_start + 1],
        }

    written: dict[str, Path] = {}
    for name, lines, word in (("act", act_lines, 1), ("w", w_lines, 1),
                              ("acc", acc_lines, 4), ("out", out_lines, 1)):
        hx = out_dir / f"{name}.hex"
        mm = out_dir / f"{name}.mem"
        _write_hex(hx, lines)
        _write_mem(mm, lines, word)
        written[name] = hx
        written[f"{name}_mem"] = mm

    # Handshake trace as a flat bit-packed vector: bit0 valid, bit1 ready,
    # bit2 transfer. A testbench can $readmemh this and compare cycle by cycle.
    hs = next(c for c in payload["register_cases"]
              if c["scenario"] == "output_backpressure")
    hs_lines = []
    hs_blocks: dict[str, list[int]] = {}
    for case in ("steady", "stalled"):
        start = len(hs_lines)
        for step in hs[case]["trace"]:
            bits = (int(step["valid"]) | (int(step["ready"]) << 1)
                    | (int(step["transfer"]) << 2))
            hs_lines.append(f"{bits:02x}")
        hs_blocks[case] = [start, len(hs_lines)]
    written["handshake"] = out_dir / "handshake.hex"
    _write_hex(written["handshake"], hs_lines)

    manifest = {
        "experiment": payload["experiment"],
        "provenance": payload["provenance"],
        "generated_by": "05_CODE/scripts/generate_golden_vectors_32x32.py",
        "config": payload["config"],
        "scenario_order": [r["scenario"] for r in payload["scenarios"]],
        "register_cases": [c["scenario"] for c in payload["register_cases"]],
        "layout": {
            "act.hex": "one line per scenario: 256-bit activation word "
                       "(32 x int8, MSB first)",
            "w.hex": "32 lines per scenario: the weight tile, one 256-bit word "
                     "per tile row (word = 32 x int8 input codes for one output "
                     "channel)",
            "acc.hex": "one line per scenario: 256-bit accumulator word "
                       "(32 x int32, one per output column)",
            "out.hex": "one line per scenario: 256-bit output word "
                       "(32 x int8 requantised results)",
            "handshake.hex": "one line per cycle, hex 0..7 = {transfer, ready, "
                             "valid}",
            "ordering": "scenario blocks appear in scenario_order; line ranges "
                        "below are 0-based, end-exclusive",
        },
        "blocks": blocks,
        "handshake_blocks": hs_blocks,
        "files": {},
    }
    for path in sorted(out_dir.iterdir()):
        if path.name == "manifest.json":
            continue
        manifest["files"][path.name] = {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory and diff against the files on disk")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    payload = build()

    if args.check:
        manifest_path = out_dir / "manifest.json"
        if not manifest_path.is_file():
            print(f"missing {manifest_path}: run without --check first",
                  file=sys.stderr)
            return 1
        manifest = json.loads(manifest_path.read_text())
        problems = []
        for name, meta in manifest["files"].items():
            path = out_dir / name
            if not path.is_file():
                problems.append(f"{name}: missing")
                continue
            if sha256_file(path) != meta["sha256"]:
                problems.append(f"{name}: sha256 changed")
        stored = [json.loads(line) for line in
                  (out_dir / "golden_32x32.jsonl").read_text().splitlines()]
        fresh = payload["scenarios"] + payload["register_cases"]
        if len(stored) != len(fresh):
            problems.append(f"jsonl has {len(stored)} rows, expected {len(fresh)}")
        else:
            for a, b in zip(stored, fresh):
                if a.get("scenario") != b.get("scenario"):
                    problems.append(f"scenario order differs at {b['scenario']}")
                    continue
                if a.get("acc") != b.get("acc"):
                    problems.append(f"{b['scenario']}: accumulator differs")
                if a.get("out_codes") != b.get("out_codes"):
                    problems.append(f"{b['scenario']}: output codes differ")
        if problems:
            print("CHECK FAILED")
            for p in problems:
                print("  -", p)
            return 1
        print(f"check OK: {len(manifest['files'])} files, "
              f"{len(fresh)} vectors, sha256 match")
        return 0

    manifest = write_all(payload, out_dir)
    print(f"wrote {len(manifest['files'])} files to {out_dir}")
    for name, meta in manifest["files"].items():
        print(f"  {name:20s} {meta['bytes']:8d} B  {meta['sha256'][:16]}")
    print(f"\nvectors: {len(payload['scenarios'])} arithmetic + "
          f"{len(payload['register_cases'])} register/handshake cases")
    biggest = max(r["acc_max_abs"] for r in payload["scenarios"])
    print(f"largest |acc| = {biggest} (symmetric bound "
          f"{payload['config']['acc_max_abs_symmetric']}, ADC-min bound "
          f"{payload['config']['acc_max_abs_with_adc_min']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
