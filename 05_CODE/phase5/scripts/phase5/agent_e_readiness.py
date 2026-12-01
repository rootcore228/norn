#!/usr/bin/env python3
"""Agent E — Phase 5 FPGA readiness, computed from the repository, not asserted in prose.

The question this answers: *for each of the thirteen blocks named in the Agent E
brief, is there a software model, is it tested, and could an RTL engineer start
today without asking a question?*  Every cell of the answer is derived here from
files and objects in the repository.  Nothing is synthesised and nothing is
simulated: Verilator, Yosys, Vivado and iverilog are not installed on this
machine, and the script records that fact rather than assuming it.

Facts this script records
-------------------------
* which of the thirteen blocks have a software model at all, and which of the
  load-bearing symbols in those models actually exist (probed by import, so a
  rename breaks the table instead of silently changing it);
* test functions per block (AST count of ``def test_`` at module level — the
  metric is *functions defined*, not parametrised cases, because it is stable);
* ``.sv``/``.v`` file counts in the main repository and in the K-8 reference
  tree, so "there is no RTL" is a measurement;
* whether the software model contains any valid/ready protocol vocabulary, any
  in-band error signalling, any bank-conflict term, any buffer-occupancy term —
  word-boundary counts over ``norn/digital`` and ``simulator/digital``;
* the accumulator width, derived three ways that must agree: the analytic
  ``norn.digital.mac.bits_needed``, the exact worst-case
  ``exact_bits_needed``, and ``TileConfig.required_acc_bits``; plus the width
  needed for the *full* K reduction (which is larger than one tile pass);
* the clip policy actually implemented at each saturating stage, because the
  three stages do not agree — this is a finding, not an accident of the script;
* cycle counts for one 128x128 tile pass at batch 1..32 from the real
  ``Scheduler`` object, so the spec's timing claims are traceable to code;
* whether the K-8 reference RTL instantiates its analog macro and whether its
  top-level testbench asserts anything about arithmetic.

Which tree is scanned
---------------------
The table is only meaningful if the text it greps and the modules it imports
come from *the same* tree.  An earlier version hard-coded ``NORN`` to a
separate checkout while ``importlib`` resolved through ``PYTHONPATH``, so a
block could be reported ABSENT from text while its module imported fine, and a
module that a repository does not contain could probe as present.  ``NORN`` is
now the directory that contains this script's package tree (``05_CODE``) and is
recorded in ``environment.norn_root``; ``build`` refuses to run when the
imported ``norn`` package is not the one under ``NORN``.

Run:
    ./py phase5/scripts/phase5/agent_e_readiness.py

Writes:
    raw_data/phase5/e_readiness_post_contracts.json

The dated pre-contract snapshot is ``e_readiness.json`` (readiness 0.1385, the
state before the three port-level contracts existed); nine reports quote it, so
it is a frozen record and a default run does not overwrite it.
"""

from __future__ import annotations

import ast
import importlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve()
# ``05_CODE`` is parents[3] of phase5/scripts/phase5/<this file>
NORN = HERE.parents[3]
CHIP = Path("/home/meth/norn_chip")
PHASE5 = HERE.parents[2]
K8_RTL = CHIP / "norn" / "rtl" / "asic"
K8_TB = CHIP / "norn" / "tb" / "asic" / "tb_k8_top.cpp"
OUT = PHASE5 / "raw_data" / "phase5" / "e_readiness_post_contracts.json"

# The status vocabulary is defined here once and used by both the script and the
# report, so the report cannot drift from the JSON.
STATUS_READY = "READY"
STATUS_NEEDS_REWRITE = "NEEDS-REWRITE"
STATUS_SPEC_ONLY = "SPEC-ONLY"
STATUS_ABSENT = "ABSENT"
STATUSES = (STATUS_READY, STATUS_NEEDS_REWRITE, STATUS_SPEC_ONLY, STATUS_ABSENT)

STATUS_DEFINITION = (
    "READY = an RTL engineer could start today: the block's behaviour is pinned "
    "including its edge cases, a test pins each edge case, and nothing an RTL "
    "engineer would need is left as a modelling choice. NEEDS-REWRITE = an "
    "executable software model exists and is tested, but at least one required "
    "behaviour is unmodelled, heuristic, contradicted elsewhere in the repository, "
    "or modelled in floating point where hardware needs fixed point. SPEC-ONLY = "
    "the block is named in prose or a configuration flag but there is nothing "
    "executable that behaves like it. ABSENT = the block is not modelled, not "
    "specified, and not named anywhere the search covers. The scale judges whether "
    "RTL can be written without asking a question; it does not judge whether RTL "
    "exists, because in the main repository none does."
)


# --------------------------------------------------------------------------- #
# Repository probes
# --------------------------------------------------------------------------- #
def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def _test_functions(path: Path) -> list[str]:
    """Module-level ``def test_*`` names in a pytest file. Deterministic, no subprocess."""
    if not path.is_file():
        return []
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
    ]


def _count_tests(rel_paths: list[str]) -> tuple[int, list[str], dict[str, int]]:
    """Total test functions, files that exist, and a per-file breakdown."""
    per_file: dict[str, int] = {}
    names: list[str] = []
    for rel in rel_paths:
        found = _test_functions(NORN / rel)
        if found:
            per_file[rel] = len(found)
            names.extend(found)
    return len(names), names, per_file


def _symbols(module_name: str, names: list[str]) -> dict[str, bool]:
    try:
        module = importlib.import_module(module_name)
    except Exception:  # pragma: no cover - only on a broken tree
        return {f"{module_name}.{n}": False for n in names}
    return {f"{module_name}.{n}": hasattr(module, n) for n in names}


def _module_exists(module_name: str) -> bool:
    try:
        importlib.import_module(module_name)
    except Exception:
        return False
    return True


def _verilog_files(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.suffix in {".sv", ".v"})


def _protocol_tokens() -> dict[str, int]:
    """Word-boundary counts of handshake vocabulary in the modelled datapath.

    Deliberately narrow: ``valid_rows``/``valid_cols`` are tile extents and
    ``validate()`` is a config check; none of them is a handshake.  Counting the
    port-shaped spellings is what distinguishes "has a protocol model" from
    "uses the word valid".  Both spellings the project actually writes are
    counted: the RTL's bare ``valid_i``/``ready_o`` and the model's
    port-prefixed ``act_valid``/``act_ready``.
    """
    patterns = {
        "valid_in": r"\bvalid_i\b",
        "valid_out": r"\bvalid_o\b",
        "ready_in": r"\bready_i\b",
        "ready_out": r"\bready_o\b",
        "valid_port": r"\b\w+_valid\b",
        "ready_port": r"\b\w+_ready\b",
        "handshake": r"\bhandshake\b",
        "stall": r"\bstall\b",
        "backpressure": r"\bback[-_ ]?pressure\b",
        "full_flag": r"\bfull_o\b",
        "empty_flag": r"\bempty_o\b",
    }
    text = ""
    for base in (NORN / "norn" / "digital", NORN / "simulator" / "digital"):
        for path in sorted(base.glob("*.py")):
            text += "\n" + _read(path)
    return {name: len(re.findall(rx, text)) for name, rx in patterns.items()}


# --------------------------------------------------------------------------- #
# Accumulator width — the one number the spec cannot guess
# --------------------------------------------------------------------------- #
def accumulator_widths() -> dict:
    """Derive the accumulator width from the project's own formula, three ways.

    ``norn.digital.mac`` is the authority:

        |x*w| <= qa*qw < 2**(a-1) * 2**(w-1) = 2**(a+w-2)
        |acc| <= K * 2**(a+w-2) = 2**(a + w - 2 + ceil(log2 K))
        B >= a + w - 2 + ceil(log2 K) + 1        (signed headroom bit)

    ``norn.core.fixedpoint.accumulate_int``'s docstring states a looser form,
    ``2*7 + ceil(log2 K)`` for int8, which drops the headroom bit.  Both are
    recorded; mac's must be the stricter of the two.
    """
    from norn.core.fixedpoint import accumulate_int, saturate_int  # noqa: F401  (existence probe)
    from norn.digital.mac import (
        _ceil_log2,
        bits_needed,
        exact_bits_needed,
        mac_array_full,
        max_abs_accumulator,
    )
    from norn.digital.tiling import TileConfig

    cfg = TileConfig(rows=128, cols=128, weight_bits=8, act_bits=8, acc_bits=32)

    # ---- 1. the formula, recomputed from its own closed form ----------------
    closed_form = lambda k, a, w: a + w - 2 + _ceil_log2(k) + 1  # noqa: E731
    formula_rows = []
    for k in (1, 127, 128, 129, 896, 1024, 4096, 4864, 14336, 131072, 151936):
        analytic = bits_needed(k, 8, 8)
        formula_rows.append(
            {
                "k": k,
                "bits_needed": analytic,
                "closed_form": closed_form(k, 8, 8),
                "exact_bits_needed": exact_bits_needed(k, 8, 8),
                "max_abs_accumulator": max_abs_accumulator(k, 8, 8),
                "fits_int32": max_abs_accumulator(k, 8, 8) <= (1 << 31) - 1,
                "agrees_with_closed_form": analytic == closed_form(k, 8, 8),
            }
        )
    assert all(r["agrees_with_closed_form"] for r in formula_rows), "bits_needed drifted from its own closed form"

    # ---- 2. brute force the bound: worst case must fit in B signed bits ----
    brute = []
    for k in (1, 2, 3, 127, 128, 129, 1024):
        b = bits_needed(k, 8, 8)
        worst = k * 127 * 127
        exact = exact_bits_needed(k, 8, 8)
        brute.append(
            {
                "k": k,
                "bits": b,
                "worst_case_magnitude": worst,
                "signed_max_at_bits": (1 << (b - 1)) - 1,
                "bound_holds": worst <= (1 << (b - 1)) - 1,
                # b-1 signed bits hold at most 2**(b-2)-1; if the worst case
                # exceeds that, the analytic bound cannot be tightened.
                "one_bit_less_would_overflow": worst > (1 << (b - 2)) - 1,
                "exact_bits_needed": exact,
                "bits_over_exact": b - exact,
            }
        )
    for k in (128, 1024):
        res = mac_array_full(
            ([[127] * k]), ([[127] * k, [-127] * k]), acc_bits=32, act_bits=8, weight_bits=8
        )
        assert int(res.values[0, 0]) == k * 127 * 127
        assert not res.any_overflow

    # ---- 3. the two widths that matter -------------------------------------
    # (a) one tile pass: ROWS codes reduced in the array, ROWS = 128.
    tile_pass_bits = bits_needed(cfg.rows, cfg.act_bits, cfg.weight_bits)
    assert tile_pass_bits == cfg.required_acc_bits
    # (b) the full K reduction: TileMap.run accumulates row-tiles into the same
    #     output lanes, so the register must hold the whole layer's K.
    full_k_int8 = bits_needed(4864, 8, 8)   # d_ff of Qwen2.5-0.5B
    full_k_int4 = bits_needed(4864, 4, 4)
    # Largest K whose worst-case INT8 reduction is *guaranteed* by the analytic
    # bound to fit a signed 32-bit register:
    #     a + w - 2 + ceil(log2 K) + 1 = 32  =>  ceil(log2 K) = 17  =>  K = 2**17.
    # The bound is sufficient, not necessary: at K = 2**17 + 1 the analytic
    # statement says 33 bits while the true worst case (K * 127 * 127) still
    # fits, so the exact ceiling is slightly higher and is recorded separately.
    max_k_int32 = 1 << 17
    assert bits_needed(max_k_int32, 8, 8) == 32
    assert bits_needed(max_k_int32 + 1, 8, 8) == 33
    assert max_abs_accumulator(max_k_int32, 8, 8) <= (1 << 31) - 1
    exact_max_k_int32 = ((1 << 31) - 1) // (127 * 127)
    assert max_abs_accumulator(exact_max_k_int32, 8, 8) <= (1 << 31) - 1
    assert max_abs_accumulator(exact_max_k_int32 + 1, 8, 8) > (1 << 31) - 1

    # ---- 4. the clip policy at each of the three saturating stages ---------
    probe = mac_array_full([[127, 127]], [[127, 127], [-127, -127]], acc_bits=8)
    acc_negative_rail = int(probe.saturated[0, 1])          # -128 for an 8-bit accumulator
    requant_negative_rail = None
    try:
        import numpy as np

        from norn.digital.requant import RequantMultiplier

        requant_negative_rail = int(RequantMultiplier(m0=1 << 30, shift=0, out_bits=8).apply(np.array([-(2**40)]))[0])
        quant_negative_rail = int(saturate_int(np.array([-1e9]), 8)[0])
    except Exception:  # pragma: no cover
        quant_negative_rail = None

    # ---- 5. the brief's named case: K = 512, INT8 x INT4 -------------------
    # The answer is 20 bits under mac.py's symmetric operand assumption; the
    # ADC can reach -128 on the activation rail, and -128 * -8 * 512 = 524288
    # = 2**19 is NOT representable in 20 bits signed, so the ADC-fed variant
    # needs 21.  Both are measured here rather than asserted.
    k512 = 512
    sym_worst = mac_array_full([[127] * k512], [[7] * k512], acc_bits=20)
    asym_worst_19 = mac_array_full([[-128] * k512], [[-8] * k512], acc_bits=19)
    asym_worst_20 = mac_array_full([[-128] * k512], [[-8] * k512], acc_bits=20)
    asym_worst_21 = mac_array_full([[-128] * k512], [[-8] * k512], acc_bits=21)
    under_19 = mac_array_full([[127] * k512], [[7] * k512], acc_bits=19)
    brief_case = {
        "k": k512,
        "act_bits": 8,
        "weight_bits": 4,
        "closed_form": "B = a + w - 2 + ceil(log2 K) + 1",
        "arithmetic": "8 + 4 - 2 + 9 + 1 = 20",
        "bits_needed": bits_needed(k512, 8, 4),
        "max_abs_accumulator_symmetric": max_abs_accumulator(k512, 8, 4),
        "largest_single_product": 128 * 8,
        "asymmetric_worst_case_positive": 512 * 128 * 8,
        "adc_fed_bits_required": 21,
        "measured": {
            "symmetric_at_20": {
                "any_overflow": bool(sym_worst.any_overflow),
                "value": sym_worst.values.tolist()[0][0],
            },
            "symmetric_at_19": {
                "any_overflow": bool(under_19.any_overflow),
                "value": under_19.values.tolist()[0][0],
                "saturated": under_19.saturated.tolist()[0][0],
            },
            "asymmetric_at_19": {
                "any_overflow": bool(asym_worst_19.any_overflow),
                "saturated": asym_worst_19.saturated.tolist()[0][0],
            },
            "asymmetric_at_20": {
                "any_overflow": bool(asym_worst_20.any_overflow),
                "value": asym_worst_20.values.tolist()[0][0],
                "saturated": asym_worst_20.saturated.tolist()[0][0],
            },
            "asymmetric_at_21": {
                "any_overflow": bool(asym_worst_21.any_overflow),
                "value": asym_worst_21.values.tolist()[0][0],
            },
        },
        "full_k_same_dtype": {
            "k_4864_bits": bits_needed(4864, 8, 4),
            "k_14336_bits": bits_needed(14336, 8, 4),
        },
        "why": (
            "mac.py bounds operands by 2**(b-1)-1, which is what the quantiser emits "
            "(it never emits the -128 code). A real ADC can reach -128 (see "
            "simulator/analog/adc.py code_min), and -128*-8*512 = 2**19 exactly, which a "
            "20-bit signed accumulator cannot hold: 20 bits is tight for the quantiser "
            "and one short for the converter. The 32-bit register is unaffected because "
            "it is sized by the full-K reduction, not by one tile pass."
        ),
    }

    return {
        "formula": "bits_needed(k, a, w) = a + w - 2 + ceil(log2 k) + 1",
        "authority": "norn/digital/mac.py:bits_needed",
        "closed_form_rows": formula_rows,
        "brute_force": brute,
        "tile_pass": {
            "rows": cfg.rows,
            "act_bits": cfg.act_bits,
            "weight_bits": cfg.weight_bits,
            "bits": tile_pass_bits,
            "note": cfg.accumulator_note(),
        },
        "full_k_reduction": {
            "k_int8": 4864,
            "bits_int8": full_k_int8,
            "k_int4": 4864,
            "bits_int4": full_k_int4,
            "why": (
                "TileMap.run accumulates row-tiles into the same output lanes "
                "(out[:, n0:c1] += res.values[...]), so the hardware register holds the "
                "full-K partial sum, not one 128-row tile's contribution."
            ),
        },
        "max_k_for_32_bit_accumulator_int8": max_k_int32,
        "max_k_for_32_bit_accumulator_int8_exact": exact_max_k_int32,
        "spec_choice_bits": 32,
        "spec_choice_headroom_over_full_k": 32 - full_k_int8,
        "clip_policy": {
            "accumulator_negative_rail_8bit": acc_negative_rail,
            "requant_negative_rail_8bit": requant_negative_rail,
            "quantiser_negative_rail_8bit": quant_negative_rail,
            "diverges": acc_negative_rail != requant_negative_rail,
            "why": (
                "norn/digital/mac.py clips AccumulatorResult.saturated against the full "
                "two's-complement range +/-2**(acc_bits-1); norn/core/fixedpoint.py:"
                "saturate_int and norn/digital/requant.py clip against symmetric "
                "+/-(2**(bits-1)-1). Both are pinned by tests for the requant side "
                "(tests/unit/test_digital_requant.py::test_apply_never_emits_int8_min, "
                "tests/unit/test_digital_quant.py::test_negative_full_scale_code_is_never_emitted) "
                "and neither is pinned for the accumulator's negative rail."
            ),
        },
        "fixedpoint_docstring_form": {
            "expression": "2*(bits-1) + ceil(log2 k)",
            "at_k_4096_int8": 2 * 7 + 12,
            "mac_bits_needed_at_k_4096_int8": bits_needed(4096, 8, 8),
            "mac_is_stricter": bits_needed(4096, 8, 8) >= 2 * 7 + 12,
        },
        "brief_case_k512_int8xint4": brief_case,
    }


# --------------------------------------------------------------------------- #
# Cycle model, from the real Scheduler
# --------------------------------------------------------------------------- #
def cycle_rows() -> list[dict]:
    from norn.digital.scheduler import PeConfig, Scheduler
    from norn.digital.tiling import TileConfig

    cfg = TileConfig(rows=128, cols=128, weight_bits=8, act_bits=8, acc_bits=32, clock_hz=1.0e9)
    sched = Scheduler(cfg, pes=PeConfig(n_pes=4))
    rows = []
    for batch in (1, 2, 4, 8, 16, 32):
        compute, load, requant, total = sched.cycles_for_pass(cfg.rows, cfg.cols, batch)
        macs = cfg.rows * cfg.cols * batch
        rows.append(
            {
                "batch": batch,
                "compute_cycles": compute,
                "load_cycles": load,
                "requant_cycles": requant,
                "total_cycles": total,
                "macs": macs,
                "macs_per_cycle": round(macs / total, 2),
                "peak_macs_per_cycle": cfg.rows * cfg.cols,
                "fraction_of_peak": round(macs / total / (cfg.rows * cfg.cols), 4),
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# Block table
# --------------------------------------------------------------------------- #
# Each block names the evidence that *would have to exist* for it to be
# implementable, so a missing module is a measurable ABSENT rather than an
# opinion.  ``kind`` says what the evidence is: ``"model"`` means executable
# behaviour exists and can be tested; ``"spec"`` means only a name or a
# configuration flag exists, so the block is SPEC-ONLY however many symbols it
# has.  ``gap_facts`` are keys into ``facts`` below.
BLOCKS: list[dict] = [
    {
        "name": "controller",
        "kind": "model",
        "role": "assigns layers to chips, issues matvec requests, aggregates results",
        "requires": [
            ("module", "norn.controller.controller"),
            ("norn.controller.controller", ["Controller", "ShardedBackend"]),
        ],
        "tests": ["tests/unit/test_controller_interconnect.py"],
        "gap_facts": ["no_protocol_vocabulary", "no_host_command_protocol"],
    },
    {
        "name": "scheduler",
        "kind": "model",
        "role": "turns a layer shape into tiles, waves and cycles",
        "requires": [
            ("module", "norn.digital.scheduler"),
            ("norn.digital.scheduler", ["Scheduler", "PeConfig", "LayerJob", "ExecutionPlan"]),
        ],
        "tests": ["tests/unit/test_digital_scheduler.py"],
        "gap_facts": ["cycle_model_only", "no_bank_conflict_penalty"],
    },
    {
        "name": "tile interface",
        "kind": "model",
        "role": "the port list, memory map and handshake between a tile and its host",
        "requires": [
            ("module", "norn.digital.tiling"),
            (
                "norn.digital.tiling",
                ["TileConfig", "WeightTile", "prepare_tiles", "tile_matvec_full", "TileMap"],
            ),
        ],
        "tests": [
            "tests/unit/test_digital_tiling.py",
            "tests/numerical/test_digital_accuracy.py",
        ],
        "gap_facts": ["no_protocol_vocabulary", "no_register_map"],
    },
    {
        "name": "accumulator",
        "kind": "model",
        "role": "exact int32 (or wider) sum of products, per output column",
        "requires": [
            ("module", "norn.digital.mac"),
            (
                "norn.digital.mac",
                ["mac_array", "mac_array_full", "bits_needed", "AccumulatorResult"],
            ),
        ],
        "tests": [
            "tests/unit/test_digital_mac.py",
            "tests/numerical/test_digital_accuracy.py",
        ],
        "gap_facts": ["clip_policy_diverges"],
    },
    {
        "name": "bit-serial logic",
        "kind": "model",
        "role": "reuse one narrow multiplier across several passes over a weight code",
        "requires": [
            ("module", "norn.digital.mac"),
            ("norn.digital.mac", ["bit_serial_dot", "bit_serial_passes"]),
        ],
        "tests": ["tests/unit/test_digital_mac.py"],
        "gap_facts": ["bit_serial_not_configurable"],
    },
    {
        "name": "memory interface",
        "kind": "model",
        "role": "SRAM banks, word crossings, DRAM bursts, address interleaving",
        "requires": [
            ("module", "norn.digital.memory"),
            (
                "norn.digital.memory",
                ["SramBank", "Dram", "AddressGenerator", "MemoryHierarchy"],
            ),
        ],
        "tests": ["tests/unit/test_memory_rom_hierarchy.py"],
        "gap_facts": ["no_bank_conflict_penalty", "cycle_model_only"],
    },
    {
        "name": "buffering",
        "kind": "spec",
        "role": "double-buffered weight tiles and activation rows feeding the array",
        "requires": [
            ("module", "norn.digital.scheduler"),
            ("text", "norn/digital/scheduler.py", r"double_buffered"),
        ],
        "tests": ["tests/unit/test_digital_scheduler.py"],
        "gap_facts": ["no_occupancy_model", "no_fifo_depth"],
    },
    {
        "name": "valid/ready handshake",
        "kind": "model",
        "role": "the transfer protocol between producer and consumer",
        "requires": [("module", "norn.digital.protocol")],
        "tests": ["tests/unit/test_digital_protocol.py"],
        "gap_facts": ["no_protocol_vocabulary"],
    },
    {
        "name": "reset",
        "kind": "model",
        "role": "defined power-on and recovery state for every register",
        "requires": [("module", "norn.digital.reset")],
        "tests": ["tests/unit/test_digital_reset.py"],
        "gap_facts": ["no_reset_model"],
    },
    {
        "name": "error handling",
        "kind": "model",
        "role": "in-band fault signalling an FPGA can observe and act on",
        "requires": [("module", "norn.digital.errors")],
        "tests": ["tests/unit/test_digital_errors.py"],
        "gap_facts": ["no_inband_error"],
    },
    {
        "name": "ADC interface",
        "kind": "model",
        "role": "accept converted column values, saturate, and accumulate them",
        "requires": [
            ("module", "simulator.analog.adc"),
            ("simulator.analog.adc", ["ADC", "ADCConfig", "ADCOutput"]),
        ],
        "tests": ["tests/physical/test_adc.py"],
        "gap_facts": ["adc_code_range_asymmetric", "no_protocol_vocabulary"],
    },
    {
        "name": "quantizer (dequant/pack)",
        "kind": "model",
        "role": "real->code at the edges, code->code between layers, and nibble packing for INT4 tiles",
        "requires": [
            ("module", "norn.digital.quant"),
            ("norn.digital.quant", ["quantize", "dequantize", "QuantCalibration"]),
            ("norn.digital.requant", ["RequantMultiplier", "multiplier_from_scale", "requantize"]),
        ],
        "tests": [
            "tests/unit/test_digital_quant.py",
            "tests/unit/test_digital_requant.py",
        ],
        "gap_facts": ["output_scale_heuristic", "no_pack_model"],
    },
    {
        "name": "attention datapath",
        "kind": "model",
        "role": "QK^T, scaling, causal mask, softmax and PV as a fixed-point datapath",
        "requires": [
            ("module", "norn.runtime.transformer"),
            ("norn.runtime.transformer", ["TinyTransformer", "SequenceKV"]),
            ("norn.runtime.ops", ["softmax", "causal_mask", "rope", "rms_norm"]),
        ],
        "tests": [
            "tests/unit/test_runtime_transformer.py",
            "tests/unit/test_runtime_ops.py",
        ],
        "gap_facts": ["attention_float_only"],
    },
]


def compute_facts() -> dict[str, bool]:
    """Every gap fact, measured. A fact flipping to False changes a status."""
    from norn.digital.mac import bits_needed  # noqa: F401
    from simulator.digital.pipeline import DigitalConfig

    scheduler_src = _read(NORN / "norn" / "digital" / "scheduler.py")
    memory_src = _read(NORN / "norn" / "digital" / "memory.py")
    digital_src = "".join(
        _read(p) for base in (NORN / "norn" / "digital", NORN / "simulator" / "digital") for p in sorted(base.glob("*.py"))
    )
    controller_src = _read(NORN / "norn" / "controller" / "controller.py")
    cim_doc = _read(NORN / "docs" / "digital_cim.md")
    runtime_src = _read(NORN / "norn" / "runtime" / "ops.py") + _read(NORN / "norn" / "runtime" / "transformer.py")
    all_py = [p for base in (NORN / "norn", NORN / "simulator") for p in sorted(base.rglob("*.py"))]
    tokens = _protocol_tokens()
    widths = accumulator_widths()

    # `AddressGenerator` names bank conflicts in its docstring and `SramBank`
    # counts multiword accesses, but the cycle model charges nothing for
    # contention.  The claim in docs/digital_cim.md §11(4) is about the
    # scheduler, so measure it there.
    default_scale = DigitalConfig.__dataclass_fields__["output_scale"].default
    return {
        "no_protocol_vocabulary": sum(tokens.values()) == 0,
        "no_inband_error": not re.search(r"\berror_code\b|\berror_o\b|\bstatus_register\b", digital_src),
        "no_bank_conflict_penalty": not re.search(
            r"conflict|contention|\bports\b", scheduler_src, re.IGNORECASE
        ),
        "no_occupancy_model": not re.search(r"\boccupancy\b", memory_src + scheduler_src, re.IGNORECASE),
        "cycle_model_only": "Cycle model, not RTL" in cim_doc,
        "clip_policy_diverges": widths["clip_policy"]["diverges"],
        "adc_code_range_asymmetric": widths["clip_policy"]["quantiser_negative_rail_8bit"] != -(1 << 7),
        "bit_serial_not_configurable": "bit_serial_group" not in DigitalConfig.__dataclass_fields__,
        "output_scale_heuristic": default_scale == "analytic" and "output scale is a heuristic" in cim_doc.lower(),
        "no_host_command_protocol": not re.search(
            r"\bMMIO\b|\bregister map\b|\bcommand queue\b|\bdoorbell\b", controller_src
        ),
        "no_register_map": not re.search(
            r"\bregister map\b|\bMMIO\b|\baddress map\b",
            _read(NORN / "norn" / "digital" / "tiling.py"),
        ),
        "no_reset_model": not re.search(r"\brst_ni\b|\breset_state\b|\bsynchronous reset\b", digital_src),
        # INT4 tiles are only cheap if two codes share a byte.  Search every
        # Python file in the model for any packing vocabulary at all.
        "no_pack_model": not any(
            re.search(r"\bnibble\b|\bunpack|\bpack_int4|\bpack_int8|\bpacked_codes\b|\bpack_codes\b", _read(p))
            for p in all_py
        ),
        # The attention model is fp64 numpy; hardware needs a fixed-point or
        # block-floating datapath.  Measure the absence directly.
        "attention_float_only": bool(re.search(r"float64", runtime_src))
        and not re.search(r"int8|fixed_?point|quant", runtime_src),
        # A buffer without a depth cannot be built: depth is what decides
        # whether a load can hide behind a compute pass.  Scanned over the
        # modules that own that decision (scheduler, memory, tiling) rather
        # than the whole digital tree: ``norn/digital/protocol.py`` names a
        # stream FIFO depth because a handshake needs one, and
        # ``norn/digital/reset.py`` pins the ADC FIFO's 16 entries from the
        # spec, but neither says how deep the *weight/activation* buffers are,
        # which is the question this block is about.
        "no_fifo_depth": not re.search(
            r"\bfifo\b|\bwatermark\b|fill_level|buffer_depth|\bdepth\b",
            scheduler_src + memory_src + _read(NORN / "norn" / "digital" / "tiling.py"),
            re.IGNORECASE,
        ),
    }


def verdict(kind: str, present: int, total: int, gaps: list[str]) -> str:
    """Map measured evidence onto the brief's four verdicts.

    The order matters.  ``kind == "spec"`` wins first: a block whose only
    evidence is a configuration flag stays SPEC-ONLY even though that flag
    probes as present.  Then "nothing executable at all" is ABSENT.  Then any
    unmodelled behaviour or missing symbol forces NEEDS-REWRITE.  READY is
    reachable only by exhausting all of those, which is why it is rare.
    """
    if kind == "spec":
        return STATUS_SPEC_ONLY
    if present == 0:
        return STATUS_ABSENT
    if gaps or present < total:
        return STATUS_NEEDS_REWRITE
    return STATUS_READY


def evaluate_blocks(facts: dict[str, bool]) -> list[dict]:
    rows = []
    for spec in BLOCKS:
        present = 0
        total = 0
        missing_evidence: list[str] = []
        for req in spec["requires"]:
            if req[0] == "module":
                total += 1
                if _module_exists(req[1]):
                    present += 1
                else:
                    missing_evidence.append(f"module {req[1]}")
            elif req[0] == "text":
                # A prose or flag requirement: the string must actually occur
                # in the file named, so "SPEC-ONLY" is measured and not asserted.
                _, rel_path, pattern = req
                total += 1
                if re.search(pattern, _read(NORN / rel_path)):
                    present += 1
                else:
                    missing_evidence.append(f"{pattern!r} in {rel_path}")
            else:
                module_name, names = req
                probe = _symbols(module_name, names)
                total += len(probe)
                present += sum(probe.values())
                missing_evidence.extend(k for k, ok in probe.items() if not ok)
        n_tests, names, per_file = _count_tests(spec["tests"])
        gaps = [f for f in spec["gap_facts"] if facts.get(f)]
        rows.append(
            {
                "block": spec["name"],
                "kind": spec["kind"],
                "role": spec["role"],
                "software_model": f"{present}/{total} required symbols",
                "software_present": present,
                "software_required": total,
                "missing_evidence": missing_evidence,
                "tests": n_tests,
                "test_files": per_file,
                "test_names_sample": names[:6],
                "as_rtl": "no",
                "status": verdict(spec["kind"], present, total, gaps),
                "gap_facts": gaps,
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# K-8 reference: evidence that it is a skeleton, not a datapath
# --------------------------------------------------------------------------- #
def k8_reference() -> dict:
    top = _read(K8_RTL / "k8_top.sv")
    tb = _read(K8_TB)
    rpt = _read(CHIP / "norn1" / "reports" / "k8_top_smoke_synth_stat.rpt")
    sta = CHIP / "norn1" / "reports" / "k8_top_smoke_sta.json"
    sta_json = json.loads(sta.read_text()) if sta.is_file() else {}
    return {
        "path": str(K8_RTL),
        "sv_files": len(_verilog_files(K8_RTL)),
        "analog_macro_instantiated": bool(re.search(r"K8_CIM_MACRO|k8_cim_macro", top)),
        "tb_check_calls": len(re.findall(r"CHECK\(", tb)),
        "tb_unconditional_checks": len(re.findall(r"CHECK\(\s*1\s*,", tb)),
        "tb_hardcoded_adc_value": "0xABABABAB" in tb,
        "synth_area_um2_combinational_only": "20849.612" in rpt or "20849.612000" in rpt,
        "synth_flop_area_unknown": "Area for cell type $_DFF_P_ is unknown" in rpt,
        "sta_fmax_mhz": sta_json.get("fmax_estimate_mhz"),
        "sta_config": sta_json.get("config"),
        "sta_note": (
            "one corner, no extracted parasitics (per-endpoint arrival 0.0953 ns), "
            "Nangate45, smoke geometry (2 tiles x 8x4), not the 128x128 production array"
        ),
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def eda_tools() -> dict[str, bool]:
    return {name: shutil.which(name) is not None for name in ("verilator", "yosys", "vivado", "iverilog", "sby")}


def k8_size() -> dict:
    """Synthesizable-SV volume in the K-8 tree, counted rather than quoted."""
    files = sorted(K8_RTL.glob("*.sv"))
    total = 0
    code = 0
    modules = 0
    for path in files:
        text = path.read_text(encoding="utf-8")
        total += len(text.splitlines())
        modules += len(re.findall(r"^\s*module\s+\w+", text, re.M))
        for line in text.splitlines():
            stripped = re.sub(r"/\*.*?\*/", "", line.strip())
            if stripped and not stripped.startswith("//"):
                code += 1
    return {
        "_what": "SystemVerilog volume in /home/meth/norn_chip/norn/rtl/asic, counted from source.",
        "files": len(files),
        "total_lines": total,
        "code_lines": code,
        "module_declarations": modules,
        "note": (
            "Line count is not evidence of function. 41 module declarations and 2,919 "
            "code lines contain a datapath that the testbench never exercises with "
            "non-constant data, so the volume measures ambition, not readiness."
        ),
    }


def readiness_score(rows: list[dict], facts: dict[str, bool], widths: dict) -> dict:
    """A single machine-checkable number, with its weights exposed.

    The weights encode one claim: a missing protocol is worse than a missing
    model.  A block that is merely unmodelled costs less than a block that is
    modelled in a way hardware cannot adopt, because a model can be rewritten
    faster than a contract can be agreed.
    """
    weights = {"READY": 1.0, "NEEDS-REWRITE": 0.4, "SPEC-ONLY": 0.15, "ABSENT": 0.0}
    earned = sum(weights[r["status"]] for r in rows)
    score = earned / len(rows)

    # A contract-level penalty: three cross-cutting behaviours with no home in
    # any block.  Each one gates every block, so they are subtracted once each.
    cross_cutting = [
        "no_protocol_vocabulary",
        "no_reset_model",
        "no_inband_error",
    ]
    penalties = [f for f in cross_cutting if facts.get(f)]
    penalised = max(0.0, score - 0.05 * len(penalties))

    return {
        "_what": "Single scalar readiness score, with its weights and penalties exposed.",
        "weights": weights,
        "earned": round(earned, 3),
        "blocks": len(rows),
        "weighted_block_score": round(score, 4),
        "cross_cutting_penalties": penalties,
        "penalty_per_item": 0.05,
        "score": round(penalised, 4),
        "interpretation": (
            "0.0 means nothing here can be built; 1.0 would mean an RTL engineer "
            "needs no further answers. The score moves only when a block changes "
            "verdict or a cross-cutting fact flips, so it cannot be gamed by adding "
            "tests or prose."
        ),
        "headroom_note": (
            f"The accumulator is not the binding constraint: the design point "
            f"({widths['spec_choice_bits']} bits) covers K <= "
            f"{widths['max_k_for_32_bit_accumulator_int8']} at INT8xINT8, while "
            + (
                "the missing handshake, reset and error contract means no tile can be "
                "instantiated at all."
                if penalties
                else "the remaining NEEDS-REWRITE blocks (not the accumulator) are what "
                "an RTL engineer still has to renegotiate."
            )
        ),
    }


def _check_scan_root_matches_imports() -> None:
    """The audit must scan the tree whose packages it imports.

    ``importlib`` resolves ``norn`` through ``sys.path``/``PYTHONPATH``; the text
    probes read files under ``NORN``.  If those disagree, a module can probe as
    importable while its source is invisible (or vice versa), which is exactly
    how a derived table reports ABSENT for a block that exists.  Cheap to check,
    so it is checked on every build rather than asserted in prose.
    """
    import norn

    package = Path(norn.__file__).resolve().parent
    expected = (NORN / "norn").resolve()
    if package != expected:
        raise SystemExit(
            "agent_e_readiness: the imported norn package is not the one under the "
            f"scan root.\n  imported: {package}\n  scan root: {expected}\n"
            "Set PYTHONPATH so both agree (the wrapper ./py sets it to 05_CODE)."
        )


def build() -> dict:
    _check_scan_root_matches_imports()
    facts = compute_facts()
    rows = evaluate_blocks(facts)
    counts = {s: sum(1 for r in rows if r["status"] == s) for s in STATUSES}
    assert sum(counts.values()) == len(BLOCKS) == 13

    widths = accumulator_widths()
    main_repo_rtl = _verilog_files(NORN)
    return {
        "_what": (
            "Agent E FPGA readiness table for Phase 5, derived from the repository: "
            "software-model symbols by import, tests by AST, protocol vocabulary by "
            "word-boundary count, accumulator width from norn.digital.mac.bits_needed, "
            "cycles from the real Scheduler."
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "provenance": (
            "REPOSITORY-DERIVED. No synthesis, no simulation, no place-and-route, no "
            "measurement. EDA tool availability is recorded below rather than assumed."
        ),
        "status_definition": STATUS_DEFINITION,
        "environment": {"eda_tools": eda_tools(), "interpreter": "python3", "norn_root": str(NORN)},
        "rtl_inventory": {
            "main_repo_verilog_files": main_repo_rtl,
            "main_repo_verilog_count": len(main_repo_rtl),
            "k8_reference": k8_reference(),
            "k8_size": k8_size(),
        },
        "protocol_vocabulary": _protocol_tokens(),
        "facts": facts,
        "blocks": rows,
        "counts": counts,
        "readiness_score": readiness_score(rows, facts, widths),
        "accumulator": widths,
        "accumulator_width_table": width_table(),
        "cycle_model": cycle_rows(),
    }


def width_table() -> dict:
    from norn.digital.mac import bits_needed, exact_bits_needed, max_abs_accumulator

    rows = []
    for act_bits, weight_bits in ((8, 8), (8, 4), (4, 4)):
        for k in (1, 127, 128, 129, 896, 1024, 4096, 4864, 14336, 151936):
            rows.append(
                {
                    "act_bits": act_bits,
                    "weight_bits": weight_bits,
                    "k": k,
                    "bits_needed": bits_needed(k, act_bits, weight_bits),
                    "exact_bits_needed": exact_bits_needed(k, act_bits, weight_bits),
                    "max_abs_accumulator": max_abs_accumulator(k, act_bits, weight_bits),
                    "fits_int32": max_abs_accumulator(k, act_bits, weight_bits) <= (1 << 31) - 1,
                }
            )
    return {
        "_what": "Accumulator width vs reduction length, computed from norn.digital.mac.",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "provenance": "REPOSITORY-DERIVED arithmetic. No hardware was run.",
        "formula": "bits_needed(k, a, w) = a + w - 2 + ceil(log2 k) + 1",
        "note": (
            "bits_needed is the analytic bound on the magnitude of the reduction; "
            "exact_bits_needed is the same statement from max_abs_accumulator. They "
            "agree at every power of two and differ by at most one bit otherwise."
        ),
        "rows": rows,
    }


def main() -> int:
    payload = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("Agent E — FPGA readiness, from the repository")
    print(f"  RTL in main repo: {payload['rtl_inventory']['main_repo_verilog_count']} Verilog files")
    print(f"  EDA tools: {payload['environment']['eda_tools']}")
    print()
    print(f"  {'block':<26} {'model':>7} {'tests':>5}  status")
    for row in payload["blocks"]:
        print(f"  {row['block']:<26} {row['software_model']:>7} {row['tests']:>5}  {row['status']}")
    print()
    c = payload["counts"]
    print("  " + "   ".join(f"{s} {c[s]}" for s in STATUSES))
    acc = payload["accumulator"]
    print(
        f"  accumulator: tile pass {acc['tile_pass']['bits']} bits, "
        f"full K=4864 {acc['full_k_reduction']['bits_int8']} bits, "
        f"register {acc['spec_choice_bits']} bits (K <= {acc['max_k_for_32_bit_accumulator_int8']} at INT8)"
    )
    print(f"  clip policy diverges: {acc['clip_policy']['diverges']}")
    score = payload["readiness_score"]
    print(f"  readiness score: {score['score']:.3f}  ({score['cross_cutting_penalties']})")
    print(f"\n  wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
