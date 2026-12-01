"""The readiness script's own claims, asserted.

This does not test that the readiness *numbers* are right — several of them are
judgements about what an RTL engineer would need.  It tests that the script's
claims are *derived* rather than asserted: that every table cell traces to a
file or an object in the repository, and that the load-bearing arithmetic (the
accumulator width, the clip policy, the K-8 brokenness) is recomputed here
independently of the script, so a later edit cannot quietly flip a conclusion.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve()
PHASE5 = HERE.parents[2]
# The tree the script scans is the tree that contains it (``05_CODE``), not a
# separate checkout.  These tests read the same files the script reads, so a
# disagreement here is a real disagreement in the audit.
NORN = PHASE5.parent
SCRIPT = PHASE5 / "scripts" / "phase5" / "agent_e_readiness.py"
SNAPSHOT = PHASE5 / "raw_data" / "phase5" / "e_readiness.json"
K8_RTL = Path("/home/meth/norn_chip/norn/rtl/asic")
K8_TB = Path("/home/meth/norn_chip/norn/tb/asic/tb_k8_top.cpp")

if not SCRIPT.is_file():
    pytest.skip(f"missing {SCRIPT}", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("agent_e_readiness", SCRIPT)
assert _spec is not None and _spec.loader is not None
agent_e = importlib.util.module_from_spec(_spec)
sys.modules["agent_e_readiness"] = agent_e
_spec.loader.exec_module(agent_e)


@pytest.fixture(scope="module")
def payload() -> dict:
    return agent_e.build()


@pytest.fixture(scope="module")
def widths() -> dict:
    return agent_e.accumulator_widths()


# --------------------------------------------------------------------------- #
# Table shape
# --------------------------------------------------------------------------- #
def test_thirteen_blocks_and_status_counts_sum(payload) -> None:
    assert len(payload["blocks"]) == 13
    assert sum(payload["counts"].values()) == 13
    assert set(payload["counts"]) == {"READY", "NEEDS-REWRITE", "SPEC-ONLY", "ABSENT"}


def test_every_status_is_one_of_the_four_declared_values(payload) -> None:
    for row in payload["blocks"]:
        assert row["status"] in {"READY", "NEEDS-REWRITE", "SPEC-ONLY", "ABSENT"}, row["block"]


def test_every_block_in_the_brief_is_present(payload) -> None:
    named = {row["block"] for row in payload["blocks"]}
    for required in (
        "controller",
        "scheduler",
        "tile interface",
        "accumulator",
        "bit-serial logic",
        "memory interface",
        "buffering",
        "valid/ready handshake",
        "reset",
        "error handling",
        "ADC interface",
        "quantizer (dequant/pack)",
        "attention datapath",
    ):
        assert required in named, required


def test_absent_blocks_have_no_software_model_and_no_tests() -> None:
    """ABSENT must mean *nothing there*, so it cannot be earned by a thin model.

    The rule is asserted on the dated pre-contract snapshot, where three blocks
    were genuinely absent; the live table is pinned separately by
    ``test_the_three_contracts_are_now_ready_and_carry_their_tests``.
    """
    snapshot = json.loads(SNAPSHOT.read_text())
    absent = [r for r in snapshot["blocks"] if r["status"] == "ABSENT"]
    assert absent, "the pre-contract snapshot loses its three ABSENT blocks"
    for row in absent:
        assert row["software_present"] == 0, row["block"]
        assert row["tests"] == 0, row["block"]
        assert row["missing_evidence"], row["block"]


def test_the_three_contracts_are_now_ready_and_carry_their_tests(payload) -> None:
    """The contracts the RTL spec requires are implemented, tested and READY.

    This is the live counterpart of the ABSENT snapshot: a block is READY only
    if every required symbol resolves, no gap fact fires, and real test
    functions exist in the files the table names.
    """
    for name, module, test_file in (
        ("valid/ready handshake", "norn.digital.protocol", "tests/unit/test_digital_protocol.py"),
        ("reset", "norn.digital.reset", "tests/unit/test_digital_reset.py"),
        ("error handling", "norn.digital.errors", "tests/unit/test_digital_errors.py"),
    ):
        row = next(r for r in payload["blocks"] if r["block"] == name)
        assert row["status"] == "READY", (name, row["status"], row["gap_facts"])
        assert row["software_present"] == row["software_required"] > 0, name
        assert not row["missing_evidence"], name
        assert not row["gap_facts"], name
        assert row["tests"] > 0, name
        assert test_file in row["test_files"], row["test_files"]
        assert importlib.util.find_spec(module) is not None, module


def test_needs_rewrite_blocks_always_name_a_gap(payload) -> None:
    """NEEDS-REWRITE is a claim of a specific defect, so it must cite one."""
    rows = [r for r in payload["blocks"] if r["status"] == "NEEDS-REWRITE"]
    assert rows
    for row in rows:
        assert row["gap_facts"] or row["missing_evidence"], row["block"]


def test_spec_only_blocks_have_a_flag_but_no_depth(payload) -> None:
    """SPEC-ONLY must be earned by evidence that is a name, not a behaviour."""
    spec = [r for r in payload["blocks"] if r["status"] == "SPEC-ONLY"]
    assert [r["block"] for r in spec] == ["buffering"]
    for row in spec:
        assert row["kind"] == "spec", row["block"]
        assert row["software_present"] == row["software_required"], row["block"]


def test_the_ready_set_is_exactly_the_three_contracts(payload) -> None:
    """No model block survives the READY test except the three port contracts.

    The admission rule is asserted directly rather than through a hard-coded
    empty set, so a block promoted to READY later must satisfy it, and a block
    demoted back to NEEDS-REWRITE must stop satisfying it.
    """
    ready = sorted(r["block"] for r in payload["blocks"] if r["status"] == "READY")
    assert ready == ["error handling", "reset", "valid/ready handshake"], ready
    for row in payload["blocks"]:
        would_be_ready = (
            row["kind"] == "model"
            and row["software_present"] == row["software_required"]
            and not row["gap_facts"]
        )
        assert would_be_ready == (row["status"] == "READY"), row["block"]


def test_test_counts_come_from_files_that_exist(payload) -> None:
    for row in payload["blocks"]:
        counted = sum(row["test_files"].values())
        assert counted == row["tests"], row["block"]
        for rel in row["test_files"]:
            assert (NORN / rel).is_file(), rel


def test_protocol_vocabulary_is_present_and_counted(payload) -> None:
    """The modelled datapath now carries handshake vocabulary, and it is counted.

    The pre-contract snapshot recorded zero hits for every spelling; that is
    still true of the snapshot.  The live tree has the contract module, so the
    derived count must be non-zero for the port-shaped spellings and the file
    must really contain them.
    """
    snapshot = json.loads(SNAPSHOT.read_text())
    assert all(v == 0 for v in snapshot["protocol_vocabulary"].values()), (
        "the dated snapshot no longer records the pre-contract state"
    )

    counts = payload["protocol_vocabulary"]
    # ``PortSpec`` builds the signal names from the port prefix at run time, so
    # the source text carries ``_valid``/``_ready`` spellings rather than the
    # RTL's bare ``valid_i``/``ready_o``.
    assert counts["valid_port"] > 0 and counts["ready_port"] > 0, counts
    assert counts["handshake"] > 0 and counts["stall"] > 0, counts
    assert counts["backpressure"] > 0, counts

    proto = (NORN / "norn" / "digital" / "protocol.py").read_text(encoding="utf-8")
    for spelling in ("_valid", "_ready", "handshake", "stall"):
        assert spelling in proto, spelling
    # The five declared ports really resolve to the RTL's 256/32-bit widths.
    from norn.digital.protocol import TILE_STREAM_PORTS

    widths = {p.name: p.data_bits for p in TILE_STREAM_PORTS}
    assert widths == {"act": 256, "w": 256, "out": 256, "adc": 256, "dbg_acc": 32}, widths
    for p in TILE_STREAM_PORTS:
        assert p.valid.startswith(p.name) and p.ready.startswith(p.name), p.name


def test_no_verilog_in_the_main_repository(payload) -> None:
    """'There is no RTL' is measured, not claimed."""
    assert payload["rtl_inventory"]["main_repo_verilog_count"] == 0
    assert payload["rtl_inventory"]["main_repo_verilog_files"] == []


def test_no_eda_tool_is_recorded_as_available_that_is_not_installed(payload) -> None:
    """The report may not claim synthesis; the environment block pins that."""
    tools = payload["environment"]["eda_tools"]
    assert set(tools) == {"verilator", "yosys", "vivado", "iverilog", "sby"}
    # Every entry is a boolean probe, not a prose claim.
    assert all(isinstance(v, bool) for v in tools.values())


# --------------------------------------------------------------------------- #
# Accumulator width — the number the spec must not guess
# --------------------------------------------------------------------------- #
def test_bits_needed_is_macs_formula_not_a_restatement(widths) -> None:
    from norn.digital.mac import _ceil_log2, bits_needed

    for row in widths["closed_form_rows"]:
        k = row["k"]
        assert row["bits_needed"] == 8 + 8 - 2 + _ceil_log2(k) + 1
        assert row["closed_form"] == row["bits_needed"]
        assert bits_needed(k, 8, 8) == row["bits_needed"]


def test_analytic_bound_is_sufficient_for_the_worst_case(widths) -> None:
    for row in widths["brute_force"]:
        assert row["bound_holds"], row
        # The analytic bound is never more than one bit looser than the exact
        # worst-case width, and where it is exact one bit fewer really overflows.
        assert 0 <= row["bits_over_exact"] <= 1, row
        if row["bits_over_exact"] == 0:
            assert row["one_bit_less_would_overflow"], row


def test_tile_pass_width_matches_tileconfig_and_its_own_note(widths) -> None:
    from norn.digital.tiling import TileConfig

    cfg = TileConfig(rows=128, cols=128, weight_bits=8, act_bits=8, acc_bits=32)
    assert cfg.required_acc_bits == 22
    assert widths["tile_pass"]["bits"] == cfg.required_acc_bits
    assert widths["tile_pass"]["note"] == cfg.accumulator_note()
    assert cfg.accumulator_note() == "bits_needed = 8 + 8 - 2 + ceil(log2 128) + 1 = 22"


def test_full_k_reduction_needs_more_than_one_tile_pass(widths) -> None:
    """A tile pass is 22 bits; the layer's K reduction is not.

    TileMap.run accumulates row-tiles into the same output lanes, so the
    register must hold the whole K.  For Qwen2.5-0.5B d_ff = 4864 that is 28.
    """
    from norn.digital.mac import bits_needed

    assert widths["full_k_reduction"]["bits_int8"] == bits_needed(4864, 8, 8) == 28
    assert widths["full_k_reduction"]["bits_int4"] == bits_needed(4864, 4, 4) == 20
    assert widths["full_k_reduction"]["bits_int8"] > widths["tile_pass"]["bits"]


def test_chosen_register_width_covers_the_full_reduction_with_headroom(widths) -> None:
    assert widths["spec_choice_bits"] == 32
    assert widths["spec_choice_headroom_over_full_k"] == 4
    assert widths["spec_choice_bits"] >= widths["full_k_reduction"]["bits_int8"]


def test_int32_ceiling_is_computed_both_ways(widths) -> None:
    from norn.digital.mac import bits_needed, max_abs_accumulator

    guaranteed = widths["max_k_for_32_bit_accumulator_int8"]
    exact = widths["max_k_for_32_bit_accumulator_int8_exact"]
    assert guaranteed == 1 << 17
    assert bits_needed(guaranteed, 8, 8) == 32
    assert bits_needed(guaranteed + 1, 8, 8) == 33
    assert max_abs_accumulator(exact, 8, 8) <= (1 << 31) - 1
    assert max_abs_accumulator(exact + 1, 8, 8) > (1 << 31) - 1
    assert exact >= guaranteed


def test_mac_formula_is_stricter_than_the_fixedpoint_docstring(widths) -> None:
    """fixedpoint.py states 2*(b-1) + ceil(log2 K); mac.py adds the sign bit."""
    from norn.core.fixedpoint import accumulate_int
    from norn.digital.mac import bits_needed

    statement = widths["fixedpoint_docstring_form"]
    assert statement["at_k_4096_int8"] == 2 * 7 + 12
    assert statement["mac_bits_needed_at_k_4096_int8"] == bits_needed(4096, 8, 8) == 27
    assert statement["mac_is_stricter"]
    assert bits_needed(4096, 8, 8) > statement["at_k_4096_int8"]
    # accumulate_int really does accept 32 bits and return unclamped int64.
    out = accumulate_int(np.array([[127, 127]], dtype=np.int32), np.array([[127, 127]], dtype=np.int32))
    assert out.dtype == np.int64
    assert int(out[0, 0]) == 127 * 127 * 2


# --------------------------------------------------------------------------- #
# Clip policy — the divergence the spec has to resolve, pinned from both sides
# --------------------------------------------------------------------------- #
def test_clip_policy_divergence_is_real_and_reproduced_here(widths) -> None:
    from norn.digital.mac import mac_array_full

    res = mac_array_full([[127, 127]], [[127, 127], [-127, -127]], acc_bits=8)
    assert int(res.saturated[0, 0]) == 127
    assert int(res.saturated[0, 1]) == -128          # full two's-complement rail
    assert widths["clip_policy"]["accumulator_negative_rail_8bit"] == -128


def test_quantiser_and_requant_clip_to_symmetric_qmax(widths) -> None:
    from norn.core.fixedpoint import saturate_int
    from norn.digital.requant import RequantMultiplier

    assert int(saturate_int(np.array([-1e9]), 8)[0]) == -127
    rq = RequantMultiplier(m0=1 << 30, shift=0, out_bits=8)
    assert int(rq.apply(np.array([-(2**40)]))[0]) == -127
    assert widths["clip_policy"]["requant_negative_rail_8bit"] == -127
    assert widths["clip_policy"]["diverges"] is True


def test_both_sides_of_the_divergence_are_pinned_by_existing_tests() -> None:
    """The spec may only claim a policy is pinned if the test actually exists."""
    requant_tests = (NORN / "tests/unit/test_digital_requant.py").read_text(encoding="utf-8")
    quant_tests = (NORN / "tests/unit/test_digital_quant.py").read_text(encoding="utf-8")
    assert "def test_apply_never_emits_int8_min" in requant_tests
    assert "def test_negative_full_scale_code_is_never_emitted" in quant_tests


# --------------------------------------------------------------------------- #
# Cycle model numbers the spec quotes
# --------------------------------------------------------------------------- #
def test_cycle_rows_match_the_scheduler(payload) -> None:
    from norn.digital.scheduler import PeConfig, Scheduler
    from norn.digital.tiling import TileConfig

    cfg = TileConfig(rows=128, cols=128, weight_bits=8, act_bits=8, acc_bits=32, clock_hz=1.0e9)
    sched = Scheduler(cfg, pes=PeConfig(n_pes=4))
    for row in payload["cycle_model"]:
        compute, load, requant, total = sched.cycles_for_pass(cfg.rows, cfg.cols, row["batch"])
        assert (compute, load, requant, total) == (
            row["compute_cycles"],
            row["load_cycles"],
            row["requant_cycles"],
            row["total_cycles"],
        )
        assert total == max(compute, load) + requant + 4  # pipeline_depth


def test_batch_one_is_load_bound_by_exactly_one_cycle(payload) -> None:
    row = next(r for r in payload["cycle_model"] if r["batch"] == 1)
    assert row["load_cycles"] - row["compute_cycles"] == 1
    assert row["total_cycles"] == 388


def test_requant_dominates_beyond_batch_two(payload) -> None:
    for row in payload["cycle_model"]:
        if row["batch"] >= 4:
            assert row["requant_cycles"] > row["compute_cycles"], row["batch"]
            assert row["requant_cycles"] == row["batch"] * 128


# --------------------------------------------------------------------------- #
# K-8 reference — recorded as broken, so it cannot be cited as working
# --------------------------------------------------------------------------- #
def test_k8_rtl_exists_and_is_twenty_six_files() -> None:
    files = agent_e._verilog_files(K8_RTL)
    assert len(files) == 26
    assert "k8_top.sv" in files


def test_k8_top_never_instantiates_the_analog_macro(payload) -> None:
    top = (K8_RTL / "k8_top.sv").read_text(encoding="utf-8")
    assert not re.search(r"K8_CIM_MACRO|k8_cim_macro\s+\w+\s*\(", top)
    assert payload["rtl_inventory"]["k8_reference"]["analog_macro_instantiated"] is False


def test_k8_testbench_proves_no_arithmetic(payload) -> None:
    tb = K8_TB.read_text(encoding="utf-8")
    checks = re.findall(r"CHECK\(", tb)
    unconditional = re.findall(r"CHECK\(\s*1\s*,", tb)
    assert len(checks) == 8
    assert len(unconditional) == 3
    assert "0xABABABAB" in tb
    assert payload["rtl_inventory"]["k8_reference"]["tb_hardcoded_adc_value"] is True


def test_k8_synthesis_area_is_combinational_only(payload) -> None:
    rpt = (Path("/home/meth/norn_chip/norn1/reports/k8_top_smoke_synth_stat.rpt")).read_text(encoding="utf-8")
    assert "Area for cell type $_DFF_P_ is unknown!" in rpt
    assert payload["rtl_inventory"]["k8_reference"]["synth_flop_area_unknown"] is True


def test_k8_fmax_is_recorded_with_its_caveat(payload) -> None:
    ref = payload["rtl_inventory"]["k8_reference"]
    assert ref["sta_fmax_mhz"] == pytest.approx(939.2)
    assert ref["sta_config"] == "smoke"
    assert "no extracted parasitics" in ref["sta_note"]


# --------------------------------------------------------------------------- #
# The gap facts that decide three of the verdicts, each measured independently
# --------------------------------------------------------------------------- #
def test_no_int4_packing_model_exists_anywhere(payload) -> None:
    """INT4 tiles are only cheap if two codes share a byte. Nothing models that."""
    assert payload["facts"]["no_pack_model"] is True
    blob = ""
    for path in sorted((NORN / "norn").rglob("*.py")) + sorted((NORN / "simulator").rglob("*.py")):
        blob += path.read_text(encoding="utf-8")
    for spelling in ("nibble", "unpack", "pack_int4", "pack_codes"):
        assert not re.search(rf"\b{spelling}", blob, re.IGNORECASE), spelling


def test_attention_datapath_is_float_only(payload) -> None:
    """The attention row is NEEDS-REWRITE because the model is fp64, not fixed point."""
    row = next(r for r in payload["blocks"] if r["block"] == "attention datapath")
    assert row["status"] == "NEEDS-REWRITE"
    assert "attention_float_only" in row["gap_facts"]
    ops = (NORN / "norn" / "runtime" / "ops.py").read_text(encoding="utf-8")
    assert ops.count("float64") >= 10
    assert not re.search(r"int8|fixed_?point", ops, re.IGNORECASE)


def test_buffering_is_spec_only_because_there_is_no_depth(payload) -> None:
    row = next(r for r in payload["blocks"] if r["block"] == "buffering")
    assert row["status"] == "SPEC-ONLY"
    assert payload["facts"]["no_fifo_depth"] is True
    sched = (NORN / "norn" / "digital" / "scheduler.py").read_text(encoding="utf-8")
    assert "double_buffered" in sched          # the flag exists
    assert not re.search(r"\bfifo\b|buffer_depth|fill_level", sched, re.IGNORECASE)


# --------------------------------------------------------------------------- #
# The K = 512 INT8 x INT4 figure the tile specification quotes
# --------------------------------------------------------------------------- #
def test_k512_int8xint4_needs_twenty_bits(widths) -> None:
    """The brief's derivation: 8 + 4 - 2 + ceil(log2 512) + 1 = 20."""
    from norn.digital.mac import bits_needed, max_abs_accumulator

    assert bits_needed(512, 8, 4) == 20
    assert 8 + 4 - 2 + 9 + 1 == 20
    # qa = 127 (int8 max) and qw = 7 (int4 max) give 455168.  The ADC's
    # reachable -128 rail gives 458752 and the same 20 bits, so the asymmetric
    # negative rail does not widen this accumulator.
    assert max_abs_accumulator(512, 8, 4) == 512 * 127 * 7 == 455168
    assert (512 * 128 * 7).bit_length() == 19


def test_nineteen_bits_would_overflow_at_k512_int8xint4() -> None:
    """Prove 20 is tight rather than merely sufficient."""
    from norn.digital.mac import mac_array_full

    # 512 * 127 * 7 = 455168, which exceeds 2**18 - 1 = 262143.
    res = mac_array_full([[127] * 512], [[7] * 512], acc_bits=19)
    assert res.any_overflow
    assert int(res.values[0, 0]) == 455168
    assert int(res.saturated[0, 0]) == 262143          # clipped to 2**18 - 1
    ok = mac_array_full([[127] * 512], [[7] * 512], acc_bits=20)
    assert not ok.any_overflow
    assert int(ok.values[0, 0]) == 455168
    # Driven by the ADC's reachable -128 rail the magnitude grows to 458752,
    # still inside 20 bits (2**19 - 1 = 524287).
    rail = mac_array_full([[-128] * 512], [[7] * 512], acc_bits=20)
    assert not rail.any_overflow
    assert int(rail.values[0, 0]) == -458752


def test_k512_int8xint8_would_need_twenty_four_not_twenty_three() -> None:
    """The fixedpoint.py docstring's form is one bit short; the hardware must not copy it."""
    from norn.digital.mac import bits_needed, mac_array_full

    assert 2 * 7 + 9 == 23
    assert bits_needed(512, 8, 8) == 24
    # 512 * 127 * 127 = 8,258,048 exceeds 2**22 - 1 = 4,194,303.
    res = mac_array_full([[127] * 512], [[127] * 512], acc_bits=23)
    assert res.any_overflow
    assert int(res.values[0, 0]) == 8258048
    assert not mac_array_full([[127] * 512], [[127] * 512], acc_bits=24).any_overflow


def test_width_table_is_embedded_in_the_single_emitted_json(payload) -> None:
    """One artefact, not two: the report and the widths cannot disagree."""
    assert payload["accumulator_width_table"]["rows"]
    assert payload["accumulator_width_table"]["formula"] == payload["accumulator"]["formula"]


def test_brief_case_is_recorded_with_both_operand_conventions(payload) -> None:
    """The K=512 INT8xINT4 case: 20 bits for quantised operands, 21 for ADC-fed ones.

    Recomputing rather than reading the stored answer, because the stored answer is
    what this test exists to check.
    """
    from norn.digital.mac import bits_needed, mac_array_full, max_abs_accumulator

    case = payload["accumulator"]["brief_case_k512_int8xint4"]
    assert case["arithmetic"] == "8 + 4 - 2 + 9 + 1 = 20"
    assert bits_needed(512, 8, 4) == case["bits_needed"] == 20
    assert max_abs_accumulator(512, 8, 4) == case["max_abs_accumulator_symmetric"] == 455168
    # Quantiser operands (127, 7): 20 is tight, 19 overflows.
    assert not mac_array_full([[127] * 512], [[7] * 512], acc_bits=20).any_overflow
    assert mac_array_full([[127] * 512], [[7] * 512], acc_bits=19).any_overflow
    # ADC operands (-128, -8) reach exactly 2**19 = 524288, which needs 21 signed bits.
    assert 512 * 128 * 8 == 2**19 == case["asymmetric_worst_case_positive"]
    assert mac_array_full([[-128] * 512], [[-8] * 512], acc_bits=20).any_overflow
    assert not mac_array_full([[-128] * 512], [[-8] * 512], acc_bits=21).any_overflow
    assert case["adc_fed_bits_required"] == 21


def test_int4_weights_need_fewer_bits_than_int8_at_the_same_full_k() -> None:
    """INT4 is 4 bits narrower per term at the same K; the register must still be 32."""
    from norn.digital.mac import bits_needed

    assert bits_needed(4864, 8, 4) == 24
    assert bits_needed(4864, 8, 8) == 28
    assert bits_needed(14336, 8, 4) == 25
    assert bits_needed(14336, 8, 8) == 29


# --------------------------------------------------------------------------- #
# Emissions
# --------------------------------------------------------------------------- #
def test_emitted_json_round_trips(payload) -> None:
    encoded = json.dumps(payload)
    assert json.loads(encoded)["counts"] == payload["counts"]


def test_width_table_covers_every_hardware_format() -> None:
    table = agent_e.width_table()
    combos = {(r["act_bits"], r["weight_bits"]) for r in table["rows"]}
    assert combos == {(8, 8), (8, 4), (4, 4)}


def test_width_table_agrees_with_bits_needed() -> None:
    from norn.digital.mac import bits_needed

    for row in agent_e.width_table()["rows"]:
        assert row["bits_needed"] == bits_needed(row["k"], row["act_bits"], row["weight_bits"])
