"""The reset contract: one standard, a complete table, and a provable invariant.

Each test targets a failure mode that has a name in hardware practice:

* a register that is not in the table (found by iterating the table, not by
  listing fields);
* a register that is "reset" but keeps stale data (the invariant compares against
  the value *before* reset, so a no-op reset fails);
* a mid-transaction reset that leaves a partial accumulator alive;
* weights that get cleared by a reset and break the host's pre-load contract;
* ``X`` that survives a reset (the reason `X` exists as an object at all).
"""

from __future__ import annotations

import numpy as np
import pytest

from norn.digital.errors import ErrorCode
from norn.digital.reset import (
    ACC_BITS,
    COLS,
    CYCLES_TO_IDLE_AFTER_ASSERT,
    RESET_RELEASE_CYCLES,
    ROWS,
    TILE_REGISTER_MAP,
    FsmState,
    RegisterSpec,
    ResetPhase,
    ResetSequencer,
    ResetViolation,
    TileRegisterFile,
    X,
    assert_reset_invariants,
    check_reset_invariants,
    cleared_registers,
    preserved_registers,
    register_spec,
    reset_register_file,
)


# --------------------------------------------------------------------------- #
# The table
# --------------------------------------------------------------------------- #
def test_every_register_in_the_specification_is_in_the_table() -> None:
    names = [s.name for s in TILE_REGISTER_MAP]
    assert names == [
        "fsm", "busy", "done", "error_code", "status_ovf", "cycle_count",
        "adc_overrun", "fifo_count", "fifo_head", "fifo_tail", "rqc_ready",
        "bitserial_cfg", "accumulator", "output_reg", "out_valid", "in_valid",
        "in_ready", "weight_store",
    ]
    assert len(set(names)) == len(names)


def test_exactly_one_register_is_preserved_and_it_is_the_weight_store() -> None:
    preserved = preserved_registers()
    assert [s.name for s in preserved] == ["weight_store"]
    assert preserved[0].kind == "weights"
    assert preserved[0].shape == (2, ROWS, COLS)
    assert preserved[0].cleared is False
    assert preserved[0].reset_value is None
    assert "mask-ROM has no write port" in preserved[0].note


def test_cleared_registers_all_declare_their_reset_value() -> None:
    for spec in cleared_registers():
        assert spec.reset_value is not None
        assert spec.reset_value == 0 or spec.name == "fsm"
    fsm = register_spec("fsm")
    assert fsm.reset_value == int(FsmState.IDLE) == 0


def test_reset_values_match_the_port_semantics() -> None:
    assert register_spec("error_code").reset_value == int(ErrorCode.NONE) == 0
    assert register_spec("busy").reset_value == 0
    assert register_spec("done").reset_value == 0
    assert register_spec("rqc_ready").reset_value == 0
    assert register_spec("out_valid").reset_value == 0
    assert register_spec("accumulator").width == ACC_BITS
    assert register_spec("accumulator").shape == (COLS,)
    assert register_spec("output_reg").width == 8
    assert register_spec("status_ovf").width == COLS
    assert register_spec("cycle_count").width == 32


def test_table_widths_fit_the_error_port() -> None:
    assert register_spec("error_code").width == 4
    # 4 bits can carry every code this project defines.
    assert max(int(c) for c in ErrorCode) < (1 << 4)


def test_unknown_register_lookup_raises() -> None:
    with pytest.raises(KeyError, match="no register named"):
        register_spec("nonexistent")


@pytest.mark.parametrize("kind", ["register", "", "SCALAR", "ints"])
def test_register_spec_rejects_unknown_kinds(kind: str) -> None:
    with pytest.raises(ValueError, match="unknown kind"):
        RegisterSpec("x", kind, 1, 0, True, "test")


def test_register_spec_rejects_a_cleared_register_without_a_value() -> None:
    with pytest.raises(ValueError, match="cleared but has no reset value"):
        RegisterSpec("x", "scalar", 1, None, True, "test")


def test_register_spec_rejects_a_preserved_register_with_a_value() -> None:
    with pytest.raises(ValueError, match="preserved but declares a reset value"):
        RegisterSpec("x", "scalar", 1, 0, False, "test")


def test_register_spec_rejects_zero_width() -> None:
    with pytest.raises(ValueError, match="width must be >= 1"):
        RegisterSpec("x", "scalar", 0, 0, True, "test")


def test_register_spec_to_dict() -> None:
    d = register_spec("accumulator").to_dict()
    assert d["name"] == "accumulator"
    assert d["shape"] == [COLS]
    assert d["cleared"] is True
    assert d["reset_value"] == 0


# --------------------------------------------------------------------------- #
# X, the four-state sentinel
# --------------------------------------------------------------------------- #
def test_x_is_a_singleton_that_is_not_a_number() -> None:
    from norn.digital.reset import XSentinel

    assert X is XSentinel()
    assert X is not None
    assert X == X
    assert X != 0
    assert X != "X"
    assert not (X == 0)


def test_x_has_no_truth_value() -> None:
    with pytest.raises(TypeError, match="no truth value"):
        bool(X)
    with pytest.raises(TypeError):
        if X:  # pragma: no cover - the branch must never execute
            pass


def test_x_hashes_and_reprs() -> None:
    assert repr(X) == "X"
    assert hash(X) == hash("XSentinel")
    assert len({X, X}) == 1


# --------------------------------------------------------------------------- #
# The register file
# --------------------------------------------------------------------------- #
def test_power_up_state_is_all_x_and_nan() -> None:
    rf = TileRegisterFile.uninitialised()
    assert rf.get("busy") is X
    assert rf.get("fsm") is X
    assert np.all(np.isnan(rf.get("accumulator")))
    assert rf.generation == 0
    # A power-up file violates the invariant: that is the point of resetting.
    assert check_reset_invariants(rf)


def test_reset_clears_every_cleared_register_exactly() -> None:
    rf = TileRegisterFile.uninitialised()
    rf.reset()
    assert check_reset_invariants(rf) == []
    assert rf.generation == 1
    for spec in cleared_registers():
        v = rf.get(spec.name)
        if spec.kind == "scalar":
            assert v == spec.reset_value
            assert type(v) is int
        else:
            assert v.shape == spec.shape
            assert np.all(v == 0)


def test_reset_preserves_the_weight_store() -> None:
    rf = TileRegisterFile.uninitialised()
    weights = np.arange(2 * ROWS * COLS, dtype=np.int64).reshape(2, ROWS, COLS) % 127
    rf.load_weights(weights)
    rf.reset()
    np.testing.assert_array_equal(rf.get("weight_store"), weights)
    assert check_reset_invariants(rf) == []


def test_reset_twice_does_not_clear_weights_and_advances_generation() -> None:
    rf = reset_register_file()
    weights = np.ones((2, ROWS, COLS), dtype=np.int64)
    rf.load_weights(weights)
    rf.reset()
    rf.reset()
    assert rf.generation == 3
    np.testing.assert_array_equal(rf.get("weight_store"), weights)


def test_stale_data_is_detected_not_just_zeroed() -> None:
    """A reset that silently does nothing must fail the invariant."""
    rf = reset_register_file()
    rf.set_int("busy", 1)
    rf.set_array("accumulator", np.full(COLS, 12345, dtype=np.int64))
    rf.set_int("error_code", int(ErrorCode.ROW_COUNT))
    problems = check_reset_invariants(rf)
    assert any("busy: 1 != reset value 0" in p for p in problems)
    assert any("accumulator: not all zero" in p for p in problems)
    assert any("error_code" in p for p in problems)

    rf.reset()
    assert check_reset_invariants(rf) == []


def test_reset_clears_an_accumulator_mid_transaction() -> None:
    """The partial sum is gone on the assert, not after a drain."""
    rf = reset_register_file()
    rf.set_array("accumulator", np.full(COLS, 2**30, dtype=np.int64))
    rf.set_int("busy", 1)
    rf.set_int("fsm", int(FsmState.COMPUTE))
    rf.set_int("cycle_count", 42)
    rf.reset()
    assert check_reset_invariants(rf) == []
    assert rf.get_int("cycle_count") == 0
    assert rf.get_int("fsm") == int(FsmState.IDLE)


def test_nan_in_an_array_is_caught() -> None:
    rf = reset_register_file()
    rf.values["accumulator"] = np.full(COLS, np.nan)
    assert any("NaN/Inf" in p for p in check_reset_invariants(rf))


def test_x_inside_an_array_is_caught() -> None:
    rf = reset_register_file()
    rf.values["accumulator"] = np.full(COLS, X, dtype=object)
    assert any("contains X" in p for p in check_reset_invariants(rf))


def test_wrong_array_shape_is_caught() -> None:
    rf = reset_register_file()
    rf.values["output_reg"] = np.zeros(7, dtype=np.int32)
    assert any("shape (7,)" in p for p in check_reset_invariants(rf))


def test_missing_register_is_caught() -> None:
    rf = reset_register_file()
    del rf.values["busy"]
    assert any("busy: missing" in p for p in check_reset_invariants(rf))
    with pytest.raises(KeyError, match="absent from the file"):
        rf.get("busy")


def test_missing_weight_store_is_caught() -> None:
    rf = reset_register_file()
    del rf.values["weight_store"]
    assert any("weight_store: missing" in p for p in check_reset_invariants(rf))


def test_unreset_file_is_caught_by_the_generation_check() -> None:
    rf = TileRegisterFile.uninitialised()
    rf.generation = 0
    rf.values["busy"] = 0
    assert any("never reset" in p for p in check_reset_invariants(rf))


def test_scalar_holding_a_wrong_type_is_caught() -> None:
    rf = reset_register_file()
    rf.values["busy"] = True
    assert any("has type bool" in p for p in check_reset_invariants(rf))
    rf.values["busy"] = 0.0
    assert any("has type float" in p for p in check_reset_invariants(rf))


def test_derived_ports_are_checked_individually() -> None:
    for name in ("busy", "done", "out_valid", "rqc_ready"):
        rf = reset_register_file()
        rf.values[name] = 1
        assert any(name in p for p in check_reset_invariants(rf))
    rf = reset_register_file()
    rf.values["error_code"] = int(ErrorCode.ADC_OVERRUN)
    assert any("error_code_o is 2" in p for p in check_reset_invariants(rf))


def test_derived_port_check_is_skipped_when_scalars_are_illegal() -> None:
    rf = reset_register_file()
    rf.values["busy"] = X
    problems = check_reset_invariants(rf)
    assert any("busy: is X" in p for p in problems)


# --------------------------------------------------------------------------- #
# Accessors
# --------------------------------------------------------------------------- #
def test_get_int_enforces_width() -> None:
    rf = reset_register_file()
    rf.set_int("cycle_count", (1 << 32) - 1)
    assert rf.get_int("cycle_count") == (1 << 32) - 1
    with pytest.raises(ValueError, match="does not fit 32 bits"):
        rf.set_int("cycle_count", 1 << 32)
    with pytest.raises(ValueError, match="does not fit 1 bits"):
        rf.set_int("busy", 2)
    with pytest.raises(TypeError, match="plain ints"):
        rf.set_int("busy", True)


def test_get_int_rejects_non_integer_register_values() -> None:
    rf = reset_register_file()
    rf.values["busy"] = 0.0
    with pytest.raises(TypeError, match="not an int"):
        rf.get_int("busy")


def test_set_int_rejects_arrays() -> None:
    rf = reset_register_file()
    with pytest.raises(TypeError, match="not a scalar"):
        rf.set_int("accumulator", 0)


def test_set_array_validates_shape_and_kind() -> None:
    rf = reset_register_file()
    rf.set_array("accumulator", np.ones(COLS, dtype=np.int64))
    with pytest.raises(ValueError, match="expects shape"):
        rf.set_array("accumulator", np.ones(3, dtype=np.int64))
    with pytest.raises(TypeError, match="is a scalar"):
        rf.set_array("busy", np.ones(1))


def test_load_weights_validates_shape() -> None:
    rf = TileRegisterFile.uninitialised()
    with pytest.raises(ValueError, match="weight store expects"):
        rf.load_weights(np.zeros((1, 2, 3)))
    rf.load_weights(np.zeros((2, ROWS, COLS)))
    assert rf.get("weight_store").shape == (2, ROWS, COLS)


def test_snapshot_is_a_copy_not_a_view() -> None:
    rf = reset_register_file()
    rf.set_array("accumulator", np.full(COLS, 5, dtype=np.int64))
    snap = rf.snapshot()
    rf.get("accumulator")[0] = 999
    assert snap["accumulator"][0] == 5
    assert rf.get("accumulator")[0] == 999
    assert snap["busy"] == rf.get("busy")


def test_to_dict_reports_scalars_arrays_and_x() -> None:
    rf = TileRegisterFile.uninitialised()
    d = rf.to_dict()
    assert d["generation"] == 0
    assert d["registers"]["busy"] == "X"
    assert d["registers"]["weight_store"] == "X"
    rf.reset()
    d = rf.to_dict()
    assert d["generation"] == 1
    assert d["registers"]["busy"] == 0
    assert d["registers"]["accumulator"]["abs_sum"] == 0
    assert d["registers"]["output_reg"]["shape"] == [COLS]


def test_to_dict_marks_a_partially_x_array_as_mixed() -> None:
    rf = TileRegisterFile.uninitialised()
    rf.values["weight_store"] = np.array([[X, 1]], dtype=object)
    assert rf.to_dict()["registers"]["weight_store"] == "mixed"


# --------------------------------------------------------------------------- #
# Sequencer
# --------------------------------------------------------------------------- #
def test_release_takes_the_documented_number_of_edges() -> None:
    rf = TileRegisterFile.uninitialised()
    seq = ResetSequencer(rf)
    assert seq.phase is ResetPhase.IDLE
    assert seq.rst_n == 0
    n = seq.reset_and_run()
    assert n == RESET_RELEASE_CYCLES
    assert seq.phase is ResetPhase.RUNNING
    assert seq.rst_n == 1
    assert seq.rst_sync1 == 1
    assert seq.releases == 1
    assert check_reset_invariants(rf) == []


def test_assert_is_immediate_and_does_not_need_a_clock() -> None:
    rf = reset_register_file()
    seq = ResetSequencer(rf)
    seq.reset_and_run()
    rf.set_int("busy", 1)
    generation_before = rf.generation
    asserts_before = seq.asserted_cycles
    seq.assert_async()
    assert seq.phase is ResetPhase.ASSERTED
    assert seq.rst_n == 0
    assert rf.get_int("busy") == 0          # cleared without a tick
    assert rf.generation == generation_before + 1
    assert seq.asserted_cycles == asserts_before + 1


def test_sequencer_phases_advance_one_edge_at_a_time() -> None:
    seq = ResetSequencer(TileRegisterFile.uninitialised())
    seq.assert_async()
    assert seq.tick() is ResetPhase.RELEASE_SYNC
    assert seq.release_count == 1
    assert seq.rst_sync1 == 0
    assert seq.tick() is ResetPhase.RUNNING
    assert seq.release_count == 2
    assert seq.tick() is ResetPhase.RUNNING
    assert seq.releases == 1


def test_tick_in_idle_is_a_no_op() -> None:
    seq = ResetSequencer(TileRegisterFile.uninitialised())
    assert seq.tick() is ResetPhase.IDLE
    assert seq.release_count == 0
    assert seq.rst_n == 0


def test_cycles_to_idle_is_the_release_plus_one() -> None:
    assert CYCLES_TO_IDLE_AFTER_ASSERT == RESET_RELEASE_CYCLES + 1 == 3


def test_reset_mid_transaction_costs_a_fixed_number_of_cycles() -> None:
    """The pipeline is flushed on the assert; recovery is 3 cycles, not 99."""
    rf = reset_register_file()
    seq = ResetSequencer(rf)
    seq.reset_and_run()
    rf.set_int("fsm", int(FsmState.COMPUTE))
    rf.set_int("busy", 1)
    rf.set_int("cycle_count", 61)
    rf.set_array("accumulator", np.full(COLS, 77, dtype=np.int64))
    n = seq.reset_and_run()
    assert n == RESET_RELEASE_CYCLES
    assert rf.get_int("fsm") == int(FsmState.IDLE)
    assert rf.get_int("cycle_count") == 0
    assert check_reset_invariants(rf) == []


def test_sequencer_to_dict() -> None:
    seq = ResetSequencer(TileRegisterFile.uninitialised())
    seq.assert_async()
    d = seq.to_dict()
    assert d["phase"] == "ASSERTED"
    assert d["rst_n"] == 0
    assert d["rst_sync1"] == 0
    assert d["release_count"] == 0
    assert d["generation"] == 1


# --------------------------------------------------------------------------- #
# Invariant API
# --------------------------------------------------------------------------- #
def test_assert_reset_invariants_raises_with_every_problem() -> None:
    rf = reset_register_file()
    rf.values["busy"] = 1
    rf.values["done"] = 1
    with pytest.raises(ResetViolation) as excinfo:
        assert_reset_invariants(rf)
    assert len(excinfo.value.problems) >= 2
    assert "busy" in str(excinfo.value)
    assert isinstance(excinfo.value, AssertionError)


def test_reset_register_file_builds_and_checks_without_an_argument() -> None:
    rf = reset_register_file()
    assert rf.generation == 1
    assert check_reset_invariants(rf) == []


def test_reset_state_classmethod_is_deterministic() -> None:
    a = TileRegisterFile.reset_state()
    b = TileRegisterFile.reset_state()
    assert a.to_dict()["registers"] == b.to_dict()["registers"]


def test_constant_geometry_matches_the_tile() -> None:
    assert (ROWS, COLS, ACC_BITS) == (32, 32, 32)
    assert register_spec("weight_store").shape == (2, ROWS, COLS)
