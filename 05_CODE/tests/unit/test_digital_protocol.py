"""The ``valid``/``ready`` contract: P1 stability, P2 independence, backpressure.

The negative controls are the point of this file.  A protocol checker that has
never fired is an untested checker, so each rule is tested twice: once with a
conforming link that must pass, and once with an injected fault that must raise
`ProtocolViolation` and latch `PROTOCOL_VIOLATION`.  The rest is cycle
accounting — a stall is a cycle, a transfer is a cycle, and neither may be
silently miscounted, because the tile's 99-cycle budget is built from those
numbers.
"""

from __future__ import annotations

import numpy as np
import pytest

from norn.digital.errors import ErrorCode, NornDigitalError
from norn.digital.protocol import (
    Beat,
    HandshakeCounters,
    HandshakeSim,
    HandshakeState,
    HandshakeStep,
    ProtocolViolation,
    TILE_STREAM_PORTS,
    port_spec,
    ready_is_state_function,
    simulate_stream,
)


# --------------------------------------------------------------------------- #
# Port catalogue
# --------------------------------------------------------------------------- #
def test_port_catalogue_matches_the_tile_specification() -> None:
    names = [p.name for p in TILE_STREAM_PORTS]
    assert names == ["act", "w", "out", "adc", "dbg_acc"]
    for p in TILE_STREAM_PORTS:
        expected = 32 if p.name == "dbg_acc" else 256
        assert p.data_bits == expected
        assert p.lanes == expected // 8
        assert p.valid == f"{p.name}_valid"
        assert p.ready == f"{p.name}_ready"
        assert p.data == f"{p.name}_data"
        assert p.last == f"{p.name}_last"


def test_port_spec_lookup_and_rejection() -> None:
    assert port_spec("act").data_bits == 256
    assert port_spec("dbg_acc").lanes == 4
    with pytest.raises(KeyError, match="no streaming port named"):
        port_spec("nope")


@pytest.mark.parametrize("bits", [0, -8, 12, 100])
def test_port_width_must_be_a_whole_number_of_bytes(bits: int) -> None:
    from norn.digital.protocol import PortSpec

    with pytest.raises(ValueError, match="positive multiple of 8"):
        PortSpec("x", bits, "host", "test")


def test_port_spec_to_dict_is_complete() -> None:
    d = port_spec("out").to_dict()
    assert d["name"] == "out"
    assert d["data_bits"] == 256
    assert d["lanes"] == 32
    assert d["source"] == "tile output"
    assert set(d) == {"name", "data_bits", "lanes", "source", "valid", "ready",
                      "data", "last", "description"}


# --------------------------------------------------------------------------- #
# P2: ready is a function of downstream state only
# --------------------------------------------------------------------------- #
def test_capacity_ready_is_a_state_function() -> None:
    assert ready_is_state_function(lambda occ, valid: occ < 4, depth=4)
    assert ready_is_state_function(lambda occ, valid: True, depth=4)
    assert ready_is_state_function(lambda occ, valid: False, depth=4)


def test_ready_depending_on_valid_is_rejected_by_the_property() -> None:
    """``ready = enable`` where enable is valid-derived: exactly the banned loop."""
    assert not ready_is_state_function(lambda occ, valid: valid, depth=4)
    assert not ready_is_state_function(lambda occ, valid: valid and occ < 4, depth=4)
    assert not ready_is_state_function(lambda occ, valid: not valid, depth=4)


def test_enable_ready_policy_is_refused_at_construction() -> None:
    with pytest.raises(ProtocolViolation, match="forbidden"):
        HandshakeSim([1, 2, 3], ready_policy="enable")
    try:
        HandshakeSim([1], ready_policy="enable")
    except ProtocolViolation as exc:
        assert exc.code is ErrorCode.PROTOCOL_VIOLATION
        assert isinstance(exc, NornDigitalError)


def test_simulator_ready_ignores_valid_argument() -> None:
    sim = HandshakeSim([1, 2, 3], depth=2)
    for occ in range(0, 5):
        assert sim.ready(occ, valid=False) == sim.ready(occ, valid=True)
    # ... and it really is the capacity predicate, not a constant.
    assert sim.ready(1, valid=True) is True
    assert sim.ready(2, valid=True) is False


def test_depth_must_be_at_least_one() -> None:
    with pytest.raises(ValueError, match="depth must be >= 1"):
        HandshakeSim([1], depth=0)


# --------------------------------------------------------------------------- #
# A conforming link
# --------------------------------------------------------------------------- #
def test_beat_per_cycle_with_no_backpressure() -> None:
    sim = HandshakeSim([10, 20, 30, 40, 50], depth=4, name="act")
    steps = sim.run()

    assert sim.done
    assert len(steps) == 5
    assert all(s.transfer for s in steps)
    assert not any(s.stall for s in steps)
    assert sim.counters.transfers == 5
    assert sim.counters.stall_cycles == 0
    assert sim.counters.idle_cycles == 0
    assert sim.counters.cycles == 5
    assert sim.counters.efficiency == 1.0
    assert sim.counters.transfer_rate == 1.0
    assert sim.violations == []
    assert not sim.latch.error
    assert sim.transferred == [10, 20, 30, 40, 50]


def test_cycle_zero_already_offers_the_first_beat() -> None:
    """A producer whose output register is full does not waste a bubble."""
    sim = HandshakeSim([1, 2], depth=2)
    first = sim.step(0)
    assert first.valid and first.transfer
    assert first.index == 0


def test_empty_stream_finishes_without_transfers() -> None:
    sim = HandshakeSim([], depth=2)
    steps = sim.run()
    assert sim.done
    assert len(steps) == 1
    assert sim.counters.transfers == 0
    assert sim.counters.idle_cycles == 1
    assert steps[0].state is HandshakeState.DONE


def test_last_travels_with_the_final_beat() -> None:
    sim = HandshakeSim([1, 2, 3], depth=4)
    sim.run()
    assert [s.last for s in sim.steps] == [False, False, True]
    assert sim.beats[-1].last is True
    assert all(not b.last for b in sim.beats[:-1])


def test_explicitly_marked_last_is_preserved() -> None:
    sim = HandshakeSim([Beat(1, last=True), Beat(2)], depth=4)
    sim.run()
    assert [s.last for s in sim.steps] == [True, True]


def test_simulate_stream_convenience_runs_to_completion() -> None:
    sim = simulate_stream(range(7), depth=2, name="w")
    assert sim.done
    assert sim.counters.transfers == 7
    assert sim.name == "w"


# --------------------------------------------------------------------------- #
# Backpressure
# --------------------------------------------------------------------------- #
def test_backpressure_costs_cycles_but_never_beats() -> None:
    """Consumer pops on every third cycle: the FIFO fills, the link stalls."""
    sim = HandshakeSim([1, 2, 3, 4, 5], depth=2,
                       drain_pattern=lambda c: 1 if c % 3 == 2 else 0)
    sim.run()

    assert sim.counters.transfers == 5
    assert sim.counters.stall_cycles > 0
    # Producer stalls while the FIFO is full, then idles while it drains: no
    # cycle is unaccounted for.
    assert sim.counters.busy_cycles + sim.counters.idle_cycles == sim.counters.cycles
    assert sim.counters.efficiency < 1.0
    assert sim.counters.transfer_rate < 1.0
    assert sim.counters.max_stall_run >= 1
    assert sim.transferred == [1, 2, 3, 4, 5]
    assert not sim.latch.error


def test_full_fifo_makes_ready_low_and_freezes_the_payload() -> None:
    sim = HandshakeSim([42, 43, 44], depth=1, drain_pattern=lambda c: 0)
    sim.step(0)  # beat 42 transferred into the FIFO, nothing drained
    assert sim.occupancy == 1
    second = sim.step(1)
    assert second.valid and not second.ready and second.stall
    third = sim.step(2)
    assert third.stall
    assert sim.counters.stall_cycles == 2
    assert sim.counters.max_stall_run == 2
    # The beat under an active valid is still the same beat, unchanged.
    assert sim.steps[1].index == sim.steps[2].index == 1


def test_a_link_that_never_drains_raises_instead_of_hanging() -> None:
    sim = HandshakeSim([1, 2, 3], depth=1, drain_pattern=lambda c: 0,
                       max_cycles=10, name="stuck")
    with pytest.raises(ProtocolViolation, match="did not drain"):
        sim.run()


def test_always_ready_policy_is_legal_and_never_stalls() -> None:
    sim = HandshakeSim([1, 2, 3], depth=1, ready_policy="always")
    sim.run()
    assert sim.counters.transfers == 3
    assert sim.counters.stall_cycles == 0


# --------------------------------------------------------------------------- #
# P1: stability, and the detectors that prove it is checked
# --------------------------------------------------------------------------- #
def test_payload_change_under_active_valid_raises_and_latches() -> None:
    sim = HandshakeSim([1, 2, 3], depth=1, drain_pattern=lambda c: 0)
    sim.step(0)  # beat 1 stored in the FIFO
    sim.step(1)  # beat 2 held, FIFO full -> stall
    sim.inject_change(999)
    with pytest.raises(ProtocolViolation, match="P1 violated"):
        sim.step(2)

    assert sim.violations and "payload changed" in sim.violations[0]
    assert sim.latch.error_code is ErrorCode.PROTOCOL_VIOLATION
    assert sim.latch.error is True


def test_in_place_array_rewrite_is_caught_by_the_fingerprint() -> None:
    """``id()``-based checking would miss this; the byte hash does not."""
    payload = np.arange(4, dtype=np.int32)
    sim = HandshakeSim([payload], depth=1, drain_pattern=lambda c: 0)
    sim._held.data[0] = -7  # same object, different bytes
    with pytest.raises(ProtocolViolation, match="payload changed"):
        sim.step(0)


def test_valid_drop_without_ready_is_recorded_not_raised() -> None:
    """A producer that pulls valid is a fault the *consumer* records in-band."""
    sim = HandshakeSim([1, 2, 3], depth=1, drain_pattern=lambda c: 0)
    sim.step(0)
    sim.step(1)
    sim.inject_valid_drop()
    assert sim.violations and "valid dropped" in sim.violations[0]
    assert sim.latch.error_code is ErrorCode.PROTOCOL_VIOLATION
    assert sim._state is HandshakeState.IDLE


def test_injectors_refuse_when_nothing_is_held() -> None:
    sim = HandshakeSim([], depth=1)
    with pytest.raises(ProtocolViolation, match="nothing held to corrupt"):
        sim.inject_change(0)
    with pytest.raises(ProtocolViolation, match="nothing held to drop"):
        sim.inject_valid_drop()


def test_fingerprint_distinguishes_arrays_and_scalars() -> None:
    a = Beat(np.zeros(3, dtype=np.int8))
    b = Beat(np.zeros(3, dtype=np.int16))
    assert a.fingerprint() != b.fingerprint()
    assert Beat(1).fingerprint() == Beat(1).fingerprint()
    assert Beat(1, last=True).fingerprint() != Beat(1).fingerprint()
    assert Beat([1, 2]).fingerprint() != Beat([2, 1]).fingerprint()


# --------------------------------------------------------------------------- #
# Counters and records
# --------------------------------------------------------------------------- #
def test_counters_are_zero_before_any_cycle() -> None:
    c = HandshakeCounters()
    assert c.efficiency == 0.0
    assert c.transfer_rate == 0.0
    assert c.busy_cycles == 0
    assert set(c.to_dict()) == {"cycles", "transfers", "stall_cycles", "idle_cycles",
                                "busy_cycles", "max_stall_run", "efficiency",
                                "transfer_rate"}


def test_counters_busy_cycles_is_transfers_plus_stalls() -> None:
    sim = HandshakeSim(range(6), depth=2, drain_pattern=lambda c: 1 if c % 2 else 0)
    sim.run()
    c = sim.counters
    assert c.busy_cycles == c.transfers + c.stall_cycles
    assert c.busy_cycles + c.idle_cycles == c.cycles


def test_step_record_to_dict() -> None:
    sim = HandshakeSim([7], depth=1)
    step = sim.step(0)
    d = step.to_dict()
    assert isinstance(step, HandshakeStep)
    assert d["cycle"] == 0
    assert d["valid"] is True
    assert d["transfer"] is True
    assert d["state"] == "DONE"
    assert set(d) == {"cycle", "valid", "ready", "transfer", "stall", "state",
                      "occupancy", "index", "last"}


def test_to_dict_reports_the_whole_link() -> None:
    sim = HandshakeSim([1, 2], depth=2, name="out")
    sim.run()
    d = sim.to_dict()
    assert d["name"] == "out"
    assert d["depth"] == 2
    assert d["ready_policy"] == "capacity"
    assert d["beats"] == 2
    assert d["finished"] is True
    assert d["violations"] == []
    assert d["errors"]["error_o"] is False
    assert len(d["trace"]) == 2


def test_state_enum_names_are_the_contract() -> None:
    assert HandshakeState.IDLE == 0
    assert HandshakeState.PRESENT == 1
    assert HandshakeState.DONE == 2
