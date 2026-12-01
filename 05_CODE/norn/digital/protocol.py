"""The `valid`/`ready` handshake contract, and a cycle simulator for it.

Why a contract module and not just an interface
==============================================
Phase 5's readiness audit lists *no protocol vocabulary* as a defect on five of
thirteen blocks (``04_EVIDENCE/phase5/e_readiness.json``).  That absence is not
cosmetic: the old project contained

    assign adc_ready = enable;

(``99_OLD_K8``, quoted in ``03_REPORTS/50_FPGA.md`` §2.2) which is a
combinational path from a control decision to a backpressure signal.  It works
in a testbench and fails in a chip, because it makes the producer's decision to
offer data a function of the consumer's decision to accept it — and that loop
has no fixed point when both sides reason about each other.

So the interface is stated as two rules, and both are *executable* here:

**P1 (stability).**  Once ``X_valid`` is asserted it remains asserted, and
``X_data`` (and ``X_last``) remain stable, until the rising clock edge on which
``X_valid && X_ready`` both hold.  A transfer occurs on that edge and only that
edge.

**P2 (no combinational dependence).**  ``X_ready`` must be a function of
downstream state only.  It must never be ``assign ready = enable``, and it must
never depend on ``X_valid``.

P2 is what `ready_is_state_function` tests: hold the FIFO occupancy fixed, toggle
``valid``, and require ``ready`` not to move.  P1 is what `HandshakeSim.step`
tests every cycle: it fingerprints the payload whenever a transfer did **not**
happen and fails the run with `PROTOCOL_VIOLATION` if the fingerprint changed.

Cycle semantics (normative for the SystemVerilog in `rtl/norn_tile.sv`)
=====================================================================
::

    cycle n                        cycle n+1 (rising edge)
    --------------------------------------------------------------
    valid=1, ready=1, data=D   ->  transfer; producer may change data/valid
    valid=1, ready=0, data=D   ->  STALL; both valid and data MUST be unchanged
    valid=0, ready=1           ->  no transfer; a producer MAY assert valid
    valid=0, ready=0           ->  idle

Three consequences the RTL must satisfy and this module makes testable:

1. ``ready`` is a register-derivable function: ``ready = (count < depth)`` for a
   FIFO, ``ready = downstream_ready || !occupied`` for a one-deep skid buffer.
   Neither reads ``valid``.
2. A stall costs a cycle but never corrupts a beat: the producer's data register
   is not enabled by ``ready``, only by ``valid && ready``.
3. ``last`` travels with ``data`` and is subject to the same stability rule.  A
   ``last`` that is asserted for one cycle and then deasserted because the
   transfer stalled splits a packet — which is why it is in `Beat` and not a
   side channel.

Port catalogue
==============
`TILE_STREAM_PORTS` is the five streaming interfaces of ``norn_tile`` from
``03_REPORTS/50_FPGA.md`` §2.1, with their declared widths.  Code that builds a
tile model can iterate it instead of hard-coding names, and a mismatch between a
port's declared width and the datapath width is then a test failure rather than a
comment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from norn.digital.errors import ErrorCode, ErrorLatch, NornDigitalError

__all__ = [
    "PortSpec",
    "TILE_STREAM_PORTS",
    "port_spec",
    "HandshakeState",
    "Beat",
    "ProtocolViolation",
    "ready_is_state_function",
    "HandshakeSim",
    "HandshakeCounters",
    "HandshakeStep",
    "simulate_stream",
]


# --------------------------------------------------------------------------- #
# Port catalogue
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PortSpec:
    """One streaming interface: five signals, one direction, one width.

    ``valid``/``ready``/``data``/``last`` name the four signals the contract
    governs; ``data_bits`` is the concatenated lane width (``256`` for a 32x32
    INT8 tile: 32 columns x 8 bits).  ``source`` names the module that drives
    ``valid`` so a reviewer can tell a producer from a consumer without reading
    the RTL.
    """

    name: str
    data_bits: int
    source: str
    description: str
    valid: str = ""
    ready: str = ""
    data: str = ""
    last: str = ""

    def __post_init__(self) -> None:
        if self.data_bits <= 0 or self.data_bits % 8:
            raise ValueError(f"port {self.name!r}: data_bits must be a positive multiple of 8")
        prefix = self.name
        object.__setattr__(self, "valid", self.valid or f"{prefix}_valid")
        object.__setattr__(self, "ready", self.ready or f"{prefix}_ready")
        object.__setattr__(self, "data", self.data or f"{prefix}_data")
        object.__setattr__(self, "last", self.last or f"{prefix}_last")

    @property
    def lanes(self) -> int:
        return self.data_bits // 8

    @property
    def last_bits(self) -> int:
        """Width of the ``last`` signal: 0 when the port is unpaced."""
        return 0 if self.last == "" else 1

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "data_bits": self.data_bits,
            "lanes": self.lanes,
            "source": self.source,
            "valid": self.valid,
            "ready": self.ready,
            "data": self.data,
            "last": self.last,
            "description": self.description,
        }


#: The five streaming interfaces of the 32x32 INT8 tile (``50_FPGA.md`` §2.1).
#: Widths are the *declared* ones; the tests assert them against the datapath.
TILE_STREAM_PORTS: tuple[PortSpec, ...] = (
    PortSpec("act", 256, "host/activation buffer",
             "input activation vector: 32 lanes x INT8, one row per beat"),
    PortSpec("w", 256, "host/weight loader",
             "weight row: 32 columns x INT8, one row per beat, w_row_i selects buffer"),
    PortSpec("out", 256, "tile output",
             "requantised output row: 32 columns x INT8, out_last marks the vector"),
    PortSpec("adc", 256, "analog column ADC",
             "digitised column currents: 32 x INT8, may legitimately carry -128"),
    PortSpec("dbg_acc", 32, "accumulator debug tap",
             "one 32-bit accumulator lane per beat, out-of-band diagnostics only"),
)


def port_spec(name: str) -> PortSpec:
    """Look up a streaming port by its bare name (``"act"``, ``"w"``, ...)."""
    for p in TILE_STREAM_PORTS:
        if p.name == name:
            return p
    raise KeyError(f"no streaming port named {name!r}; have {[p.name for p in TILE_STREAM_PORTS]}")


# --------------------------------------------------------------------------- #
# Violation
# --------------------------------------------------------------------------- #
class ProtocolViolation(NornDigitalError):
    """A `valid`/`ready` rule was broken.  Carries `PROTOCOL_VIOLATION`."""

    def __init__(self, detail: str) -> None:
        super().__init__(ErrorCode.PROTOCOL_VIOLATION, detail)


# --------------------------------------------------------------------------- #
# FSM state
# --------------------------------------------------------------------------- #
class HandshakeState(IntEnum):
    """Producer-side state machine of one streaming port.

    ``IDLE``    no beat offered (``valid=0``)
    ``PRESENT`` beat offered and not yet accepted (``valid=1``); the payload
                register holds ``data``/``last`` and must not change
    ``DONE``    every beat was accepted; ``valid=0`` forever until reload
    """

    IDLE = 0
    PRESENT = 1
    DONE = 2


@dataclass(frozen=True)
class Beat:
    """One transfer unit.  ``data`` is opaque to the protocol (int, tuple, array)."""

    data: Any
    last: bool = False
    index: int = 0

    def fingerprint(self) -> tuple[int, ...]:
        """Stable identity for the P1 stability check.

        Arrays are reduced to a content hash — the *shape and bytes*, not the
        object identity — so that a producer that rewrites an array in place
        under an active ``valid`` is caught.  ``id()`` would not catch it.
        """
        return (self.last, _fingerprint(self.data))


def _fingerprint(data: Any) -> int:
    if isinstance(data, np.ndarray):
        a = np.ascontiguousarray(data)
        return hash((a.dtype.str, a.shape, a.tobytes()))
    if isinstance(data, (list, tuple)):
        return hash(tuple(_fingerprint(x) for x in data))
    return hash(data)


# --------------------------------------------------------------------------- #
# Ready policy
# --------------------------------------------------------------------------- #
def ready_is_state_function(ready_fn: Callable[[int, bool], bool], depth: int) -> bool:
    """P2 as an executable property: ``ready`` must not move when ``valid`` does.

    ``ready_fn(occupancy, valid)`` is the candidate implementation.  For every
    occupancy the queue can hold, the value with ``valid=0`` and with ``valid=1``
    must be identical.  A design that writes ``ready = enable`` where ``enable``
    is derived from ``valid`` fails here even if it passes a directed test.

    A *constant* ready (always 1, or always 0) passes: it is a (degenerate)
    function of state.  A ready that is 1 only when ``valid`` is 1 fails, and that
    is exactly the loop the rule forbids.
    """
    for occ in range(0, depth + 2):
        if bool(ready_fn(occ, False)) != bool(ready_fn(occ, True)):
            return False
    return True


# --------------------------------------------------------------------------- #
# Counters and step record
# --------------------------------------------------------------------------- #
@dataclass
class HandshakeCounters:
    """Cycle accounting for one link.  All values are cycles, not seconds."""

    cycles: int = 0
    transfers: int = 0
    stall_cycles: int = 0
    idle_cycles: int = 0
    max_stall_run: int = 0
    _run: int = 0

    @property
    def busy_cycles(self) -> int:
        """Cycles on which a beat was offered (a transfer or a stall)."""
        return self.transfers + self.stall_cycles

    @property
    def efficiency(self) -> float:
        """Transfers per offered cycle: 1.0 means no backpressure ever hit."""
        return self.transfers / self.busy_cycles if self.busy_cycles else 0.0

    @property
    def transfer_rate(self) -> float:
        """Transfers per elapsed cycle."""
        return self.transfers / self.cycles if self.cycles else 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "cycles": self.cycles,
            "transfers": self.transfers,
            "stall_cycles": self.stall_cycles,
            "idle_cycles": self.idle_cycles,
            "busy_cycles": self.busy_cycles,
            "max_stall_run": self.max_stall_run,
            "efficiency": self.efficiency,
            "transfer_rate": self.transfer_rate,
        }


@dataclass(frozen=True)
class HandshakeStep:
    """What happened on one rising edge.  ``state`` is *after* the edge."""

    cycle: int
    valid: bool
    ready: bool
    transfer: bool
    stall: bool
    state: HandshakeState
    occupancy: int
    index: int
    last: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "cycle": self.cycle,
            "valid": self.valid,
            "ready": self.ready,
            "transfer": self.transfer,
            "stall": self.stall,
            "state": self.state.name,
            "occupancy": self.occupancy,
            "index": self.index,
            "last": self.last,
        }


# --------------------------------------------------------------------------- #
# The link simulator
# --------------------------------------------------------------------------- #
@dataclass
class HandshakeSim:
    """One producer, one FIFO, one consumer, stepped a cycle at a time.

    Parameters
    ----------
    beats
        Payloads to send, in order.  The last one is marked ``last=True``
        automatically unless the caller marked a beat itself.
    depth
        FIFO depth downstream of the handshake.  ``ready = occupancy < depth``:
        a pure function of stored state, which is what P2 requires.
    drain_pattern
        ``drain_pattern(cycle) -> int`` beats the consumer pops at the *end* of
        a cycle.  ``lambda c: 1`` is a consumer that always keeps up; returning
        0 for a stretch is a stall injection.
    ready_policy
        ``"capacity"`` (the only conforming policy), ``"always"`` (a degenerate
        but legal state function) or ``"enable"`` which is *rejected* at
        construction because it is the rule violation the module exists to stop.
    max_cycles
        Safety bound; a link that has not finished by then raises.

    The simulator never asserts a beat's payload itself — it *observes* the
    producer's register and checks P1.  That is why `Beat.fingerprint` exists:
    a bug that rewrites ``data`` mid-stall is a real hardware bug, not a
    simulator artefact to be smoothed over.
    """

    beats: Sequence[Beat | Any]
    depth: int = 4
    drain_pattern: Callable[[int], int] = lambda c: 1
    ready_policy: str = "capacity"
    max_cycles: int = 10_000
    name: str = "link"

    # -- derived state (not constructor arguments) -------------------------- #
    _queue: list[Beat] = field(default_factory=list, init=False, repr=False)
    _producer: list[Beat] = field(default_factory=list, init=False, repr=False)
    _state: HandshakeState = field(default=HandshakeState.IDLE, init=False)
    _held: Beat | None = field(default=None, init=False, repr=False)
    _held_fp: tuple[int, ...] | None = field(default=None, init=False)
    _sent: list[Any] = field(default_factory=list, init=False, repr=False)
    _latch: ErrorLatch = field(default_factory=ErrorLatch, init=False)
    counters: HandshakeCounters = field(default_factory=HandshakeCounters, init=False)
    steps: list[HandshakeStep] = field(default_factory=list, init=False)
    violations: list[str] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if self.depth < 1:
            raise ValueError("depth must be >= 1")
        if self.ready_policy not in ("capacity", "always"):
            raise ProtocolViolation(
                f"ready_policy={self.ready_policy!r} is forbidden: X_ready must be a "
                "function of downstream state only, never of enable/valid (P2)"
            )
        normalised: list[Beat] = []
        for i, b in enumerate(self.beats):
            if isinstance(b, Beat):
                normalised.append(Beat(data=b.data, last=b.last, index=i))
            else:
                normalised.append(Beat(data=b, last=False, index=i))
        if normalised:
            normalised[-1] = Beat(data=normalised[-1].data, last=True, index=len(normalised) - 1)
        self.beats = normalised
        self._producer = list(normalised)
        # The first beat is already in the producer's output register when the
        # trace starts, so cycle 0 offers it instead of wasting a cycle loading.
        # That is the normal case: `start_i` and the first `valid` are concurrent.
        self._load_next()

    # -- ready -------------------------------------------------------------- #
    @property
    def occupancy(self) -> int:
        return len(self._queue)

    def ready(self, occupancy: int | None = None, valid: bool = False) -> bool:
        """``X_ready``: function of occupancy (and, degenerately, nothing else).

        The ``valid`` argument exists *only* so `ready_is_state_function` can
        prove this implementation ignores it.  It is deliberately unused in the
        body — a reader who "fixes" the unused parameter by using it reintroduces
        the bug the module documents.
        """
        del valid  # P2: ready is not a function of valid.  Not a typo.
        occ = self.occupancy if occupancy is None else int(occupancy)
        if self.ready_policy == "always":
            return True
        return occ < self.depth

    # -- one cycle ---------------------------------------------------------- #
    def _load_next(self) -> None:
        """Present the next beat if the output register is empty.

        Three cases, and the simplicity is the point:

        * holding a beat -> nothing to do (P1 forbids replacing it);
        * empty register, producer has a beat -> latch it, ``valid`` rises in the
          *same* cycle, so a consumer never sees a bubble between beats;
        * empty register, producer empty -> ``DONE``, ``valid`` stays low.
        """
        if self._held is not None:
            return
        if self._producer:
            nxt = self._producer.pop(0)
            self._held = nxt
            self._held_fp = nxt.fingerprint()
            self._state = HandshakeState.PRESENT
        else:
            self._state = HandshakeState.DONE

    def step(self, cycle: int) -> HandshakeStep:
        """Advance one rising edge and return what happened."""
        self._check_p1(cycle)
        self._load_next()

        held = self._held
        valid = held is not None
        ready = self.ready()
        transfer = bool(valid and ready)
        stall = bool(valid and not ready)

        if transfer:
            assert held is not None
            self._queue.append(held)
            self._sent.append(held.data)
            self._held = None
            self._held_fp = None
            self.counters.transfers += 1
            self.counters._run = 0
            self._state = HandshakeState.IDLE if self._producer else HandshakeState.DONE
        elif stall:
            self.counters.stall_cycles += 1
            self.counters._run += 1
            self.counters.max_stall_run = max(self.counters.max_stall_run,
                                              self.counters._run)
        else:
            self.counters.idle_cycles += 1
            self.counters._run = 0

        # Consumer pops after the edge; ready next cycle reflects the new count.
        n_pop = max(0, int(self.drain_pattern(cycle)))
        for _ in range(min(n_pop, len(self._queue))):
            self._queue.pop(0)

        self.counters.cycles += 1
        step = HandshakeStep(
            cycle=cycle, valid=valid, ready=ready, transfer=transfer, stall=stall,
            state=self._state, occupancy=len(self._queue),
            index=held.index if held is not None else -1,
            last=bool(held.last) if held is not None else False,
        )
        self.steps.append(step)
        return step

    def _check_p1(self, cycle: int) -> None:
        """P1: while ``valid && !ready`` the payload fingerprint must not move."""
        if self._state is not HandshakeState.PRESENT:
            return
        if self._held_fp is None:
            return
        if self._held is None:  # pragma: no cover - defensive
            raise ProtocolViolation(f"{self.name}: PRESENT state without a held beat")
        now = self._held.fingerprint()
        if now != self._held_fp:
            msg = (f"{self.name}: payload changed under active valid at cycle {cycle} "
                   f"(beat {self._held.index}); P1 violated")
            self.violations.append(msg)
            self._latch.raise_error(ErrorCode.PROTOCOL_VIOLATION, cycle=cycle, detail=msg)
            raise ProtocolViolation(msg)

    # -- n cycles / whole run ----------------------------------------------- #
    def run(self) -> list[HandshakeStep]:
        """Step until every beat is transferred and the FIFO is empty."""
        c = 0
        while c < self.max_cycles:
            self.step(c)
            c += 1
            finished = (self._state is HandshakeState.DONE and not self._queue)
            if finished:
                break
        else:
            raise ProtocolViolation(
                f"{self.name}: did not drain {len(self._queue)} queued / "
                f"{len(self._producer)} pending beat(s) in {self.max_cycles} cycles"
            )
        return self.steps

    def inject_change(self, beat_data: Any) -> None:
        """Corrupt the held payload — the negative control for the P1 checker.

        Used only by tests: it proves the detector fires rather than assuming it
        would.  A checker that has never failed is an untested checker.
        """
        if self._held is None:
            raise ProtocolViolation(f"{self.name}: nothing held to corrupt")
        self._held = Beat(data=beat_data, last=self._held.last, index=self._held.index)

    def inject_valid_drop(self) -> None:
        """Drop ``valid`` while a beat is held — the P1 'valid fell' violation."""
        if self._held is None:
            raise ProtocolViolation(f"{self.name}: nothing held to drop")
        beat = self._held
        self._state = HandshakeState.IDLE
        self._producer.insert(0, beat)
        self._held = None
        self._held_fp = None
        # Re-appearing later would be a *new* beat under a new valid; the fault
        # is that the consumer saw valid fall without a transfer.
        self.violations.append(
            f"{self.name}: valid dropped without ready (beat {beat.index}); P1 violated"
        )
        self._latch.raise_error(ErrorCode.PROTOCOL_VIOLATION,
                               detail=self.violations[-1])

    # -- results ------------------------------------------------------------ #
    @property
    def latch(self) -> ErrorLatch:
        return self._latch

    @property
    def transferred(self) -> list[Any]:
        """Payloads in transfer order (the FIFO is drained during the run)."""
        return list(self._sent)

    @property
    def done(self) -> bool:
        return self._state is HandshakeState.DONE and not self._queue

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "depth": self.depth,
            "ready_policy": self.ready_policy,
            "beats": len(self.beats),
            "counters": self.counters.to_dict(),
            "finished": self.done,
            "violations": list(self.violations),
            "errors": self._latch.to_dict(),
            "trace": [s.to_dict() for s in self.steps],
        }


# --------------------------------------------------------------------------- #
# Convenience
# --------------------------------------------------------------------------- #
def simulate_stream(
    beats: Iterable[Any],
    *,
    depth: int = 4,
    drain_pattern: Callable[[int], int] = lambda c: 1,
    ready_policy: str = "capacity",
    name: str = "stream",
) -> HandshakeSim:
    """Build and run a link in one call.  Returns the finished simulator."""
    sim = HandshakeSim(list(beats), depth=depth, drain_pattern=drain_pattern,
                       ready_policy=ready_policy, name=name)
    sim.run()
    return sim
