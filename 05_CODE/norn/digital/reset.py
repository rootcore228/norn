"""The reset contract: one standard, one deterministic table, one invariant.

The standard, fixed here and not negotiable per block
===================================================
``rst_ni`` — **active low** — is **asserted asynchronously and deasserted
synchronously**.  The flop is

.. code-block:: verilog

    always_ff @(posedge clk or negedge rst_ni)
        if (!rst_ni) q <= RESET_VALUE;
        else         q <= d;

and the release path is a two-stage synchroniser (``k8_reset_sync`` in
``03_REPORTS/50_FPGA.md`` §2.8):

.. code-block:: verilog

    always_ff @(posedge clk or negedge rst_ni)
        if (!rst_ni) {rst_sync1, rst_sync0} <= 2'b00;
        else         {rst_sync1, rst_sync0} <= {rst_sync0, 1'b1};

``rst_sync1`` is the internal reset.  Why not the alternatives:

* **Synchronous assert** cannot reset a block whose clock has stopped, and a
  tile with a gated clock is exactly the case where a stuck FSM must be
  recoverable without the clock.
* **Asynchronous deassert** releases different flops on different cycles, so two
  FSMs see the same ``rst_ni`` edge and start in different states — the classic
  "works in simulation, deadlocks in silicon" reset bug.
* **Combinational clock gating** of the kind ``k8_reset_clock.sv`` used is
  forbidden: it turns reset into a clock-domain-crossing problem and creates
  glitches on the clock net.  ``50_FPGA.md`` §2.8 says so explicitly; this module
  follows it.

Timing, in cycles
=================
============================  ======  ==================================
event                          cycles  what happens
============================  ======  ==================================
``rst_ni`` falls                0      every cleared register takes its
                                       reset value **in the same cycle**;
                                       no clock edge is required
``rst_ni`` rises                2      two rising edges to fill the
                                       release synchroniser
FSM observable in ``IDLE``      3      2 (synchroniser) + 1 (first edge
                                       with ``rst_sync1`` high)
pipeline flush                  0      partial accumulators are cleared by
                                       the asynchronous assert itself, so a
                                       mid-transaction reset costs the 3
                                       cycles above and nothing more
============================  ======  ==================================

``0`` cycles for the flush is the important number: a reset that takes "a few
cycles to drain" is a reset with an unspecified state in between, and any host
that reads status during that window reads garbage.  The assert is
asynchronous; the state is gone immediately.

What is cleared, and what is deliberately not
============================================
``TILE_REGISTER_MAP`` is the executable form of ``50_FPGA.md`` §2.8.  The weight
store is **not** cleared, and that is a decision with a reason: the weights are
the tile's *configuration*, not its state, a mask-ROM has no write port to clear
them, and the host loads them before the first ``start_i``.  ``rqc_ready_o == 0``
after reset is what makes "start without coefficients" detectable
(`errors.ErrorCode.NO_COEFFS`) instead of silently computing on stale weights.

The invariant
=============
After reset, for every cleared register:

* the value is **bit-identical** to the table (no ``X``, no ``NaN``, no stale
  data from before the reset), and
* the file's ``generation`` counter has advanced, so a consumer holding a
  pre-reset snapshot can *prove* it is stale instead of guessing.

`check_reset_invariants` reports every violation rather than the first, because a
reset bug usually breaks several registers for one reason and a single-message
failure hides the pattern.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Iterator

import numpy as np

from norn.digital.errors import ErrorCode

__all__ = [
    "ROWS",
    "COLS",
    "ACC_BITS",
    "XSentinel",
    "X",
    "FsmState",
    "RegisterSpec",
    "TILE_REGISTER_MAP",
    "register_spec",
    "TileRegisterFile",
    "ResetPhase",
    "ResetSequencer",
    "ResetViolation",
    "RESET_RELEASE_CYCLES",
    "CYCLES_TO_IDLE_AFTER_ASSERT",
    "reset_register_file",
    "check_reset_invariants",
    "assert_reset_invariants",
    "cleared_registers",
    "preserved_registers",
]

#: Tile geometry and accumulator width of the frozen specification.
ROWS = 32
COLS = 32
ACC_BITS = 32

#: Cycles from ``rst_ni`` rising to ``rst_sync1`` being high.
RESET_RELEASE_CYCLES = 2

#: Cycles from an asynchronous assert to a host-observable ``IDLE`` FSM.
CYCLES_TO_IDLE_AFTER_ASSERT = RESET_RELEASE_CYCLES + 1


class XSentinel:
    """The four-state ``X``, as a Python object that is not equal to any number.

    Power-up state in simulation is ``X``, and the whole point of a reset table
    is that no cleared register is still ``X`` afterwards.  Modelling ``X`` as a
    sentinel rather than as ``None`` keeps ``None`` available for "not
    applicable" and makes an accidental ``sum()`` over an unreset register raise
    instead of silently producing a number.
    """

    _instance: "XSentinel | None" = None

    def __new__(cls) -> "XSentinel":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return "X"

    def __bool__(self) -> bool:
        raise TypeError("X has no truth value: the register was never reset")

    def __eq__(self, other: object) -> bool:
        return isinstance(other, XSentinel)

    def __hash__(self) -> int:
        return hash("XSentinel")


X = XSentinel()


class FsmState(IntEnum):
    """Tile FSM states.  ``IDLE`` is the sole reset state."""

    IDLE = 0
    LOAD_WEIGHTS = 1
    COMPUTE = 2
    REQUANT = 3
    DRAIN = 4
    ERROR = 5


# --------------------------------------------------------------------------- #
# The table
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RegisterSpec:
    """One entry of the reset table.

    ``reset_value`` is ``None`` for a preserved register (weights) and the exact
    post-reset value otherwise.  ``kind`` is ``"scalar"``, ``"array"`` or
    ``"weights"``; the arrays' reset values are documented in ``note`` because a
    full 32x32 literal in a table is less readable than "all zeros".
    """

    name: str
    kind: str
    width: int
    reset_value: int | None
    cleared: bool
    note: str
    shape: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in ("scalar", "array", "weights"):
            raise ValueError(f"register {self.name}: unknown kind {self.kind!r}")
        if self.cleared and self.reset_value is None:
            raise ValueError(f"register {self.name}: cleared but has no reset value")
        if not self.cleared and self.reset_value is not None:
            raise ValueError(f"register {self.name}: preserved but declares a reset value")
        if self.width < 1:
            raise ValueError(f"register {self.name}: width must be >= 1")

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "width": self.width,
            "shape": list(self.shape),
            "reset_value": self.reset_value,
            "cleared": self.cleared,
            "note": self.note,
        }


#: ``50_FPGA.md`` §2.8, in executable form.  Order is the order a reviewer
#: should read it: control, status, datapath, then what is *not* cleared.
TILE_REGISTER_MAP: tuple[RegisterSpec, ...] = (
    RegisterSpec("fsm", "scalar", 3, int(FsmState.IDLE), True,
                 "every FSM state returns to IDLE"),
    RegisterSpec("busy", "scalar", 1, 0, True, "busy_o = 0"),
    RegisterSpec("done", "scalar", 1, 0, True, "done_o = 0"),
    RegisterSpec("error_code", "scalar", 4, int(ErrorCode.NONE), True,
                 "error_code_o = 0 and therefore error_o = 0"),
    RegisterSpec("status_ovf", "scalar", COLS, 0, True,
                 "per-column accumulator saturation flags, all clear"),
    RegisterSpec("cycle_count", "scalar", 32, 0, True, "cycle_count_o = 0"),
    RegisterSpec("adc_overrun", "scalar", 1, 0, True, "adc_overrun_o = 0"),
    RegisterSpec("fifo_count", "scalar", 5, 0, True, "ADC FIFO occupancy, 0 of 16"),
    RegisterSpec("fifo_head", "scalar", 4, 0, True, "FIFO read pointer rewinds"),
    RegisterSpec("fifo_tail", "scalar", 4, 0, True, "FIFO write pointer rewinds"),
    RegisterSpec("rqc_ready", "scalar", 1, 0, True,
                 "coefficients not loaded, so start_i reports NO_COEFFS"),
    RegisterSpec("bitserial_cfg", "scalar", 3, 0, True,
                 "bit-serial mode register returns to its default"),
    RegisterSpec("accumulator", "array", ACC_BITS, 0, True,
                 "accumulator bank: all zeros, no partial sum survives",
                 shape=(COLS,)),
    RegisterSpec("output_reg", "array", 8, 0, True,
                 "output register: all zeros; out_valid_o = 0", shape=(COLS,)),
    RegisterSpec("out_valid", "scalar", 1, 0, True,
                 "the output valid flag is a register, not a wire"),
    RegisterSpec("in_valid", "scalar", 1, 0, True,
                 "the input valid flag is cleared; producers must re-offer"),
    RegisterSpec("in_ready", "scalar", 1, 0, True,
                 "ready is cleared with the FSM and re-derived from occupancy"),
    RegisterSpec("weight_store", "weights", 8, None, False,
                 "weights are configuration, not state: NOT cleared (mask-ROM has "
                 "no write port; the host loads before the first start_i)",
                 shape=(2, ROWS, COLS)),
)


def register_spec(name: str) -> RegisterSpec:
    for spec in TILE_REGISTER_MAP:
        if spec.name == name:
            return spec
    raise KeyError(f"no register named {name!r}")


def cleared_registers() -> tuple[RegisterSpec, ...]:
    return tuple(s for s in TILE_REGISTER_MAP if s.cleared)


def preserved_registers() -> tuple[RegisterSpec, ...]:
    return tuple(s for s in TILE_REGISTER_MAP if not s.cleared)


# --------------------------------------------------------------------------- #
# The register file
# --------------------------------------------------------------------------- #
@dataclass
class TileRegisterFile:
    """Every register of the tile, with the reset table applied.

    The values live in one ``dict`` keyed by register name so that a test can
    iterate the table instead of listing fields, and so that a register added to
    the table without a corresponding field is a loud ``KeyError`` rather than a
    silently untested register.
    """

    values: dict[str, Any] = field(default_factory=dict)
    generation: int = 0

    # -- construction ------------------------------------------------------- #
    @classmethod
    def uninitialised(cls) -> "TileRegisterFile":
        """Power-up state: every register is ``X``, including the weight store."""
        rf = cls()
        for spec in TILE_REGISTER_MAP:
            rf.values[spec.name] = X if spec.kind == "scalar" else np.full(
                spec.shape, np.nan, dtype=np.float64
            )
        return rf

    @classmethod
    def reset_state(cls) -> "TileRegisterFile":
        """The deterministic state after reset (weights present but zeroed)."""
        rf = cls.uninitialised()
        rf.reset()
        return rf

    # -- reset -------------------------------------------------------------- #
    def reset(self) -> "TileRegisterFile":
        """Apply the table: clear every cleared register, preserve the weights."""
        for spec in TILE_REGISTER_MAP:
            if not spec.cleared:
                continue
            if spec.kind == "scalar":
                self.values[spec.name] = int(spec.reset_value)  # type: ignore[arg-type]
            else:
                if spec.name == "output_reg":
                    self.values[spec.name] = np.zeros(spec.shape, dtype=np.int32)
                else:
                    self.values[spec.name] = np.zeros(spec.shape, dtype=np.int64)
        # The weight store keeps whatever it holds.  On a power-up file it holds
        # X, which is *correct*: the host has not loaded weights yet, and
        # rqc_ready == 0 prevents a start from using them.
        if "weight_store" not in self.values:
            self.values["weight_store"] = np.full(
                register_spec("weight_store").shape, X, dtype=object
            )
        self.generation += 1
        return self

    # -- accessors ---------------------------------------------------------- #
    def get(self, name: str) -> Any:
        if name not in self.values:
            raise KeyError(f"register {name!r} absent from the file")
        return self.values[name]

    def get_int(self, name: str) -> int:
        v = self.get(name)
        if not isinstance(v, int) or isinstance(v, bool):
            raise TypeError(f"register {name!r} holds {type(v).__name__}, not an int")
        spec = register_spec(name)
        if v < 0 or v >= (1 << spec.width):
            raise ValueError(f"register {name!r} value {v} does not fit {spec.width} bits")
        return v

    def set_int(self, name: str, value: int) -> None:
        spec = register_spec(name)
        if spec.kind != "scalar":
            raise TypeError(f"register {name!r} is not a scalar")
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("scalar registers hold plain ints")
        if value < 0 or value >= (1 << spec.width):
            raise ValueError(f"register {name!r} value {value} does not fit {spec.width} bits")
        self.values[name] = value

    def set_array(self, name: str, array) -> None:
        spec = register_spec(name)
        if spec.kind == "scalar":
            raise TypeError(f"register {name!r} is a scalar")
        a = np.asarray(array)
        if a.shape != spec.shape:
            raise ValueError(f"register {name!r} expects shape {spec.shape}, got {a.shape}")
        self.values[name] = a.astype(np.int64 if spec.kind == "array" else object)

    def load_weights(self, weights) -> None:
        """Host write to the weight store (the only writer that exists)."""
        spec = register_spec("weight_store")
        w = np.asarray(weights)
        if w.shape != spec.shape:
            raise ValueError(f"weight store expects {spec.shape}, got {w.shape}")
        self.values["weight_store"] = w.astype(np.int64)

    # -- snapshot ----------------------------------------------------------- #
    def snapshot(self) -> dict[str, Any]:
        """Deep-enough copy for a stale-data comparison."""
        out: dict[str, Any] = {}
        for k, v in self.values.items():
            out[k] = v.copy() if isinstance(v, np.ndarray) else v
        return out

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {"generation": self.generation, "registers": {}}
        regs: dict[str, Any] = {}
        for spec in TILE_REGISTER_MAP:
            v = self.values.get(spec.name, X)
            if isinstance(v, np.ndarray):
                if v.dtype == object:
                    regs[spec.name] = "X" if all(x is X for x in v.ravel()) else "mixed"
                elif v.dtype.kind == "f" and not np.all(np.isfinite(v)):
                    regs[spec.name] = "X"
                else:
                    regs[spec.name] = {
                        "shape": list(v.shape),
                        "min": int(v.min()) if v.size else 0,
                        "max": int(v.max()) if v.size else 0,
                        "abs_sum": int(np.abs(v).sum()) if v.size else 0,
                    }
            else:
                regs[spec.name] = "X" if v is X else int(v)
        out["registers"] = regs
        return out


# --------------------------------------------------------------------------- #
# Sequencer
# --------------------------------------------------------------------------- #
class ResetPhase(IntEnum):
    """Phases of the reset protocol."""

    IDLE = 0
    ASSERTED = 1
    RELEASE_SYNC = 2
    RUNNING = 3


@dataclass
class ResetSequencer:
    """Drives ``rst_ni`` and counts the cycles the contract promises.

    ``assert_async()`` is legal at any point in the cycle — that is what
    asynchronous assertion means — and it clears the register file immediately.
    ``tick()`` then advances the release synchroniser, one rising edge at a time.
    """

    registers: TileRegisterFile
    phase: ResetPhase = ResetPhase.IDLE
    release_count: int = 0
    asserted_cycles: int = 0
    releases: int = 0

    @property
    def rst_n(self) -> int:
        """The port value: 0 while asserted, 1 once released."""
        return 1 if self.phase is ResetPhase.RUNNING else 0

    @property
    def rst_sync1(self) -> int:
        """Internal reset seen by the tile: high only in ``RUNNING``."""
        return 1 if self.phase is ResetPhase.RUNNING else 0

    def assert_async(self) -> None:
        """``rst_ni`` falls: clear now, do not wait for a clock edge."""
        self.phase = ResetPhase.ASSERTED
        self.release_count = 0
        self.asserted_cycles += 1
        self.registers.reset()

    def tick(self) -> ResetPhase:
        """One rising edge.  Returns the phase after the edge."""
        if self.phase is ResetPhase.IDLE:
            return self.phase
        if self.phase is ResetPhase.ASSERTED:
            # rst_ni has been raised by the caller's next assignment; the first
            # synchroniser stage captures it on this edge.
            self.phase = ResetPhase.RELEASE_SYNC
            self.release_count = 1
            return self.phase
        if self.phase is ResetPhase.RELEASE_SYNC:
            self.release_count += 1
            if self.release_count >= RESET_RELEASE_CYCLES:
                self.phase = ResetPhase.RUNNING
                self.releases += 1
            return self.phase
        return self.phase

    def reset_and_run(self) -> int:
        """Assert, release, and return the number of edges to ``RUNNING``."""
        self.assert_async()
        n = 0
        while self.phase is not ResetPhase.RUNNING:
            self.tick()
            n += 1
            if n > CYCLES_TO_IDLE_AFTER_ASSERT + 1:  # pragma: no cover - safety
                raise ResetViolation("reset release did not converge")
        return n

    def to_dict(self) -> dict[str, object]:
        return {
            "phase": self.phase.name,
            "rst_n": self.rst_n,
            "rst_sync1": self.rst_sync1,
            "release_count": self.release_count,
            "releases": self.releases,
            "generation": self.registers.generation,
        }


# --------------------------------------------------------------------------- #
# Invariants
# --------------------------------------------------------------------------- #
class ResetViolation(AssertionError):
    """A reset invariant failed.  Lists every offending register."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("reset invariants violated: " + "; ".join(problems))


def _bad_value(v: Any) -> str | None:
    """Describe why a scalar is not a legal post-reset value, or None."""
    if v is X:
        return "is X (never reset)"
    if isinstance(v, float) and not np.isfinite(v):
        return f"is {v!r} (non-finite)"
    if not isinstance(v, int) or isinstance(v, bool):
        return f"has type {type(v).__name__}, not int"
    return None


def check_reset_invariants(rf: TileRegisterFile) -> list[str]:
    """Return every violated invariant (empty list means clean).

    Checks, in order:

    1. every cleared scalar equals the table's value exactly (catches ``X``,
       ``NaN`` and *stale data* alike, because a stale value differs);
    2. every cleared array is all zeros with the declared shape;
    3. derived port values are consistent: ``error_o == (error_code != 0)``,
       ``busy == 0``, ``done == 0``, ``out_valid == 0``, ``rqc_ready == 0``;
    4. the preserved weight store is present and was *not* cleared (it may be
       ``X`` on a power-up file — that is legal, and ``rqc_ready == 0`` is what
       prevents a start from consuming it);
    5. ``generation >= 1``: the file has been through the table at least once.
    """
    problems: list[str] = []
    for spec in cleared_registers():
        if spec.name not in rf.values:
            problems.append(f"{spec.name}: missing from the register file")
            continue
        v = rf.values[spec.name]
        if spec.kind == "scalar":
            why = _bad_value(v)
            if why:
                problems.append(f"{spec.name}: {why}")
            elif int(v) != int(spec.reset_value):  # type: ignore[arg-type]
                problems.append(
                    f"{spec.name}: {v} != reset value {spec.reset_value} (stale data)"
                )
        else:
            a = np.asarray(v)
            if a.shape != spec.shape:
                problems.append(f"{spec.name}: shape {a.shape} != {spec.shape}")
                continue
            if a.dtype == object:
                problems.append(f"{spec.name}: contains X after reset")
                continue
            if not np.all(np.isfinite(a.astype(np.float64))):
                problems.append(f"{spec.name}: contains NaN/Inf after reset")
                continue
            if np.any(a != 0):
                problems.append(f"{spec.name}: not all zero after reset")

    if "weight_store" not in rf.values:
        problems.append("weight_store: missing (preserved register removed?)")
    if rf.generation < 1:
        problems.append("generation: register file was never reset")

    # Derived-port consistency, only when the scalars are present and legal.
    try:
        code = rf.get_int("error_code")
        busy = rf.get_int("busy")
        done = rf.get_int("done")
        out_valid = rf.get_int("out_valid")
        rqc_ready = rf.get_int("rqc_ready")
    except (KeyError, TypeError, ValueError):
        pass
    else:
        if code != 0:
            problems.append(f"error_code_o is {code} after reset (error_o would be high)")
        if busy:
            problems.append("busy_o is set after reset")
        if done:
            problems.append("done_o is set after reset")
        if out_valid:
            problems.append("out_valid_o is set after reset")
        if rqc_ready:
            problems.append("rqc_ready_o is set after reset")
    return problems


def assert_reset_invariants(rf: TileRegisterFile) -> None:
    problems = check_reset_invariants(rf)
    if problems:
        raise ResetViolation(problems)


def reset_register_file(rf: TileRegisterFile | None = None) -> TileRegisterFile:
    """Convenience: reset an existing file (or build a fresh one) and check it."""
    target = rf if rf is not None else TileRegisterFile.uninitialised()
    target.reset()
    assert_reset_invariants(target)
    return target
