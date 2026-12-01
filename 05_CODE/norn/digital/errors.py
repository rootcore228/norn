"""In-band error contract: status registers, sticky flags and the codes on the port.

Why this module exists
======================
The Phase-5 readiness audit found 93 bare ``raise`` statements in
``norn/digital/`` and no error code that a host could read back from a port.
A Python exception is not a hardware behaviour: it unwinds a stack that silicon
does not have.  What silicon has is

    error_o        = (error_code_o != 0)          one bit, sticky
    error_code_o   = 4 bits, first nonzero code latched
    status_ovf_o   = COLS bits, per-column saturation flags

and that is the contract this module declares.  ``03_REPORTS/50_FPGA.md`` §2.9
fixes codes 1..6; this module keeps them exactly and adds the three
**simulation-boundary** codes the software needs (7..9) *above* the ones the
RTL spec assigns, so a 4-bit port can still carry every code in this file.

Saturation is deliberately *not* an error code
==============================================
A saturated accumulator is a legal arithmetic outcome, not a protocol fault:
the datapath produces ``+2**31-1`` and the requantiser turns it into ``+127``,
which is the same output clipping would have produced anyway
(``50_FPGA.md`` §2.9, "accumulator saturation is not an error").  Two
consequences that this module encodes:

* saturation sets a bit in ``status_ovf_o`` (one per output column, sticky) and
  never touches ``error_code_o``;
* because the flag is sticky, a host that clears it must do so explicitly, and
  the interface is ``clear_error()`` — the same call that unlatches the code.
  There is no "self-clearing on read": a status register that clears when read
  loses the event between the read and the handling.

Sticky, first-wins
==================
``error_code_o`` holds the **first** nonzero code until ``reset`` (or an
explicit, host-driven ``clear_error``).  Later faults do not overwrite it; they
are counted in ``events`` so a developer can see the full history while the
port stays deterministic.  Property F4 of the verification ladder
(``50_FPGA.md`` §3) is exactly this statement.

Parity and non-finite data
==========================
The analog boundary can hand the digital core a code that no quantiser produced
(``-128`` from an 8-bit ADC is legal and passes through; ``NaN``/``Inf`` is
not).  ``INVALID_DATA`` and ``PARITY`` are boundary faults: they are detected by
the *simulator* wrapper, because there is no such thing as a NaN in an integer
datapath — which is precisely why the check has to happen at the boundary and
be reported in-band rather than raised into a Python caller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Iterable

import numpy as np

__all__ = [
    "ErrorCode",
    "ErrorEvent",
    "ErrorLatch",
    "NornDigitalError",
    "NarrowingResult",
    "BoundaryCheck",
    "clip_accumulator",
    "narrow_codes",
    "detect_nonfinite",
    "parity_of",
    "check_parity",
    "check_boundary",
]


# --------------------------------------------------------------------------- #
# Codes
# --------------------------------------------------------------------------- #
class ErrorCode(IntEnum):
    """In-band error codes.

    ``0`` means "no error" and is the reset value of the port.  Codes ``1..6``
    are the RTL specification's (``50_FPGA.md`` §2.9) and must not be
    renumbered: they are what the SystemVerilog will emit.  ``7..9`` are the
    software-boundary codes this module adds; they fit the same 4-bit port.
    """

    NONE = 0
    #: ``start_i`` asserted while ``rqc_ready_o == 0``: no coefficients loaded.
    NO_COEFFS = 1
    #: The ADC FIFO was read while empty (``adc_ready_o == 0`` violation).
    ADC_OVERRUN = 2
    #: ``start_i`` asserted while ``busy_o == 1``.
    START_WHILE_BUSY = 3
    #: ``rqc_m0_i >= 2**31`` or ``rqc_shift_i > 62``.
    BAD_COEFF = 4
    #: A weight row index outside the declared row count.
    ROW_COUNT = 5
    #: Bit-serial configuration changed while the mode was active.
    BITSERIAL_CONFLICT = 6
    #: ``valid`` dropped without ``ready``, or payload moved under an active
    #: ``valid``: a violation of protocol rule P1 (``protocol.py``).
    PROTOCOL_VIOLATION = 7
    #: A non-finite or out-of-range value arrived at the simulator boundary.
    INVALID_DATA = 8
    #: A parity check over a code word failed.
    PARITY = 9

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return self.name


#: Codes the RTL specification assigns (``50_FPGA.md`` §2.9).  Anything outside
#: this set is a software-boundary code and must not be emitted by RTL.
RTL_ERROR_CODES: tuple[ErrorCode, ...] = (
    ErrorCode.NONE,
    ErrorCode.NO_COEFFS,
    ErrorCode.ADC_OVERRUN,
    ErrorCode.START_WHILE_BUSY,
    ErrorCode.BAD_COEFF,
    ErrorCode.ROW_COUNT,
    ErrorCode.BITSERIAL_CONFLICT,
)

#: Width of ``error_code_o`` in the tile specification.
ERROR_CODE_BITS = 4


# --------------------------------------------------------------------------- #
# Exception carrying a code
# --------------------------------------------------------------------------- #
class NornDigitalError(Exception):
    """A Python exception that still owns an in-band code.

    Raised by the *software* model when a caller violates a contract the
    hardware could only report.  The same event, delivered by hardware, is an
    `ErrorLatch` state; carrying the code on the exception keeps the two paths
    comparable in tests and in logs.
    """

    def __init__(self, code: ErrorCode, detail: str = "") -> None:
        self.code = ErrorCode(code)
        self.detail = detail
        super().__init__(f"{self.code.name}: {detail}" if detail else self.code.name)

    @property
    def error_o(self) -> bool:
        return self.code is not ErrorCode.NONE


@dataclass(frozen=True)
class ErrorEvent:
    """One fault that reached the status register, with the cycle it arrived."""

    code: ErrorCode
    cycle: int
    detail: str = ""

    def to_dict(self) -> dict[str, object]:
        return {"code": int(self.code), "name": self.code.name,
                "cycle": self.cycle, "detail": self.detail}


# --------------------------------------------------------------------------- #
# Saturation: a status flag, never an error code
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class NarrowingResult:
    """What a narrowing/quantising step did, and which lanes it clipped.

    ``saturated`` uses the *asymmetric* accumulator range
    ``[-2**(bits-1), 2**(bits-1)-1]`` because that is what a saturating
    two's-complement register does, and `norn.digital.mac.mac_array_full` models
    the same thing.  ``narrow_codes`` uses the *symmetric* code range
    ``[-qmax, qmax]`` because Norn's quantisers never emit ``-2**(b-1)``
    (contract §3).  The two ranges differ by exactly one code at the bottom, and
    keeping the functions separate is what stops that difference from being
    applied in the wrong place.
    """

    values: np.ndarray
    saturated: np.ndarray  # bool: lane was clipped
    n_positive: int
    n_negative: int
    bits: int

    @property
    def any_saturated(self) -> bool:
        return bool(np.any(self.saturated))

    @property
    def saturation_fraction(self) -> float:
        return float(np.mean(self.saturated)) if self.saturated.size else 0.0

    @property
    def column_mask(self) -> int:
        """Saturation lanes as a bit mask, the shape of ``status_ovf_o``."""
        m = 0
        for i, flag in enumerate(np.ravel(self.saturated)):
            if flag:
                m |= 1 << int(i)
        return m

    def to_dict(self) -> dict[str, object]:
        return {
            "bits": self.bits,
            "lanes": int(self.saturated.size),
            "n_positive": self.n_positive,
            "n_negative": self.n_negative,
            "saturation_fraction": self.saturation_fraction,
            "column_mask": self.column_mask,
        }


def clip_accumulator(values, bits: int = 32) -> NarrowingResult:
    """Saturate an int64 accumulator into a ``bits``-wide two's-complement register.

    Asymmetric range, matching ``50_FPGA.md`` §2.9 and `mac_array_full`:
    ``lo = -2**(bits-1)``, ``hi = +2**(bits-1)-1``.
    """
    if not 8 <= bits <= 64:
        raise ValueError(f"accumulator bits={bits} outside modelled range 8..64")
    a = np.asarray(values, dtype=np.int64)
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    hi_mask = a > hi
    lo_mask = a < lo
    out = np.clip(a, lo, hi).astype(np.int64 if bits > 32 else np.int32)
    return NarrowingResult(values=out, saturated=hi_mask | lo_mask,
                           n_positive=int(np.count_nonzero(hi_mask)),
                           n_negative=int(np.count_nonzero(lo_mask)), bits=bits)


def narrow_codes(values, bits: int = 8) -> NarrowingResult:
    """Round-and-saturate real values into symmetric ``bits``-wide codes.

    Two rounding points, and this is the second one: RNE then clamp.  Used by the
    golden-vector generator for the requantisation stage, so that the vector
    file and the simulator share one implementation of the narrowing rule.
    """
    if not 2 <= bits <= 32:
        raise ValueError(f"code bits={bits} outside modelled range 2..32")
    a = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError("narrow_codes received non-finite input")
    qmax = (1 << (bits - 1)) - 1
    r = np.rint(a)
    hi_mask = r > qmax
    lo_mask = r < -qmax
    out = np.clip(r, -qmax, qmax).astype(np.int64)
    return NarrowingResult(values=out, saturated=hi_mask | lo_mask,
                           n_positive=int(np.count_nonzero(hi_mask)),
                           n_negative=int(np.count_nonzero(lo_mask)), bits=bits)


# --------------------------------------------------------------------------- #
# Boundary checks: NaN/Inf and parity
# --------------------------------------------------------------------------- #
def detect_nonfinite(a) -> np.ndarray:
    """Boolean mask of non-finite entries (NaN, +Inf, -Inf) in a float array."""
    arr = np.asarray(a)
    if arr.dtype.kind == "f":
        return ~np.isfinite(arr)
    return np.zeros(arr.shape, dtype=bool)


def parity_of(codes, bits: int = 8) -> int:
    """XOR parity over the code words of an integer array, LSB-first.

    Parity is modelled over the *stored code words*, not over a byte stream: the
    memory macro that will carry it computes one parity bit per word, and the
    word width is the code width.  An odd count of set bits gives ``1``.

    A signed array is legal input — its stored word is the two's-complement bit
    pattern — so both ``[-2**(b-1), 2**b-1]`` signed codes and raw unsigned words
    are accepted, and anything outside the union of those two ranges is rejected
    rather than silently masked.
    """
    if bits < 1:
        raise ValueError("bits must be >= 1")
    c = np.asarray(codes, dtype=np.int64)
    lo = -(1 << (bits - 1))
    hi = (1 << bits) - 1
    if c.size and (int(c.min()) < lo or int(c.max()) > hi):
        raise ValueError(f"codes outside the {bits}-bit word range [{lo}, {hi}]")
    u = c & ((1 << bits) - 1)
    acc = 0
    for b in range(bits):
        acc ^= int(np.count_nonzero((u >> b) & 1) & 1)
    return acc


def check_parity(codes, expected: int, bits: int = 8) -> bool:
    """Compare a computed parity with the stored one."""
    if expected not in (0, 1):
        raise ValueError("expected parity must be 0 or 1")
    return parity_of(codes, bits) == expected


@dataclass(frozen=True)
class BoundaryCheck:
    """Result of validating a payload at the simulator/hardware boundary."""

    ok: bool
    code: ErrorCode
    n_nonfinite: int = 0
    n_out_of_range: int = 0
    observed_min: int | None = None
    observed_max: int | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "code": int(self.code),
            "name": self.code.name,
            "n_nonfinite": self.n_nonfinite,
            "n_out_of_range": self.n_out_of_range,
            "observed_min": self.observed_min,
            "observed_max": self.observed_max,
            "detail": self.detail,
        }


def check_boundary(values, bits: int = 8, *, allow_twos_complement_min: bool = True) -> BoundaryCheck:
    """Validate a boundary payload: finite, and inside a ``bits``-wide code range.

    ``allow_twos_complement_min`` is True for the ADC path, which legitimately
    emits ``-2**(b-1)`` (``-128`` at 8 bits) and the tile passes it through
    unchanged — ``50_FPGA.md`` §2.9 is explicit that golden vectors must contain
    that value.  Set it False for activation/weight codes, where the symmetric
    quantiser's range is the contract.
    """
    arr = np.asarray(values)
    if arr.dtype.kind == "f":
        bad = detect_nonfinite(arr)
        n_bad = int(np.count_nonzero(bad))
        if n_bad:
            return BoundaryCheck(ok=False, code=ErrorCode.INVALID_DATA,
                                 n_nonfinite=n_bad,
                                 detail=f"{n_bad} non-finite value(s) at the boundary")
        arr = np.rint(arr).astype(np.int64)
    else:
        arr = arr.astype(np.int64)
        n_bad = 0
    lo = -(1 << (bits - 1)) if allow_twos_complement_min else -((1 << (bits - 1)) - 1)
    hi = (1 << (bits - 1)) - 1
    oor = (arr < lo) | (arr > hi)
    n_oor = int(np.count_nonzero(oor))
    if n_oor:
        return BoundaryCheck(
            ok=False, code=ErrorCode.INVALID_DATA, n_out_of_range=n_oor,
            observed_min=int(arr.min()), observed_max=int(arr.max()),
            detail=f"{n_oor} code(s) outside [{lo},{hi}] at {bits} bits",
        )
    return BoundaryCheck(
        ok=True, code=ErrorCode.NONE,
        observed_min=int(arr.min()) if arr.size else None,
        observed_max=int(arr.max()) if arr.size else None,
    )


# --------------------------------------------------------------------------- #
# The status register
# --------------------------------------------------------------------------- #
@dataclass
class ErrorLatch:
    """``error_o`` / ``error_code_o`` / ``status_ovf_o``, with sticky semantics.

    ``error_code``
        First nonzero code since the last clear/reset.  Later faults are recorded
        in ``events`` and counted in ``dropped_events`` but do not overwrite it
        (property F4).
    ``status_ovf``
        Bit mask of columns that saturated.  Sticky and independent of the error
        code: saturation is not an error.
    """

    error_code: ErrorCode = ErrorCode.NONE
    status_ovf: int = 0
    events: list[ErrorEvent] = field(default_factory=list)
    saturation_columns: set[int] = field(default_factory=set)
    n_parity_errors: int = 0
    n_invalid_data: int = 0
    _cleared: int = 0

    # -- raising ----------------------------------------------------------- #
    def raise_error(self, code: ErrorCode | int, *, cycle: int = 0, detail: str = "") -> bool:
        """Latch a fault.  Returns True if this call *set* ``error_code``.

        ``NONE`` is a no-op (asserting "no error" must not erase one), and a
        later fault after the first latched one returns False but is still
        recorded — that is what makes the history debuggable without breaking
        first-wins determinism.
        """
        c = ErrorCode(code)
        if c is ErrorCode.NONE:
            return False
        self.events.append(ErrorEvent(code=c, cycle=cycle, detail=detail))
        if c is ErrorCode.PARITY:
            self.n_parity_errors += 1
        if c is ErrorCode.INVALID_DATA:
            self.n_invalid_data += 1
        if self.error_code is ErrorCode.NONE:
            self.error_code = c
            return True
        return False

    def set_saturation(self, mask: int, *, cycle: int = 0) -> int:
        """OR a saturation column mask into ``status_ovf``.  Never sets a code."""
        if mask < 0:
            raise ValueError("saturation mask must be non-negative")
        new = mask & ~self.status_ovf
        self.status_ovf |= mask
        for col in range(mask.bit_length()):
            if new & (1 << col):
                self.saturation_columns.add(col)
        if new:
            self.events.append(
                ErrorEvent(code=ErrorCode.NONE, cycle=cycle,
                           detail=f"saturation mask 0x{new:x} (status_ovf only)")
            )
        return new

    def observe_narrowing(self, result: NarrowingResult, *, cycle: int = 0,
                          column_base: int = 0) -> int:
        """Fold a `NarrowingResult` into ``status_ovf`` (shifted by ``column_base``)."""
        if column_base < 0:
            raise ValueError("column_base must be non-negative")
        return self.set_saturation(result.column_mask << column_base, cycle=cycle)

    def observe_boundary(self, check: BoundaryCheck, *, cycle: int = 0,
                         detail: str = "") -> bool:
        if check.ok:
            return False
        return self.raise_error(check.code, cycle=cycle,
                               detail=detail or check.detail)

    # -- clearing ---------------------------------------------------------- #
    def clear_error(self) -> None:
        """Explicit host clear: unlatches the code and the saturation flags.

        Called only from the host side (register write) or from ``reset``.  The
        event history is kept — clearing a *port* must not erase the audit trail.
        """
        self.error_code = ErrorCode.NONE
        self.status_ovf = 0
        self.saturation_columns.clear()
        self._cleared += 1

    def reset(self) -> None:
        """``rst_n`` behaviour: same as `clear_error` plus history erased."""
        self.clear_error()
        self.events.clear()
        self.n_parity_errors = 0
        self.n_invalid_data = 0

    # -- port view --------------------------------------------------------- #
    @property
    def error(self) -> bool:
        """``error_o``."""
        return self.error_code is not ErrorCode.NONE

    @property
    def error_o(self) -> bool:
        return self.error

    @property
    def n_events(self) -> int:
        return len(self.events)

    def fault_codes(self) -> list[int]:
        """Every distinct code seen since the last reset, in arrival order."""
        out: list[int] = []
        for e in self.events:
            if e.code is not ErrorCode.NONE and int(e.code) not in out:
                out.append(int(e.code))
        return out

    def to_dict(self) -> dict[str, object]:
        return {
            "error_o": self.error,
            "error_code": int(self.error_code),
            "error_name": self.error_code.name,
            "status_ovf": self.status_ovf,
            "saturation_columns": sorted(self.saturation_columns),
            "n_events": self.n_events,
            "fault_codes": self.fault_codes(),
            "n_parity_errors": self.n_parity_errors,
            "n_invalid_data": self.n_invalid_data,
        }


# --------------------------------------------------------------------------- #
# Helpers used by the tile model and the golden-vector generator
# --------------------------------------------------------------------------- #
def require_codes(codes, bits: int, what: str = "codes") -> None:
    """Raise `NornDigitalError` (INVALID_DATA) if codes violate the declared range."""
    check = check_boundary(codes, bits, allow_twos_complement_min=False)
    if not check.ok:
        raise NornDigitalError(check.code, f"{what}: {check.detail}")


def first_fault(codes: Iterable[ErrorCode]) -> ErrorCode:
    """First nonzero code of an iterable, or NONE."""
    for c in codes:
        if ErrorCode(c) is not ErrorCode.NONE:
            return ErrorCode(c)
    return ErrorCode.NONE


def saturation_from_accumulator(values, acc_bits: int = 32) -> ErrorLatch:
    """Convenience: latch whose ``status_ovf`` reflects an accumulator array."""
    latch = ErrorLatch()
    latch.observe_narrowing(clip_accumulator(values, acc_bits))
    return latch


def is_finite_scalar(x: object) -> bool:
    """True for a real, finite number (used by the reset invariant checks)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
