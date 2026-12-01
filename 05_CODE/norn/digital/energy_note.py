"""Machine-checkable provenance notes for `EnergyLedger` events.

Why this module exists
======================
An energy ledger whose entries cannot be recomputed is a list of plausible
numbers.  A5's traceability audit (`benchmarks/energy/audit.py`) inverts each
event through the documented per-unit formula and asks two questions:

1. does the claimed joule value reproduce as ``per_unit(width) * n`` for an
   *integer* ``n``?
2. does the note state the width and the count, so that exactly **one**
   interpretation fits?

The original notes named the operation but not its operands, so a value such as
``2.048e-08 J`` was consistent with ``sram_read(bits=2, n=65536)``,
``bits=4, n=32768`` and ``bits=8, n=16384`` alike — unauditable (finding P-002).

The convention
==============
Every note is ``<formula>(<operand>=<value>, ...)`` with at least one numeric
operand, and the formula name matches a rule in the audit.  Examples::

    sram_read(n_bits=131072, width=8b, n_codes=16384)
    sram_write(n_bits=262144, width=8b, n_codes=32768)
    dram_read(n_bytes=4096, n_bits=32768, width=8b, n_bursts=64)
    mac_int8(count=8192, weight_bits=8b, act_bits=8b, acc_bits=32b)
    int32_add(count=16, operation=requant)

The auditor's `_infer_bits` reads the *first* width-like token, so the width it
will use is `width=Nb` for memory notes and `intNb` for MAC notes.  `intN` comes
first in the MAC note on purpose: that is the width `mac_energy` is priced at,
and it is what the auditor must recover.  Every note here is validated against
`audit_event` in `tests/unit/test_digital_energy_note.py`, so a future format
change that breaks the audit fails a test instead of silently producing
unverifiable numbers.

Units
=====
``n_bits`` is a bit count, ``n_codes``/``count`` are operation counts, ``width``
is bits per code, ``n_bytes``/``n_bursts`` are DRAM transfer terms.  Counts are
integers by construction: the audit rejects a non-integer operand count, and a
fractional count means the energy formula and the note disagree about what one
operation is.
"""

from __future__ import annotations

__all__ = [
    "sram_note",
    "dram_note",
    "mac_note",
    "requant_note",
    "quant_note",
    "parse_note",
    "NOTE_PATTERN",
]

import re

#: One `name=value` operand.  Values are integers or decimals (optionally with a
#: `b` bit-width suffix, as in `width=8b`) or a bare word (as in
#: `operation=requant`).  The parser strips the suffix; only the numeric operands
#: are used for recomputation.
NOTE_PATTERN = re.compile(
    r"^(?P<formula>[a-z][a-z0-9_]*)\("
    r"(?P<operands>[a-z][a-z0-9_]*=(?:[0-9.eE+-]+[bB]?|[a-z][a-z0-9_]*)"
    r"(?:,\s*[a-z][a-z0-9_]*=(?:[0-9.eE+-]+[bB]?|[a-z][a-z0-9_]*))*)\)$"
)


def _fmt_int(value) -> int:
    """Round a count to an integer and check it really is one.

    A fractional operand count is not a rounding nuisance: it means the joule
    value and the stated formula disagree, which is exactly the ambiguity the
    audit exists to catch.  Refusing here keeps that error local.
    """
    v = int(round(float(value)))
    if abs(float(value) - v) > 1e-9 * max(1.0, abs(float(value))):
        raise ValueError(f"operand count {value!r} is not an integer")
    if v < 0:
        raise ValueError(f"operand count {value!r} is negative")
    return v


# --------------------------------------------------------------------------- #
# Memory
# --------------------------------------------------------------------------- #
def sram_note(
    operation: str,
    n_bits: int,
    width_bits: int,
    n_codes: int | None = None,
    *,
    layer: str = "",
    bank: int | None = None,
) -> str:
    """Note for one SRAM read or write.

    ``n_codes`` is the number of codes moved; it defaults to ``n_bits/width_bits``.
    Stating it makes the note read like the hardware operation (a count of codes
    at a declared width) rather than a bare bit total, which is what lets a
    reviewer check the *width* independently of the joule value.
    """
    if n_bits < 0:
        raise ValueError("n_bits must be non-negative")
    if width_bits < 1:
        raise ValueError("width_bits must be >= 1")
    codes = _fmt_int(n_bits / width_bits) if n_codes is None else _fmt_int(n_codes)
    verb = "sram_write" if operation.split("_")[-1] in ("write", "program") else "sram_read"
    parts = [f"n_bits={int(n_bits)}", f"width={int(width_bits)}b", f"n_codes={codes}"]
    if bank is not None:
        parts.append(f"bank={int(bank)}")
    body = f"{verb}({', '.join(parts)})"
    prefix = f"layer {layer}: " if layer else ""
    return f"{prefix}{body}"


def dram_note(
    *,
    n_bytes: float,
    n_bits: int,
    width_bits: int,
    n_bursts: int,
    operation: str = "dram_read",
    layer: str = "",
) -> str:
    """Note for a DRAM transfer.

    ``n_bits`` is the *burst-rounded* bit count the cost is billed on (DRAM
    cannot move less than one burst, so ``n_bits = n_bursts * burst_bytes * 8``).
    It comes first so the auditor's width inference cannot latch onto a byte
    count by accident; ``width=Nb`` then pins the code width.
    """
    if width_bits < 1:
        raise ValueError("width_bits must be >= 1")
    body = (
        f"dram_read(n_bits={int(n_bits)}, width={int(width_bits)}b, "
        f"n_bytes={_fmt_int(n_bytes)}, n_bursts={_fmt_int(n_bursts)})"
    )
    prefix = f"layer {layer}: " if layer else ""
    return f"{prefix}{body}"


# --------------------------------------------------------------------------- #
# Compute
# --------------------------------------------------------------------------- #
def mac_note(
    *,
    count: int,
    weight_bits: int,
    act_bits: int,
    acc_bits: int,
    layer: str = "",
) -> str:
    """Note for integer MAC energy.

    The formula name carries the *billed* weight width (``mac_int8``) because
    `norn.core.energy.mac_energy` prices INT4 and INT8 differently and nothing
    else.  ``act_bits`` and ``acc_bits`` are stated for the reviewer but do not
    change the price; the tech table has no separate activation term.
    """
    if weight_bits not in (4, 8):
        raise ValueError(f"mac_energy is only modelled for INT4/INT8, not {weight_bits}")
    body = (
        f"mac_int{int(weight_bits)}(count={_fmt_int(count)}, "
        f"weight_bits={int(weight_bits)}b, act_bits={int(act_bits)}b, "
        f"acc_bits={int(acc_bits)}b)"
    )
    prefix = f"layer {layer}: " if layer else ""
    return f"{prefix}{body}"


def requant_note(*, count: int, acc_bits: int = 32, out_bits: int | None = None,
                 layer: str = "") -> str:
    """Note for requantisation energy: one int32 multiply-add per output code."""
    parts = [f"count={_fmt_int(count)}", f"acc_bits={int(acc_bits)}b"]
    if out_bits is not None:
        parts.append(f"out_bits={int(out_bits)}b")
    body = f"int32_add({', '.join(parts)}, operation=requant)"
    prefix = f"layer {layer}: " if layer else ""
    return f"{prefix}{body}"


def quant_note(*, count: int, bits: int, layer: str = "") -> str:
    """Note for offline weight quantisation: one int32 add per weight."""
    body = f"int32_add(count={_fmt_int(count)}, operation=quantise, width={int(bits)}b)"
    prefix = f"layer {layer}: " if layer else ""
    return f"{prefix}{body}"


# --------------------------------------------------------------------------- #
# Checker (used by the tests and available to callers)
# --------------------------------------------------------------------------- #
def parse_note(note: str) -> dict[str, object]:
    """Parse a note into ``{"formula": str, "operands": {name: value}}``.

    The layer prefix, when present, is preserved under ``"layer"``.  Raises
    ``ValueError`` for a note that does not follow the convention, which is what
    the unit test relies on.
    """
    text = note.strip()
    layer = ""
    if text.startswith("layer ") and ": " in text:
        layer, text = text[len("layer "):].split(": ", 1)
    m = NOTE_PATTERN.match(text)
    if m is None:
        raise ValueError(f"note does not follow '<formula>(<name>=<value>, ...)': {note!r}")
    operands: dict[str, object] = {}
    for item in m.group("operands").split(","):
        key, _, raw = item.strip().partition("=")
        key = key.strip()
        # `width=8b` / `acc_bits=32b` carry a unit suffix; keep the number.
        raw = raw.strip().rstrip("bB")
        try:
            val: object = int(raw)
        except ValueError:
            try:
                val = float(raw)
            except ValueError:
                val = raw  # a bare word such as `operation=requant`
        operands[key] = val
    return {"formula": m.group("formula"), "operands": operands, "layer": layer}
