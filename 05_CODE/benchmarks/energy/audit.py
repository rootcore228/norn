"""Independent energy audit.

What this does
==============
`norn.core.energy.EnergyLedger` is append-only and trusts whatever a component
puts in it.  That is not evidence — it is a claim.  This module re-derives every
energy term from the *stated formula* in `norn/core/energy.py` and compares it to
the ledger contents, so a report built on the ledger is defensible.

It also enforces provenance discipline, which is where fake numbers enter:

* ``measured`` is impossible in this environment (there is no power meter) and
  the ledger already refuses it; we independently refuse it too.
* every ``estimated`` event must carry a non-empty note naming its basis.
* every ``simulated`` event must come from a model we can name.
* an event whose value cannot be reproduced from a documented formula is an
  **unauditable claim**, and is reported as a finding, not a warning.

Three verdicts, because "matches a formula" has two strengths
=============================================================
A ledger event holds a *total* energy with the operation count folded in, so
verification means inverting the formula.  Three outcomes are distinguished,
and collapsing them would be dishonest:

``VERIFIED``
    The note or operation string states the operand width, and the energy equals
    ``formula(bits) * n`` for a positive integer ``n``.  Fully traceable.
``UP_TO_OPERAND``
    The width is not stated, but the energy is an exact integer multiple of the
    per-unit cost for *some* plausible width.  This proves the number is
    internally consistent with the technology table but **not** traceable to a
    specific operation count.  Reported as a MEDIUM finding: the note should
    cite the count.
``UNREPRODUCIBLE``
    No documented formula produces the number at any operand width.  This is a
    defect in the event, not a formatting problem.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np

from norn.core.energy import (
    DEFAULT_TECH,
    EnergyEvent,
    EnergyLedger,
    TechPoint,
    adc_energy,
    dac_energy,
    dram_read_energy,
    mac_energy,
    sram_read_energy,
)

__all__ = [
    "Verdict",
    "AuditRule",
    "EventAudit",
    "AuditReport",
    "audit_ledger",
    "audit_event",
    "landauer_j",
    "sanity_check_energy",
    "SanityFinding",
]

LANDAUER_J_PER_BIT_300K = 1.380649e-23 * 300.0 * np.log(2.0)


def landauer_j(n_bits: int, temperature_k: float = 300.0) -> float:
    """Landauer limit for `n_bits` irreversible bit erasures."""
    return n_bits * 1.380649e-23 * temperature_k * np.log(2.0)


class Verdict:
    VERIFIED = "VERIFIED"
    UP_TO_OPERAND = "UP_TO_OPERAND"
    UNREPRODUCIBLE = "UNREPRODUCIBLE"
    UNVERIFIABLE = "UNVERIFIABLE"  # simulated-from-solve, cannot re-derive from ledger
    PROVENANCE = "PROVENANCE"  # formula fine, provenance discipline violated


@dataclass(frozen=True)
class AuditRule:
    """One reproducible energy formula, in per-unit form.

    ``per_unit(bits)`` is the cost of ONE operation (one conversion, one MAC,
    one bit transferred).  ``%``-format in the formula string documents it.
    """

    name: str
    formula: str
    components: frozenset[str]
    per_unit: Callable[[int], float]
    unit: str = "operation"
    needs_bits: bool = True


@dataclass
class EventAudit:
    index: int
    component: str
    operation: str
    claimed_j: float
    provenance: str
    note: str
    count: int
    verdict: str = Verdict.UNREPRODUCIBLE
    rule: str | None = None
    reproduced_j: float | None = None
    n_units: int | None = None
    unit: str | None = None
    bits: int | None = None
    #: True when the number is reproduced *and* the formula is pinned down to a
    #: single (rule, width) by an explicit hint in the note.  False means the
    #: value is consistent with the table but the note does not say which
    #: interpretation was intended.
    traceable: bool = False
    #: How many (rule, width) pairs reproduce the value.  >1 means the ledger
    #: event is ambiguous and cannot, on its own, support an attribution claim.
    n_matches: int = 0
    findings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """A finding is raised only for an unreproducible value or bad provenance."""
        return self.verdict in (Verdict.VERIFIED, Verdict.UP_TO_OPERAND, Verdict.UNVERIFIABLE)

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "component": self.component,
            "operation": self.operation,
            "claimed_j": self.claimed_j,
            "provenance": self.provenance,
            "note": self.note,
            "count": self.count,
            "verdict": self.verdict,
            "rule": self.rule,
            "reproduced_j": self.reproduced_j,
            "n_units": self.n_units,
            "unit": self.unit,
            "bits": self.bits,
            "traceable": self.traceable,
            "n_matches": self.n_matches,
            "ok": self.ok,
            "findings": self.findings,
        }


# --------------------------------------------------------------------------- #
# Rules: per-unit costs, straight from norn/core/energy.py
# --------------------------------------------------------------------------- #
_RULES: tuple[AuditRule, ...] = (
    AuditRule(
        "adc_walden",
        "E = fom_adc * 2**bits per conversion",
        frozenset({"adc", "adc_conversion"}),
        lambda b: adc_energy(b),
        "ADC conversion",
    ),
    AuditRule(
        "dac_walden",
        "E = fom_dac * 2**bits per conversion",
        frozenset({"dac", "dac_conversion"}),
        lambda b: dac_energy(b),
        "DAC conversion",
    ),
    AuditRule(
        "digital_mac",
        "E = e_mac_int{bits} + e_add_int32 per MAC",
        frozenset({"digital_mac", "mac"}),
        lambda b: mac_energy(b),
        "MAC",
    ),
    AuditRule(
        "sram_read",
        "E = e_sram_bit * bits per bit read",
        frozenset({"digital_sram", "sram"}),
        lambda b: sram_read_energy(b),
        "SRAM bit read",
    ),
    AuditRule(
        "sram_write",
        "E = e_sram_bit_write * bits per bit written",
        frozenset({"digital_sram", "sram"}),
        lambda b: DEFAULT_TECH.e_sram_bit_write * b,
        "SRAM bit write",
    ),
    AuditRule(
        "dram_read",
        "E = e_dram_bit * bits per bit read",
        frozenset({"dram", "hbm"}),
        lambda b: dram_read_energy(b),
        "DRAM bit",
    ),
    AuditRule(
        "noc_bit",
        "E = e_noc_bit_mm * bits * length per transfer",
        frozenset({"noc", "interconnect"}),
        lambda b: DEFAULT_TECH.e_noc_bit_mm * b,
        "NoC bit",
    ),
    AuditRule(
        "serdes_bit",
        "E = e_serdes_bit * bits per bit",
        frozenset({"serdes"}),
        lambda b: DEFAULT_TECH.e_serdes_bit * b,
        "SerDes bit",
    ),
    AuditRule(
        "int32_add",
        "E = e_add_int32 per integer add / requantise",
        frozenset({"controller", "flop", "register"}),
        lambda b: DEFAULT_TECH.e_add_int32,
        "int32 add",
        needs_bits=False,
    ),
    AuditRule(
        "flop_toggle",
        "E = e_flop_bit * bits per register toggle",
        frozenset({"controller", "flop", "register"}),
        lambda b: DEFAULT_TECH.e_flop_bit * b,
        "register bit",
    ),
)

#: Rules whose applicability depends on *which* operation was recorded, not just
#: the component.  Without this, an SRAM write priced at the write cost would be
#: "verified" against the read cost and the difference silently absorbed into the
#: operation count — exactly the kind of looseness this module exists to stop.
def _rule_applies(rule: AuditRule, ev: EnergyEvent) -> bool:
    op = f"{ev.operation} {ev.note}".lower()
    if rule.name == "sram_write":
        return any(k in op for k in ("write", "program", "store"))
    if rule.name == "sram_read":
        return not any(k in op for k in ("write", "program", "store"))
    if rule.name == "int32_add":
        return any(k in op for k in ("requant", "quant", "add", "accum"))
    if rule.name == "flop_toggle":
        return not any(k in op for k in ("requant", "quant", "add", "accum"))
    return True

#: Components whose energy must come from the electrical solve.  A closed
#: formula cannot reproduce them from the ledger alone; we mark them
#: UNVERIFIABLE and demand the solve be cited, rather than pretending.
_SOLVE_COMPONENTS = frozenset({"crossbar", "analog_cim", "tia"})

_PLAUSIBLE_BITS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 32, 64)


def _infer_bits(ev: EnergyEvent) -> int | None:
    """Recover an operand width from the operation string or note, if stated."""
    import re

    s = f"{ev.operation} {ev.note}".lower()
    # ordered patterns, most explicit first
    for pat in (
        r"int(\d+)",
        r"(\d+)\s*[-_]?\s*bit",
        r"\b(\d+)b\b",
        r"_(\d+)b_",
        r"(\d+)b-",
    ):
        m = re.search(pat, s)
        if m:
            v = int(m.group(1))
            if 2 <= v <= 64:
                return v
    return None


def _close(a: float, b: float, rel: float = 1e-9, abs_: float = 1e-30) -> bool:
    if a == b:
        return True
    if not (np.isfinite(a) and np.isfinite(b)):
        return False
    return abs(a - b) <= max(abs_, rel * max(abs(a), abs(b)))


def audit_event(index: int, ev: EnergyEvent, tech: TechPoint = DEFAULT_TECH) -> EventAudit:
    a = EventAudit(
        index=index,
        component=ev.component,
        operation=ev.operation,
        claimed_j=float(ev.energy_j),
        provenance=ev.provenance,
        note=ev.note,
        count=int(ev.count),
    )

    # -- structural validity ------------------------------------------------ #
    if ev.energy_j < 0 or not np.isfinite(ev.energy_j):
        a.findings.append("energy is negative or non-finite")
        a.verdict = Verdict.UNREPRODUCIBLE
        return a
    if ev.count <= 0:
        a.findings.append(f"count={ev.count} is not a positive integer")

    # -- provenance discipline --------------------------------------------- #
    provenance_problem = False
    if ev.provenance == "measured":
        a.findings.append(
            "claims 'measured' but Norn has no power meter; unfalsifiable"
        )
        provenance_problem = True
    if ev.provenance == "estimated" and not ev.note.strip():
        a.findings.append("'estimated' event has no provenance note naming its basis")
        provenance_problem = True
    if ev.provenance == "simulated" and not ev.note.strip():
        a.findings.append("'simulated' event has no note naming the model")
        provenance_problem = True
    if ev.provenance not in ("measured", "simulated", "estimated"):
        a.findings.append(f"provenance {ev.provenance!r} is not in the contract enum")
        provenance_problem = True

    # -- crossbar energy: only the solve can produce it -------------------- #
    if ev.component in _SOLVE_COMPONENTS:
        # A TIA has two distinct energy terms: the *signal* power from the nodal
        # solve (simulated) and the *static bias/headroom* power of the amplifier
        # (estimated from a datasheet-style current).  Only the signal term must
        # come from the solve; flagging the bias term as unauditable would be
        # wrong.  We discriminate on the operation name.
        op_l = f"{ev.operation} {ev.note}".lower()
        is_signal = any(k in op_l for k in ("dissipation", "signal", "crossbar", "nodal"))
        is_bias = any(k in op_l for k in ("bias", "static", "quiescent", "headroom"))
        if ev.component == "tia" and is_bias and not is_signal:
            a.verdict = Verdict.UP_TO_OPERAND
            a.rule = "tia_static_bias"
            a.unit = "TIA bias"
            if ev.provenance != "estimated":
                a.findings.append(
                    f"TIA static bias power should be 'estimated' from a stated current, "
                    f"not {ev.provenance!r}"
                )
                a.verdict = Verdict.PROVENANCE
            a.reproduced_j = None
            return a
        a.verdict = Verdict.UNVERIFIABLE
        if ev.provenance != "simulated":
            a.findings.append(
                f"crossbar energy must be 'simulated' from the nodal solve, not {ev.provenance!r}"
            )
            provenance_problem = True
        note_l = ev.note.lower()
        if not any(k in note_l for k in ("nodal", "crossbar", "solver", "solve", "tile")):
            a.findings.append("crossbar energy note does not cite the electrical solve")
            provenance_problem = True
        if provenance_problem:
            a.verdict = Verdict.PROVENANCE
        return a

    # -- invert the documented formula ------------------------------------- #
    candidates = [r for r in _RULES if ev.component in r.components and _rule_applies(r, ev)]
    if not candidates:
        a.verdict = Verdict.UNREPRODUCIBLE
        a.findings.append(
            f"no documented formula exists for component {ev.component!r} (unauditable claim)"
        )
        return a

    total = a.claimed_j * (a.count if a.count > 0 else 1)
    bits_known = _infer_bits(ev)
    a.bits = bits_known

    # 1. exact verification at the stated width
    if bits_known is not None:
        for rule in candidates:
            try:
                pu = rule.per_unit(bits_known)
            except Exception:  # noqa: BLE001
                continue
            if pu <= 0:
                continue
            n = total / pu
            n_r = round(n)
            if n_r >= 1 and _close(total, pu * n_r, rel=1e-6):
                a.verdict = Verdict.VERIFIED
                a.rule = rule.name
                a.reproduced_j = pu * n_r
                a.n_units = int(n_r)
                a.unit = rule.unit
                a.traceable = True
                a.n_matches = 1
                if provenance_problem:
                    a.verdict = Verdict.PROVENANCE
                return a

    # 2. weaker: the value is an exact integer multiple of a documented per-unit
    #    cost, but the note does not state the width/count, so we cannot say
    #    which interpretation was intended.  Count the distinct matches: if there
    #    is more than one, the event genuinely cannot support an attribution.
    matches: list[tuple[str, int, int, float]] = []
    for rule in candidates:
        # A rule that does not depend on the operand width has exactly one
        # interpretation; enumerating widths for it would manufacture fake
        # ambiguity (14 identical matches) and hide the real question.
        widths: tuple[int | None, ...]
        if not rule.needs_bits:
            widths = (0,)
        elif bits_known is not None:
            widths = (bits_known,)
        else:
            widths = _PLAUSIBLE_BITS
        for b in widths:
            try:
                pu = rule.per_unit(b if b is not None else 0)
            except Exception:  # noqa: BLE001
                continue
            if pu <= 0:
                continue
            n = total / pu
            n_r = round(n)
            if n_r >= 1 and _close(total, pu * n_r, rel=1e-9):
                matches.append((rule.name, b if b is not None else 0, int(n_r), pu * n_r))

    if matches:
        rule_name, b, n_r, repro = matches[0]
        a.verdict = Verdict.UP_TO_OPERAND
        a.rule = rule_name
        a.reproduced_j = repro
        a.n_units = n_r
        a.unit = next(r.unit for r in candidates if r.name == rule_name)
        a.bits = b
        a.n_matches = len(matches)
        a.traceable = len(matches) == 1 and bits_known is not None
        if len(matches) > 1:
            a.findings.append(
                f"value is consistent with {len(matches)} different (formula, width) "
                f"interpretations, e.g. {rule_name}(bits={b}, n={n_r}); the note must "
                "state the operand width and count for the attribution to be defensible"
            )
        elif bits_known is None:
            a.findings.append(
                f"value reproduces as {rule_name}(bits={b}, n={n_r}) but the note does "
                "not state the operand width"
            )
        if provenance_problem:
            a.verdict = Verdict.PROVENANCE
        return a

    a.verdict = Verdict.UNREPRODUCIBLE
    tried = ", ".join(
        f"{r.name}(bits={b})" for r in candidates for b in (_PLAUSIBLE_BITS if bits_known is None else (bits_known,))
    )
    a.findings.append(
        f"{ev.energy_j:.6e} J matches no documented formula at any plausible operand "
        f"width or integer count (tried {tried})"
    )
    if provenance_problem:
        a.verdict = Verdict.PROVENANCE
    return a


@dataclass
class AuditReport:
    events: list[EventAudit] = field(default_factory=list)
    tech: TechPoint = DEFAULT_TECH

    @property
    def n_events(self) -> int:
        return len(self.events)

    @property
    def by_verdict(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.events:
            out[e.verdict] = out.get(e.verdict, 0) + 1
        return out

    @property
    def n_failures(self) -> int:
        """Events that are genuinely defective: unreproducible value or bad provenance."""
        return sum(
            1
            for e in self.events
            if e.verdict in (Verdict.UNREPRODUCIBLE, Verdict.PROVENANCE)
        )

    @property
    def n_untraceable(self) -> int:
        """Reproducible values whose note does not pin down formula + operand count."""
        return sum(1 for e in self.events if e.verdict == Verdict.UP_TO_OPERAND and not e.traceable)

    @property
    def total_claimed_j(self) -> float:
        return float(sum(e.claimed_j * e.count for e in self.events))

    @property
    def n_unreproducible(self) -> int:
        return sum(1 for e in self.events if e.verdict == Verdict.UNREPRODUCIBLE)

    @property
    def n_unverified(self) -> int:
        return sum(
            1 for e in self.events if e.verdict in (Verdict.UNVERIFIABLE, Verdict.UP_TO_OPERAND)
        )

    def failures(self) -> list[EventAudit]:
        return [
            e for e in self.events if e.verdict in (Verdict.UNREPRODUCIBLE, Verdict.PROVENANCE)
        ]

    def untraceable(self) -> list[EventAudit]:
        return [e for e in self.events if e.verdict == Verdict.UP_TO_OPERAND and not e.traceable]

    def summary(self) -> dict[str, Any]:
        by_prov: dict[str, float] = {}
        for e in self.events:
            by_prov[e.provenance] = by_prov.get(e.provenance, 0.0) + e.claimed_j * e.count
        return {
            "n_events": self.n_events,
            "by_verdict": self.by_verdict,
            "n_failures": self.n_failures,
            "n_untraceable": self.n_untraceable,
            "n_unreproducible": self.n_unreproducible,
            "n_unverified": self.n_unverified,
            "total_claimed_j": self.total_claimed_j,
            "by_provenance_j": by_prov,
            "pass": self.n_failures == 0,
            "events": [e.as_dict() for e in self.events],
        }


def audit_ledger(
    ledger: EnergyLedger | Iterable[EnergyEvent], tech: TechPoint = DEFAULT_TECH
) -> AuditReport:
    events = ledger.events if isinstance(ledger, EnergyLedger) else list(ledger)
    rep = AuditReport(tech=tech)
    for i, ev in enumerate(events):
        rep.events.append(audit_event(i, ev, tech))
    return rep


# --------------------------------------------------------------------------- #
# Sanity bounds on system-level energy
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SanityFinding:
    severity: str
    message: str


def sanity_check_energy(
    total_j: float,
    n_macs: int,
    *,
    n_analog_macs: int = 0,
    n_adc: int = 0,
    adc_bits: int = 8,
    n_dac: int = 0,
    dac_bits: int = 8,
    gpu_j_per_mac: float = 1e-12,
) -> list[SanityFinding]:
    """Flag physically implausible system energy claims."""
    out: list[SanityFinding] = []
    if total_j <= 0:
        out.append(SanityFinding("HIGH", f"non-positive total energy {total_j} J"))
        return out
    if n_macs > 0:
        land = landauer_j(n_macs)
        if total_j < land:
            out.append(
                SanityFinding(
                    "CRITICAL",
                    f"total energy {total_j:.3e} J is below the Landauer limit "
                    f"{land:.3e} J for {n_macs} MACs at 300 K — physically impossible",
                )
            )
        naive_gpu = n_macs * gpu_j_per_mac
        if total_j > 1000.0 * naive_gpu:
            out.append(
                SanityFinding(
                    "HIGH",
                    f"total energy {total_j:.3e} J exceeds 1000x a naive GPU estimate "
                    f"{naive_gpu:.3e} J — check units and counts",
                )
            )
    if n_analog_macs > 0 and (n_adc or n_dac):
        per_mac = total_j / n_analog_macs
        converter = (
            n_adc * adc_energy(adc_bits) + n_dac * dac_energy(dac_bits)
        ) / n_analog_macs
        # Strictly below the converter cost is impossible.  Equal is *allowed* and
        # means the total included nothing but the converters (a floor, with the
        # crossbar/TIA terms omitted), which is a legitimate — if incomplete —
        # accounting.  Compare with a tolerance so float rounding cannot turn a
        # floor into a false CRITICAL.
        if per_mac < converter * (1.0 - 1e-9):
            out.append(
                SanityFinding(
                    "HIGH",
                    f"per-analog-MAC energy {per_mac:.3e} J is below the DAC+ADC cost "
                    f"alone {converter:.3e} J — periphery cannot be cheaper than its "
                    "own converters",
                )
            )
        elif abs(per_mac - converter) <= 1e-9 * max(converter, 1e-300):
            out.append(
                SanityFinding(
                    "INFO",
                    f"per-analog-MAC energy equals the DAC+ADC cost exactly "
                    f"({per_mac:.3e} J); the total is a converter-only floor with no "
                    "crossbar/TIA term, so it is a lower bound, not a system estimate",
                )
            )
    return out
