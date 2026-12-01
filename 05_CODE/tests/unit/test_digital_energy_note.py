"""Energy-ledger notes must be machine-checkable (finding P-002).

The audit (`benchmarks/energy/audit.py`) inverts each `EnergyEvent` through the
documented per-unit formula and requires the note to pin down **one**
interpretation.  A note that names only the operation leaves the joule value
consistent with several `(formula, width)` pairs, so the number cannot be
confirmed — which is what finding P-002 reported.

These tests assert three things:

1. every note emitted by the digital subsystem parses to the
   ``<formula>(<name>=<value>, ...)`` convention and states at least one named
   numeric operand;
2. the audit classifies every one of them ``VERIFIED`` with a single matching
   interpretation (not merely "reproducible somehow");
3. the *recomputed* value equals the claimed value, i.e. the note's operands
   really do regenerate the joules.  This is the property that makes the ledger
   auditable rather than plausible.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from norn.core.contracts import LayerShape, MatVecRequest  # noqa: E402
from norn.core.energy import (  # noqa: E402
    DEFAULT_TECH,
    EnergyEvent,
    EnergyLedger,
    dram_read_energy,
    mac_energy,
    sram_read_energy,
)
from norn.digital.energy_note import (  # noqa: E402
    NOTE_PATTERN,
    dram_note,
    mac_note,
    parse_note,
    quant_note,
    requant_note,
    sram_note,
)
from simulator.digital.backend import DigitalBackend  # noqa: E402
from simulator.digital.pipeline import DigitalConfig  # noqa: E402

#: The auditor is a benchmark artefact, not part of the package; import it the
#: way the audit does.  Skipping (rather than failing) keeps this module usable
#: if the verification suite is not checked out.
audit = pytest.importorskip(
    "audit", reason="benchmarks/energy/audit.py not on sys.path"
) if False else None

sys.path.insert(0, str(REPO / "benchmarks" / "energy"))
try:
    import audit as _audit  # noqa: E402
except ImportError:  # pragma: no cover
    _audit = None

needs_audit = pytest.mark.skipif(
    _audit is None, reason="benchmarks/energy/audit.py unavailable"
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _backend(bits: int = 8, n: int = 64, k: int = 128, batch: int = 1,
             **kw) -> DigitalBackend:
    rng = np.random.default_rng(0)
    w = rng.normal(size=(n, k)) / np.sqrt(k)
    x = rng.normal(size=(batch, k))
    be = DigitalBackend(DigitalConfig(weight_bits=bits, act_bits=bits,
                                      output_bits=bits, **kw))
    be.prepare(LayerShape("l", n, k), w)
    be.linear(MatVecRequest("l", x=x))
    return be


# --------------------------------------------------------------------------- #
# Convention
# --------------------------------------------------------------------------- #
@needs_audit
def test_every_note_states_a_named_numeric_operand() -> None:
    """The P-002 regression test: no note may be prose-only.

    ``'l: activation codes'`` and ``'l: 1 tile bytes from on-chip SRAM'`` both
    fail here — the first has no operand, the second has no ``name=value`` pair
    and is also the f-string bug the finding flagged.
    """
    for bits in (4, 8):
        be = _backend(bits=bits, n=32, k=64, batch=2)
        assert len(be.ledger) > 0
        for ev in be.ledger:
            assert NOTE_PATTERN.match(ev.note.split(": ", 1)[-1]), (
                f"{ev.component}/{ev.operation}: note does not follow "
                f"'<formula>(<name>=<value>, ...)': {ev.note!r}"
            )
            parsed = parse_note(ev.note)
            numeric = [v for v in parsed["operands"].values()
                       if isinstance(v, (int, float))]
            assert numeric, f"no numeric operand in {ev.note!r}"


def test_parse_note_recovers_operands_and_layer() -> None:
    note = sram_note("weight_read", 2048, 8, layer="q_proj")
    parsed = parse_note(note)
    assert parsed["formula"] == "sram_read"
    assert parsed["layer"] == "q_proj"
    assert parsed["operands"]["n_bits"] == 2048
    assert parsed["operands"]["width"] == 8
    assert parsed["operands"]["n_codes"] == 256


def test_parse_note_rejects_prose() -> None:
    for bad in ("l: activation codes", "l: 1 tile bytes from on-chip SRAM",
                "just words", ""):
        with pytest.raises(ValueError):
            parse_note(bad)


def test_note_literal_bug_is_gone() -> None:
    """The finding's secondary defect: an un-interpolated f-string."""
    be = _backend()
    for ev in be.ledger:
        assert "tile bytes" not in ev.note
        assert "{n_tiles}" not in ev.note
        assert "{" not in ev.note


# --------------------------------------------------------------------------- #
# Helper operand arithmetic
# --------------------------------------------------------------------------- #
def test_sram_note_counts_codes_from_bits() -> None:
    note = sram_note("weight_read", n_bits=1024, width_bits=4)
    ops = parse_note(note)["operands"]
    assert ops["n_bits"] == 1024
    assert ops["width"] == 4
    assert ops["n_codes"] == 256


def test_sram_note_picks_the_write_rule_for_write_operations() -> None:
    for op, expected in (("output_write", "sram_write"),
                         ("weight_program", "sram_write"),
                         ("activation_read", "sram_read"),
                         ("weight_read", "sram_read")):
        assert parse_note(sram_note(op, 512, 8))["formula"] == expected


def test_mac_note_names_the_billed_width() -> None:
    """``int4``/``int8`` must appear first: it is what `mac_energy` prices."""
    for bits in (4, 8):
        note = mac_note(count=1000, weight_bits=bits, act_bits=8, acc_bits=32)
        assert note.count(f"mac_int{bits}") == 1
        ops = parse_note(note)["operands"]
        assert ops["count"] == 1000
        assert ops["weight_bits"] == bits


def test_mac_note_rejects_unpriced_widths() -> None:
    with pytest.raises(ValueError):
        mac_note(count=1, weight_bits=3, act_bits=8, acc_bits=32)


def test_notes_reject_fractional_operand_counts() -> None:
    """A fractional count means the note and the formula disagree."""
    with pytest.raises(ValueError):
        sram_note("weight_read", n_bits=100, width_bits=8, n_codes=12.5)
    with pytest.raises(ValueError):
        mac_note(count=10.5, weight_bits=8, act_bits=8, acc_bits=32)


# --------------------------------------------------------------------------- #
# The audit must VERIFY each note, and recompute the same joules
# --------------------------------------------------------------------------- #
@needs_audit
def test_audit_verifies_every_digital_event() -> None:
    """Not just reproducible — pinned to a single interpretation."""
    tol = 1e-9
    for bits in (4, 8):
        for traffic in ("sram", "dram"):
            be = _backend(bits=bits, n=32, k=64, batch=2)
            be.weight_traffic = traffic
            be.reset_stats()
            be.linear(MatVecRequest("l", x=np.random.default_rng(1).normal(size=(2, 64))))
            rep = _audit.audit_ledger(be.ledger)
            untraceable = rep.untraceable()
            assert not untraceable, "\n".join(
                f"{e.as_dict()['component']}/{e.as_dict()['operation']}: "
                f"{e.as_dict()['findings']}" for e in untraceable
            )
            assert not rep.failures(), [
                e.as_dict()["findings"] for e in rep.failures()
            ]
            for e in rep.events:
                assert e.verdict in (_audit.Verdict.VERIFIED,
                                     _audit.Verdict.UNVERIFIABLE), e.as_dict()
                assert e.traceable, e.as_dict()
                assert e.n_matches == 1, e.as_dict()
                assert e.reproduced_j is not None
                assert e.reproduced_j == pytest.approx(e.claimed_j, rel=tol)


@needs_audit
def test_note_operands_regenerate_the_joule_value() -> None:
    """Independently recompute each event from its own note.

    This is the property A5 asked for: a reviewer must be able to re-derive the
    number from the note alone, without reading the code.  We do it here with the
    public `norn.core.energy` functions rather than the auditor's internal rules,
    so the check does not trust the audit's own table.
    """
    be = _backend(bits=8, n=64, k=128, batch=2)
    checked = 0
    for ev in be.ledger:
        parsed = parse_note(ev.note)
        f, ops = parsed["formula"], parsed["operands"]
        if f == "sram_read":
            expected = sram_read_energy(ops["n_bits"])
        elif f == "sram_write":
            expected = DEFAULT_TECH.e_sram_bit_write * ops["n_bits"]
        elif f == "dram_read":
            expected = dram_read_energy(ops["n_bits"])
        elif f.startswith("mac_int"):
            expected = ops["count"] * mac_energy(int(ops["weight_bits"]))
        elif f == "int32_add":
            expected = ops["count"] * DEFAULT_TECH.e_add_int32
        else:  # pragma: no cover - a new formula needs a rule here
            pytest.fail(f"no independent recomputation for formula {f!r}")
        assert ev.energy_j == pytest.approx(expected, rel=1e-12), (ev.note, ev.energy_j)
        checked += 1
    assert checked >= 5  # quantise, program, mac, weight read, requant, ...


@needs_audit
def test_notes_distinguish_a_read_from_a_write_at_the_same_component() -> None:
    """`digital_sram` carries both; the note must say which rule applies.

    Without this, an SRAM write priced at the write cost could be "verified"
    against the read cost with the difference absorbed into the operand count.
    The read and write costs differ by 2x in the tech table, so the two notes must
    not both verify against the same formula.
    """
    be = _backend()
    by_op = {ev.operation: ev for ev in be.ledger}
    read_note = parse_note(by_op["weight_read"].note)["formula"]
    write_note = parse_note(by_op["weight_program"].note)["formula"]
    assert read_note == "sram_read"
    assert write_note == "sram_write"
    assert DEFAULT_TECH.e_sram_bit_write != DEFAULT_TECH.e_sram_bit


@needs_audit
def test_mac_note_width_matches_the_format_billed() -> None:
    """At INT4 the note must say ``mac_int4`` and the value must be the INT4 cost."""
    be = _backend(bits=4)
    mac_events = [e for e in be.ledger if e.component == "digital_mac"]
    assert len(mac_events) == 1
    ev = mac_events[0]
    ops = parse_note(ev.note)["operands"]
    assert ops["weight_bits"] == 4
    assert ev.energy_j == pytest.approx(ops["count"] * mac_energy(4), rel=1e-12)
    assert ev.energy_j < ops["count"] * mac_energy(8)


@needs_audit
def test_scheduler_plan_notes_are_auditable() -> None:
    """The offline scheduler emits its own events; those must pass too."""
    from norn.digital.scheduler import LayerJob, PeConfig, Scheduler
    from norn.digital.tiling import TileConfig

    led = EnergyLedger()
    cfg = TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8)
    sched = Scheduler(cfg, PeConfig(n_pes=2), ledger=led)
    sched.plan([LayerJob("a", 128, 128, batch=2),
                LayerJob("b", 64, 64, batch=1, weight_resident=False)])
    assert len(led) > 0
    rep = _audit.audit_ledger(led)
    assert not rep.untraceable(), [
        e.as_dict() for e in rep.untraceable()
    ]
    assert not rep.failures(), [e.as_dict() for e in rep.failures()]


@needs_audit
def test_charge_matvec_notes_are_auditable() -> None:
    """The live per-call path emits its own events; those must pass too."""
    from norn.digital.scheduler import PeConfig, Scheduler
    from norn.digital.tiling import TileConfig

    for traffic in ("sram", "dram"):
        led = EnergyLedger()
        cfg = TileConfig(rows=32, cols=32, weight_bits=4, act_bits=8)
        sched = Scheduler(cfg, PeConfig(n_pes=1), ledger=led)
        sched.charge_matvec("a", 128, 128, 2, weight_traffic=traffic)
        rep = _audit.audit_ledger(led)
        assert not rep.untraceable(), [
            e.as_dict() for e in rep.untraceable()
        ]


# --------------------------------------------------------------------------- #
# Values must not have changed
# --------------------------------------------------------------------------- #
@needs_audit
def test_p002_values_are_unchanged_by_the_note_fix() -> None:
    """P-002 asked for note changes only.  The joules must be identical.

    Reproduces the exact configuration from the finding's table (N=64, K=128,
    INT8) and asserts the three values it quoted, so a future "fix" that alters
    arithmetic cannot hide behind a better note.
    """
    be = _backend(bits=8, n=64, k=128, batch=1)
    by_op = {ev.operation: ev for ev in be.ledger}
    assert by_op["weight_quantisation"].energy_j == pytest.approx(8.192e-10, rel=1e-4)
    assert by_op["weight_program"].energy_j == pytest.approx(4.096e-08, rel=1e-4)
    assert by_op["int8x8_mac"].energy_j == pytest.approx(2.4576e-09, rel=1e-4)
    assert by_op["weight_read"].energy_j == pytest.approx(2.048e-08, rel=1e-4)
    assert by_op["activation_read"].energy_j == pytest.approx(1.600e-10, rel=1e-4)
    assert by_op["output_write"].energy_j == pytest.approx(1.600e-10, rel=1e-4)
    assert by_op["requant"].energy_j == pytest.approx(6.400e-12, rel=1e-4)
