"""Digital memory hierarchy: SRAM banks, DRAM, address generation, energy.

Model
=====
This is a *counted* memory model, not a cache simulator.  A digital accelerator's
energy is dominated by where the bytes came from, and the two facts that decide
the whole design are:

    SRAM read   ~0.156 pJ/bit    (5 pJ per 32-bit word, Horowitz ISSCC 2014)
    DRAM read   ~20 pJ/bit       (640 pJ per 32-bit word)

i.e. one DRAM bit costs ~128 SRAM bits.  A weight that must be re-fetched from
DRAM for every MAC makes the MAC energy irrelevant (0.2 pJ vs 80 pJ at INT4);
a weight that sits in on-chip SRAM costs less than one MAC per *use* only if it
is reused.  That is the quantitative reason a weight-stationary digital
accelerator, and a fortiori a CIM array, exists.  `MemoryTrace` therefore
records every access with its component, so an experiment can attribute joules
to "weights streamed from DRAM" versus "weights resident in SRAM".

SRAM bank
=========
Configurable ``capacity_bytes``, ``word_bits``, ``ports`` (1 = single-ported,
which means read and write cannot share a cycle), ``read_energy_per_bit`` and
``write_energy_per_bit`` derived from the technology point.  A bank has a
*cycle time* so the scheduler can charge latency: ``word_bits``/``ports`` bits per
cycle, plus per-access address-decode overhead which we treat as free
(Horowitz).  Accesses that cross a word boundary cost two words — that is real
(bank width is a hardware constraint) and is modelled.

DRAM
====
``bandwidth_bytes_per_s`` plus ``latency_s`` for an open-row hit.  A burst is a
whole cacheline (64 B by default); a partial burst costs a whole burst, because
DRAM cannot read less than the burst length.  This is the single largest source
of "our simulator says 3 pJ/MAC but the chip cannot possibly do that" errors, so
it is modelled explicitly rather than pretending DRAM is byte-addressable.

Energy always goes through `EnergyLedger` with provenance ``estimated`` and a
note naming the technology table (contract §5): the table is Horowitz 45 nm, not
a measurement on a silicon instance of this design.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from norn.core.energy import (
    DEFAULT_TECH,
    EnergyLedger,
    TechPoint,
    dram_read_energy,
    sram_read_energy,
)
from norn.digital.energy_note import dram_note, sram_note

__all__ = [
    "MemoryAccess",
    "MemoryTrace",
    "SramBank",
    "Dram",
    "MemoryHierarchy",
    "MemoryRequest",
    "AddressGenerator",
]


# --------------------------------------------------------------------------- #
# Trace
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MemoryAccess:
    """One modelled memory transaction, recorded so energy is attributable."""

    kind: str  # "sram" | "dram"
    operation: str  # e.g. "weight_read", "activation_read", "output_write"
    bank: int
    address: int
    n_bits: int
    n_words: int
    energy_j: float
    cycles: int
    note: str = ""


@dataclass
class MemoryTrace:
    """Append-only log of every modelled access.

    The trace is what makes a benchmark trustworthy: `by_operation()` answers
    "how many joules went to streaming weights from DRAM" without re-running the
    simulation.  Storing one Python object per access is fine at the scale of
    these experiments (thousands to millions of accesses); for the largest sweeps
    the caller can set ``enabled=False`` and rely on the aggregate counters.
    """

    enabled: bool = True
    accesses: list[MemoryAccess] = field(default_factory=list)

    def record(self, acc: MemoryAccess) -> None:
        if self.enabled:
            self.accesses.append(acc)

    # -- aggregation ------------------------------------------------------- #
    def by_operation(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for a in self.accesses:
            row = out.setdefault(a.operation, {"energy_j": 0.0, "bytes": 0.0, "count": 0.0})
            row["energy_j"] += a.energy_j
            row["bytes"] += a.n_bits / 8.0
            row["count"] += 1.0
        return dict(sorted(out.items(), key=lambda kv: -kv[1]["energy_j"]))

    def by_kind(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for a in self.accesses:
            row = out.setdefault(a.kind, {"energy_j": 0.0, "bytes": 0.0, "count": 0.0, "cycles": 0.0})
            row["energy_j"] += a.energy_j
            row["bytes"] += a.n_bits / 8.0
            row["count"] += 1.0
            row["cycles"] += a.cycles
        return out

    @property
    def total_energy_j(self) -> float:
        return float(sum(a.energy_j for a in self.accesses))

    @property
    def total_bytes(self) -> float:
        return float(sum(a.n_bits for a in self.accesses) / 8.0)

    def clear(self) -> None:
        self.accesses.clear()

    def report(self) -> dict[str, object]:
        return {
            "n_accesses": len(self.accesses),
            "total_bytes": self.total_bytes,
            "total_energy_j": self.total_energy_j,
            "by_kind": self.by_kind(),
            "by_operation": self.by_operation(),
        }


# --------------------------------------------------------------------------- #
# SRAM
# --------------------------------------------------------------------------- #
@dataclass
class SramBank:
    """One on-chip SRAM bank.

    ``capacity_bytes`` is a hard limit: a write past it raises rather than
    silently aliasing, because an address decoder bug that aliases two weight
    tiles produces plausible-looking garbage and is nearly impossible to find
    downstream.
    """

    name: str
    capacity_bytes: int
    word_bits: int = 64
    ports: int = 1
    tech: TechPoint = DEFAULT_TECH
    clock_hz: float = 1.0e9

    bytes_written: float = 0.0
    bytes_read: float = 0.0
    n_reads: int = 0
    n_writes: int = 0
    n_conflicts: int = 0  # accesses that needed >1 word

    def __post_init__(self) -> None:
        if self.capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be positive")
        if self.word_bits <= 0 or self.word_bits % 8:
            raise ValueError("word_bits must be a positive multiple of 8")
        if self.ports < 1:
            raise ValueError("ports must be >= 1")

    @property
    def word_bytes(self) -> int:
        return self.word_bits // 8

    @property
    def n_words(self) -> int:
        return self.capacity_bytes // self.word_bytes

    def words_for(self, n_bits: int) -> int:
        """Words touched by a ``n_bits`` access (crossing a word costs a word)."""
        if n_bits <= 0:
            return 0
        bits_per_cycle = self.word_bits * self.ports
        return -(-int(n_bits) // bits_per_cycle)

    def cycles_for(self, n_bits: int) -> int:
        return self.words_for(n_bits)

    def read(self, n_bits: int, trace: MemoryTrace, *, bank_id: int, operation: str,
             address: int = 0, note: str = "") -> MemoryAccess:
        if n_bits <= 0:
            raise ValueError("read needs a positive bit count")
        if address + (n_bits + 7) // 8 > self.capacity_bytes:
            raise IndexError(
                f"SRAM {self.name!r}: read past end ({address}+{(n_bits + 7) // 8} > "
                f"{self.capacity_bytes} bytes)"
            )
        words = self.words_for(n_bits)
        if words > 1:
            self.n_conflicts += 1
        energy = sram_read_energy(n_bits, self.tech)
        acc = MemoryAccess(
            kind="sram",
            operation=operation,
            bank=bank_id,
            address=address,
            n_bits=int(n_bits),
            n_words=words,
            energy_j=energy,
            cycles=self.cycles_for(n_bits),
            note=note,
        )
        self.bytes_read += n_bits / 8.0
        self.n_reads += 1
        trace.record(acc)
        return acc

    def write(self, n_bits: int, trace: MemoryTrace, *, bank_id: int, operation: str,
              address: int = 0, note: str = "") -> MemoryAccess:
        if n_bits <= 0:
            raise ValueError("write needs a positive bit count")
        if address + (n_bits + 7) // 8 > self.capacity_bytes:
            raise IndexError(f"SRAM {self.name!r}: write past end")
        words = self.words_for(n_bits)
        energy = self.tech.e_sram_bit_write * n_bits
        acc = MemoryAccess(
            kind="sram",
            operation=operation,
            bank=bank_id,
            address=address,
            n_bits=int(n_bits),
            n_words=words,
            energy_j=energy,
            cycles=self.cycles_for(n_bits),
            note=note,
        )
        self.bytes_written += n_bits / 8.0
        self.n_writes += 1
        trace.record(acc)
        return acc

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "capacity_bytes": self.capacity_bytes,
            "word_bits": self.word_bits,
            "ports": self.ports,
            "n_words": self.n_words,
            "bytes_read": self.bytes_read,
            "bytes_written": self.bytes_written,
            "reads": self.n_reads,
            "writes": self.n_writes,
            "multiw_word_accesses": self.n_conflicts,
        }


# --------------------------------------------------------------------------- #
# DRAM
# --------------------------------------------------------------------------- #
@dataclass
class Dram:
    """Off-chip DRAM: burst-granular, bandwidth-limited, with open-row latency."""

    name: str = "dram"
    capacity_bytes: int = 1 << 30
    bandwidth_bytes_per_s: float = 50.0e9
    burst_bytes: int = 64
    latency_s: float = 40.0e-9
    tech: TechPoint = DEFAULT_TECH

    bytes_read: float = 0.0
    bytes_written: float = 0.0
    n_bursts: int = 0

    def __post_init__(self) -> None:
        if self.bandwidth_bytes_per_s <= 0.0:
            raise ValueError("bandwidth must be positive")
        if self.burst_bytes <= 0:
            raise ValueError("burst_bytes must be positive")

    def bursts_for(self, n_bytes: float) -> int:
        """Whole bursts needed to move ``n_bytes`` (DRAM cannot read less)."""
        if n_bytes <= 0.0:
            return 0
        return int(np.ceil(n_bytes / self.burst_bytes))

    def transfer_time_s(self, n_bytes: float) -> float:
        return n_bytes / self.bandwidth_bytes_per_s

    def read(self, n_bytes: float, trace: MemoryTrace, *, operation: str,
             bank: int = 0, address: int = 0, note: str = "") -> MemoryAccess:
        if n_bytes <= 0:
            raise ValueError("DRAM read needs a positive byte count")
        bursts = self.bursts_for(n_bytes)
        moved = bursts * self.burst_bytes  # partial burst costs a full burst
        n_bits = int(moved) * 8
        energy = dram_read_energy(n_bits, self.tech)
        cycles = int(np.ceil((self.latency_s + self.transfer_time_s(moved)) * 1e9))
        acc = MemoryAccess(
            kind="dram",
            operation=operation,
            bank=bank,
            address=address,
            n_bits=n_bits,
            n_words=bursts,
            energy_j=energy,
            cycles=cycles,
            note=note,
        )
        self.bytes_read += moved
        self.n_bursts += bursts
        trace.record(acc)
        return acc

    def write(self, n_bytes: float, trace: MemoryTrace, *, operation: str,
              bank: int = 0, address: int = 0, note: str = "") -> MemoryAccess:
        if n_bytes <= 0:
            raise ValueError("DRAM write needs a positive byte count")
        bursts = self.bursts_for(n_bytes)
        moved = bursts * self.burst_bytes
        n_bits = int(moved) * 8
        # Writes to DRAM are modelled at the same per-bit cost as reads (the
        # Horowitz table gives one DRAM access energy); this is conservative.
        energy = dram_read_energy(n_bits, self.tech)
        cycles = int(np.ceil((self.latency_s + self.transfer_time_s(moved)) * 1e9))
        acc = MemoryAccess(
            kind="dram",
            operation=operation,
            bank=bank,
            address=address,
            n_bits=n_bits,
            n_words=bursts,
            energy_j=energy,
            cycles=cycles,
            note=note,
        )
        self.bytes_written += moved
        self.n_bursts += bursts
        trace.record(acc)
        return acc

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "capacity_bytes": self.capacity_bytes,
            "bandwidth_bytes_per_s": self.bandwidth_bytes_per_s,
            "burst_bytes": self.burst_bytes,
            "latency_s": self.latency_s,
            "bytes_read": self.bytes_read,
            "bytes_written": self.bytes_written,
            "bursts": self.n_bursts,
        }


# --------------------------------------------------------------------------- #
# Address generation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MemoryRequest:
    """A logical access before it is turned into bank/word transactions."""

    operation: str
    n_bytes: float
    stride_bytes: int = 0
    element_bytes: int | None = None


class AddressGenerator:
    """Turns logical (tile, k-block, n-block) coordinates into bank addresses.

    Two layouts are modelled because the difference is a factor of ``ports`` in
    bank conflicts:

    ``row_major``
        ``addr = tile_index * tile_bytes + row * row_bytes + col * elem_bytes``.
        A full tile read is sequential, so it is one run of words.

    ``interleaved``
        Consecutive K rows go to consecutive banks (``bank = row % n_banks``),
        which is what lets a 128-row MAC array read 128 rows in parallel.  The
        address within a bank is ``(row // n_banks) * row_bytes + col * elem``.
    """

    def __init__(self, n_banks: int, tile_bytes: int, row_bytes: int, elem_bytes: int,
                 layout: str = "interleaved") -> None:
        if n_banks < 1:
            raise ValueError("n_banks must be >= 1")
        if layout not in ("row_major", "interleaved"):
            raise ValueError(f"unknown layout {layout!r}")
        self.n_banks = n_banks
        self.tile_bytes = tile_bytes
        self.row_bytes = row_bytes
        self.elem_bytes = elem_bytes
        self.layout = layout

    def bank_of(self, tile: int, row: int) -> int:
        if self.layout == "interleaved":
            return (tile * 0 + row) % self.n_banks
        return tile % self.n_banks

    def addr_of(self, tile: int, row: int, col: int) -> int:
        base = tile * self.tile_bytes
        if self.layout == "interleaved":
            return (base // self.n_banks) + (row // self.n_banks) * self.row_bytes \
                + col * self.elem_bytes
        return base + row * self.row_bytes + col * self.elem_bytes

    def plan_tile_read(self, tile: int, rows: int, cols: int) -> list[tuple[int, int, int, int]]:
        """Return ``(bank, address, n_bits, n_rows)`` runs for one tile read.

        Interleaved layout collapses contiguous rows per bank into one run, which
        is the whole point: a 128x128 INT8 tile becomes ``n_banks`` runs, not
        16384 scalar accesses.
        """
        elem_bits = self.elem_bytes * 8
        if self.layout != "interleaved" or self.n_banks == 1:
            return [(tile % self.n_banks, tile * self.tile_bytes, rows * cols * elem_bits, rows)]
        runs: list[tuple[int, int, int, int]] = []
        for b in range(self.n_banks):
            n_rows = len(range(b, rows, self.n_banks))
            if n_rows == 0:
                continue
            runs.append((b, self.addr_of(tile, b, 0), n_rows * cols * elem_bits, n_rows))
        return runs


# --------------------------------------------------------------------------- #
# Hierarchy
# --------------------------------------------------------------------------- #
@dataclass
class MemoryHierarchy:
    """SRAM banks + DRAM + trace + ledger.

    The hierarchy owns the `EnergyLedger` events for memory.  `MemoryHierarchy`
    does not decide *what* must be fetched; the backend does.  It only models the
    cost of the accesses it is told about, and always with provenance
    ``estimated`` (the energy table is a published per-bit figure, not a
    measurement of this silicon).
    """

    banks: list[SramBank] = field(default_factory=list)
    dram: Dram = field(default_factory=Dram)
    trace: MemoryTrace = field(default_factory=MemoryTrace)
    ledger: EnergyLedger = field(default_factory=EnergyLedger)
    tech: TechPoint = DEFAULT_TECH

    def __post_init__(self) -> None:
        if not self.banks:
            self.banks = [SramBank("sram0", capacity_bytes=1 << 20)]

    @classmethod
    def weight_stationary(cls, weight_bytes: int, n_banks: int = 4,
                          **kwargs) -> "MemoryHierarchy":
        """Enough on-chip SRAM to hold every weight, split over `n_banks`."""
        per = max(1, -(-weight_bytes // n_banks))
        banks = [SramBank(f"sram{i}", capacity_bytes=per) for i in range(n_banks)]
        return cls(banks=banks, **kwargs)

    # -- access ------------------------------------------------------------ #
    def _stripe(self, n_bits: int) -> list[tuple[int, int]]:
        """Split ``n_bits`` over the banks the way the address generator does.

        Weights and activations are striped across banks, so an access of
        ``n_bits`` touches every bank with ``n_bits / n_banks`` bits (plus a
        remainder on the low banks).  Modelling the stripe here -- rather than
        putting the whole payload on bank 0 -- is what makes bank capacity a real
        constraint instead of an arbitrary limit, and it is why the energy is the
        same either way (SRAM energy is per bit) while the *capacity check* is
        per bank.
        """
        if n_bits <= 0:
            return []
        nb = len(self.banks)
        per = n_bits // nb
        rem = n_bits - per * nb
        out: list[tuple[int, int]] = []
        for i in range(nb):
            bits = per + (1 if i < rem else 0)
            if bits:
                out.append((i, bits))
        return out

    def read_sram(self, n_bits: int, *, bank: int | None = None, operation: str,
                  address: int = 0, note: str = "", width_bits: int | None = None,
                  layer: str = "") -> MemoryAccess:
        """Read from one bank (``bank`` given) or striped across all banks."""
        if bank is not None:
            if not 0 <= bank < len(self.banks):
                raise IndexError(f"bank {bank} out of range (have {len(self.banks)})")
            acc = self.banks[bank].read(
                n_bits, self.trace, bank_id=bank, operation=operation,
                address=address, note=note,
            )
            self._ledger_add("digital_sram", operation, acc.energy_j, acc.n_bits,
                             bank=bank, width_bits=width_bits, layer=layer)
            return acc
        total = 0.0
        bits = 0
        cycles = 0
        for b, nb in self._stripe(n_bits):
            a = self.banks[b].read(nb, self.trace, bank_id=b, operation=operation,
                                   address=address, note=note)
            total += a.energy_j
            bits += a.n_bits
            cycles += a.cycles
        acc = MemoryAccess("sram", operation, 0, address, bits, 0, total, cycles, note)
        self._ledger_add("digital_sram", operation, total, bits,
                         width_bits=width_bits, layer=layer)
        return acc

    def write_sram(self, n_bits: int, *, bank: int | None = None, operation: str,
                   address: int = 0, note: str = "", width_bits: int | None = None,
                   layer: str = "") -> MemoryAccess:
        """Write to one bank (``bank`` given) or striped across all banks."""
        if bank is not None:
            if not 0 <= bank < len(self.banks):
                raise IndexError(f"bank {bank} out of range (have {len(self.banks)})")
            acc = self.banks[bank].write(
                n_bits, self.trace, bank_id=bank, operation=operation,
                address=address, note=note,
            )
            self._ledger_add("digital_sram", operation, acc.energy_j, acc.n_bits,
                             bank=bank, width_bits=width_bits, layer=layer)
            return acc
        total = 0.0
        bits = 0
        cycles = 0
        for b, nb in self._stripe(n_bits):
            a = self.banks[b].write(nb, self.trace, bank_id=b, operation=operation,
                                    address=address, note=note)
            total += a.energy_j
            bits += a.n_bits
            cycles += a.cycles
        acc = MemoryAccess("sram", operation, 0, address, bits, 0, total, cycles, note)
        self._ledger_add("digital_sram", operation, total, bits,
                         width_bits=width_bits, layer=layer)
        return acc

    def read_dram(self, n_bytes: float, *, operation: str, note: str = "",
                  width_bits: int = 8, layer: str = "") -> MemoryAccess:
        acc = self.dram.read(n_bytes, self.trace, operation=operation, note=note)
        self.ledger.add(
            "dram", operation, acc.energy_j, "estimated",
            note=dram_note(
                n_bytes=n_bytes, n_bits=acc.n_bits, width_bits=width_bits,
                n_bursts=acc.n_words, layer=layer,
            ),
        )
        return acc

    def write_dram(self, n_bytes: float, *, operation: str, note: str = "",
                   width_bits: int = 8, layer: str = "") -> MemoryAccess:
        acc = self.dram.write(n_bytes, self.trace, operation=operation, note=note)
        self.ledger.add(
            "dram", operation, acc.energy_j, "estimated",
            note=dram_note(
                n_bytes=n_bytes, n_bits=acc.n_bits, width_bits=width_bits,
                n_bursts=acc.n_words, layer=layer,
            ),
        )
        return acc

    def _ledger_add(self, component: str, operation: str, energy_j: float, n_bits: int,
                    *, bank: int | None = None, width_bits: int | None = None,
                    layer: str = "", kind: str = "sram") -> None:
        """Append the event with a note that states every operand (finding P-002).

        The width defaults to the bank's word width only when the caller did not
        declare a code width; the note always states which was used, so the value
        is recomputable either way.  The layer name is a *prefix*, not part of the
        formula, so the audit can still parse the operand list.
        """
        width = width_bits
        if width is None:
            width = self.banks[bank].word_bits if bank is not None else (
                self.banks[0].word_bits
            )
        self.ledger.add(
            component,
            operation,
            energy_j,
            "estimated",
            note=sram_note(
                operation, int(n_bits), int(width),
                layer=layer, bank=bank,
            ),
        )

    # -- reporting --------------------------------------------------------- #
    def cycles_for(self, kind: str) -> int:
        return int(sum(a.cycles for a in self.trace.accesses if a.kind == kind))

    def report(self) -> dict[str, object]:
        return {
            "banks": [b.to_dict() for b in self.banks],
            "sram_bytes": sum(b.bytes_read + b.bytes_written for b in self.banks),
            "dram": self.dram.to_dict(),
            "trace": self.trace.report(),
            "energy": self.ledger.report(),
        }

    def clear_trace(self) -> None:
        self.trace.clear()
