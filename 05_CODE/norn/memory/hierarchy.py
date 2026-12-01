"""The Norn memory hierarchy, and the access accounting that prices it.

Levels
------
::

    register file       ~64 KiB      ~1 pJ/bit    ~0.3 ns     (per-SM, scratch)
    SRAM tile buffer    ~4 MiB       ~0.16 pJ/bit ~2 ns       (per-chip, weights+acts)
    on-chip global buf  ~32 MiB      ~0.5 pJ/bit  ~6 ns       (activation/KV staging)
    HBM/DRAM            ~64 GiB      ~20 pJ/bit   ~100 ns     (off-chip, per-channel)
    NVM weight store    model-sized  ~0.07 pJ/bit ~25 ns      (ROM-CIM, no DRAM traffic)

The first four are the conventional hierarchy; the fifth is what Norn adds.
Energy per bit for register/SRAM/HBM comes from the project's `TechPoint`
(Horowitz ISSCC 2014, 45 nm) so every joule in the report is traceable to one
table.  The ANSI numbers are *not* free: `trace_access` calls
`EnergyLedger.add` with the matching component name (``digital_sram``,
``dram``, ``noc``, ...) and an ``estimated`` provenance note.

What "1 token of decode" costs
------------------------------
`decode_accesses` enumerates the traffic of one decode step for a
`TransformerConfig`: read every weight once (from NVM or DRAM depending on the
level you assume), read the KV cache, write one K/V entry, and move the
activations.  It returns a dict of ``(level, bytes)`` pairs which
`Hierarchy.trace_plan` then prices.  This is what makes the per-token energy
claims in the report system-level rather than per-MAC.

Fidelity statement
------------------
Capacity/bandwidth/latency are *typical* numbers for the modelled node, in the
same spirit as the energy table: representative, not measured here.  The
hierarchy is a cost model, not a cycle-accurate simulator — it has no
bank/channel mapping, no refresh, and no queuing.  Bandwidth is modelled as a
transfer delay at the level's peak rate, and contention is only represented by
the NoC model in `norn.interconnect`.  Callers must not read a "latency" out of
this module as if it came from a cycle simulator.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from norn.core.energy import DEFAULT_TECH, TechPoint, EnergyLedger

__all__ = [
    "MemoryLevel",
    "Hierarchy",
    "DEFAULT_HIERARCHY",
    "decode_accesses",
    "prefill_accesses",
]


@dataclass(frozen=True)
class MemoryLevel:
    """One level of the hierarchy.

    ``energy_per_bit_j`` is the energy of moving one bit *into the level's
    consumer*, i.e. a read.  Writes cost ``write_energy_per_bit_j``.
    """

    name: str
    capacity_bytes: int
    read_bandwidth_bytes_s: float
    write_bandwidth_bytes_s: float
    latency_s: float
    energy_per_bit_j: float
    write_energy_per_bit_j: float
    component: str  # ledger component name
    note: str = ""
    #: Bytes that can be in flight before the access serialises (burst depth).
    burst_bytes: int = 32

    def read_latency_s(self, nbytes: int) -> float:
        """Latency of reading ``nbytes``: access latency + transfer time."""
        if nbytes <= 0:
            return 0.0
        return self.latency_s + nbytes / self.read_bandwidth_bytes_s

    def write_latency_s(self, nbytes: int) -> float:
        if nbytes <= 0:
            return 0.0
        return self.latency_s + nbytes / self.write_bandwidth_bytes_s

    def read_energy_j(self, nbytes: int) -> float:
        return nbytes * 8 * self.energy_per_bit_j

    def write_energy_j(self, nbytes: int) -> float:
        return nbytes * 8 * self.write_energy_per_bit_j

    def to_dict(self) -> dict[str, float | str | int]:
        return {
            "name": self.name,
            "capacity_bytes": self.capacity_bytes,
            "capacity_MiB": self.capacity_bytes / 2**20,
            "read_bandwidth_GiB_s": self.read_bandwidth_bytes_s / 2**30,
            "latency_ns": self.latency_s * 1e9,
            "energy_per_bit_pJ": self.energy_per_bit_j * 1e12,
            "component": self.component,
        }


def default_levels(tech: TechPoint = DEFAULT_TECH) -> dict[str, MemoryLevel]:
    """The default Norn hierarchy, built from the project energy table."""
    KiB, MiB, GiB = 1024, 1024**2, 1024**3
    return {
        "register": MemoryLevel(
            name="register",
            capacity_bytes=64 * KiB,
            read_bandwidth_bytes_s=4e12,
            write_bandwidth_bytes_s=4e12,
            latency_s=0.3e-9,
            energy_per_bit_j=tech.e_flop_bit,
            write_energy_per_bit_j=tech.e_flop_bit,
            component="digital_sram",
            note="per-SM register file; flop-toggle energy (Horowitz)",
        ),
        "sram": MemoryLevel(
            name="sram",
            capacity_bytes=4 * MiB,
            read_bandwidth_bytes_s=2e12,
            write_bandwidth_bytes_s=1e12,
            latency_s=2.0e-9,
            energy_per_bit_j=tech.e_sram_bit,
            write_energy_per_bit_j=tech.e_sram_bit_write,
            component="digital_sram",
            note="per-chip SRAM tile buffer; Horowitz 32b SRAM read 5 pJ",
        ),
        "global": MemoryLevel(
            name="global",
            capacity_bytes=32 * MiB,
            read_bandwidth_bytes_s=1e12,
            write_bandwidth_bytes_s=0.8e12,
            latency_s=6.0e-9,
            energy_per_bit_j=3.2 * tech.e_sram_bit,
            write_energy_per_bit_j=3.2 * tech.e_sram_bit_write,
            component="digital_sram",
            note="on-chip global buffer; 3.2x an SRAM bank for the crossbar hop",
        ),
        "hbm": MemoryLevel(
            name="hbm",
            capacity_bytes=64 * GiB,
            read_bandwidth_bytes_s=1.2e12,  # ~ HBM3 6 stacks * 200 GB/s
            write_bandwidth_bytes_s=1.2e12,
            latency_s=100e-9,
            energy_per_bit_j=tech.e_dram_bit,
            write_energy_per_bit_j=tech.e_dram_bit,
            component="dram",
            note="off-chip HBM; Horowitz 32b DRAM read 640 pJ",
        ),
        "nvm": MemoryLevel(
            name="nvm",
            capacity_bytes=4 * GiB,
            read_bandwidth_bytes_s=8e12,  # in-array: all tiles active at once
            write_bandwidth_bytes_s=1e6,  # programming is glacially slow
            latency_s=25e-9,
            energy_per_bit_j=tech.e_sram_bit / 8.0,  # in-array read, no DRAM hop
            write_energy_per_bit_j=0.25e-12,  # ~1 pJ/cell at 4 bits/cell
            component="nvm_read",
            note="ROM-CIM weight store: in-array read, programming is off critical path",
        ),
    }


DEFAULT_HIERARCHY = default_levels()


# --------------------------------------------------------------------------- #
# The hierarchy object
# --------------------------------------------------------------------------- #
@dataclass
class Hierarchy:
    """A priced memory hierarchy with an access trace.

    ``trace_access(level, nbytes, kind)`` charges the ledger and accumulates
    latency.  Every access is also appended to ``trace`` so an experiment can
    report *which* level dominated, which is the whole point of having levels.
    """

    levels: dict[str, MemoryLevel] = field(default_factory=lambda: dict(DEFAULT_HIERARCHY))
    ledger: EnergyLedger = field(default_factory=EnergyLedger)
    trace: list[dict] = field(default_factory=list)
    _energy: dict[str, float] = field(default_factory=dict, repr=False)
    _latency: dict[str, float] = field(default_factory=dict, repr=False)
    _bytes: dict[str, int] = field(default_factory=dict, repr=False)

    # -- single access ----------------------------------------------------- #
    def trace_access(
        self,
        level: str,
        nbytes: int,
        kind: str = "read",
        *,
        count: int = 1,
        note: str = "",
    ) -> dict[str, float]:
        """Price ``count`` accesses of ``nbytes`` at ``level``.

        ``kind`` is ``"read"`` or ``"write"``.  Returns the incremental
        energy/latency contribution and appends to the trace.
        """
        if level not in self.levels:
            raise KeyError(f"unknown memory level {level!r}")
        if nbytes < 0:
            raise ValueError("nbytes must be non-negative")
        lv = self.levels[level]
        total = int(nbytes) * int(count)
        if kind == "read":
            e = lv.read_energy_j(int(nbytes)) * count
            lat = lv.read_latency_s(int(nbytes)) * count
        elif kind == "write":
            e = lv.write_energy_j(int(nbytes)) * count
            lat = lv.write_latency_s(int(nbytes)) * count
        else:
            raise ValueError(f"kind must be 'read' or 'write', got {kind!r}")

        self._energy[level] = self._energy.get(level, 0.0) + e
        self._latency[level] = self._latency.get(level, 0.0) + lat
        self._bytes[level] = self._bytes.get(level, 0) + total
        self.trace.append(
            {
                "level": level,
                "kind": kind,
                "bytes": int(nbytes),
                "count": int(count),
                "total_bytes": total,
                "energy_j": e,
                "latency_s": lat,
            }
        )
        if e > 0:
            self.ledger.add(
                lv.component,
                f"{level}_{kind}",
                e,
                "estimated",
                note=note or lv.note or f"{level} {kind}",
                count=1,
            )
        return {"energy_j": e, "latency_s": lat}

    # -- batch of accesses -------------------------------------------------- #
    def trace_plan(self, plan: dict[str, dict[str, int]], *, note: str = "") -> dict[str, float]:
        """Price a ``{level: {"read": bytes, "write": bytes}}`` plan."""
        e = 0.0
        lat = 0.0
        for level, kinds in plan.items():
            for kind, nbytes in kinds.items():
                r = self.trace_access(level, int(nbytes), kind, note=note)
                e += r["energy_j"]
                lat += r["latency_s"]
        return {"energy_j": e, "latency_s": lat}

    # -- reporting ---------------------------------------------------------- #
    @property
    def total_energy_j(self) -> float:
        return float(sum(self._energy.values()))

    @property
    def total_latency_s(self) -> float:
        """Sum of all access latencies.

        This is a *serialised* bound: it assumes no overlap between levels.
        Real hardware overlaps them; the number is reported as an upper bound
        and the docs say so.
        """
        return float(sum(self._latency.values()))

    def by_level(self) -> dict[str, dict[str, float]]:
        return {
            lv: {
                "energy_j": self._energy.get(lv, 0.0),
                "latency_s": self._latency.get(lv, 0.0),
                "bytes": self._bytes.get(lv, 0),
                "fraction": (
                    self._energy.get(lv, 0.0) / self.total_energy_j
                    if self.total_energy_j > 0
                    else 0.0
                ),
            }
            for lv in self.levels
        }

    def reset(self) -> None:
        self.trace.clear()
        self._energy.clear()
        self._latency.clear()
        self._bytes.clear()
        self.ledger.clear()

    def report(self) -> dict:
        return {
            "total_energy_j": self.total_energy_j,
            "serialised_latency_s": self.total_latency_s,
            "by_level": self.by_level(),
            "ledger": self.ledger.report(),
            "n_accesses": len(self.trace),
        }


# --------------------------------------------------------------------------- #
# Workload traffic enumeration
# --------------------------------------------------------------------------- #
def decode_accesses(
    config,
    *,
    n_tokens_cached: int,
    weight_level: str = "nvm",
    kv_level: str = "sram",
    act_bits: int = 8,
    kv_bits: int = 16,
    weight_bits: int = 4,
    n_chips: int = 1,
) -> dict[str, dict[str, int]]:
    """Traffic of **one decode step** (single token) for ``config``.

    Weights are read every step (either from the NVM array, where the read is
    in-place, or from ``weight_level`` if you are modelling a conventional
    accelerator).  The KV cache is read in full and one entry is written.

    Returns ``{level: {"read": bytes, "write": bytes}}``.
    """
    weights = config.param_count()
    w_bytes = int(np.ceil(weights * weight_bits / 8 / n_chips))
    kv_read = n_tokens_cached * config.kv_bytes_per_token(kv_bits // 8)
    kv_write = config.kv_bytes_per_token(kv_bits // 8)
    act_bytes = int(config.d_model * act_bits / 8)
    # activations move between levels ~ (2 per block: after attn, after ffn)
    act_traffic = 2 * config.n_layers * act_bytes

    plan: dict[str, dict[str, int]] = {
        weight_level: {"read": w_bytes},
        kv_level: {"read": kv_read, "write": kv_write},
    }
    # activations land in the register file and spill to the global buffer
    plan.setdefault("register", {"read": 0, "write": 0})
    plan["register"]["write"] += act_traffic
    plan.setdefault("global", {"read": 0, "write": 0})
    plan["global"]["read"] += act_traffic
    return plan


def prefill_accesses(
    config,
    *,
    n_prompt: int,
    weight_level: str = "nvm",
    kv_level: str = "sram",
    act_bits: int = 8,
    kv_bits: int = 16,
    weight_bits: int = 4,
    n_chips: int = 1,
) -> dict[str, dict[str, int]]:
    """Traffic of a batched prefill of ``n_prompt`` tokens.

    Weights are read once (they are reused across the prompt), the KV cache is
    written for every prompt token, and activations scale with the prompt.
    This is why prefill has a completely different energy profile from decode.
    """
    weights = config.param_count()
    w_bytes = int(np.ceil(weights * weight_bits / 8 / n_chips))
    kv_write = n_prompt * config.kv_bytes_per_token(kv_bits // 8)
    act_bytes = int(n_prompt * config.d_model * act_bits / 8)
    act_traffic = 2 * config.n_layers * act_bytes
    return {
        weight_level: {"read": w_bytes},
        kv_level: {"write": kv_write},
        "global": {"read": act_traffic, "write": act_traffic},
    }
