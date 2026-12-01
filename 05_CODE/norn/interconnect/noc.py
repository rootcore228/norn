"""Network-on-chip and chip-to-chip interconnect model.

Fidelity statement (read this before quoting a number)
------------------------------------------------------
This is an **analytical cost model**, not a cycle-accurate network simulator.
It has no routers, no buffers, no arbitration, and no per-packet schedule.
Contention is represented by a single closed-form utilisation penalty on the
bottleneck link (a Jackson-network-style ``1/(1-U)`` slowdown, capped), which
is accurate for *average* behaviour under uniform traffic and wrong for bursts,
hotspots and head-of-line blocking.  What it does model honestly:

* link *bandwidth* and *per-hop latency* by dimension (a 2-D mesh has different
  hop counts for X and Y; a ring has one hop count per step),
* **serialisation delay** for the actual byte count of the message,
* **hop count** from the topology and the source/destination pair,
* **per-bit energy** using ``tech.e_noc_bit_mm`` scaled by wire length, which is
  why energy grows with distance while latency grows with hops,
* **SerDes** for chip-to-chip: a separate per-bit energy and a fixed
  serialisation latency per flit, because leaving the package costs ~100x an
  on-chip bit.

The distinction between on-chip and chip-to-chip is the whole point of the
multi-chip experiment: on-chip links are cheap per bit, package-crossing links
are not.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil

import numpy as np

from norn.core.energy import DEFAULT_TECH, EnergyLedger, TechPoint

__all__ = ["MeshConfig", "SerDesConfig", "NoC", "TransferResult", "topology_distance"]


@dataclass(frozen=True)
class SerDesConfig:
    """Chip-to-chip link parameters."""

    lanes: int = 16
    #: Per-lane bit rate (Gb/s).
    lane_gbps: float = 25.0
    #: Fixed serialisation + deserialisation latency per message.
    fixed_latency_s: float = 40e-9
    #: Energy per bit over the SerDes, J.  From the tech table (~5 pJ/bit).
    energy_per_bit_j: float = DEFAULT_TECH.e_serdes_bit
    #: Forward-error-correction / retimer overhead multiplier on energy.
    overhead: float = 1.3

    @property
    def bandwidth_bytes_s(self) -> float:
        return self.lanes * self.lane_gbps * 1e9 / 8.0

    def serialisation_s(self, nbytes: int) -> float:
        if nbytes <= 0:
            return 0.0
        return self.fixed_latency_s + nbytes / self.bandwidth_bytes_s

    def energy_j(self, nbytes: int) -> float:
        return nbytes * 8 * self.energy_per_bit_j * self.overhead


@dataclass(frozen=True)
class MeshConfig:
    """On-chip mesh parameters."""

    #: Rows/cols of the mesh (chips or tiles).  ``(1,1)`` means "no NoC".
    rows: int = 1
    cols: int = 1
    #: Per-link bandwidth between adjacent nodes, bytes/s.
    link_bytes_s: float = 256e9
    #: Router + wire latency for one hop.
    hop_latency_s: float = 3e-9
    #: Physical length of one hop, millimetres (for the energy term).
    hop_mm: float = 2.0
    #: Per-bit, per-mm energy from the tech table.
    energy_per_bit_mm_j: float = DEFAULT_TECH.e_noc_bit_mm
    #: Credit for spatial reuse: a mesh can carry many flows at once.
    bisection_factor: float = 1.0

    @property
    def n_nodes(self) -> int:
        return self.rows * self.cols

    def validate(self) -> "MeshConfig":
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError("mesh dimensions must be positive")
        if self.link_bytes_s <= 0:
            raise ValueError("link bandwidth must be positive")
        return self


@dataclass
class TransferResult:
    """Cost of one message."""

    src: int
    dst: int
    nbytes: int
    hops: int
    latency_s: float
    energy_j: float
    contention: float = 1.0
    chip_to_chip: bool = False

    def to_dict(self) -> dict:
        return {
            "src": self.src,
            "dst": self.dst,
            "bytes": self.nbytes,
            "hops": self.hops,
            "latency_s": self.latency_s,
            "energy_j": self.energy_j,
            "contention": self.contention,
            "chip_to_chip": self.chip_to_chip,
        }


def topology_distance(src: int, dst: int, rows: int, cols: int) -> tuple[int, int]:
    """Manhattan hops and Euclidean length (in hops) for a 2-D mesh.

    Nodes are numbered row-major.  Returns ``(hops, wire_hops)`` where
    ``wire_hops`` is the actual path length (equal to ``hops`` on a mesh; kept
    separate so a ring or tree topology can be substituted without changing
    callers).
    """
    n = rows * cols
    if not (0 <= src < n and 0 <= dst < n):
        raise ValueError(f"node id out of range for a {rows}x{cols} mesh")
    r0, c0 = divmod(src, cols)
    r1, c1 = divmod(dst, cols)
    dr = abs(r0 - r1)
    dc = abs(c0 - c1)
    return dr + dc, dr + dc


class NoC:
    """Analytical mesh + SerDes model with running statistics."""

    def __init__(
        self,
        mesh: MeshConfig | None = None,
        serdes: SerDesConfig | None = None,
        *,
        ledger: EnergyLedger | None = None,
        tech: TechPoint = DEFAULT_TECH,
        cross_package: bool = False,
    ) -> None:
        self.mesh = (mesh or MeshConfig()).validate()
        self.serdes = serdes or SerDesConfig()
        self.ledger = ledger if ledger is not None else EnergyLedger()
        self.tech = tech
        #: When True every link is a chip-to-chip SerDes rather than on-die.
        self.cross_package = cross_package
        self.total_bytes = 0
        self.total_energy_j = 0.0
        self.total_latency_s = 0.0
        self.n_transfers = 0
        self.trace: list[TransferResult] = []

    # -- one transfer ------------------------------------------------------ #
    def transfer(
        self,
        src: int,
        dst: int,
        nbytes: int,
        *,
        utilisation: float = 0.0,
        note: str = "",
    ) -> TransferResult:
        """Price moving ``nbytes`` from ``src`` to ``dst``.

        ``utilisation`` is the fraction of the bottleneck link already busy;
        it scales the serialisation delay by ``1/(1-U)`` (capped at 20x) which
        is the analytical contention model.  Zero means an idle network.
        """
        if nbytes < 0:
            raise ValueError("nbytes must be non-negative")
        if not 0.0 <= utilisation < 1.0:
            raise ValueError("utilisation must be in [0,1)")
        hops, wire_hops = topology_distance(src, dst, self.mesh.rows, self.mesh.cols)
        contention = 1.0 / (1.0 - utilisation) if utilisation > 0 else 1.0
        contention = min(contention, 20.0)

        if self.cross_package or hops == 0:
            # leaving the die: SerDes dominates and hop count is irrelevant
            base_lat = self.serdes.serialisation_s(nbytes) if hops else 0.0
            energy = self.serdes.energy_j(nbytes) if hops else 0.0
            lat = base_lat * contention
            chip = bool(hops)
            comp = "serdes"
        else:
            serial = nbytes / (self.mesh.link_bytes_s * self.mesh.bisection_factor)
            lat = (hops * self.mesh.hop_latency_s + serial) * contention
            energy = nbytes * 8 * self.mesh.energy_per_bit_mm_j * self.mesh.hop_mm * wire_hops
            chip = False
            comp = "noc"

        res = TransferResult(src, dst, int(nbytes), hops, lat, energy, contention, chip)
        self.total_bytes += int(nbytes)
        self.total_energy_j += energy
        self.total_latency_s += lat
        self.n_transfers += 1
        self.trace.append(res)
        if energy > 0:
            self.ledger.add(
                comp,
                "link_transfer",
                energy,
                "estimated",
                note=note or (
                    f"{nbytes} B, {hops} hops, {self.mesh.hop_mm} mm/hop on-die"
                    if not chip else f"{nbytes} B chip-to-chip over SerDes"
                ),
            )
        return res

    # -- collective -------------------------------------------------------- #
    def all_reduce(
        self,
        nbytes: int,
        participants: int,
        *,
        root: int = 0,
        utilisation: float = 0.0,
        algorithm: str = "ring",
    ) -> dict:
        """Cost of an all-reduce across ``participants`` nodes.

        Ring all-reduce moves ``2*(P-1)/P * nbytes`` per node over ``P`` links
        in ``2(P-1)`` sequential steps; the tree version has ``log2(P)`` steps
        but the same total volume.  We model the ring because that is what
        tensor-parallel inference uses in practice.
        """
        if participants <= 0:
            raise ValueError("participants must be positive")
        if participants == 1:
            return {"nbytes": nbytes, "latency_s": 0.0, "energy_j": 0.0, "steps": 0}
        if algorithm not in ("ring", "tree"):
            raise ValueError("algorithm must be 'ring' or 'tree'")
        steps = 2 * (participants - 1)
        per_step_bytes = int(ceil(nbytes * (participants - 1) / participants))
        # model one representative hop per step at the ring's link cost
        e = 0.0
        lat = 0.0
        for s in range(steps):
            src = (root + s) % participants
            dst = (src + 1) % participants
            r = self.transfer(src, dst, per_step_bytes, utilisation=utilisation,
                              note=f"all_reduce step {s + 1}/{steps} ({algorithm})")
            e += r.energy_j
            lat += r.latency_s
        return {
            "nbytes": nbytes,
            "per_step_bytes": per_step_bytes,
            "steps": steps,
            "latency_s": lat,
            "energy_j": e,
            "algorithm": algorithm,
        }

    # -- reporting --------------------------------------------------------- #
    def report(self) -> dict:
        return {
            "topology": f"{self.mesh.rows}x{self.mesh.cols} mesh",
            "n_nodes": self.mesh.n_nodes,
            "cross_package": self.cross_package,
            "link_bytes_s": self.mesh.link_bytes_s,
            "serdes_bandwidth_bytes_s": self.serdes.bandwidth_bytes_s,
            "n_transfers": self.n_transfers,
            "total_bytes": self.total_bytes,
            "total_energy_j": self.total_energy_j,
            "total_latency_s": self.total_latency_s,
            "energy_per_byte_pJ": (
                self.total_energy_j / self.total_bytes * 1e12 if self.total_bytes else 0.0
            ),
        }

    def reset(self) -> None:
        self.total_bytes = 0
        self.total_energy_j = 0.0
        self.total_latency_s = 0.0
        self.n_transfers = 0
        self.trace.clear()
        self.ledger.clear()
