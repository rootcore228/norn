"""NAUU — the Norn Adaptive Update Unit.

The problem it solves
---------------------
Norn's base weights are programmed into ROM-CIM tiles once
(`norn.memory.rom_cim`).  Rewriting them is slow (tens of ns per cell,
~1 pJ per cell, finite endurance), so *adapting* the model cannot mean
reprogramming the crossbar.  The NAUU keeps small LoRA adapters in a separate
read/write memory and applies them in the digital domain next to each linear
layer's output.

    y = W x  (crossbar, frozen)  +  scale * B (A x)  (NAUU, hot-swappable)

Atomicity
---------
The hard requirement is that **a concurrent reader never observes a partially
loaded adapter set**.  The implementation is a classic immutable-snapshot
scheme:

* all state a reader needs lives in one frozen `_Snapshot` object;
* a commit builds a brand-new `_Snapshot` off to the side, validates it fully,
  and only then rebinds a single reference;
* a reader takes the reference once at the top of its call and never re-reads
  it, so it either sees the whole old set or the whole new set;
* `generation` is carried inside the snapshot, so it is monotonic *and*
  consistent with the adapter data a reader is using.

`tests/unit/test_nauu_atomic.py` runs real threads: a writer commits a
sequence of adapter sets, each of which encodes its own generation in its
numbers, while readers assert that every residual they compute is consistent
with exactly one generation.  A torn write is detected as a value that mixes
two generations.

Failure handling
----------------
`stage` → `validate` → `commit` is a small transaction.  Validation rejects
wrong shapes, a wrong base-model fingerprint, non-finite values and an
unbounded norm (an adapter that would blow up the residual).  Any exception
leaves the committed state untouched; `rollback()` restores the previous
snapshot explicitly and is a no-op when nothing has been committed.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np

from norn.core.contracts import NAUUHandle
from norn.core.energy import EnergyLedger, dram_read_energy, mac_energy, sram_read_energy
from norn.core.rng import RngStream

from .lora import IncompatibleAdapterError, LoRAAdapter

__all__ = [
    "AdapterSet",
    "NAUU",
    "NAUUConfig",
    "UpdateCost",
    "AdapterMemoryFull",
]


class AdapterMemoryFull(MemoryError):
    """Raised when the adapter capacity budget would be exceeded."""


@dataclass(frozen=True)
class NAUUConfig:
    """Physical parameters of the adapter memory and its datapath."""

    #: Adapter capacity in bytes (the "300 MB" question in the brief).
    capacity_bytes: int = 64 * 1024 * 1024
    #: Bytes/s from host DRAM into the adapter memory.
    load_bandwidth_bytes_s: float = 8.0e9
    #: Fixed cost of initiating a swap (controller handshake, checksum).
    load_fixed_latency_s: float = 2.0e-6
    #: Latency of the atomic pointer flip itself (one register write).
    commit_latency_s: float = 20e-9
    #: Energy to write one bit into the adapter SRAM.
    e_write_bit_j: float = 10.0e-12 / 32
    #: Digital MAC energy for the residual matmuls (INT8 datapath).
    residual_mac_bits: int = 8
    #: Maximum L2 norm of any single adapter matrix's rows.
    max_row_norm: float = 64.0
    #: Coarse explosion gate: the RMS magnitude of the weight perturbation
    #: ``scale*B@A`` may not exceed this.  It is a sanity bound against a
    #: pathological adapter, *not* a statistical quality test (a well-trained
    #: adapter for a 0.02-std weight matrix typically sits near 0.01).
    max_delta_rms: float = 100.0

    def validate(self) -> "NAUUConfig":
        if self.capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be positive")
        if self.load_bandwidth_bytes_s <= 0:
            raise ValueError("load_bandwidth_bytes_s must be positive")
        return self


@dataclass(frozen=True)
class UpdateCost:
    """Modelled cost of one adapter operation."""

    operation: str
    bytes: int
    energy_j: float
    latency_s: float
    n_macs: int = 0
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "operation": self.operation,
            "bytes": self.bytes,
            "energy_j": self.energy_j,
            "latency_s": self.latency_s,
            "n_macs": self.n_macs,
            "note": self.note,
        }


# --------------------------------------------------------------------------- #
# Immutable state
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AdapterSet:
    """One immutable generation of adapters.

    ``adapters`` is frozen *by convention*: nothing ever mutates a stored
    `LoRAAdapter` (it is itself a frozen dataclass with read-only arrays in
    use), and a new set is built rather than edited.
    """

    name: str
    adapters: dict[str, LoRAAdapter]
    generation: int
    base_fingerprint: str
    metadata: dict = field(default_factory=dict)

    def n_bytes(self) -> int:
        return sum(a.n_bytes() for a in self.adapters.values())

    def n_parameters(self) -> int:
        return sum(a.n_parameters() for a in self.adapters.values())

    def layers(self) -> list[str]:
        return sorted(self.adapters)

    def describe(self) -> dict:
        return {
            "name": self.name,
            "generation": self.generation,
            "n_layers": len(self.adapters),
            "n_bytes": self.n_bytes(),
            "n_parameters": self.n_parameters(),
            "base_fingerprint": self.base_fingerprint,
            "layers": self.layers(),
        }


# --------------------------------------------------------------------------- #
# The unit
# --------------------------------------------------------------------------- #
class NAUU(NAUUHandle):
    """Adaptive update unit: resident adapters, atomic activation, cost model."""

    def __init__(
        self,
        base_fingerprint: str,
        config: NAUUConfig | None = None,
        *,
        ledger: EnergyLedger | None = None,
        layer_shapes: dict[str, tuple[int, int]] | None = None,
    ) -> None:
        if not base_fingerprint:
            raise ValueError("base_fingerprint is required to validate adapters")
        self.config = (config or NAUUConfig()).validate()
        self.base_fingerprint = base_fingerprint
        #: ``layer -> (out_features, in_features)`` for shape validation.
        self.layer_shapes = dict(layer_shapes or {})
        self.ledger = ledger if ledger is not None else EnergyLedger()

        empty = AdapterSet("empty", {}, 0, base_fingerprint)
        self._snapshot: AdapterSet = empty
        self._resident: dict[str, AdapterSet] = {}
        self._staged: AdapterSet | None = None
        self._previous: AdapterSet | None = None
        #: Guards the *writer* path only.  Readers never take the lock.
        self._writer_lock = threading.Lock()
        self._generation = 0

        # accounting
        self.load_energy_j = 0.0
        self.load_latency_s = 0.0
        self.commits = 0
        self.rollbacks = 0
        self.rejections = 0
        self.residual_macs = 0
        self.residual_energy_j = 0.0
        self.residual_latency_s = 0.0
        self._cost_trace: list[UpdateCost] = []

    # -- reader API (NAUUHandle) ------------------------------------------- #
    def active_lora_scale(self, layer: str) -> float:
        """Effective ``alpha/r`` for ``layer``; ``0.0`` when no adapter."""
        snap = self._snapshot  # single read: the whole call sees one generation
        ad = snap.adapters.get(layer)
        return 0.0 if ad is None else ad.scale

    def residual(self, layer: str, x: np.ndarray) -> np.ndarray:
        """Scaled LoRA delta ``x @ (B@A).T * scale``, with cost accounting.

        Returns a zero-width array when the layer has no active adapter; the
        transformer only calls this when `active_lora_scale` is non-zero, so the
        empty result is never added to a real activation.
        """
        snap = self._snapshot
        ad = snap.adapters.get(layer)
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if ad is None:
            return np.zeros((arr.shape[0], 0), dtype=np.float64)
        out = ad.forward_residual(arr)
        macs = ad.residual_macs(arr.shape[0])
        self.residual_macs += macs
        # LoRA is a digital datapath: two integer matvecs plus SRAM traffic for
        # A, B and the intermediate (r-wide) activation.
        e = macs * mac_energy(self.config.residual_mac_bits)
        e += sram_read_energy((ad.n_bytes() + arr.shape[1] * 8) * 8)
        self.residual_energy_j += e
        # latency: two matvec passes at one MAC/cycle/PE pipeline, modelled as
        # macs / (PEs * clock).  Stated as an estimate; no cycle sim.
        self.residual_latency_s += macs / (1024 * 1.0e9)
        return out

    def generation(self) -> int:
        """Monotonic update generation; consistent with the adapter snapshot."""
        return self._snapshot.generation

    # -- convenience read accessors ---------------------------------------- #
    @property
    def snapshot(self) -> AdapterSet:
        return self._snapshot

    @property
    def active_name(self) -> str:
        return self._snapshot.name

    def resident_names(self) -> list[str]:
        return sorted(self._resident)

    def resident_bytes(self) -> int:
        return sum(s.n_bytes() for s in self._resident.values())

    def capacity_bytes(self) -> int:
        return self.config.capacity_bytes

    def utilisation(self) -> float:
        return self.resident_bytes() / self.config.capacity_bytes

    # -- writer API -------------------------------------------------------- #
    def register(
        self,
        adapter_set: AdapterSet,
        *,
        stage_only: bool = False,
    ) -> AdapterSet:
        """Validate and install ``adapter_set`` into resident memory.

        With ``stage_only`` the set becomes the pending update but is not
        activated.  The bytes are counted against the capacity budget either
        way, because the memory must physically hold them.
        """
        snap = self._validate(adapter_set)
        projected = self.resident_bytes()
        if snap.name in self._resident:
            projected -= self._resident[snap.name].n_bytes()
        projected += snap.n_bytes()
        if projected > self.config.capacity_bytes:
            self.rejections += 1
            raise AdapterMemoryFull(
                f"adapter set {snap.name!r} needs {snap.n_bytes() / 1e6:.1f} MB; "
                f"resident {self.resident_bytes() / 1e6:.1f} MB of "
                f"{self.config.capacity_bytes / 1e6:.1f} MB"
            )
        new_resident = dict(self._resident)
        new_resident[snap.name] = snap
        self._resident = new_resident
        if stage_only:
            self._staged = snap
        return snap

    def stage(self, adapter_set: AdapterSet, *, name: str | None = None) -> AdapterSet:
        """Validate and park an adapter set for a later `commit`."""
        if name is not None:
            adapter_set = AdapterSet(
                name, adapter_set.adapters, adapter_set.generation,
                adapter_set.base_fingerprint, adapter_set.metadata,
            )
        snap = self.register(adapter_set, stage_only=True)
        self._staged = snap
        return snap

    def validate(self, adapter_set: AdapterSet | None = None) -> AdapterSet:
        """Public validation entry point (also called by `stage`/`register`)."""
        return self._validate(self._staged if adapter_set is None else adapter_set)

    def _validate(self, s: AdapterSet) -> AdapterSet:
        """Reject anything that must not reach a reader.  Returns the set."""
        try:
            if s.base_fingerprint != self.base_fingerprint:
                raise IncompatibleAdapterError(
                    f"adapter set {s.name!r} targets base "
                    f"{s.base_fingerprint[:12]}..., model is "
                    f"{self.base_fingerprint[:12]}..."
                )
            if not s.adapters:
                raise ValueError(f"adapter set {s.name!r} is empty")
            for layer, ad in s.adapters.items():
                if ad.layer != layer:
                    raise ValueError(f"key {layer!r} holds adapter for {ad.layer!r}")
                if layer in self.layer_shapes:
                    want = self.layer_shapes[layer]
                    got = (ad.out_features, ad.in_features)
                    if got != want:
                        raise ValueError(
                            f"{layer}: adapter geometry {got} != model {want}"
                        )
                for mat, tag in ((ad.A, "A"), (ad.B, "B")):
                    if not np.all(np.isfinite(mat)):
                        raise ValueError(f"{layer}.{tag}: NaN or inf in adapter")
                    if mat.size:
                        rn = float(np.max(np.linalg.norm(mat, axis=-1)))
                        if rn > self.config.max_row_norm:
                            raise ValueError(
                                f"{layer}.{tag}: row norm {rn:.3g} exceeds "
                                f"bound {self.config.max_row_norm:.3g}"
                            )
                d = ad.delta()
                if not np.all(np.isfinite(d)):
                    raise ValueError(f"{layer}: non-finite delta")
                # magnitude sanity: an adapter that perturbs the weight by an
                # order of magnitude more than the weight itself is a bug
                if d.size:
                    rms = float(np.sqrt(np.mean(d * d)))
                    if rms > self.config.max_delta_rms:
                        raise ValueError(
                            f"{layer}: delta RMS {rms:.3g} exceeds bound "
                            f"{self.config.max_delta_rms:.3g}"
                        )
        except Exception:
            self.rejections += 1
            raise
        return s

    def commit(self, adapter_set: AdapterSet | None = None) -> int:
        """Atomically activate a validated set.  Returns the new generation.

        The rebind of ``self._snapshot`` is the only mutation a reader can
        observe, and it happens after the new set is fully built and validated.
        """
        with self._writer_lock:
            target = adapter_set if adapter_set is not None else self._staged
            if target is None:
                raise RuntimeError("nothing staged to commit")
            vetted = self._validate(target)
            # make sure the set we activate is the one held in resident memory
            if vetted.name not in self._resident:
                self._resident = {**self._resident, vetted.name: vetted}
            gen = self._snapshot.generation + 1
            new_set = AdapterSet(
                vetted.name, dict(vetted.adapters), gen, vetted.base_fingerprint,
                dict(vetted.metadata),
            )
            self._previous = self._snapshot
            self._snapshot = new_set  # <-- the atomic swap
            self._staged = None
            self._generation = gen
            self.commits += 1
            self._account_load(new_set, operation="commit")
            return gen

    def rollback(self) -> int:
        """Restore the previously committed set (or the empty set)."""
        with self._writer_lock:
            if self._previous is None:
                # nothing committed yet: ensure we are on a clean empty set
                self._snapshot = AdapterSet("empty", {}, self._snapshot.generation, self.base_fingerprint)
                self._staged = None
                return self._snapshot.generation
            restored = self._previous
            self._previous = None
            gen = self._snapshot.generation + 1
            self._snapshot = AdapterSet(
                restored.name, dict(restored.adapters), gen, restored.base_fingerprint,
                dict(restored.metadata),
            )
            self._staged = None
            self._generation = gen
            self.rollbacks += 1
            return gen

    def unload(self, name: str) -> None:
        """Free resident adapter bytes (does not touch the active snapshot)."""
        self._resident.pop(name, None)

    # -- cost accounting --------------------------------------------------- #
    def _account_load(self, s: AdapterSet, *, operation: str) -> UpdateCost:
        cfg = self.config
        nbytes = s.n_bytes()
        e_dram = dram_read_energy(nbytes * 8)
        e_sram = nbytes * 8 * cfg.e_write_bit_j
        energy = e_dram + e_sram
        latency = cfg.load_fixed_latency_s + nbytes / cfg.load_bandwidth_bytes_s + cfg.commit_latency_s
        self.load_energy_j += energy
        self.load_latency_s += latency
        cost = UpdateCost(
            operation=operation,
            bytes=nbytes,
            energy_j=energy,
            latency_s=latency,
            note="adapter bytes: DRAM read + SRAM write + atomic pointer flip",
        )
        self._cost_trace.append(cost)
        self.ledger.add(
            "lora_memory",
            f"{operation}_adapter_set",
            energy,
            "estimated",
            note=f"{nbytes} B adapter: {e_dram / max(nbytes, 1) * 1e12:.3f} pJ/B DRAM + SRAM write",
        )
        return cost

    def update_costs(self) -> list[dict]:
        return [c.to_dict() for c in self._cost_trace]

    def stats(self) -> dict:
        return {
            "active": self._snapshot.describe(),
            "resident": {
                n: s.n_bytes() for n, s in sorted(self._resident.items())
            },
            "resident_bytes": self.resident_bytes(),
            "capacity_bytes": self.config.capacity_bytes,
            "utilisation": self.utilisation(),
            "generation": self.generation(),
            "commits": self.commits,
            "rollbacks": self.rollbacks,
            "rejections": self.rejections,
            "load_energy_j": self.load_energy_j,
            "load_latency_s": self.load_latency_s,
            "residual_macs": self.residual_macs,
            "residual_energy_j": self.residual_energy_j,
            "residual_latency_s": self.residual_latency_s,
            "ledger_total_j": self.ledger.total_j,
        }

    def reset_counters(self) -> None:
        self.residual_macs = 0
        self.residual_energy_j = 0.0
        self.residual_latency_s = 0.0
        self.load_energy_j = 0.0
        self.load_latency_s = 0.0
        self._cost_trace.clear()
        self.ledger.clear()

    # -- comparison against reprogramming the crossbar --------------------- #
    def compare_update_cost(self, rom_store, fraction: float = 1.0) -> dict:
        """Adapter hot-swap vs reprogramming ``fraction`` of the base weights.

        Three distinct comparisons are reported, because they do **not** all
        favour the adapter and the report must say so:

        ``swap``
            Cold-load the adapter from DRAM.  At 20 pJ/bit a 190 KB adapter
            costs ~31 uJ, which is *more* than reprogramming 1% of a 1.1 M-cell
            crossbar (2.2 uJ).  Cold swap wins on **latency** (26 us vs 0.44 ms)
            and on **endurance**, not on energy.
        ``resident``
            The adapter is already in the NAUU's SRAM, so activating it costs
            one pointer flip.  This is the design's actual operating point.
        ``amortised``
            Cost of a resident adapter's per-token residual matmuls, and how
            many tokens it takes to beat one reprogramming pass.  This is the
            number that decides whether the architecture is worth building.
        """
        cfg = self.config
        adapter = self._snapshot
        nbytes = adapter.n_bytes()
        e_dram = dram_read_energy(nbytes * 8)
        e_sram = nbytes * 8 * cfg.e_write_bit_j
        e_swap = e_dram + e_sram
        t_swap = cfg.load_fixed_latency_s + nbytes / cfg.load_bandwidth_bytes_s + cfg.commit_latency_s

        prog = rom_store.reconfig_cost(fraction)

        # resident: no data movement, one atomic pointer flip
        e_resident = 0.0
        t_resident = cfg.commit_latency_s

        # amortised: per-token LoRA residual matmuls at batch 1
        shapes = self.layer_shapes or {
            a.layer: (a.out_features, a.in_features) for a in adapter.adapters.values()
        }
        per_token_macs = sum(
            adapter.adapters[l].residual_macs(1) for l in adapter.adapters if l in shapes
        )
        e_per_token = per_token_macs * mac_energy(cfg.residual_mac_bits)
        tokens_to_amortise = (
            float(prog["energy_j"] / e_per_token) if e_per_token > 0 else float("inf")
        )
        return {
            "adapter_bytes": nbytes,
            "adapter_layers": len(adapter.adapters),
            "swap_energy_j": e_swap,
            "swap_latency_s": t_swap,
            "swap_dram_energy_j": e_dram,
            "swap_sram_energy_j": e_sram,
            "resident_energy_j": e_resident,
            "resident_latency_s": t_resident,
            "residual_macs_per_token": per_token_macs,
            "residual_energy_per_token_j": e_per_token,
            "tokens_to_amortise_reprogram": tokens_to_amortise,
            "reprogram_fraction": fraction,
            "reprogram_cells": prog["cells"],
            "reprogram_energy_j": prog["energy_j"],
            "reprogram_latency_s": prog["time_s"],
            "swap_energy_speedup": (
                prog["energy_j"] / e_swap if e_swap > 0 else float("inf")
            ),
            "swap_latency_speedup": (
                prog["time_s"] / t_swap if t_swap > 0 else float("inf")
            ),
            "resident_latency_speedup": (
                prog["time_s"] / t_resident if t_resident > 0 else float("inf")
            ),
            "honest_note": (
                "cold adapter swap is faster than reprogramming but NOT cheaper "
                "in energy, because adapter bytes cross DRAM at 20 pJ/bit; the "
                "energy case rests on residency and on amortising the residual "
                "matmuls over many tokens"
            ),
        }


# --------------------------------------------------------------------------- #
# Helpers for building sets
# --------------------------------------------------------------------------- #
def make_adapter_set(
    name: str,
    adapters: dict[str, LoRAAdapter],
    *,
    generation: int = 0,
    base_fingerprint: str | None = None,
    metadata: dict | None = None,
) -> AdapterSet:
    if base_fingerprint is None:
        fps = {a.base_fingerprint for a in adapters.values()}
        if len(fps) != 1:
            raise ValueError("adapters in a set must share one base fingerprint")
        base_fingerprint = fps.pop()
    return AdapterSet(name, dict(adapters), generation, base_fingerprint, dict(metadata or {}))


def zeros_like_adapters(layer_shapes: dict[str, tuple[int, int]], rank, alpha, fingerprint, rng: RngStream):
    """Build a no-op adapter set (``B = 0``) for every layer."""
    from .lora import zero_adapter

    out = {}
    for layer, (n, k) in layer_shapes.items():
        out[layer] = zero_adapter(layer, k, n, rank, alpha, fingerprint, rng=rng)
    return out
