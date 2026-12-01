"""The Norn controller: request-level scheduling across chips.

What it is responsible for
--------------------------
Given a model, a set of chips and an interconnect, decide how the model is
partitioned, then execute forward passes through a `ShardedBackend` that
implements `ComputeBackend` while actually running on N chips.  Two things are
modelled here that a single backend cannot see:

1. **Partitioning.**  Three strategies, all of which are numerically exact so
   they can be tested against the single-chip reference:
   * ``tensor`` — every linear layer is split across chips.  Column-parallel
     projections (``q/k/v/gate/up``) need no communication; row-parallel ones
     (``o_proj``, ``down``, ``lm_head``) need an all-reduce of the activation
     vector.  This is the Megatron scheme, and the all-reduce is the price.
   * ``layer`` — contiguous blocks of whole layers per chip.  Communication is
     one activation handoff per stage boundary, but a single decode step has
     only one token per stage so the pipeline is mostly bubbles.  Modelled
     honestly as the bad choice for single-stream decode.
   * ``batch`` — each chip runs a whole copy of the model on a different
     request.  Exact, trivially parallel, and useless for decode with one
     request in flight — which is exactly what the experiment shows.

2. **Synchronisation.**  An all-reduce's latency and energy come from the NoC
   model, including ``2(P-1)`` ring steps and per-hop wire energy.  Tensor
   parallel's all-reduce volume scales as ``(P-1)/P``, so it does not shrink
   with chip count — the reason multi-chip scaling flattens and then reverses.

Compute time model
------------------
The compute backends report energy and their own counters, but not a
throughput-based latency, so the controller applies a **stated** per-chip INT
throughput (`ChipThroughput`, default 8 TOPS INT8, ~estimated for a 45 nm-class
CIM macro array) to the MAC count of each shard.  This is an *estimate with a
parameter*, not a measurement, and it is the dominant assumption in the
multi-chip result.  Energy comes from the backends themselves plus the NoC
ledger, so it is not affected by that assumption.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from norn.core.contracts import (
    BackendStats,
    ComputeBackend,
    LayerShape,
    MatVecRequest,
)
from norn.core.energy import DEFAULT_TECH, EnergyLedger
from norn.interconnect.noc import MeshConfig, NoC

__all__ = [
    "ChipThroughput",
    "Chip",
    "Controller",
    "ShardedBackend",
    "StepResult",
    "STRATEGIES",
]

STRATEGIES = ("tensor", "layer", "batch")

#: Layers whose output features are split (column-parallel): no comms.
COLUMN_PARALLEL_ROLES = {"q_proj", "k_proj", "v_proj", "gate", "up"}
#: Layers whose input features are split (row-parallel): all-reduce after.
ROW_PARALLEL_ROLES = {"o_proj", "down"}
#: Special: lm_head is column-parallel but its output stays sharded until the
#: end, so it needs no all-reduce at all (only the argmax is collective).


@dataclass(frozen=True)
class ChipThroughput:
    """Per-chip compute model.  An *estimate*, not a measurement."""

    #: Effective integer MAC rate per chip.
    macs_per_second: float = 8e12
    #: Energy per MAC when the backend does not report its own ledger.
    mac_energy_j: float = 0.2e-12
    #: Fixed per-layer launch overhead (pipeline setup, instruction fetch).
    layer_launch_s: float = 80e-9
    note: str = (
        "8 TOPS INT8 per chip (~1 TOPS/mm^2 at 45 nm class, 8 mm^2 of "
        "crossbar+digital); an estimate, not measured"
    )


@dataclass
class Chip:
    """One chip: a backend, an interconnect node id, and a compute model."""

    name: str
    backend: ComputeBackend
    node: int = 0
    throughput: ChipThroughput = field(default_factory=ChipThroughput)
    #: Layers this chip owns (filled in by `Controller.plan`).
    layers: list[str] = field(default_factory=list)

    def __repr__(self) -> str:  # pragma: no cover
        return f"Chip({self.name!r}, layers={len(self.layers)})"


@dataclass
class StepResult:
    """Outcome of one controller step."""

    logits: np.ndarray
    latency_s: float
    energy_j: float
    compute_latency_s: float
    communication_latency_s: float
    compute_energy_j: float
    communication_energy_j: float
    all_reduce_bytes: int
    n_chips_used: int
    strategy: str
    stats: BackendStats | None = None

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "n_chips_used": self.n_chips_used,
            "latency_s": self.latency_s,
            "compute_latency_s": self.compute_latency_s,
            "communication_latency_s": self.communication_latency_s,
            "energy_j": self.energy_j,
            "compute_energy_j": self.compute_energy_j,
            "communication_energy_j": self.communication_energy_j,
            "all_reduce_bytes": self.all_reduce_bytes,
            "communication_fraction": (
                self.communication_energy_j / self.energy_j if self.energy_j else 0.0
            ),
        }


# --------------------------------------------------------------------------- #
# Sharded execution
# --------------------------------------------------------------------------- #
class ShardedBackend:
    """`ComputeBackend` that executes one model across ``chips``.

    The sharding is real: each chip's sub-backend is prepared with its own
    slice of the weight matrix, and this class assembles the result.  It is
    therefore a valid target for `TinyTransformer.forward`, which is how the
    integration test checks that a 4-chip tensor-parallel run reproduces the
    single-chip logits exactly.

    All communication is priced through the injected `NoC`.
    """

    name = "sharded"

    def __init__(
        self,
        chips: list[Chip],
        strategy: str,
        *,
        shapes: dict[str, LayerShape],
        noc: NoC,
        ledger: EnergyLedger | None = None,
        utilisation: float = 0.0,
    ) -> None:
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}")
        if not chips:
            raise ValueError("need at least one chip")
        self.chips = chips
        self.strategy = strategy
        self.shapes = dict(shapes)
        self.noc = noc
        self.ledger = ledger if ledger is not None else EnergyLedger()
        self.utilisation = utilisation
        self._weights: dict[str, list[np.ndarray]] = {}
        self._stats = BackendStats(self.name, "estimated")
        #: Accumulated per-step timing, reset by `begin_step`.
        self.step_compute_latency_s = 0.0
        self.step_comm_latency_s = 0.0
        self.step_compute_energy_j = 0.0
        self.step_all_reduce_bytes = 0
        self._n_reduces = 0

    # -- plan helper -------------------------------------------------------- #
    @property
    def n_chips(self) -> int:
        return len(self.chips)

    def _placement(self, layer: str) -> str:
        """How a layer is split, given this backend's strategy."""
        if self.strategy == "batch":
            return "replicate"
        if self.strategy == "layer":
            return "whole"
        role = layer.split(".")[-1]
        if role in ROW_PARALLEL_ROLES:
            return "row"
        return "column"

    def _owner(self, layer: str) -> int:
        if self.strategy != "layer":
            return 0
        for c in self.chips:
            if layer in c.layers:
                return self.chips.index(c)
        raise KeyError(f"layer {layer} is not assigned to any chip")

    # -- ComputeBackend ----------------------------------------------------- #
    def prepare(self, shape: LayerShape, weight: np.ndarray) -> None:
        w = np.asarray(weight, dtype=np.float64)
        n, k = shape.out_features, shape.in_features
        if w.shape != (n, k):
            raise ValueError(f"{shape.name}: weight {w.shape} != {(n, k)}")
        self.shapes[shape.name] = shape
        p = self.n_chips
        mode = self._placement(shape.name)

        slices: list[np.ndarray] = []
        if mode == "replicate":
            for c in self.chips:
                c.backend.prepare(shape, w)
                slices.append(w)
        elif mode == "whole":
            for i, c in enumerate(self.chips):
                if shape.name in c.layers:
                    c.backend.prepare(shape, w)
                    slices.append(w)
        elif mode == "column":
            # split output features; each chip keeps all of K
            bounds = np.linspace(0, n, p + 1).astype(int)
            for i, c in enumerate(self.chips):
                sub = w[bounds[i] : bounds[i + 1], :]
                sub_shape = LayerShape(shape.name, sub.shape[0], k)
                c.backend.prepare(sub_shape, sub)
                slices.append(sub)
        else:  # row
            # split input features; each chip sees a K/P slice of the activation
            bounds = np.linspace(0, k, p + 1).astype(int)
            for i, c in enumerate(self.chips):
                sub = w[:, bounds[i] : bounds[i + 1]]
                sub_shape = LayerShape(shape.name, n, sub.shape[1])
                c.backend.prepare(sub_shape, sub)
                slices.append(sub)
        self._weights[shape.name] = slices

    def linear(self, req: MatVecRequest) -> np.ndarray:
        if req.layer not in self._weights:
            raise KeyError(f"layer {req.layer!r} not prepared")
        sh = self.shapes[req.layer]
        x = np.atleast_2d(np.asarray(req.x, dtype=np.float64))
        mode = self._placement(req.layer)
        p = self.n_chips
        t0 = time.perf_counter()

        if mode in ("replicate", "whole"):
            owner = 0 if mode == "replicate" else self._owner(req.layer)
            y = np.atleast_2d(self.chips[owner].backend.linear(req))
            self._charge_compute(req.layer, owner, req.batch * sh.macs, sh)
            layer_t = (
                sh.macs * req.batch / self.chips[owner].throughput.macs_per_second
                + self.chips[owner].throughput.layer_launch_s
            )
            self.step_compute_latency_s += layer_t
            if mode == "whole":
                # activation handoff to the next stage's chip
                nxt = (owner + 1) % p
                if p > 1 and owner != p - 1:
                    r = self.noc.transfer(
                        self.chips[owner].node, self.chips[nxt].node,
                        req.batch * sh.out_features * 2,
                        utilisation=self.utilisation,
                        note=f"stage handoff {req.layer}",
                    )
                    self.step_comm_latency_s += r.latency_s
        elif mode == "column":
            parts = []
            bounds = np.linspace(0, sh.out_features, p + 1).astype(int)
            layer_t = 0.0
            for i, c in enumerate(self.chips):
                sub_shape = LayerShape(req.layer, bounds[i + 1] - bounds[i], sh.in_features)
                sub_req = MatVecRequest(req.layer, x=x, bias=None, min_batch=req.min_batch)
                y_i = np.atleast_2d(c.backend.linear(sub_req))
                parts.append(y_i)
                m = req.batch * sub_shape.macs
                self._charge_compute(req.layer, i, m, sub_shape)
                # the shards run in parallel: the layer's latency is the
                # slowest shard, not the sum
                layer_t = max(layer_t, m / c.throughput.macs_per_second)
            self.step_compute_latency_s += layer_t + self.chips[0].throughput.layer_launch_s
            y = np.concatenate(parts, axis=1)
        else:  # row
            bounds = np.linspace(0, sh.in_features, p + 1).astype(int)
            parts = []
            layer_t = 0.0
            for i, c in enumerate(self.chips):
                xi = x[:, bounds[i] : bounds[i + 1]]
                sub_req = MatVecRequest(req.layer, x=xi, bias=None, min_batch=req.min_batch)
                y_i = np.atleast_2d(c.backend.linear(sub_req))
                parts.append(y_i)
                m = req.batch * sh.out_features * (bounds[i + 1] - bounds[i])
                self._charge_compute(req.layer, i, m, sh)
                layer_t = max(layer_t, m / c.throughput.macs_per_second)
            self.step_compute_latency_s += layer_t + self.chips[0].throughput.layer_launch_s
            # all-reduce: sum the partial products across chips
            y = parts[0]
            for other in parts[1:]:
                y = y + other
            nbytes = req.batch * sh.out_features * 2  # fp16 activations
            red = self.noc.all_reduce(nbytes, p, utilisation=self.utilisation)
            self.step_comm_latency_s += red["latency_s"]
            self.step_all_reduce_bytes += nbytes * max(0, p - 1) * 2
            self._n_reduces += 1

        if req.bias is not None:
            y = y + np.asarray(req.bias, dtype=np.float64)[None, :]
        self._stats.tiles.matvecs += 1
        self._stats.tiles.digital_macs += req.batch * sh.macs
        self._stats.simulation_seconds += time.perf_counter() - t0
        return y

    def _charge_compute(self, layer: str, chip_i: int, macs: int, sh: LayerShape) -> None:
        c = self.chips[chip_i]
        e = macs * c.throughput.mac_energy_j
        self.step_compute_energy_j += e
        self.ledger.add(
            "digital_mac",
            f"chip{chip_i}:{layer}",
            e,
            "estimated",
            note=c.throughput.note,
        )

    def stats(self) -> BackendStats:
        self._stats.modelled_latency_s = self.step_compute_latency_s + self.step_comm_latency_s
        self._stats.modelled_energy_j = self.step_compute_energy_j + self.noc.total_energy_j
        return self._stats

    def reset_stats(self) -> None:
        self._stats = BackendStats(self.name, "estimated")
        self.begin_step()

    def begin_step(self) -> None:
        self.step_compute_latency_s = 0.0
        self.step_comm_latency_s = 0.0
        self.step_compute_energy_j = 0.0
        self.step_all_reduce_bytes = 0
        self._n_reduces = 0
        self.noc.reset()


# --------------------------------------------------------------------------- #
# Controller
# --------------------------------------------------------------------------- #
class Controller:
    """Owns the chips, the partition plan, and the per-step execution."""

    def __init__(
        self,
        chips: list[Chip],
        *,
        strategy: str = "tensor",
        mesh: MeshConfig | None = None,
        noc: NoC | None = None,
        ledger: EnergyLedger | None = None,
        utilisation: float = 0.0,
        cross_package: bool = False,
    ) -> None:
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}; choose {STRATEGIES}")
        if not chips:
            raise ValueError("need at least one chip")
        self.chips = chips
        self.strategy = strategy
        self.ledger = ledger if ledger is not None else EnergyLedger()
        if noc is None:
            n = len(chips)
            mesh = mesh or self._square_mesh(n)
            noc = NoC(mesh, ledger=self.ledger, cross_package=cross_package)
        self.noc = noc
        self.utilisation = utilisation
        self.shapes: dict[str, LayerShape] = {}
        self.backend: ShardedBackend | None = None
        self.steps = 0
        self.log: list[dict] = []

    @staticmethod
    def _square_mesh(n: int) -> MeshConfig:
        cols = max(1, int(math.ceil(math.sqrt(n))))
        rows = max(1, int(math.ceil(n / cols)))
        return MeshConfig(rows=rows, cols=cols)

    # -- planning ----------------------------------------------------------- #
    def plan(self, config) -> dict[str, list[str]]:
        """Assign layers to chips and build the sharded backend.

        * ``tensor`` — every chip holds a slice of every layer.
        * ``layer`` — contiguous blocks; the assignment is round-robin by block
          so each chip owns ``n_layers / P`` complete blocks.
        * ``batch`` — every chip holds the whole model.
        """
        shapes = config.linear_shapes()
        self.shapes = {s.name: s for s in shapes}

        for c in self.chips:
            c.layers = []

        if self.strategy == "layer":
            per_chip = max(1, math.ceil(config.n_layers / len(self.chips)))
            for i in range(config.n_layers):
                owner = min(i // per_chip, len(self.chips) - 1)
                for role in ("q_proj", "k_proj", "v_proj", "o_proj", "gate", "up", "down"):
                    self.chips[owner].layers.append(f"h{i}.{role}")
            # lm_head stays on the last chip
            self.chips[-1].layers.append("lm_head")
        else:
            for c in self.chips:
                c.layers = [s.name for s in shapes]

        self.backend = ShardedBackend(
            self.chips,
            self.strategy,
            shapes=self.shapes,
            noc=self.noc,
            ledger=self.ledger,
            utilisation=self.utilisation,
        )
        return {c.name: list(c.layers) for c in self.chips}

    def attach(self, model) -> ShardedBackend:
        """Prepare the sharded backend with the model's weights and wire it in."""
        if self.backend is None:
            self.plan(model.config)
        assert self.backend is not None
        model.attach_backend(self.backend, force=True)
        # layer-parallel does not have a shard for absent layers; make sure the
        # model knows that its backend covers exactly this plan
        return self.backend

    # -- execution ---------------------------------------------------------- #
    def run_step(self, model, tokens, *, kv_cache=None) -> tuple[np.ndarray, StepResult]:
        """Execute one forward (prefill or decode token) and report its cost.

        The model is *actually run* through the sharded backend, so the logits
        are the real multi-chip logits (verified equal to the single-chip
        reference by the integration test).
        """
        if self.backend is None:
            self.attach(model)
        be = self.backend
        assert be is not None
        be.begin_step()
        noc_e0 = self.noc.total_energy_j
        logits = model.forward(tokens, kv_cache=kv_cache)
        self.steps += 1
        res = StepResult(
            logits=logits,
            latency_s=be.step_compute_latency_s + be.step_comm_latency_s,
            energy_j=be.step_compute_energy_j + (self.noc.total_energy_j - noc_e0),
            compute_latency_s=be.step_compute_latency_s,
            communication_latency_s=be.step_comm_latency_s,
            compute_energy_j=be.step_compute_energy_j,
            communication_energy_j=self.noc.total_energy_j - noc_e0,
            all_reduce_bytes=be.step_all_reduce_bytes,
            n_chips_used=sum(1 for c in self.chips if c.layers),
            strategy=self.strategy,
            stats=be.stats(),
        )
        self.log.append(res.to_dict())
        return logits, res

    def report(self) -> dict:
        return {
            "strategy": self.strategy,
            "n_chips": len(self.chips),
            "chips": [
                {
                    "name": c.name,
                    "node": c.node,
                    "n_layers": len(c.layers),
                    "macs_per_second": c.throughput.macs_per_second,
                }
                for c in self.chips
            ],
            "steps": self.steps,
            "noc": self.noc.report(),
            "ledger_total_j": self.ledger.total_j,
        }
