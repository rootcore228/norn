"""Cycle-level execution planning for a fixed array of digital MAC tiles.

What this is
============
A scheduling *model*, not a discrete-event simulator.  It takes a list of layer
jobs (shape + batch) and a fixed set of processing elements, and produces:

* a wave plan (which tile-passes run on which PE in which wave),
* a modelled latency in seconds derived from a stated clock frequency,
* memory traffic and energy attributed through `norn.digital.memory`.

The unit of work is one **tile pass**: one ``rows x cols`` weight tile applied to
one activation vector, accumulated over ``rows`` and, for a bit-serial datapath,
over ``ceil(weight_bits / group_bits)`` ``passes``.

Cycle model (stated, not measured)
==================================
A weight-stationary systolic array of ``rows x cols`` outputs one column vector
per cycle in steady state and needs ``rows + cols - 1`` cycles to fill its skew
for the first vector.  So for ``B`` activation vectors in one tile:

    cycles_compute = passes * (rows + cols - 1 + (B - 1))
                   = passes * (rows + cols + B - 2)

``pipeline_depth`` adds the drain latency of the requant/serialiser stage once
per tile visit:

    cycles_visit = cycles_compute + pipeline_depth

Weight loading is overlapped by double buffering: while PE ``p`` computes tile
``t``, the loader fetches tile ``t+1``.  A tile whose load time exceeds the
compute time cannot be hidden, and then

    cycles_visit = max(cycles_compute, cycles_load) + pipeline_depth

with ``cycles_load = tile_weight_bits / (sram_bits_per_cycle)``.  This is the
reason weight-stationary designs are load-bound at small batch and
compute-bound at large batch, and it is the crossover the sweep measures.

Tiles run on ``n_pes`` processing elements in *waves*: wave ``w`` runs
``min(n_pes, remaining)`` tile-passes concurrently and its duration is the max
over those PEs.  ``modelled_latency_s = total_cycles / clock_hz``.

Why not wall-clock
==================
Host wall-clock is a property of numpy and this CPU, not of the accelerator.  It
is reported separately as ``simulation_seconds`` and never appears as a hardware
number (contract §5, task brief).  Every latency figure this module returns is
in cycles, converted with an explicit ``clock_hz``.

Energy
======
Compute energy is ``digital_macs * mac_energy(bits)``; memory energy comes from
the `MemoryHierarchy` (SRAM reads for weights/activations, DRAM if a tile is not
resident); requantisation costs one int multiply-shift per output value.  All of
it lands in the ledger with ``estimated`` provenance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from norn.core.energy import DEFAULT_TECH, EnergyLedger, TechPoint, mac_energy
from norn.digital.energy_note import mac_note, requant_note
from norn.digital.memory import MemoryHierarchy, SramBank
from norn.digital.tiling import MapReport, TileConfig

__all__ = [
    "LayerJob",
    "PeConfig",
    "TilePass",
    "Wave",
    "ExecutionPlan",
    "Scheduler",
]


# --------------------------------------------------------------------------- #
# Job description
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LayerJob:
    """One layer to execute: ``y = x @ W.T`` for ``batch`` vectors.

    ``weight_resident`` says whether the tile weights are already in on-chip
    SRAM.  If False, the scheduler charges a DRAM fetch of the padded weight
    bytes on first touch — which is the dominant cost in a weight-streaming
    design and the thing CIM is supposed to eliminate.
    """

    layer: str
    k: int
    n: int
    batch: int = 1
    weight_resident: bool = True
    #: Number of times this layer is invoked (decode steps share weight loads).
    invocations: int = 1

    def __post_init__(self) -> None:
        if self.k < 1 or self.n < 1:
            raise ValueError(f"layer {self.layer!r}: k and n must be >= 1")
        if self.batch < 1:
            raise ValueError("batch must be >= 1")
        if self.invocations < 1:
            raise ValueError("invocations must be >= 1")

    @property
    def macs(self) -> int:
        return self.k * self.n * self.batch


@dataclass(frozen=True)
class PeConfig:
    """The processing-element array attached to the tile config.

    ``n_pes``
        Number of tile engines.  Each owns one ``rows x cols`` MAC array.
    ``pipeline_depth``
        Cycles of requant/serialiser latency per tile visit.
    ``double_buffered``
        Whether weight loads overlap compute.
    ``sram_bits_per_cycle``
        Weight-load bandwidth into one PE.
    ``dram_bytes_per_s``
        If a weight is not resident, how fast it arrives.
    """

    n_pes: int = 4
    pipeline_depth: int = 4
    double_buffered: bool = True
    sram_bits_per_cycle: int = 512
    dram_bytes_per_s: float = 50.0e9

    def __post_init__(self) -> None:
        if self.n_pes < 1:
            raise ValueError("n_pes must be >= 1")
        if self.pipeline_depth < 0:
            raise ValueError("pipeline_depth must be >= 0")
        if self.sram_bits_per_cycle <= 0:
            raise ValueError("sram_bits_per_cycle must be positive")


# --------------------------------------------------------------------------- #
# Plan records
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TilePass:
    """One tile applied to one batch chunk, with its modelled cost."""

    job_layer: str
    tile_index: int  # linear index within the job's tile grid
    tile_row: int  # grid coordinate along K
    tile_col: int  # grid coordinate along N
    batch: int
    passes: int  # bit-serial passes
    cycles_compute: int
    cycles_load: int
    cycles_requant: int
    cycles: int
    useful_macs: int
    padded_macs: int
    overflowed_lanes: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "job": self.job_layer,
            "tile": [self.tile_row, self.tile_col],
            "batch": self.batch,
            "passes": self.passes,
            "cycles_compute": self.cycles_compute,
            "cycles_load": self.cycles_load,
            "cycles_requant": self.cycles_requant,
            "cycles": self.cycles,
            "useful_macs": self.useful_macs,
            "padded_macs": self.padded_macs,
        }


@dataclass(frozen=True)
class Wave:
    """A set of tile-passes issued together across the PE array."""

    index: int
    passes: tuple[int, ...]  # indices into ExecutionPlan.passes
    cycles: int


@dataclass
class ExecutionPlan:
    """The full timed, energy-accounted plan for a job list."""

    cfg: TileConfig
    pes: PeConfig
    clock_hz: float
    passes: list[TilePass] = field(default_factory=list)
    waves: list[Wave] = field(default_factory=list)
    reports: list[MapReport] = field(default_factory=list)

    # -- derived ----------------------------------------------------------- #
    @property
    def total_cycles(self) -> int:
        return sum(w.cycles for w in self.waves)

    @property
    def modelled_latency_s(self) -> float:
        """CYCLE MODEL, not wall-clock.  Requires an explicit ``clock_hz``."""
        return self.total_cycles / self.clock_hz

    @property
    def useful_macs(self) -> int:
        return sum(p.useful_macs for p in self.passes)

    @property
    def padded_macs(self) -> int:
        return sum(p.padded_macs for p in self.passes)

    @property
    def efficiency(self) -> float:
        return self.useful_macs / self.padded_macs if self.padded_macs else 1.0

    @property
    def n_tile_passes(self) -> int:
        return len(self.passes)

    def job_latency(self) -> dict[str, float]:
        """Modelled latency per layer, derived from the same wave schedule."""
        out: dict[str, float] = {}
        for w in self.waves:
            dur = w.cycles / self.clock_hz
            seen: set[str] = set()
            for i in w.passes:
                lay = self.passes[i].job_layer
                if lay in seen:
                    continue
                seen.add(lay)
                out[lay] = out.get(lay, 0.0) + dur
        return out

    def to_dict(self) -> dict[str, object]:
        return {
            "clock_hz": self.clock_hz,
            "tile": self.cfg.to_dict(),
            "pes": {
                "n_pes": self.pes.n_pes,
                "pipeline_depth": self.pes.pipeline_depth,
                "double_buffered": self.pes.double_buffered,
                "sram_bits_per_cycle": self.pes.sram_bits_per_cycle,
            },
            "total_cycles": self.total_cycles,
            "modelled_latency_s": self.modelled_latency_s,
            "n_tile_passes": self.n_tile_passes,
            "n_waves": len(self.waves),
            "useful_macs": self.useful_macs,
            "padded_macs": self.padded_macs,
            "tiling_efficiency": self.efficiency,
            "job_latency_s": self.job_latency(),
            "models": "systolic row+col-1 fill, bit-serial passes, double-buffered loads",
        }


# --------------------------------------------------------------------------- #
# Scheduler
# --------------------------------------------------------------------------- #
@dataclass
class Scheduler:
    """Builds `ExecutionPlan`s for a fixed tile geometry and PE array."""

    cfg: TileConfig
    pes: PeConfig = field(default_factory=PeConfig)
    tech: TechPoint = DEFAULT_TECH
    ledger: EnergyLedger = field(default_factory=EnergyLedger)
    memory: MemoryHierarchy | None = None

    @property
    def clock_hz(self) -> float:
        return self.cfg.clock_hz

    # -- single-tile cost -------------------------------------------------- #
    def cycles_for_pass(self, rows_valid: int, cols_valid: int, batch: int,
                        overflowed_lanes: int = 0) -> tuple[int, int, int, int]:
        """``(compute, load, requant, total)`` cycles for one tile visit.

        ``rows_valid`` is the *true* K extent; the array still takes
        ``cfg.rows + cfg.cols - 1`` cycles to fill, because padding occupies
        real hardware rows.  That asymmetry (padding costs cycles but not MACs)
        is why tiling efficiency and latency efficiency differ, and the sweep
        reports both.
        """
        cfg = self.cfg
        passes = cfg.passes
        compute = passes * (cfg.rows + cfg.cols + batch - 2)
        weight_bits = cfg.rows * cfg.cols * cfg.weight_bits
        load = -(-weight_bits // self.pes.sram_bits_per_cycle)
        if self.pes.double_buffered:
            visit = max(compute, load)
        else:
            visit = compute + load
        # Requant + serialise: one output value per cycle per column, batch rows.
        requant = batch * cfg.cols
        return compute, load, requant, visit + requant + self.pes.pipeline_depth

    # -- planning ---------------------------------------------------------- #
    def plan(self, jobs: list[LayerJob], *, overflow_lanes: dict[str, int] | None = None,
             record_memory: bool = True) -> ExecutionPlan:
        """Build the wave schedule.  Jobs run in order; each job's tiles fill the
        PE array wave by wave (a job boundary is a barrier — the realistic
        worst case for a layer-sequential inference engine)."""
        cfg = self.cfg
        pes = self.pes
        ovf = overflow_lanes or {}
        plan = ExecutionPlan(cfg=cfg, pes=pes, clock_hz=self.clock_hz)
        traces: list[int] = []

        sram = self.memory
        if sram is None:
            weight_bytes = sum(
                -(-j.k // cfg.rows) * cfg.rows * (-(-j.n // cfg.cols) * cfg.cols)
                * cfg.weight_bits // 8 for j in jobs
            )
            sram = MemoryHierarchy(
                banks=[SramBank("sram0", capacity_bytes=max(1 << 16, weight_bytes * 2))],
                ledger=self.ledger,
            )
            self.memory = sram

        for job in jobs:
            nr = -(-job.k // cfg.rows)
            nc = -(-job.n // cfg.cols)
            n_tiles = nr * nc
            useful = job.k * job.n * job.batch
            padded = nr * cfg.rows * nc * cfg.cols * job.batch
            rep = MapReport(
                layer=job.layer,
                k=job.k,
                n=job.n,
                cfg=cfg,
                n_tiles=n_tiles,
                tile_rows=nr,
                tile_cols=nc,
                padded_k=nr * cfg.rows,
                padded_n=nc * cfg.cols,
                useful_macs=useful,
                padded_macs=padded,
                weight_bytes=n_tiles * cfg.rows * cfg.cols * cfg.weight_bits / 8.0,
                ideal_weight_bytes=job.k * job.n * cfg.weight_bits / 8.0,
            )
            plan.reports.append(rep)

            # Weight load traffic: once per job unless not resident.
            wbits = int(rep.weight_bytes * 8)
            if record_memory:
                if job.weight_resident:
                    sram.read_sram(
                        wbits, operation="weight_read",
                        width_bits=cfg.weight_bits, layer=job.layer,
                        note=f"{job.layer}: padded weight tiles resident",
                    )
                else:
                    sram.read_dram(
                        rep.weight_bytes, operation="weight_stream",
                        width_bits=cfg.weight_bits, layer=job.layer,
                        note=f"{job.layer}: tiles not resident",
                    )
            # Activation reads: one code per (batch, k) per invocation.
            act_bits = job.batch * job.k * cfg.act_bits * job.invocations
            out_bits = job.batch * job.n * cfg.act_bits * job.invocations
            if record_memory:
                sram.read_sram(
                    int(act_bits), operation="activation_read",
                    width_bits=cfg.act_bits, layer=job.layer,
                    note=f"{job.layer}: activation codes",
                )
                sram.write_sram(
                    int(out_bits), operation="output_write",
                    width_bits=cfg.act_bits, layer=job.layer,
                    note=f"{job.layer}: output codes",
                )

            job_pass_idx: list[int] = []
            for ti in range(nr):
                for tj in range(nc):
                    vr = min(cfg.rows, job.k - ti * cfg.rows)
                    vc = min(cfg.cols, job.n - tj * cfg.cols)
                    comp, load, rq, cyc = self.cycles_for_pass(vr, vc, job.batch)
                    tp = TilePass(
                        job_layer=job.layer,
                        tile_index=ti * nc + tj,
                        tile_row=ti,
                        tile_col=tj,
                        batch=job.batch,
                        passes=cfg.passes,
                        cycles_compute=comp,
                        cycles_load=load,
                        cycles_requant=rq,
                        cycles=cyc * job.invocations,
                        useful_macs=vr * vc * job.batch * job.invocations,
                        padded_macs=cfg.rows * cfg.cols * job.batch * job.invocations,
                        overflowed_lanes=int(ovf.get(job.layer, 0)),
                    )
                    traces.append(len(plan.passes))
                    plan.passes.append(tp)
                    job_pass_idx.append(len(plan.passes) - 1)

            # Partition this job's tile-passes into waves of n_pes.
            for w0 in range(0, len(job_pass_idx), pes.n_pes):
                group = tuple(job_pass_idx[w0:w0 + pes.n_pes])
                cyc = max(plan.passes[i].cycles for i in group)
                plan.waves.append(Wave(index=len(plan.waves), passes=group, cycles=cyc))

            # Compute energy: real MAC count at the declared format.
            macs = useful
            billed_bits = cfg.weight_bits if cfg.weight_bits in (4, 8) else 8
            e_mac = macs * mac_energy(billed_bits, self.tech)
            self.ledger.add(
                "digital_mac",
                f"int{billed_bits}x{cfg.act_bits}_mac",
                e_mac,
                "estimated",
                note=mac_note(
                    count=macs, weight_bits=billed_bits, act_bits=cfg.act_bits,
                    acc_bits=cfg.acc_bits, layer=job.layer,
                ),
            )
            # Requant energy: one 32-bit multiply-add per output code.
            rq_count = job.batch * job.n * job.invocations
            e_rq = rq_count * self.tech.e_add_int32
            self.ledger.add(
                "controller",
                "requant",
                e_rq,
                "estimated",
                note=requant_note(count=rq_count, acc_bits=cfg.acc_bits,
                                  out_bits=cfg.act_bits, layer=job.layer),
            )
        return plan

    def sram_bits(self, n_values: int) -> int:
        """Bits moved for ``n_values`` codes of this format (zero-padded words)."""
        return int(n_values * self.cfg.weight_bits)

    def charge_matvec(
        self,
        layer: str,
        k: int,
        n: int,
        batch: int,
        *,
        overflow_lanes: int = 0,
        invocation: int = 1,
        weight_traffic: str = "sram",
    ) -> int:
        """Time and energy for one layer invocation; returns its cycles.

        This is the entry point the pipeline calls per `linear`, so the same cycle
        model that produced an offline `ExecutionPlan` also prices a live
        inference call.  Keeping one implementation means a report's latency and
        a test's latency cannot disagree.

        ``weight_traffic`` selects where the weight codes come from, which is the
        single most consequential architectural knob in this project:

        ``"sram"``
            Weight-stationary: tiles are resident in on-chip SRAM and are
            re-read by the staging buffer every pass.  This is the digital CIM
            configuration and the default.
        ``"dram"``
            Weight-streaming: every invocation pays a DRAM fetch.
            *This is the baseline Norn exists to beat*: at INT4, one DRAM weight
            bit costs ~128 SRAM bit-reads, so it dominates by orders of
            magnitude.  Experiments run both and report the ratio.
        ``"none"``
            Idealised (weights free).  For ablations only; never for a headline.

        Note the asymmetry that matters architecturally: at batch=1 the load
        cycles dominate (each weight is used once), at large batch compute
        dominates.  The scheduler reports both so a report cannot accidentally
        claim decode-speed numbers at prefill batch sizes.
        """
        cfg = self.cfg
        if weight_traffic not in ("sram", "dram", "none"):
            raise ValueError(f"unknown weight_traffic {weight_traffic!r}")
        n_tiles = -(-k // cfg.rows) * -(-n // cfg.cols)
        # Per-tile cost: a full-size tile, because the array's fill latency is set
        # by its physical geometry even when the edge tile only holds part of it.
        # This is the same call `plan()` makes per tile, so the live price and the
        # offline plan cannot drift apart.
        _, _, _, per_tile = self.cycles_for_pass(cfg.rows, cfg.cols, batch, overflow_lanes)
        waves = -(-n_tiles // self.pes.n_pes)
        cycles = waves * per_tile * invocation

        macs = k * n * batch * invocation
        billed_bits = cfg.weight_bits if cfg.weight_bits in (4, 8) else 8
        e_mac = macs * mac_energy(billed_bits, self.tech)
        self.ledger.add(
            "digital_mac",
            f"int{billed_bits}x{cfg.act_bits}_mac",
            e_mac,
            "estimated",
            note=mac_note(
                count=macs, weight_bits=billed_bits, act_bits=cfg.act_bits,
                acc_bits=cfg.acc_bits, layer=layer,
            ),
        )
        if self.memory is not None:
            wbits = int(n_tiles * cfg.rows * cfg.cols * cfg.weight_bits)
            wbytes = wbits / 8.0
            if weight_traffic == "sram":
                self.memory.read_sram(
                    wbits, operation="weight_read", width_bits=cfg.weight_bits,
                    layer=layer,
                    note=f"{layer}: {n_tiles} tiles resident",
                )
            elif weight_traffic == "dram":
                self.memory.read_dram(
                    wbytes * invocation, operation="weight_stream",
                    width_bits=cfg.weight_bits, layer=layer,
                    note=f"{layer}: weight-stationary violated",
                )
            self.memory.read_sram(
                int(batch * k * cfg.act_bits), operation="activation_read",
                width_bits=cfg.act_bits, layer=layer,
                note=f"{layer}: activation codes",
            )
            self.memory.write_sram(
                int(batch * n * cfg.act_bits), operation="output_write",
                width_bits=cfg.act_bits, layer=layer,
                note=f"{layer}: output codes",
            )
        rq_count = batch * n * invocation
        e_rq = rq_count * self.tech.e_add_int32
        self.ledger.add(
            "controller", "requant", e_rq, "estimated",
            note=requant_note(count=rq_count, acc_bits=cfg.acc_bits,
                              out_bits=cfg.act_bits, layer=layer),
        )
        return int(cycles)

    # -- convenience ------------------------------------------------------- #
    def latency_breakdown(self, plan: ExecutionPlan) -> dict[str, float]:
        """Modelled seconds split into compute / load / requant / fill.

        Summed *per wave* (max over the PEs sharing the wave), not per tile-pass,
        so the parts add up to the total instead of counting each PE's work
        separately.  ``overlap_saved_s`` is how much the double-buffered
        load/compute overlap bought.
        """
        comp = load = rq = 0
        for w in plan.waves:
            comp += max(plan.passes[i].cycles_compute for i in w.passes)
            load += max(plan.passes[i].cycles_load for i in w.passes)
            rq += max(plan.passes[i].cycles_requant for i in w.passes)
        total = plan.total_cycles
        hz = self.clock_hz
        return {
            "compute_s": comp / hz,
            "load_s": load / hz,
            "requant_s": rq / hz,
            "total_s": total / hz,
            "unoverlapped_s": (comp + load + rq) / hz,
            "overlap_saved_s": max(0.0, (comp + load + rq - total) / hz),
        }
