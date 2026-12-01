"""`DigitalBackend`: the digital CIM as a `ComputeBackend`.

This is a *real hardware model*, not a matmul wrapper.  Concretely, a call to
`linear` performs exactly these modelled hardware operations, in this order:

1. **Activation quantisation.** RNE + saturate to INT8/INT4 with a per-token or
   per-tensor scale.  One rounding, at the DAC-equivalent boundary.
2. **Tile dispatch.** The layer's ``(N, K)`` weight was transposed, quantised and
   split into ``rows x cols`` tiles at `prepare` time and lives in SRAM.  Each
   tile is a separate integer MAC operation; their accumulators are *not* summed
   in floating point.
3. **Exact integer accumulation.** int8 x int8 into a modelled ``acc_bits``
   accumulator, with an explicit overflow mask.  Never rounded mid-accumulation.
4. **Requantisation.** One int32 multiply plus a rounding right shift per output
   value, derived by `norn.digital.requant` from ``s_x*s_w/s_y``.  This is the
   second and last rounding.
5. **Dequantisation** to float64 at the boundary, plus bias in float.

Timing comes from `norn.digital.scheduler`'s cycle model at ``cfg.clock_hz``.
Host wall-clock is accumulated separately as ``simulation_seconds`` and never
reported as hardware time.

Counters (`BackendStats`)
=========================
``digital_macs``
    Useful MACs, i.e. ``batch * K * N`` per invocation.  This is a *real* count,
    not padded: padded MACs are reported separately in ``extra`` so the energy
    per useful MAC and the tiling waste cannot be confused.
``adc_conversions`` / ``dac_conversions``
    Always **0**: there is no analog domain in this backend, and reporting a
    nonzero value would corrupt any analog-vs-digital comparison.
``modelled_latency_s``
    From the cycle model.  Labelled as modelled, always.
``modelled_energy_j``
    Sum of the ledger, which the scheduler and memory model populate with
    per-component events (MAC, SRAM, DRAM, requant).
``extra``
    Overflow lanes, tiling efficiency, padded MACs, cycles, and the
    SQNR/max-error diagnostics against the float oracle when enabled.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from norn.core.contracts import (
    BackendStats,
    LayerShape,
    MatVecRequest,
    Provenance,
)
from norn.core.energy import DEFAULT_TECH, EnergyLedger
from norn.digital.memory import Dram, MemoryHierarchy, SramBank
from norn.digital.scheduler import PeConfig, Scheduler
from simulator.digital.pipeline import (
    DigitalConfig,
    PreparedLayer,
    prepare_layer,
    run_layer,
)

__all__ = ["DigitalBackend"]


@dataclass
class _LayerCounters:
    invocations: int = 0
    useful_macs: int = 0
    padded_macs: int = 0
    overflow_lanes: int = 0
    cycles: int = 0
    sum_sq_error: float = 0.0
    max_abs_error: float = 0.0
    n_compared: int = 0


class DigitalBackend:
    """Digital (integer datapath) implementation of `ComputeBackend`.

    Parameters
    ----------
    config
        All design choices: formats, tile geometry, output-scale policy, clock.
    name
        Backend label used in stats and reports.
    """

    name: str

    def __init__(self, config: DigitalConfig | None = None, name: str = "digital",
                 *, provenance: Provenance = "simulated",
                 weight_traffic: str = "sram") -> None:
        self.config = config or DigitalConfig()
        self.name = name
        self.provenance = provenance
        if weight_traffic not in ("sram", "dram", "none"):
            raise ValueError(f"unknown weight_traffic {weight_traffic!r}")
        #: "sram" (weight-stationary digital CIM), "dram" (the streaming baseline
        #: Norn is compared against) or "none" (ablation only).
        self.weight_traffic = weight_traffic
        self.ledger = EnergyLedger()
        self.layers: dict[str, PreparedLayer] = {}
        self._prepared_order: list[str] = []
        self._stats = BackendStats(backend=name, provenance=provenance)
        self._layer_counters: dict[str, _LayerCounters] = {}
        self._prepare_seconds = 0.0

        wbytes = 1 << 20
        self._n_banks = 4
        self.memory = MemoryHierarchy(
            banks=[SramBank(f"sram{i}", capacity_bytes=max(1 << 16, wbytes // 4))
                   for i in range(self._n_banks)],
            ledger=self.ledger,
            dram=Dram(bandwidth_bytes_per_s=50.0e9, burst_bytes=64),
        )
        self.scheduler = Scheduler(
            cfg=self.config.tile_config(),
            pes=PeConfig(
                n_pes=self.config.n_pes,
                pipeline_depth=self.config.pipeline_depth,
                double_buffered=self.config.double_buffered,
                sram_bits_per_cycle=self.config.sram_bits_per_cycle,
            ),
            tech=DEFAULT_TECH,
            ledger=self.ledger,
            memory=self.memory,
        )

    # -- ComputeBackend ---------------------------------------------------- #
    def _grow_sram(self, needed_bytes: float) -> None:
        """Ensure every bank can hold this layer's weight payload.

        Weights are striped over banks by the address generator, so the safe
        capacity is ``ceil(total / n_banks)`` per bank.  Growing is a *report*
        event, not a silent correction: a weight-stationary design must fit its
        weights or it is not weight-stationary and the memory energy would be a
        lie.  The bank capacities are reported in `memory_report()`, so a report
        can state the on-chip weight footprint it assumed.
        """
        per_bank = int(np.ceil(needed_bytes / self._n_banks))
        for bank in self.memory.banks:
            if bank.capacity_bytes < per_bank:
                bank.capacity_bytes = per_bank

    def prepare(self, shape: LayerShape, weight: np.ndarray) -> None:
        """Quantise + tile + calibrate once.  Idempotent for a given weight."""
        t0 = time.perf_counter()
        existing = self.layers.get(shape.name)
        if existing is not None and existing.shape == shape:
            w = np.asarray(weight, dtype=np.float64)
            if existing.float_weight is not None:
                if np.array_equal(existing.float_weight, w):
                    return
            else:
                return
        layer = prepare_layer(shape, np.asarray(weight, dtype=np.float64),
                              self.config, ledger=self.ledger)
        if shape.name not in self.layers:
            self._prepared_order.append(shape.name)
        self.layers[shape.name] = layer
        self._layer_counters[shape.name] = _LayerCounters()
        # Weight is programmed into on-chip SRAM: charge the write once.
        self._grow_sram(layer.tilemap.report.weight_bytes)
        self.memory.write_sram(
            int(layer.tilemap.report.weight_bytes * 8),
            operation="weight_program",
            width_bits=self.config.weight_bits,
            layer=shape.name,
            note=f"{shape.name}: program quantised tile codes",
        )
        self._prepare_seconds += time.perf_counter() - t0

    def linear(self, req: MatVecRequest) -> np.ndarray:
        """Execute ``x @ W.T + bias`` through the modelled datapath."""
        layer = self.layers.get(req.layer)
        if layer is None:
            raise KeyError(f"layer {req.layer!r} not prepared")
        t0 = time.perf_counter()
        counters = self._layer_counters.setdefault(req.layer, _LayerCounters())

        res = run_layer(
            layer,
            req.x,
            scheduler=None,  # timing/energy charged below, once, with residency
            ledger=self.ledger,
            collect_seconds=False,
        )
        B = res.y.shape[0]
        k = layer.shape.in_features
        n = layer.shape.out_features

        # Charge cycles and energy.  Weights are resident after `prepare`, so a
        # repeat invocation pays SRAM read + MAC + requant, not DRAM.
        cycles = self.scheduler.charge_matvec(
            req.layer, k, n, B,
            overflow_lanes=res.overflow_lanes,
            weight_traffic=self.weight_traffic,
        )

        y = res.y
        if req.bias is not None:
            y = y + np.asarray(req.bias, dtype=np.float64)[None, :]

        # -- counters ----------------------------------------------------- #
        counters.invocations += 1
        counters.useful_macs += res.useful_macs
        counters.padded_macs += res.padded_macs
        counters.overflow_lanes += res.overflow_lanes
        counters.cycles += cycles

        self._stats.tiles.matvecs += 1
        self._stats.tiles.digital_macs += res.useful_macs
        self._stats.tiles.device_reads += 0
        # No analog domain: an ADC/DAC conversion here would be a modelling error.
        self._stats.tiles.adc_conversions += 0
        self._stats.tiles.dac_conversions += 0

        if self.config.diagnostics and layer.float_weight is not None:
            ref = np.atleast_2d(np.asarray(req.x, dtype=np.float64)) @ layer.float_weight.T
            if req.bias is not None:
                ref = ref + np.asarray(req.bias, dtype=np.float64)[None, :]
            err = y - ref
            counters.max_abs_error = max(
                counters.max_abs_error, float(np.max(np.abs(err)))
            )
            counters.sum_sq_error += float(np.sum(err * err))
            counters.n_compared += int(err.size)
            self._stats.tiles.max_abs_error = max(
                self._stats.tiles.max_abs_error, counters.max_abs_error
            )
            self._stats.tiles.sum_sq_error += float(np.sum(err * err))
            self._stats.tiles.n_compared += int(err.size)

        self._stats.simulation_seconds += time.perf_counter() - t0
        return y

    def stats(self) -> BackendStats:
        """Snapshot; does not reset."""
        self._stats.modelled_energy_j = self.ledger.total_j
        self._stats.modelled_latency_s = sum(c.cycles for c in self._layer_counters.values()) \
            / self.config.clock_hz
        extra = self._stats.extra
        extra["clock_hz"] = float(self.config.clock_hz)
        extra["cycles"] = float(sum(c.cycles for c in self._layer_counters.values()))
        extra["padded_macs"] = float(sum(c.padded_macs for c in self._layer_counters.values()))
        useful = sum(c.useful_macs for c in self._layer_counters.values())
        extra["tiling_efficiency"] = (
            useful / extra["padded_macs"] if extra["padded_macs"] else 1.0
        )
        extra["overflow_lanes"] = float(sum(c.overflow_lanes for c in self._layer_counters.values()))
        extra["invocations"] = float(sum(c.invocations for c in self._layer_counters.values()))
        extra["n_layers"] = float(len(self.layers))
        extra["prepare_seconds"] = float(self._prepare_seconds)
        extra["sim_seconds"] = float(self._stats.simulation_seconds)
        # Energy split, so a report can attribute the digital budget honestly.
        by = self.ledger.by_component()
        for comp, val in by.items():
            extra[f"energy_{comp}_j"] = float(val)
        return self._stats

    def reset_stats(self) -> None:
        """Zero every counter and the ledger.  Weights stay programmed."""
        self._stats = BackendStats(backend=self.name, provenance=self.provenance)
        for c in self._layer_counters.values():
            c.invocations = 0
            c.useful_macs = 0
            c.padded_macs = 0
            c.overflow_lanes = 0
            c.cycles = 0
            c.sum_sq_error = 0.0
            c.max_abs_error = 0.0
            c.n_compared = 0
        self.ledger.clear()
        self.memory.clear_trace()

    # -- diagnostics ------------------------------------------------------- #
    def layer_report(self, layer: str) -> dict[str, object]:
        """Per-layer counters and calibration metadata, for experiments."""
        if layer not in self.layers:
            raise KeyError(f"layer {layer!r} not prepared")
        lay = self.layers[layer]
        c = self._layer_counters[layer]
        out: dict[str, object] = {
            "layer": layer,
            "n": lay.shape.out_features,
            "k": lay.shape.in_features,
            "invocations": c.invocations,
            "useful_macs": c.useful_macs,
            "padded_macs": c.padded_macs,
            "overflow_lanes": c.overflow_lanes,
            "cycles": c.cycles,
            "modelled_latency_s": c.cycles / self.config.clock_hz,
            "max_abs_error": c.max_abs_error,
            "rmse": float(np.sqrt(c.sum_sq_error / c.n_compared)) if c.n_compared else 0.0,
            "n_compared": c.n_compared,
            "output_scale": None if lay.output_scale is None
            else [float(np.min(lay.output_scale)), float(np.max(lay.output_scale))],
        }
        out.update({f"calib_{k}": v for k, v in lay.calibration_meta.items()})
        return out

    def energy_report(self) -> dict[str, object]:
        return self.ledger.report()

    def memory_report(self) -> dict[str, object]:
        return self.memory.report()
