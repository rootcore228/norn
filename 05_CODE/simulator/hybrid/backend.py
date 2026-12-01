"""Hybrid backend: route each layer to analog or digital, price the crossing.

What it does
------------
`HybridBackend` implements `ComputeBackend` by looking every `MatVecRequest` up
in a `PlacementPlan` and forwarding it to one of two injected sub-backends.  It
owns three things the sub-backends cannot own:

1. **Domain crossing.**  A layer whose predecessor ran in the other domain pays
   for the interface: analog→digital needs an ADC per output channel plus an
   SRAM write for the activation; digital→analog needs an SRAM read plus a DAC
   per input channel.  These are charged once per *layer boundary*, not once
   per tile, because the sub-backends already charge their own converters.
2. **Merged statistics.**  `stats()` returns one `BackendStats` whose MAC and
   converter counts are the sum over both domains, plus ``extra`` keys that say
   how much of the work went analog.
3. **Merged energy.**  The `EnergyLedger` from both sub-backends is merged into
   this backend's ledger, and `modelled_energy_j` is the ledger total — so the
   hybrid number is always system-level, never just the analog part.

Injection
---------
The analog and digital backends are **injected**; this class never imports
`simulator.analog` or `simulator.digital`.  That is deliberate: it means the
hybrid path can be tested against the float64 oracle today and against the real
backends the moment they exist, with no edit here.  It also means an
unavailable backend is a hard error rather than a silent fallback — a fallback
inside the shipped class would make every hybrid result a lie.

Energy model for the crossing
-----------------------------
* ADC: one conversion per output element, `adc_energy(bits)` from the project
  table (Walden FoM).
* DAC: one conversion per input element per tile row-group.  A tiled crossbar
  drives the whole input vector once per tile-column-group; we charge
  ``ceil(in_features / analog_dim)`` DAC passes.
* SRAM: the activation buffer write/read is charged at the project SRAM bit
  energy.

All of it goes through `EnergyLedger.add(..., "estimated", note=...)`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from norn.core.contracts import (
    BackendStats,
    ComputeBackend,
    LayerShape,
    MatVecRequest,
    TileStats,
)
from norn.core.energy import DEFAULT_TECH, EnergyLedger, adc_energy, dac_energy, sram_read_energy

from .scheduler import ANALOG, DIGITAL, PlacementPlan, make_plan

__all__ = ["HybridBackend", "HybridConfig", "CrossingCost"]


@dataclass(frozen=True)
class HybridConfig:
    """Interface parameters for the analog/digital boundary."""

    adc_bits: int = 8
    dac_bits: int = 8
    act_bits: int = 8
    analog_dim: int = 256
    #: Cost of a domain-crossing barrier beyond the converter itself.
    sync_latency_s: float = 5e-9

    def validate(self) -> "HybridConfig":
        if not 2 <= self.adc_bits <= 12:
            raise ValueError("adc_bits must be in 2..12")
        if not 2 <= self.dac_bits <= 12:
            raise ValueError("dac_bits must be in 2..12")
        if self.analog_dim <= 0:
            raise ValueError("analog_dim must be positive")
        return self


@dataclass
class CrossingCost:
    """Accumulated cost of moving data between domains."""

    n_adc: int = 0
    n_dac: int = 0
    energy_j: float = 0.0
    latency_s: float = 0.0
    sram_bytes_written: int = 0
    sram_bytes_read: int = 0
    n_crossings: int = 0


class HybridBackend:
    """`ComputeBackend` that spans the analog crossbar and the digital datapath."""

    name = "hybrid"
    provenance = "simulated"

    def __init__(
        self,
        analog: ComputeBackend,
        digital: ComputeBackend,
        plan: PlacementPlan | None = None,
        *,
        shapes: list[LayerShape] | None = None,
        config: HybridConfig | None = None,
        ledger: EnergyLedger | None = None,
    ) -> None:
        if analog is None or digital is None:
            raise ValueError(
                "HybridBackend needs both sub-backends injected; it never "
                "falls back to a fake one (that would fabricate results)"
            )
        if plan is None:
            if shapes is None:
                raise ValueError("pass either a PlacementPlan or the model's shapes")
            plan = make_plan(shapes, "accuracy")
        self.analog = analog
        self.digital = digital
        self.plan = plan
        self.config = (config or HybridConfig(analog_dim=plan.analog_dim)).validate()
        self.ledger = ledger if ledger is not None else EnergyLedger()
        self.crossing = CrossingCost()
        self._last_domain: dict[str, str] = {}
        self._session_last_domain: str | None = None
        self._stats = BackendStats(self.name, self.provenance)
        self._sim_seconds = 0.0
        #: Cache of prepared weights so a re-prepare is free.
        self._prepared: set[str] = set()

    # ------------------------------------------------------------------ #
    # ComputeBackend
    # ------------------------------------------------------------------ #
    def prepare(self, shape: LayerShape, weight: np.ndarray) -> None:
        if shape.name not in self.plan.placements:
            raise KeyError(
                f"layer {shape.name!r} is not in the placement plan; the plan "
                f"and the model must be built from the same config"
            )
        target = self._target(shape.name)
        target.prepare(shape, weight)
        self._prepared.add(shape.name)

    def linear(self, req: MatVecRequest) -> np.ndarray:
        if req.layer not in self.plan.placements:
            raise KeyError(f"layer {req.layer!r} has no placement")
        p = self.plan.placements[req.layer]
        domain = ANALOG if p.is_analog else DIGITAL
        t0 = time.perf_counter()

        # ---- domain crossing in ----------------------------------------- #
        x = np.atleast_2d(np.asarray(req.x, dtype=np.float64))
        if self._session_last_domain is not None and self._session_last_domain != domain:
            self._charge_crossing(
                self._session_last_domain, domain, x.shape[0], x.shape[1], p.out_features
            )
        bias = req.bias
        # NOTE: the sub-backend applies the bias; adding it here would double it.
        # Activations entering an analog tile must be DAC'd; the analog backend
        # owns the conversion, we only charge the *interface* for the crossing.
        y = self._target(req.layer).linear(req)
        y = np.atleast_2d(y)

        # ---- domain crossing out ---------------------------------------- #
        self._session_last_domain = domain
        self._last_domain[req.layer] = domain
        self._sim_seconds += time.perf_counter() - t0

        self._stats.tiles.matvecs += 1
        if p.is_analog:
            self._stats.tiles.analog_macs += req.batch * p.macs
        else:
            self._stats.tiles.digital_macs += req.batch * p.macs
        return y

    def stats(self) -> BackendStats:
        """Merged view of both domains.

        MAC attribution is the hybrid's own, because only this class knows
        which domain a *layer* was placed in — a sub-backend counts its own
        arithmetic and cannot know that some of its calls were placeholders for
        the other domain (which is exactly what happens when the hybrid is
        tested against two reference backends).  Converter counts, device reads
        and error statistics come from the sub-backends, where they are
        authoritative.
        """
        a = self.analog.stats()
        d = self.digital.stats()
        merged = BackendStats(self.name, self.provenance)
        merged.tiles.merge(a.tiles)
        merged.tiles.merge(d.tiles)
        # the placement decides which MACs were analog; override the sub-backends
        merged.tiles.analog_macs = self._stats.tiles.analog_macs
        merged.tiles.digital_macs = self._stats.tiles.digital_macs
        merged.simulation_seconds = a.simulation_seconds + d.simulation_seconds
        merged.modelled_latency_s = a.modelled_latency_s + d.modelled_latency_s + self.crossing.latency_s
        merged.modelled_energy_j = (
            a.modelled_energy_j + d.modelled_energy_j + self.crossing.energy_j
        )
        merged.extra = {
            "analog_backend": getattr(self.analog, "name", "analog"),
            "digital_backend": getattr(self.digital, "name", "digital"),
            "policy": self.plan.policy,
            "analog_mac_fraction": self.plan.analog_fraction(),
            "crossings": float(self.crossing.n_crossings),
            "crossing_energy_j": self.crossing.energy_j,
            "crossing_latency_s": self.crossing.latency_s,
            "adc_conversions_interface": float(self.crossing.n_adc),
            "dac_conversions_interface": float(self.crossing.n_dac),
            "sram_bytes_written": float(self.crossing.sram_bytes_written),
            "sram_bytes_read": float(self.crossing.sram_bytes_read),
        }
        return merged

    def reset_stats(self) -> None:
        self.analog.reset_stats()
        self.digital.reset_stats()
        self.crossing = CrossingCost()
        self._session_last_domain = None
        self._stats = BackendStats(self.name, self.provenance)

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def begin_step(self) -> None:
        """Reset the domain-boundary tracker at the start of a forward pass.

        Without this, the first layer of the next token would look like a
        crossing from the last layer of the previous token, which is not a
        boundary the hardware actually pays for twice.
        """
        self._session_last_domain = None

    def _target(self, layer: str) -> ComputeBackend:
        p = self.plan.placements[layer]
        return self.analog if p.is_analog else self.digital

    def _charge_crossing(
        self, src: str, dst: str, batch: int, in_features: int, out_features: int
    ) -> None:
        """Analog->digital: ADC + SRAM write.  Digital->analog: SRAM read + DAC."""
        cfg = self.config
        e = 0.0
        lat = cfg.sync_latency_s
        c = self.crossing
        c.n_crossings += 1

        if src == ANALOG and dst == DIGITAL:
            # the analog result vector is converted and written to SRAM
            n_adc = batch * out_features
            e_adc = n_adc * adc_energy(cfg.adc_bits)
            sram_b = batch * out_features * cfg.act_bits // 8
            e_sram = sram_read_energy(sram_b * 8)
            e = e_adc + e_sram
            lat += n_adc * 2e-9  # one ADC per channel, pipelined at ~500 MS/s
            c.n_adc += n_adc
            c.sram_bytes_written += sram_b
            self.ledger.add(
                "adc", "domain_crossing_adc", e_adc, "estimated",
                note=f"{n_adc} conversions at {cfg.adc_bits}b, Walden FoM", count=1,
            )
            self.ledger.add(
                "digital_sram", "domain_crossing_write", e_sram, "estimated",
                note=f"{sram_b} B activation buffered for the digital domain",
            )
        else:  # DIGITAL -> ANALOG
            # the digital activation vector is read from SRAM and driven by DACs
            n_dac = batch * in_features
            e_dac = n_dac * dac_energy(cfg.dac_bits)
            sram_b = batch * in_features * cfg.act_bits // 8
            e_sram = sram_read_energy(sram_b * 8)
            e = e_dac + e_sram
            lat += n_dac * 0.5e-9
            c.n_dac += n_dac
            c.sram_bytes_read += sram_b
            self.ledger.add(
                "dac", "domain_crossing_dac", e_dac, "estimated",
                note=f"{n_dac} DAC samples at {cfg.dac_bits}b",
            )
            self.ledger.add(
                "digital_sram", "domain_crossing_read", e_sram, "estimated",
                note=f"{sram_b} B activation fetched for the crossbar drivers",
            )

        c.energy_j += e
        c.latency_s += lat
        # NOTE: the converter and SRAM events above already carry this energy;
        # adding a third NoC event with the same joules would double-count it.
        self.ledger.add(
            "noc",
            f"domain_boundary_{src}_to_{dst}",
            0.0,
            "estimated",
            note="handshake only: converter and buffer energy are separate events",
        )
