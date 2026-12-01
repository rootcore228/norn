"""System-level assembly: chips + interconnect + controller + memory hierarchy.

`NornSystem` is the object a report should quote numbers from.  It wires
together

* a compute backend (reference, hybrid, sharded) for the model's linears,
* a `Hierarchy` that prices every byte of weight, KV and activation traffic,
* a `NoC` for chip-to-chip traffic,
* a `Controller` that schedules decode steps across chips,
* an optional `NAUU` and `ROMWeightStore` so adapter memory and the frozen
  weight array are part of the same energy ledger,

and reports **one** `EnergyLedger` plus a subsystem breakdown.  The breakdown is
the deliverable: a system energy number without a breakdown cannot support the
architectural claims in the report.

Method
------
``run_decode`` executes the model for real (through whatever backend it was
built with) and, for each step, adds the memory traffic that the *backend*
cannot see: reading the weights out of the NVM array or DRAM, reading and
writing the KV cache, and moving activations between levels.  The compute
energy comes from the backend; the memory energy comes from the hierarchy.  That
split is exact and stated, so no joule is double counted and none is missing.

Why the traffic is priced here and not in the backend
----------------------------------------------------
`ComputeBackend` is a *linear-op* interface.  It knows nothing about the KV
cache, the hierarchy's level choice, or how many chips exist.  Putting that
accounting in the system object keeps the contract intact and makes the
assumption explicit ("weights come from the NVM array", "KV lives in SRAM").

Assumptions that matter (all are constructor arguments)
------------------------------------------------------
* ``weight_level`` — where the weights are read from.  ``"nvm"`` is the Norn
  design; ``"hbm"`` is the conventional accelerator baseline the comparison
  needs.
* ``kv_level`` — where the KV cache lives.  ``"sram"`` for a small context,
  ``"hbm"`` once it spills.
* ``act_bits``/``kv_bits``/``weight_bits`` — traffic width, not arithmetic.
* ``compute_backend`` — its own ledger is merged in untouched.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from norn.core.contracts import ComputeBackend
from norn.core.energy import EnergyLedger
from norn.core.rng import RngStream
from norn.memory.hierarchy import Hierarchy, decode_accesses, prefill_accesses
from norn.memory.rom_cim import ROMWeightStore
from norn.runtime.kv_cache import PagedKVCache
from norn.runtime.model_config import TransformerConfig
from norn.runtime.transformer import GenerationResult, TinyTransformer, generate

__all__ = ["SystemConfig", "NornSystem", "SystemReport"]


@dataclass
class SystemConfig:
    """Everything the system needs to know that the model does not."""

    weight_level: str = "nvm"  # "nvm" | "hbm" | "sram"
    kv_level: str = "sram"
    act_bits: int = 8
    kv_bits: int = 16
    weight_bits: int = 4
    n_chips: int = 1
    #: Fraction of the weight bytes that must be re-fetched per token.  Default
    #: 1.0 (no weight reuse); a CIM array reads all of them in place anyway.
    weight_traffic_fraction: float = 1.0
    kv_block_size: int = 16
    kv_n_blocks: int = 512
    #: Include the KV write for the current token even on prefill.
    include_prefill: bool = True
    case: str = "norn"

    def validate(self) -> "SystemConfig":
        if self.n_chips <= 0:
            raise ValueError("n_chips must be positive")
        if self.weight_level not in ("nvm", "hbm", "sram", "global"):
            raise ValueError(f"unknown weight_level {self.weight_level!r}")
        if not 0.0 <= self.weight_traffic_fraction <= 1.0:
            raise ValueError("weight_traffic_fraction must be in [0,1]")
        return self


@dataclass
class SystemReport:
    """A system-level result with its subsystem breakdown."""

    case: str
    n_chips: int
    tokens_generated: int
    prefill_tokens: int
    #: All in modelled hardware units, never wall-clock.
    latency_s: float
    energy_j: float
    compute_energy_j: float
    memory_energy_j: float
    interconnect_energy_j: float
    lora_energy_j: float
    breakdown: dict
    memory_by_level: dict
    bytes_moved: dict
    stats: dict = field(default_factory=dict)
    #: Host wall-clock of the *simulation*, reported as time.
    simulation_seconds: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def energy_per_token_j(self) -> float:
        return self.energy_j / self.tokens_generated if self.tokens_generated else 0.0

    @property
    def latency_per_token_s(self) -> float:
        return self.latency_s / self.tokens_generated if self.tokens_generated else 0.0

    @property
    def tokens_per_second_modelled(self) -> float:
        return 1.0 / self.latency_per_token_s if self.latency_per_token_s else 0.0

    def to_dict(self) -> dict:
        return {
            "case": self.case,
            "n_chips": self.n_chips,
            "tokens_generated": self.tokens_generated,
            "prefill_tokens": self.prefill_tokens,
            "latency_s": self.latency_s,
            "energy_j": self.energy_j,
            "energy_per_token_j": self.energy_per_token_j,
            "latency_per_token_s": self.latency_per_token_s,
            "tokens_per_second_modelled": self.tokens_per_second_modelled,
            "compute_energy_j": self.compute_energy_j,
            "memory_energy_j": self.memory_energy_j,
            "interconnect_energy_j": self.interconnect_energy_j,
            "lora_energy_j": self.lora_energy_j,
            "energy_fraction": {
                "compute": self.compute_energy_j / self.energy_j if self.energy_j else 0.0,
                "memory": self.memory_energy_j / self.energy_j if self.energy_j else 0.0,
                "interconnect": (
                    self.interconnect_energy_j / self.energy_j if self.energy_j else 0.0
                ),
                "lora": self.lora_energy_j / self.energy_j if self.energy_j else 0.0,
            },
            "memory_by_level": self.memory_by_level,
            "bytes_moved": self.bytes_moved,
            "breakdown": self.breakdown,
            "stats": self.stats,
            "simulation_seconds": self.simulation_seconds,
            "extra": self.extra,
        }


class NornSystem:
    """N chips + interconnect + controller + hierarchy, executing a real model."""

    def __init__(
        self,
        model: TinyTransformer,
        backend: ComputeBackend,
        *,
        config: SystemConfig | None = None,
        hierarchy: Hierarchy | None = None,
        rom: ROMWeightStore | None = None,
        nauu=None,
        controller=None,
        seed: int = 20261113,
    ) -> None:
        self.model = model
        self.backend = backend
        self.config = (config or SystemConfig()).validate()
        self.hierarchy = hierarchy or Hierarchy()
        self.rom = rom
        self.nauu = nauu
        self.controller = controller
        self.seed = seed
        self.model.attach_backend(backend)

    # -- helpers ------------------------------------------------------------ #
    def _memory_plan(self, n_tokens_cached: int, n_new: int, *, prefill: bool) -> dict:
        cfg = self.model.config
        c = self.config
        if prefill:
            plan = prefill_accesses(
                cfg,
                n_prompt=n_new,
                weight_level=c.weight_level,
                kv_level=c.kv_level,
                act_bits=c.act_bits,
                kv_bits=c.kv_bits,
                weight_bits=c.weight_bits,
                n_chips=c.n_chips,
            )
        else:
            plan = decode_accesses(
                cfg,
                n_tokens_cached=n_tokens_cached,
                weight_level=c.weight_level,
                kv_level=c.kv_level,
                act_bits=c.act_bits,
                kv_bits=c.kv_bits,
                weight_bits=c.weight_bits,
                n_chips=c.n_chips,
            )
        if c.weight_traffic_fraction != 1.0:
            for level, kinds in plan.items():
                if "read" in kinds:
                    kinds["read"] = int(kinds["read"] * c.weight_traffic_fraction)
        return plan

    def _merge_backend_ledger(self) -> EnergyLedger:
        """Collect the backend's own ledger if it exposes one."""
        led = EnergyLedger()
        for subsystem in (self.backend, getattr(self.backend, "analog", None),
                          getattr(self.backend, "digital", None)):
            sub = getattr(subsystem, "ledger", None)
            if sub is not None:
                led.merge(sub)
        return led

    # -- the main entry point ----------------------------------------------- #
    def run_decode(
        self,
        prompt_tokens,
        n_new: int,
        *,
        sampling=None,
        kv_cache: PagedKVCache | None = None,
        rng: RngStream | None = None,
    ) -> tuple[GenerationResult, SystemReport]:
        """Run a real generation and produce a system-level energy/latency report.

        Memory and interconnect energy are added per *step* (one prefill + one
        per generated token) because that is how the traffic actually scales.
        """
        t0 = time.perf_counter()
        cfg = self.model.config
        c = self.config
        prompt = [int(t) for t in prompt_tokens]
        n_prompt = len(prompt)

        pool = kv_cache
        own_pool = False
        if pool is None:
            blocks = max(4, (n_prompt + n_new + c.kv_block_size) // c.kv_block_size + 2)
            pool = PagedKVCache(
                cfg,
                n_blocks=min(c.kv_n_blocks, blocks),
                block_size=c.kv_block_size,
                dtype_bytes=max(1, c.kv_bits // 8),
            )
            own_pool = True

        self.hierarchy.reset()
        if self.controller is not None and self.controller.backend is None:
            self.controller.attach(self.model)
        elif self.controller is not None:
            self.model.attach_backend(self.controller.backend, force=True)

        # --- accounting accumulators --------------------------------------- #
        mem_energy = 0.0
        mem_latency = 0.0
        gen_energy = 0.0
        gen_latency = 0.0

        # --- prefill -------------------------------------------------------- #
        if c.include_prefill:
            plan = self._memory_plan(0, n_prompt, prefill=True)
            r = self.hierarchy.trace_plan(plan, note="prefill")
            mem_energy += r["energy_j"]
            mem_latency += r["latency_s"]

        res = generate(
            self.model,
            prompt,
            n_new,
            self.backend if self.controller is None else None,
            sampling=sampling,
            kv_cache=pool,
            rng=rng,
            record_logits=False,
        )

        # --- per-step memory traffic --------------------------------------- #
        # prefill covered above; each generated token is one decode step
        for step in range(len(res.tokens)):
            n_cached = n_prompt + step
            plan = self._memory_plan(n_cached, 1, prefill=False)
            r = self.hierarchy.trace_plan(plan, note=f"decode step {step}")
            mem_energy += r["energy_j"]
            mem_latency += r["latency_s"]
            if self.controller is not None:
                gen_energy += 0.0
                gen_latency += res.latency_modelled_s / max(1, len(res.tokens))

        # --- compute energy from the backend -------------------------------- #
        compute_energy = res.energy_j
        compute_latency = res.latency_modelled_s
        lora_energy = self.nauu.residual_energy_j if self.nauu is not None else 0.0
        lora_latency = self.nauu.residual_latency_s if self.nauu is not None else 0.0

        # --- interconnect --------------------------------------------------- #
        noc_energy = 0.0
        noc_latency = 0.0
        if self.controller is not None:
            noc_energy = self.controller.noc.total_energy_j
            noc_latency = self.controller.noc.total_latency_s

        # --- ROM read cost (if a store is attached) ------------------------- #
        rom_energy = 0.0
        if self.rom is not None and c.weight_level == "nvm":
            n_steps = max(1, len(res.tokens) + (1 if c.include_prefill else 0))
            per_pass = sum(
                spec.physical_cells(self.rom.cfg) * self.rom.cfg.e_read_per_cell_j
                for spec in self.rom.specs.values()
            )
            rom_energy = per_pass * n_steps
            self.hierarchy.ledger.add(
                "nvm_read",
                "weight_activation",
                rom_energy,
                "estimated",
                note=f"{n_steps} full-array activations at INT{self.rom.cfg.weight_bits}",
            )

        # --- merge ledgers --------------------------------------------------- #
        backend_ledger = self._merge_backend_ledger()
        total = EnergyLedger()
        total.merge(backend_ledger)
        total.merge(self.hierarchy.ledger)

        # decompose the total into the four subsystems the report needs
        by_comp = total.by_component()
        comp_memory = sum(
            v for k, v in by_comp.items()
            if k in ("dram", "digital_sram", "nvm_read", "lora_memory")
        )
        comp_noc = sum(v for k, v in by_comp.items() if k in ("noc", "serdes"))
        comp_compute = sum(
            v for k, v in by_comp.items()
            if k in ("digital_mac", "adc", "dac", "crossbar", "tia", "analog_cim", "nvm_program")
        )
        measured_total = total.total_j
        # If the backend reported a total but no ledger, fall back to its number.
        if measured_total == 0.0 and compute_energy > 0:
            measured_total = compute_energy

        # the four-way split has to sum to the total; anything unclassified is
        # attributed to compute and reported as such
        classified = comp_memory + comp_noc + comp_compute
        if measured_total > classified:
            comp_compute += measured_total - classified

        envelope_energy = max(measured_total, compute_energy + mem_energy + lora_energy + rom_energy + noc_energy)
        envelope_latency = max(compute_latency + mem_latency + lora_latency + noc_latency, res.latency_modelled_s)

        report = SystemReport(
            case=c.case,
            n_chips=c.n_chips,
            tokens_generated=len(res.tokens),
            prefill_tokens=n_prompt,
            latency_s=envelope_latency,
            energy_j=envelope_energy,
            compute_energy_j=comp_compute if comp_compute > 0 else compute_energy,
            memory_energy_j=comp_memory + mem_energy if comp_memory == 0 else comp_memory,
            interconnect_energy_j=comp_noc,
            lora_energy_j=lora_energy,
            breakdown=by_comp,
            memory_by_level=self.hierarchy.by_level(),
            bytes_moved={k: v["bytes"] for k, v in self.hierarchy.by_level().items()},
            stats=res.stats.summary() if res.stats is not None else {},
            simulation_seconds=time.perf_counter() - t0,
            extra={
                "generated_text_ids": res.tokens,
                "kv_stats": res.kv_stats,
                "backend_name": getattr(self.backend, "name", "unknown"),
                "rom_read_energy_j": rom_energy,
                "memory_latency_serialised_s": mem_latency,
                "noc_latency_s": noc_latency,
                "latency_note": (
                    "latency = compute (from backend) + serialised memory access "
                    "latency + LoRA + NoC; memory latency is an upper bound "
                    "(no overlap assumed)"
                ),
            },
        )
        if own_pool:
            pool.reset_stats()
        return res, report
