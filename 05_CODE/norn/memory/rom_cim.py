"""ROM-CIM weight store: NVM crossbar tiles that are programmed once.

What this module models
-----------------------
A Norn chip holds the base model's weights in non-volatile ReRAM crossbar
tiles.  The weights are **programmed at provisioning time and then never
rewritten** during inference — that is the entire premise of the architecture,
and it is why the adapter memory (NAUU) exists: adapting the model must not
require touching the crossbar.

The model has four cost surfaces, each with its own parameters:

1. **Program** — writing a tile costs ``e_program_per_cell`` joules and
   ``t_program_per_cell`` seconds per cell, and consumes one endurance cycle.
   Writing is done one cell at a time in a real array (verification loops
   included), so this is genuinely slow: the numbers below are why
   "just fine-tune and ship" is not an option for a CIM accelerator.
2. **Read** — a read is one crossbar activation.  The *cell* read is cheap; the
   cost is the periphery (DAC/ADC), which
   `simulator.analog`/`simulator.digital` own.  Here we model the array-side
   cost: wordline/bitline drive energy plus a read latency that scales with the
   number of rows driven (RC of the line).
3. **Retention / drift** — ReRAM conductance relaxes after programming
   (power-law drift).  We model ``G(t) = G0 * (t/t0) ** (-nu)`` with a
   per-device random exponent, and expose `drifted_weight` so an experiment can
   state how much accuracy a given retention budget costs.
4. **Update** — actually *changing* the weights means reprogramming.  Because
   the tile is a whole crossbar, a single weight update costs a whole
   read-modify-write pass at best, and a whole tile reprogram at worst.  This
   module prices both, which is the comparison `run_lora.py` reports.

Honesty about the parameters
----------------------------
Every constant below is a **model parameter with a literature-typical value**,
not a measurement made in this project.  They are all constructor arguments so
an experiment can sweep them, and every event written to the ledger is labelled
``estimated`` with a note naming the source of the figure.  The values are
chosen from the conservative end of published ReRAM characterisations
(programming energies in the pJ/cell range, endurance 1e6, drift exponent
0.03-0.1); the report must not describe them as measured.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from norn.core.energy import EnergyLedger
from norn.core.rng import RngStream

__all__ = [
    "ROMCIMConfig",
    "ROMSpec",
    "ROMTile",
    "ROMWeightStore",
    "quantise_weight_bits",
    "footprint_report",
]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ROMCIMConfig:
    """Parameters of the NVM weight store.

    Defaults are literature-typical for HfOx / TaOx ReRAM crossbars and are
    deliberately conservative (they make reprogramming look *cheap* relative to
    the pessimistic literature, and still lose badly to the NAUU).

    Parameters
    ----------
    tile_rows, tile_cols:
        Crossbar geometry.  128x128 is the usual "small enough that wire IR drop
        is tolerable" choice; the analog solver in `simulator/analog` owns the
        physics, this module only needs the count.
    weight_bits:
        INT4 or INT8 storage.  Differential cells double the physical count.
    e_program_per_cell_j:
        Energy to bring one cell to its target conductance, including the
        verify-read iterations.  ~1 pJ is a mid-range published figure.
    t_program_per_cell_s:
        Time per cell.  ~20 ns is optimistic (set+verify); real arrays are
        slower, and the read-modify-write of a whole tile multiplies it.
    endurance_cycles:
        1e6 is the conservative end for oxide ReRAM (some stacks reach 1e9+).
    read_latency_s:
        Array access time for a tile activation (wordline RC + sense).
    e_read_per_cell_j:
        Dynamic energy per cell touched by one activation.
    drift_nu:
        Median power-law drift exponent; per-device spread is `drift_sigma`.
    drift_t0_s:
        Reference time at which the programmed conductance is defined.
    retention_half_life_s:
        Time for the *worst-case* device to leave the readable window; used to
        derive a refresh interval, not to change drift physics.
    vdd:
        Used for the optional dynamic-energy cross-check (E = C V^2).
    """

    tile_rows: int = 128
    tile_cols: int = 128
    weight_bits: int = 4
    differential: bool = True
    e_program_per_cell_j: float = 1.0e-12
    t_program_per_cell_s: float = 20.0e-9
    endurance_cycles: int = 1_000_000
    read_latency_s: float = 25.0e-9
    e_read_per_cell_j: float = 2.0e-16
    drift_nu: float = 0.05
    drift_sigma: float = 0.02
    drift_t0_s: float = 1.0
    retention_half_life_s: float = 365 * 24 * 3600.0
    vdd: float = 1.2
    note: str = (
        "ReRAM crossbar parameter set: literature-typical values "
        "(program ~1 pJ/cell, 20 ns/cell, 1e6 endurance, drift nu~0.05); "
        "published ranges, not measured in this project"
    )

    def validate(self) -> "ROMCIMConfig":
        if self.tile_rows <= 0 or self.tile_cols <= 0:
            raise ValueError("tile geometry must be positive")
        if self.weight_bits not in (2, 4, 8):
            raise ValueError("ROM-CIM models INT2/INT4/INT8 weights")
        if self.endurance_cycles <= 0:
            raise ValueError("endurance_cycles must be positive")
        if self.e_program_per_cell_j < 0 or self.t_program_per_cell_s < 0:
            raise ValueError("program cost cannot be negative")
        if not 0.0 <= self.drift_nu < 1.0:
            raise ValueError("drift exponent must be in [0,1)")
        return self

    @property
    def cells_per_tile(self) -> int:
        return self.tile_rows * self.tile_cols

    @property
    def cell_multiplier(self) -> int:
        """Physical cells per logical weight (differential pair -> 2)."""
        return 2 if self.differential else 1

    def bits_per_logical_weight(self) -> int:
        return self.weight_bits * self.cell_multiplier


# --------------------------------------------------------------------------- #
# Specification of one stored tensor
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ROMSpec:
    """One weight tensor as it is stored in the NVM array."""

    name: str
    out_features: int
    in_features: int
    weight_bits: int = 4

    @property
    def n_weights(self) -> int:
        return self.out_features * self.in_features

    def tiles(self, cfg: ROMCIMConfig) -> int:
        """Number of ``cfg``-sized crossbar tiles needed (ceil in both dims)."""
        r = math.ceil(self.in_features / cfg.tile_rows)
        c = math.ceil(self.out_features / cfg.tile_cols)
        return r * c

    def physical_cells(self, cfg: ROMCIMConfig) -> int:
        """Cells actually fabricated, including tile padding."""
        return self.tiles(cfg) * cfg.cells_per_tile * cfg.cell_multiplier

    def padded_weights(self, cfg: ROMCIMConfig) -> int:
        return self.tiles(cfg) * cfg.cells_per_tile


@dataclass
class ROMTile:
    """One programmed crossbar tile."""

    spec_name: str
    tile_index: int
    programmed_at_s: float = 0.0
    program_energy_j: float = 0.0
    program_time_s: float = 0.0
    endurance_used: int = 0


# --------------------------------------------------------------------------- #
# Quantisation of the stored weights
# --------------------------------------------------------------------------- #
def quantise_weight_bits(w: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel affine quantisation, written here so the
    ROM model does not import the digital subsystem.

    Returns ``(codes, scale)`` with ``codes`` in ``[-qmax, qmax]`` and
    ``scale`` of shape ``(N, 1)``.  This is the *same* arithmetic the digital
    quantiser performs; it is duplicated deliberately to keep the dependency
    direction clean (`memory` must not import `digital`).
    """
    a = np.asarray(w, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("expected a 2-D weight matrix")
    qmax = (1 << (bits - 1)) - 1
    amax = np.max(np.abs(a), axis=1, keepdims=True)
    scale = np.where(amax > 0, amax / qmax, 1.0)
    codes = np.clip(np.rint(a / scale), -qmax, qmax)
    return codes, scale


def storage_bytes(n_weights: int, bits: int) -> int:
    """Packed storage bytes for ``n_weights`` at ``bits`` per weight."""
    return int(math.ceil(n_weights * bits / 8.0))


# --------------------------------------------------------------------------- #
# The store
# --------------------------------------------------------------------------- #
class ROMWeightStore:
    """A bank of NVM tiles holding the base model, plus its cost model."""

    def __init__(
        self,
        cfg: ROMCIMConfig | None = None,
        *,
        rng: RngStream | None = None,
    ) -> None:
        self.cfg = (cfg or ROMCIMConfig()).validate()
        self._specs: dict[str, ROMSpec] = {}
        self._tiles: list[ROMTile] = []
        self._programmed = False
        self._rng = rng or RngStream(20261113).child("rom_drift")
        self._drift_exponents: dict[str, np.ndarray] = {}
        self.program_energy_j = 0.0
        self.program_time_s = 0.0
        self.read_energy_j = 0.0
        self.read_time_s = 0.0
        self.reads = 0

    # -- provisioning ------------------------------------------------------ #
    def add_tensor(self, spec: ROMSpec) -> None:
        if spec.weight_bits != self.cfg.weight_bits:
            raise ValueError(
                f"{spec.name}: tensor is INT{spec.weight_bits} but the store is "
                f"INT{self.cfg.weight_bits}"
            )
        if spec.name in self._specs:
            raise ValueError(f"{spec.name} already registered")
        self._specs[spec.name] = spec

    def add_model(self, shapes) -> None:
        """Register every `LayerShape` of a model config."""
        for s in shapes:
            self.add_tensor(ROMSpec(s.name, s.out_features, s.in_features, self.cfg.weight_bits))

    @property
    def specs(self) -> dict[str, ROMSpec]:
        return dict(self._specs)

    def total_tiles(self) -> int:
        return sum(s.tiles(self.cfg) for s in self._specs.values())

    def total_physical_cells(self) -> int:
        return sum(s.physical_cells(self.cfg) for s in self._specs.values())

    def total_logical_weights(self) -> int:
        return sum(s.n_weights for s in self._specs.values())

    def total_padded_weights(self) -> int:
        return sum(s.padded_weights(self.cfg) for s in self._specs.values())

    def footprint_bytes(self, *, packed: bool = True) -> int:
        """Silicon footprint of the weight store.

        ``packed=True`` charges only the logical weights at their bit width
        (what an ideal memory macro would need).  ``packed=False`` charges the
        *padded, differential* physical cell count at the full cell cost, which
        is the honest number for a crossbar: tile padding plus the second cell
        of every differential pair both cost area.
        """
        if packed:
            return storage_bytes(self.total_logical_weights(), self.cfg.bits_per_logical_weight())
        # one physical cell ~= one bit of storage in the modelled array
        return int(math.ceil(self.total_physical_cells() * self.cfg.weight_bits / 8.0))

    # -- programming ------------------------------------------------------- #
    def program(
        self,
        ledger: EnergyLedger | None = None,
        *,
        reprogram: bool = False,
        only: set[str] | None = None,
    ) -> dict[str, float]:
        """Program every registered tensor (or just ``only``).

        With ``reprogram=False`` a tensor that has already been programmed is
        skipped, which is the normal case: NVM is non-volatile.  Returns the
        incremental cost.  Charges one endurance cycle per cell.
        """
        if self._programmed and not reprogram and only is None:
            return {"energy_j": 0.0, "time_s": 0.0, "cells": 0, "tiles": 0}
        cfg = self.cfg
        cells = 0
        tiles = 0
        for spec in self._specs.values():
            if only is not None and spec.name not in only:
                continue
            n_tiles = spec.tiles(cfg)
            t_cells = n_tiles * cfg.cells_per_tile * cfg.cell_multiplier
            cells += t_cells
            tiles += n_tiles
            for k in range(n_tiles):
                self._tiles.append(
                    ROMTile(
                        spec_name=spec.name,
                        tile_index=k,
                        programmed_at_s=self.program_time_s,
                        program_energy_j=cfg.e_program_per_cell_j * cfg.cells_per_tile * cfg.cell_multiplier,
                        program_time_s=cfg.t_program_per_cell_s * cfg.cells_per_tile * cfg.cell_multiplier,
                        endurance_used=1,
                    )
                )
        energy = cells * cfg.e_program_per_cell_j
        time_s = cells * cfg.t_program_per_cell_s
        self.program_energy_j += energy
        self.program_time_s += time_s
        self._programmed = True
        if ledger is not None:
            ledger.add(
                "nvm_program",
                "program_cells",
                energy,
                "estimated",
                note=f"{cells} cells at {cfg.e_program_per_cell_j * 1e12:.2f} pJ/cell; {cfg.note}",
            )
        return {"energy_j": energy, "time_s": time_s, "cells": cells, "tiles": tiles}

    def reconfig_cost(self, fraction: float = 1.0) -> dict[str, float]:
        """Cost of rewriting ``fraction`` of the base weights.

        The interesting architectural number: rewriting even 1% of a 100M
        parameter model costs ~1e6 cells * 1 pJ = 1 uJ and ~20 ms — the same
        order as generating a token, for *one* adapter.  See
        `experiments/a4/run_lora.py`.
        """
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("fraction must be in [0,1]")
        cells = self.total_physical_cells() * fraction
        return {
            "fraction": fraction,
            "cells": cells,
            "energy_j": cells * self.cfg.e_program_per_cell_j,
            "time_s": cells * self.cfg.t_program_per_cell_s,
            "endurance_cycles": 1,
        }

    def endurance_check(self, updates: int) -> dict[str, float | bool]:
        """Does ``updates`` full rewrites fit in the endurance budget?"""
        cfg = self.cfg
        per_update = 1
        used = updates * per_update
        return {
            "updates": updates,
            "cycles_used": used,
            "endurance_cycles": cfg.endurance_cycles,
            "within_endurance": used <= cfg.endurance_cycles,
            "fraction_of_life": used / cfg.endurance_cycles,
        }

    # -- reading ----------------------------------------------------------- #
    def read_tensor(self, name: str, ledger: EnergyLedger | None = None) -> dict[str, float]:
        """Price one full activation of one tensor's tiles."""
        spec = self._specs[name]
        cfg = self.cfg
        cells = spec.physical_cells(cfg)
        energy = cells * cfg.e_read_per_cell_j
        # tiles are read in parallel within a layer, serially across layers, so
        # one tensor costs one tile latency (the array is tiled in space).
        latency = cfg.read_latency_s
        self.read_energy_j += energy
        self.read_time_s += latency
        self.reads += 1
        if ledger is not None:
            ledger.add(
                "nvm_read",
                f"activate:{name}",
                energy,
                "estimated",
                note=f"{cells} cells at {cfg.e_read_per_cell_j * 1e15:.1f} fJ/cell; {cfg.note}",
            )
        return {"energy_j": energy, "latency_s": latency, "cells": cells}

    # -- retention / drift -------------------------------------------------- #
    def drift_exponent(self, name: str, shape: tuple[int, int]) -> np.ndarray:
        """Per-device drift exponents, drawn once and cached per tensor.

        Re-drawing per call would make retention look like fresh noise every
        time it is evaluated; a device's exponent is a property of the device.
        """
        key = f"{name}:{shape}"
        if key not in self._drift_exponents:
            n = self._rng.normal(0.0, self.cfg.drift_sigma, shape)
            self._drift_exponents[key] = np.clip(self.cfg.drift_nu + n, 0.0, 0.5)
        return self._drift_exponents[key]

    def drift_factor(self, name: str, shape: tuple[int, int], t_s: float) -> np.ndarray:
        """Multiplicative conductance change after ``t_s`` seconds."""
        if t_s <= 0:
            return np.ones(shape)
        nu = self.drift_exponent(name, shape)
        return (max(t_s, 1e-12) / self.cfg.drift_t0_s) ** (-nu)

    def drifted_weight(self, name: str, w: np.ndarray, t_s: float) -> np.ndarray:
        """The weight actually read back after ``t_s`` of retention."""
        a = np.asarray(w, dtype=np.float64)
        return a * self.drift_factor(name, a.shape, t_s)

    def retention_summary(self) -> dict[str, float]:
        cfg = self.cfg
        return {
            "drift_nu_median": cfg.drift_nu,
            "drift_nu_sigma": cfg.drift_sigma,
            "retention_half_life_s": cfg.retention_half_life_s,
            "fraction_change_at_half_life": float(
                (max(cfg.retention_half_life_s, 1e-12) / cfg.drift_t0_s) ** (-cfg.drift_nu)
            ),
        }


# --------------------------------------------------------------------------- #
# Footprint analysis: the 300 MB question
# --------------------------------------------------------------------------- #
def footprint_report(config, *, bits=(4, 8), cfg: ROMCIMConfig | None = None) -> dict:
    """Weight-store footprint for a `TransformerConfig` at each bit width.

    Returns both the ideal packed size and the padded differential crossbar
    size, plus the KV cache and adapter budgets for context.  The 300 MB budget
    in the brief is an *adapter* budget; this report makes it possible to say
    whether that is the right scale.
    """
    cfg = cfg or ROMCIMConfig()
    out: dict = {
        "model": {
            "vocab_size": config.vocab_size,
            "d_model": config.d_model,
            "n_layers": config.n_layers,
            "d_ff": config.d_ff,
            "n_heads": config.n_heads,
            "n_kv_heads": config.n_kv_heads,
            "params": config.param_count(),
        },
        "formats": {},
    }
    shapes = config.linear_shapes()
    for b in bits:
        store = ROMWeightStore(
            ROMCIMConfig(**{**cfg.__dict__, "weight_bits": b}) if b != cfg.weight_bits else cfg
        )
        store.add_model(shapes)
        packed = store.footprint_bytes(packed=True)
        padded = store.footprint_bytes(packed=False)
        prog = store.reconfig_cost(1.0)
        out["formats"][f"int{b}"] = {
            "logical_weights": store.total_logical_weights(),
            "padded_weights": store.total_padded_weights(),
            "tiles": store.total_tiles(),
            "packed_bytes": packed,
            "packed_MB": packed / 1e6,
            "padded_differential_bytes": padded,
            "padded_differential_MB": padded / 1e6,
            "program_energy_j_full": prog["energy_j"],
            "program_time_s_full": prog["time_s"],
            "read_energy_j_per_token_upper_bound": sum(
                s.physical_cells(ROMCIMConfig(**{**cfg.__dict__, "weight_bits": b}))
                for s in store.specs.values()
            )
            * cfg.e_read_per_cell_j,
        }
    # context: KV cache and adapter budget
    out["kv_cache"] = {
        "bytes_per_token_fp16": config.kv_bytes_per_token(2),
        "bytes_per_token_int8": config.kv_bytes_per_token(1),
        "MB_at_2048_tokens_fp16": config.kv_bytes_per_token(2) * 2048 / 1e6,
        "MB_at_8192_tokens_fp16": config.kv_bytes_per_token(2) * 8192 / 1e6,
    }
    return out
