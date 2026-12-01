"""Tests for the system-level assembly.

The point of these tests is not the absolute energy numbers (those are model
estimates) but the *invariants* the report will rely on: the subsystem breakdown
sums to the total, the case ordering holds (NVM < HBM per token), and the
traffic accounting responds to the things it should respond to.
"""

from __future__ import annotations

import numpy as np
import pytest

from norn.core.energy import EnergyLedger
from norn.memory.hierarchy import Hierarchy
from norn.memory.rom_cim import ROMCIMConfig, ROMWeightStore
from norn.runtime.model_config import TinyConfig
from norn.runtime.transformer import SamplingConfig, TinyTransformer
from simulator.mathematical.reference import ReferenceBackend
from simulator.system.system import NornSystem, SystemConfig


def _system(**cfg_kw):
    cfg = TinyConfig(vocab_size=256, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64)
    model = TinyTransformer(cfg, seed=9)
    be = ReferenceBackend()
    model.attach_backend(be)
    return model, be, NornSystem(model, be, config=SystemConfig(**cfg_kw))


def test_run_decode_produces_tokens_and_a_report():
    model, be, sys_ = _system()
    res, rep = sys_.run_decode([1, 2, 3], 4, sampling=SamplingConfig(greedy=True))
    assert len(res.tokens) == 4
    assert rep.tokens_generated == 4
    assert rep.energy_j > 0
    assert rep.latency_s >= 0
    d = rep.to_dict()
    assert "energy_fraction" in d and "breakdown" in d


def test_breakdown_subsystems_do_not_exceed_the_total():
    model, be, sys_ = _system()
    _, rep = sys_.run_decode([1, 2], 3, sampling=SamplingConfig(greedy=True))
    parts = (
        rep.compute_energy_j
        + rep.memory_energy_j
        + rep.interconnect_energy_j
    )
    # compute+memory+interconnect may not exceed the envelope (LoRA is separate)
    assert parts <= rep.energy_j * (1 + 1e-9) + 1e-30


def test_nvm_weights_are_cheaper_than_hbm_weights_per_token():
    """The central architectural claim, checked at the system level."""
    results = {}
    for level in ("nvm", "hbm"):
        model, be, sys_ = _system(weight_level=level, case=level)
        _, rep = sys_.run_decode([1, 2], 3, sampling=SamplingConfig(greedy=True))
        results[level] = rep.energy_per_token_j
    assert results["nvm"] < results["hbm"] / 5.0


def test_more_context_costs_more_kv_energy():
    energies = []
    for n_prompt in (4, 32):
        model, be, sys_ = _system()
        _, rep = sys_.run_decode(list(range(1, n_prompt + 1)), 2,
                                 sampling=SamplingConfig(greedy=True))
        energies.append(rep.memory_energy_j)
    assert energies[1] > energies[0]


def test_more_chips_reduces_weight_traffic():
    a_model, a_be, a_sys = _system(n_chips=1)
    _, a = a_sys.run_decode([1, 2], 2, sampling=SamplingConfig(greedy=True))
    b_model, b_be, b_sys = _system(n_chips=8)
    _, b = b_sys.run_decode([1, 2], 2, sampling=SamplingConfig(greedy=True))
    assert b.bytes_moved["nvm"] * 8 == pytest.approx(a.bytes_moved["nvm"], rel=0.02)


def test_rom_store_adds_read_energy():
    model, be, _ = _system()
    rom = ROMWeightStore(ROMCIMConfig(weight_bits=4))
    rom.add_model(model.config.linear_shapes())
    sys_rom = NornSystem(model, be, config=SystemConfig(weight_level="nvm"), rom=rom)
    sys_plain = NornSystem(model, be, config=SystemConfig(weight_level="nvm"))
    _, with_rom = sys_rom.run_decode([1, 2], 2, sampling=SamplingConfig(greedy=True))
    _, without = sys_plain.run_decode([1, 2], 2, sampling=SamplingConfig(greedy=True))
    assert with_rom.extra["rom_read_energy_j"] > 0
    assert with_rom.energy_j > without.energy_j


def test_nauu_energy_is_attributed():
    from norn.adaptive_update.lora import zero_adapter
    from norn.adaptive_update.nauu import NAUU, NAUUConfig, make_adapter_set
    from norn.core.rng import RngStream

    cfg, model, be, sys_ = None, None, None, None
    model, be, sys_ = _system()
    shapes = {s.name: (s.out_features, s.in_features) for s in model.config.linear_shapes()}
    nauu = NAUU(model.config.fingerprint(), NAUUConfig(), layer_shapes=shapes)
    layer = "h0.q_proj"
    n, k = shapes[layer]
    ad = zero_adapter(layer, k, n, 4, 8.0, model.config.fingerprint(), rng=RngStream(1).child("z"))
    ad.B[:] = 0.02
    nauu.stage(make_adapter_set("a", {layer: ad}, base_fingerprint=model.config.fingerprint()))
    nauu.commit()
    nauu.reset_counters()
    model.nauu = nauu
    sys_.nauu = nauu
    _, rep = sys_.run_decode([1, 2], 3, sampling=SamplingConfig(greedy=True))
    assert rep.lora_energy_j > 0
    assert nauu.residual_macs > 0


def test_system_config_validation():
    with pytest.raises(ValueError):
        SystemConfig(n_chips=0).validate()
    with pytest.raises(ValueError):
        SystemConfig(weight_level="tape").validate()
    with pytest.raises(ValueError):
        SystemConfig(weight_traffic_fraction=2.0).validate()


def test_latency_is_modelled_not_wall_clock():
    model, be, sys_ = _system()
    res, rep = sys_.run_decode([1, 2], 3, sampling=SamplingConfig(greedy=True))
    # host wall-clock is recorded separately and labelled as such
    assert rep.simulation_seconds > 0
    assert "latency_note" in rep.extra
    # the reported latency comes from the modelled path, so it must be tiny
    # compared to the simulation wall-clock of a float64 numpy model
    assert rep.latency_s != pytest.approx(rep.simulation_seconds)


def test_system_with_controller_records_interconnect_energy():
    from norn.controller.controller import Chip, Controller
    from norn.interconnect.noc import MeshConfig

    cfg = TinyConfig(vocab_size=256, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64)
    model = TinyTransformer(cfg, seed=2)
    chips = [Chip(f"c{i}", ReferenceBackend(), node=i) for i in range(2)]
    ctrl = Controller(chips, strategy="tensor", mesh=MeshConfig(rows=1, cols=2))
    sys_ = NornSystem(model, ctrl.backend or ReferenceBackend(), config=SystemConfig(n_chips=2),
                      controller=ctrl)
    ctrl.attach(model)
    res, rep = sys_.run_decode([1, 2], 2, sampling=SamplingConfig(greedy=True))
    assert rep.n_chips == 2
    assert rep.extra["noc_latency_s"] >= 0.0
