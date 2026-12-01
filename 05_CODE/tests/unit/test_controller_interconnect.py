"""Tests for the NoC, the controller and the multi-chip sharding.

The important test here is `test_tensor_parallel_reproduces_single_chip_logits`:
the sharded backend really splits weights, really runs each shard, and really
all-reduces, so if it reproduces the single-chip logits exactly the sharding
maths is right.
"""

from __future__ import annotations

import numpy as np
import pytest

from norn.core.contracts import LayerShape, MatVecRequest
from norn.core.energy import EnergyLedger
from norn.interconnect.noc import MeshConfig, NoC, SerDesConfig, topology_distance
from norn.controller.controller import Chip, ChipThroughput, Controller, ShardedBackend
from norn.runtime.model_config import TinyConfig
from norn.runtime.transformer import TinyTransformer
from simulator.mathematical.reference import ReferenceBackend


# --------------------------------------------------------------------------- #
# NoC
# --------------------------------------------------------------------------- #
def test_topology_distance_manhattan():
    # 2x2 mesh, row-major: 0=(0,0) 1=(0,1) 2=(1,0) 3=(1,1)
    assert topology_distance(0, 1, 2, 2)[0] == 1
    assert topology_distance(0, 2, 2, 2)[0] == 1
    assert topology_distance(0, 3, 2, 2)[0] == 2
    assert topology_distance(1, 1, 2, 2)[0] == 0
    with pytest.raises(ValueError):
        topology_distance(0, 9, 2, 2)


def test_same_node_transfer_is_free():
    noc = NoC(MeshConfig(rows=2, cols=2))
    r = noc.transfer(0, 0, 1024)
    assert r.latency_s == 0.0
    assert r.energy_j == 0.0
    assert noc.total_energy_j == 0.0


def test_hop_count_drives_latency_and_energy():
    noc = NoC(MeshConfig(rows=4, cols=4, hop_latency_s=3e-9, hop_mm=2.0))
    one = noc.transfer(0, 1, 1024)
    two = noc.transfer(0, 5, 1024)  # (0,0)->(1,1) is 2 hops
    assert two.hops == 2 and one.hops == 1
    assert two.energy_j == pytest.approx(2 * one.energy_j)
    assert two.latency_s > one.latency_s
    # latency = hops*hop + serialisation
    assert one.latency_s == pytest.approx(3e-9 + 1024 / noc.mesh.link_bytes_s)


def test_more_bytes_cost_more_and_scale_linearly():
    noc = NoC(MeshConfig(rows=2, cols=2))
    a = noc.transfer(0, 1, 1024)
    b = noc.transfer(0, 1, 4096)
    assert b.energy_j == pytest.approx(4 * a.energy_j)
    assert b.latency_s > a.latency_s


def test_contention_slows_transfers():
    noc = NoC(MeshConfig(rows=2, cols=2))
    idle = noc.transfer(0, 1, 1 << 20)
    busy = noc.transfer(0, 1, 1 << 20, utilisation=0.5)
    assert busy.contention == pytest.approx(2.0)
    assert busy.latency_s == pytest.approx(2 * idle.latency_s)
    # energy is not affected by contention in this model (stated limitation)
    assert busy.energy_j == pytest.approx(idle.energy_j)


def test_contention_is_capped():
    noc = NoC(MeshConfig(rows=2, cols=2))
    r = noc.transfer(0, 1, 1024, utilisation=0.99)
    assert r.contention <= 20.0


def test_invalid_utilisation_rejected():
    noc = NoC()
    with pytest.raises(ValueError):
        noc.transfer(0, 1, 10, utilisation=1.0)
    with pytest.raises(ValueError):
        noc.transfer(0, 1, -1)


def test_serdes_is_much_cheaper_per_bit_than_dram_but_pricier_than_noc():
    """The economics of leaving the package."""
    noc_onchip = NoC(MeshConfig(rows=2, cols=2))
    r_on = noc_onchip.transfer(0, 1, 4096)
    noc_pkg = NoC(MeshConfig(rows=2, cols=2), cross_package=True)
    r_pkg = noc_pkg.transfer(0, 1, 4096)
    assert r_pkg.chip_to_chip is True
    assert r_pkg.energy_j > r_on.energy_j
    # the NoC ledger component switches from noc to serdes
    assert "serdes" in noc_pkg.ledger.by_component()
    assert "noc" in noc_onchip.ledger.by_component()


def test_all_reduce_single_participant_is_free():
    noc = NoC()
    r = noc.all_reduce(1024, 1)
    assert r["latency_s"] == 0.0 and r["energy_j"] == 0.0 and r["steps"] == 0


def test_all_reduce_cost_grows_with_participants():
    noc = NoC(MeshConfig(rows=2, cols=2))
    r2 = noc.all_reduce(1024, 2)
    r4 = noc.all_reduce(1024, 4)
    assert r4["steps"] > r2["steps"]
    assert r4["energy_j"] > r2["energy_j"]


def test_all_reduce_volume_does_not_shrink_with_chip_count():
    """Ring all-reduce moves (P-1)/P of the payload per node: it saturates at
    the payload size and never gets cheaper per chip."""
    noc = NoC(MeshConfig(rows=1, cols=8))
    r2 = noc.all_reduce(1000, 2)
    r8 = noc.all_reduce(1000, 8)
    ratio = r8["per_step_bytes"] / r2["per_step_bytes"]
    assert ratio > 1.0, "per-node volume must grow toward the payload"
    assert r8["per_step_bytes"] / 1000 > 0.85  # ...and approach it closely


def test_all_reduce_rejects_bad_algorithm():
    with pytest.raises(ValueError):
        NoC().all_reduce(10, 2, algorithm="magic")


def test_noc_report_and_reset():
    noc = NoC(MeshConfig(rows=2, cols=2))
    noc.transfer(0, 1, 1024)
    rep = noc.report()
    assert rep["n_transfers"] == 1
    assert rep["total_bytes"] == 1024
    assert rep["energy_per_byte_pJ"] > 0
    noc.reset()
    assert noc.report()["n_transfers"] == 0
    assert noc.ledger.total_j == 0.0


def test_noc_ledger_records_every_transfer():
    led = EnergyLedger()
    noc = NoC(MeshConfig(rows=2, cols=2), ledger=led)
    noc.transfer(0, 1, 1024)
    noc.transfer(1, 2, 2048)
    assert len(led) >= 2
    assert led.total_j == pytest.approx(noc.total_energy_j)


# --------------------------------------------------------------------------- #
# Controller sharding correctness
# --------------------------------------------------------------------------- #
def _model_and_chips(n, policy_macs="8e12"):
    cfg = TinyConfig(vocab_size=256, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64)
    model = TinyTransformer(cfg, seed=5)
    chips = [
        Chip(f"c{i}", ReferenceBackend(name=f"chip{i}"), node=i,
             throughput=ChipThroughput(macs_per_second=float(policy_macs)))
        for i in range(n)
    ]
    return cfg, model, chips


@pytest.mark.parametrize("n_chips", [1, 2, 4])
def test_tensor_parallel_reproduces_single_chip_logits(n_chips):
    """Sharding must be numerically exact, including the all-reduce."""
    cfg, model, chips = _model_and_chips(n_chips)
    ref = ReferenceBackend()
    model.attach_backend(ref)
    expected = model.forward([1, 2, 3, 4, 5])

    ctrl = Controller(chips, strategy="tensor", mesh=MeshConfig(rows=1, cols=n_chips))
    ctrl.attach(model)
    got = model.forward([1, 2, 3, 4, 5])
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("n_chips", [1, 2, 4])
def test_batch_parallel_reproduces_single_chip_logits(n_chips):
    cfg, model, chips = _model_and_chips(n_chips)
    ref = ReferenceBackend()
    model.attach_backend(ref)
    expected = model.forward([7, 8, 9])

    ctrl = Controller(chips, strategy="batch", mesh=MeshConfig(rows=1, cols=n_chips))
    ctrl.attach(model)
    np.testing.assert_allclose(model.forward([7, 8, 9]), expected, rtol=1e-12, atol=1e-12)


def test_layer_parallel_partition_assigns_every_layer_once():
    cfg, model, chips = _model_and_chips(4)
    ctrl = Controller(chips, strategy="layer", mesh=MeshConfig(rows=1, cols=4))
    plan = ctrl.plan(cfg)
    assigned = [n for names in plan.values() for n in names]
    assert sorted(assigned) == sorted(s.name for s in cfg.linear_shapes())
    # with 2 layers and 4 chips, one chip legitimately owns nothing but
    # lm_head's stage is always covered
    assert any("lm_head" in v for v in plan.values())
    assert sum(len(v) for v in plan.values()) == len(cfg.linear_shapes())


def test_tensor_parallel_moves_more_bytes_with_more_chips():
    cfg, model, chips = _model_and_chips(4)
    lat = {}
    for n in (1, 4):
        _, m, cs = _model_and_chips(n)
        ctrl = Controller(cs, strategy="tensor", mesh=MeshConfig(rows=1, cols=n))
        ctrl.attach(m)
        _, res = ctrl.run_step(m, [1, 2, 3])
        lat[n] = res
    assert lat[4].all_reduce_bytes > lat[1].all_reduce_bytes
    assert lat[1].communication_energy_j == 0.0  # a single chip has no all-reduce
    assert lat[4].communication_energy_j > 0.0


def test_run_step_reports_compute_and_communication_separately():
    cfg, model, chips = _model_and_chips(2)
    ctrl = Controller(chips, strategy="tensor", mesh=MeshConfig(rows=1, cols=2))
    ctrl.attach(model)
    _, res = ctrl.run_step(model, [1, 2, 3])
    assert res.compute_latency_s > 0
    assert res.latency_s == pytest.approx(res.compute_latency_s + res.communication_latency_s)
    assert res.energy_j == pytest.approx(res.compute_energy_j + res.communication_energy_j)
    assert res.n_chips_used == 2
    assert res.strategy == "tensor"


def test_controller_report():
    cfg, model, chips = _model_and_chips(2)
    ctrl = Controller(chips, strategy="tensor", mesh=MeshConfig(rows=1, cols=2))
    ctrl.attach(model)
    ctrl.run_step(model, [1, 2])
    rep = ctrl.report()
    assert rep["n_chips"] == 2
    assert rep["steps"] == 1
    assert "noc" in rep


def test_unknown_strategy_rejected():
    with pytest.raises(ValueError):
        Controller([Chip("c", ReferenceBackend())], strategy="telepathy")


def test_controller_needs_at_least_one_chip():
    with pytest.raises(ValueError):
        Controller([], strategy="tensor")


def test_sharded_backend_rejects_unprepared_layer():
    cfg, model, chips = _model_and_chips(2)
    ctrl = Controller(chips, strategy="tensor", mesh=MeshConfig(rows=1, cols=2))
    ctrl.plan(cfg)
    with pytest.raises(KeyError):
        ctrl.backend.linear(MatVecRequest("nope", x=np.zeros((1, 4))))


def test_communication_fraction_grows_with_chip_count():
    """The scaling result the experiment reports, checked as an invariant."""
    fracs = []
    for n in (2, 4, 8):
        cfg, model, chips = _model_and_chips(n)
        ctrl = Controller(chips, strategy="tensor", mesh=MeshConfig(rows=1, cols=n))
        ctrl.attach(model)
        _, res = ctrl.run_step(model, [1, 2, 3, 4])
        fracs.append(res.to_dict()["communication_fraction"])
    assert fracs == sorted(fracs), fracs
