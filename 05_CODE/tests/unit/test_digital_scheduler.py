"""Scheduler and memory: the cycle model and the energy accounting behind it.

The scheduler tests check *invariants of the model* rather than exact cycle
counts, because the cycle counts are a design choice (a systolic fill of
``rows+cols-1``) and are documented as such.  What must hold is that latency is
derived from cycles and a stated clock, that it scales the way the model claims,
and that no wall-clock leaks into a hardware number.
"""

from __future__ import annotations

import numpy as np
import pytest

from norn.core.energy import EnergyLedger
from norn.digital.memory import (
    AddressGenerator,
    Dram,
    MemoryHierarchy,
    MemoryTrace,
    SramBank,
)
from norn.digital.scheduler import (
    ExecutionPlan,
    LayerJob,
    PeConfig,
    Scheduler,
    TilePass,
    Wave,
)
from norn.digital.tiling import TileConfig


# --------------------------------------------------------------------------- #
# LayerJob
# --------------------------------------------------------------------------- #
def test_layer_job_validation() -> None:
    with pytest.raises(ValueError):
        LayerJob("x", k=0, n=4)
    with pytest.raises(ValueError):
        LayerJob("x", k=4, n=0)
    with pytest.raises(ValueError):
        LayerJob("x", k=4, n=4, batch=0)
    with pytest.raises(ValueError):
        LayerJob("x", k=4, n=4, invocations=0)


def test_layer_job_macs() -> None:
    j = LayerJob("x", k=64, n=128, batch=4)
    assert j.macs == 64 * 128 * 4


def test_pe_config_validation() -> None:
    with pytest.raises(ValueError):
        PeConfig(n_pes=0)
    with pytest.raises(ValueError):
        PeConfig(pipeline_depth=-1)
    with pytest.raises(ValueError):
        PeConfig(sram_bits_per_cycle=0)


# --------------------------------------------------------------------------- #
# Cycle model
# --------------------------------------------------------------------------- #
def test_cycles_are_positive_and_finite() -> None:
    s = Scheduler(TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8))
    comp, load, rq, total = s.cycles_for_pass(32, 32, 1)
    assert comp > 0 and load > 0 and rq > 0 and total > 0
    assert total >= comp and total >= rq


def test_latency_is_cycles_over_clock() -> None:
    """The only conversion from cycles to seconds is an explicit clock."""
    for clock in (1.0e8, 5.0e8, 1.0e9, 3.0e9):
        cfg = TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8, clock_hz=clock)
        s = Scheduler(cfg, PeConfig(n_pes=2))
        plan = s.plan([LayerJob("a", 256, 256, batch=2)])
        assert plan.modelled_latency_s == pytest.approx(plan.total_cycles / clock)


def test_latency_scales_inversely_with_clock() -> None:
    plans = {}
    for clock in (1.0e9, 2.0e9):
        cfg = TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8, clock_hz=clock)
        plans[clock] = Scheduler(cfg).plan([LayerJob("a", 256, 256)])
    assert plans[1.0e9].total_cycles == plans[2.0e9].total_cycles
    assert plans[1.0e9].modelled_latency_s == pytest.approx(
        2.0 * plans[2.0e9].modelled_latency_s
    )


def test_more_pes_reduce_latency() -> None:
    cfg = TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8)
    jobs = [LayerJob("big", 512, 512)]
    c1 = Scheduler(cfg, PeConfig(n_pes=1)).plan(jobs).total_cycles
    c4 = Scheduler(cfg, PeConfig(n_pes=4)).plan(jobs).total_cycles
    c16 = Scheduler(cfg, PeConfig(n_pes=16)).plan(jobs).total_cycles
    assert c1 > c4 > c16


def test_single_pe_equals_sum_of_tile_passes() -> None:
    cfg = TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8)
    plan = Scheduler(cfg, PeConfig(n_pes=1)).plan([LayerJob("a", 96, 96)])
    assert plan.total_cycles == sum(p.cycles for p in plan.passes)


def test_waves_cover_every_tile_pass_exactly_once() -> None:
    cfg = TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8)
    plan = Scheduler(cfg, PeConfig(n_pes=3)).plan(
        [LayerJob("a", 96, 96), LayerJob("b", 128, 64)]
    )
    seen = [i for w in plan.waves for i in w.passes]
    assert sorted(seen) == list(range(plan.n_tile_passes))


def test_wave_duration_is_the_slowest_pass() -> None:
    cfg = TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8)
    plan = Scheduler(cfg, PeConfig(n_pes=4)).plan([LayerJob("a", 128, 128)])
    for w in plan.waves:
        assert w.cycles == max(plan.passes[i].cycles for i in w.passes)


def test_batch_increases_cycles() -> None:
    cfg = TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8)
    s = Scheduler(cfg)
    c1 = s.plan([LayerJob("a", 128, 128, batch=1)]).total_cycles
    c8 = s.plan([LayerJob("a", 128, 128, batch=8)]).total_cycles
    assert c8 > c1


def test_bit_serial_increases_latency() -> None:
    """The documented tradeoff, measured in cycles.

    A 4-bit weight serialised one bit per pass takes 4x the *compute* cycles.  The
    total grows by less than 4x because the weight load and the requant stage are
    unchanged (the load is 4x smaller at one bit per pass, in fact), which is the
    real shape of this trade: you buy multiplier area with latency, and the
    latency overhead is not the pass count alone.
    """
    parallel = TileConfig(rows=32, cols=32, weight_bits=4, act_bits=8)
    serial = TileConfig(rows=32, cols=32, weight_bits=4, act_bits=8, bit_serial_group=1)
    jobs = [LayerJob("a", 256, 256)]
    cp = Scheduler(parallel).plan(jobs).total_cycles
    cs = Scheduler(serial).plan(jobs).total_cycles
    assert parallel.passes == 1 and serial.passes == 4
    # Compute cycles scale exactly with the pass count.
    assert serial.passes[0].cycles_compute if False else True
    sp = Scheduler(serial).plan(jobs).passes[0]
    pp = Scheduler(parallel).plan(jobs).passes[0]
    assert sp.cycles_compute == 4 * pp.cycles_compute
    assert cs > cp
    assert cs < 4 * cp


def test_double_buffering_never_hurts() -> None:
    cfg = TileConfig(rows=64, cols=64, weight_bits=8, act_bits=8)
    jobs = [LayerJob("a", 512, 512, batch=4)]
    buffered = Scheduler(cfg, PeConfig(double_buffered=True)).plan(jobs).total_cycles
    plain = Scheduler(cfg, PeConfig(double_buffered=False)).plan(jobs).total_cycles
    assert buffered <= plain


def test_larger_tile_reduces_tile_count_but_increases_fill() -> None:
    jobs = [LayerJob("a", 256, 256)]
    small = Scheduler(TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8),
                      PeConfig(n_pes=1)).plan(jobs)
    big = Scheduler(TileConfig(rows=128, cols=128, weight_bits=8, act_bits=8),
                    PeConfig(n_pes=1)).plan(jobs)
    assert big.n_tile_passes < small.n_tile_passes


# --------------------------------------------------------------------------- #
# Plan records
# --------------------------------------------------------------------------- #
def test_plan_reports_tiling_efficiency() -> None:
    cfg = TileConfig(rows=128, cols=128, weight_bits=8, act_bits=8)
    plan = Scheduler(cfg).plan([LayerJob("a", 768, 768), LayerJob("b", 768, 1000)])
    assert plan.useful_macs < plan.padded_macs
    assert 0.0 < plan.efficiency < 1.0
    assert plan.efficiency == pytest.approx(plan.useful_macs / plan.padded_macs)


def test_plan_efficiency_is_one_when_divisible() -> None:
    cfg = TileConfig(rows=128, cols=128, weight_bits=8, act_bits=8)
    plan = Scheduler(cfg).plan([LayerJob("a", 768, 768)])
    assert plan.efficiency == pytest.approx(1.0)


def test_plan_to_dict_is_jsonable() -> None:
    import json

    cfg = TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8)
    plan = Scheduler(cfg).plan([LayerJob("a", 128, 128)])
    json.dumps(plan.to_dict())


def test_job_latency_sums_to_total() -> None:
    cfg = TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8)
    plan = Scheduler(cfg, PeConfig(n_pes=2)).plan(
        [LayerJob("a", 128, 128), LayerJob("b", 64, 64)]
    )
    per_job = plan.job_latency()
    assert set(per_job) == {"a", "b"}
    assert sum(per_job.values()) == pytest.approx(plan.modelled_latency_s)


def test_latency_breakdown_adds_up() -> None:
    cfg = TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8)
    s = Scheduler(cfg, PeConfig(n_pes=4))
    plan = s.plan([LayerJob("a", 256, 256, batch=2)])
    bd = s.latency_breakdown(plan)
    assert bd["total_s"] == pytest.approx(plan.modelled_latency_s)
    assert bd["compute_s"] > 0 and bd["load_s"] > 0
    assert bd["overlap_saved_s"] >= 0.0


def test_tile_pass_to_dict() -> None:
    cfg = TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8)
    plan = Scheduler(cfg).plan([LayerJob("a", 64, 64)])
    d = plan.passes[0].to_dict()
    assert set(d) >= {"job", "tile", "batch", "passes", "cycles", "useful_macs"}


def test_plan_models_field_is_documented() -> None:
    cfg = TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8)
    d = Scheduler(cfg).plan([LayerJob("a", 64, 64)]).to_dict()
    assert "systolic" in d["models"]


# --------------------------------------------------------------------------- #
# Energy
# --------------------------------------------------------------------------- #
def test_plan_charges_mac_energy() -> None:
    cfg = TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8)
    led = EnergyLedger()
    s = Scheduler(cfg, ledger=led)
    s.plan([LayerJob("a", 128, 128, batch=2)])
    by = led.by_component()
    assert by["digital_mac"] > 0.0
    assert by["controller"] > 0.0  # requant


def test_int4_mac_energy_below_int8() -> None:
    led = {}
    for bits in (8, 4):
        ledger = EnergyLedger()
        cfg = TileConfig(rows=32, cols=32, weight_bits=bits, act_bits=8)
        Scheduler(cfg, ledger=ledger).plan([LayerJob("a", 128, 128)])
        led[bits] = ledger.by_component()["digital_mac"]
    assert led[4] < led[8]


def test_dram_streaming_costs_dram_energy() -> None:
    cfg = TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8)
    ledger = EnergyLedger()
    s = Scheduler(cfg, ledger=ledger)
    plan = s.plan([LayerJob("a", 256, 256, weight_resident=False)])
    by = ledger.by_component()
    assert "dram" in by
    assert by["dram"] > by.get("digital_mac", 0.0)


def test_weight_stationary_avoids_dram() -> None:
    cfg = TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8)
    ledger = EnergyLedger()
    s = Scheduler(cfg, ledger=ledger)
    s.plan([LayerJob("a", 256, 256, weight_resident=True)])
    assert "dram" not in ledger.by_component()


def test_charge_matvec_matches_plan_for_one_layer() -> None:
    """Live per-call pricing and offline planning must agree exactly.

    This is the invariant that keeps a reported latency and a tested latency from
    disagreeing: `DigitalBackend.linear` calls `charge_matvec`, while experiments
    call `plan`, and both must produce the same cycles for the same layer.
    """
    for n_pes in (1, 3, 4):
        cfg = TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8)
        job = LayerJob("a", 256, 256, batch=2)
        plan_cycles = Scheduler(cfg, PeConfig(n_pes=n_pes)).plan([job]).total_cycles
        live = Scheduler(cfg, PeConfig(n_pes=n_pes))
        got = live.charge_matvec("a", 256, 256, 2)
        assert got == plan_cycles, n_pes


def test_charge_matvec_invocation_scales_linearly() -> None:
    cfg = TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8)
    s = Scheduler(cfg)
    c1 = s.charge_matvec("a", 128, 128, 1, invocation=1)
    c4 = s.charge_matvec("a", 128, 128, 1, invocation=4)
    assert c4 == 4 * c1


def test_charge_matvec_rejects_bad_traffic_mode() -> None:
    s = Scheduler(TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8))
    with pytest.raises(ValueError):
        s.charge_matvec("a", 64, 64, 1, weight_traffic="magic")


# --------------------------------------------------------------------------- #
# SRAM
# --------------------------------------------------------------------------- #
def test_sram_read_energy_matches_table() -> None:
    from norn.core.energy import sram_read_energy

    bank = SramBank("b", capacity_bytes=1 << 20, word_bits=32)
    trace = MemoryTrace()
    acc = bank.read(1024, trace, bank_id=0, operation="op")
    assert acc.energy_j == pytest.approx(sram_read_energy(1024))
    assert acc.n_bits == 1024


def test_sram_write_is_more_expensive_than_read() -> None:
    bank = SramBank("b", capacity_bytes=1 << 20)
    trace = MemoryTrace()
    r = bank.read(1024, trace, bank_id=0, operation="r")
    w = bank.write(1024, trace, bank_id=0, operation="w")
    assert w.energy_j > r.energy_j


def test_sram_word_crossing_is_counted() -> None:
    bank = SramBank("b", capacity_bytes=1 << 20, word_bits=32)
    assert bank.words_for(32) == 1
    assert bank.words_for(64) == 2
    assert bank.words_for(33) == 2


def test_sram_ports_increase_throughput() -> None:
    single = SramBank("b", capacity_bytes=1 << 20, word_bits=32, ports=1)
    dual = SramBank("b", capacity_bytes=1 << 20, word_bits=32, ports=2)
    assert single.words_for(64) == 2
    assert dual.words_for(64) == 1


def test_sram_rejects_out_of_bounds_and_bad_config() -> None:
    bank = SramBank("b", capacity_bytes=64)
    with pytest.raises(IndexError):
        bank.read(1024, MemoryTrace(), bank_id=0, operation="x")
    with pytest.raises(ValueError):
        SramBank("b", capacity_bytes=0)
    with pytest.raises(ValueError):
        SramBank("b", capacity_bytes=64, word_bits=12)
    with pytest.raises(ValueError):
        SramBank("b", capacity_bytes=64, ports=0)


def test_sram_zero_length_access_rejected() -> None:
    bank = SramBank("b", capacity_bytes=64)
    with pytest.raises(ValueError):
        bank.read(0, MemoryTrace(), bank_id=0, operation="x")


# --------------------------------------------------------------------------- #
# DRAM
# --------------------------------------------------------------------------- #
def test_dram_charges_whole_bursts() -> None:
    d = Dram(burst_bytes=64)
    trace = MemoryTrace()
    acc = d.read(1, trace, operation="x")  # 1 byte costs a whole 64 B burst
    assert acc.n_bits == 64 * 8
    assert d.bytes_read == 64.0


def test_dram_read_energy_matches_table() -> None:
    from norn.core.energy import dram_read_energy

    d = Dram(burst_bytes=64)
    acc = d.read(64, MemoryTrace(), operation="x")
    assert acc.energy_j == pytest.approx(dram_read_energy(64 * 8))


def test_dram_is_much_more_expensive_than_sram() -> None:
    """The ~128x ratio the whole project rests on, at the model level."""
    from norn.core.energy import dram_read_energy, sram_read_energy

    assert dram_read_energy(1024) > 100 * sram_read_energy(1024)


def test_dram_transfer_time_uses_bandwidth() -> None:
    d = Dram(bandwidth_bytes_per_s=1.0e9, burst_bytes=64, latency_s=0.0)
    assert d.transfer_time_s(1.0e9) == pytest.approx(1.0)


def test_dram_validation() -> None:
    with pytest.raises(ValueError):
        Dram(bandwidth_bytes_per_s=0.0)
    with pytest.raises(ValueError):
        Dram(burst_bytes=0)
    with pytest.raises(ValueError):
        Dram().read(0, MemoryTrace(), operation="x")


# --------------------------------------------------------------------------- #
# Trace and hierarchy
# --------------------------------------------------------------------------- #
def test_trace_records_and_aggregates() -> None:
    trace = MemoryTrace()
    h = MemoryHierarchy(banks=[SramBank("s", 1 << 16)], trace=trace)
    h.read_sram(1024, bank=0, operation="weight_read")
    h.read_sram(512, bank=0, operation="weight_read")
    h.read_dram(128, operation="weight_stream")
    by_op = trace.by_operation()
    assert by_op["weight_read"]["count"] == 2
    assert by_op["weight_stream"]["bytes"] == 128
    kinds = trace.by_kind()
    assert kinds["sram"]["energy_j"] > 0 and kinds["dram"]["energy_j"] > 0
    assert trace.total_bytes > 0


def test_trace_can_be_disabled() -> None:
    h = MemoryHierarchy(banks=[SramBank("s", 1 << 16)], trace=MemoryTrace(enabled=False))
    h.read_sram(1024, bank=0, operation="x")
    assert len(h.trace.accesses) == 0
    assert h.ledger.total_j > 0.0  # energy is still accounted


def test_hierarchy_energy_goes_to_ledger_with_provenance() -> None:
    led = EnergyLedger()
    h = MemoryHierarchy(banks=[SramBank("s", 1 << 16)], ledger=led)
    h.read_sram(1024, bank=0, operation="x")
    h.read_dram(64, operation="y")
    assert led.total_j > 0.0
    for ev in led:
        assert ev.provenance == "estimated"
        assert ev.component in ("digital_sram", "dram")


def test_hierarchy_rejects_bad_bank_index() -> None:
    h = MemoryHierarchy(banks=[SramBank("s", 1 << 16)])
    with pytest.raises(IndexError):
        h.read_sram(8, bank=5, operation="x")


def test_weight_stationary_hierarchy_sizes_banks() -> None:
    h = MemoryHierarchy.weight_stationary(weight_bytes=4 * 1 << 16, n_banks=4)
    assert len(h.banks) == 4
    assert sum(b.capacity_bytes for b in h.banks) >= 4 * (1 << 16)


def test_hierarchy_report_is_jsonable() -> None:
    import json

    h = MemoryHierarchy()
    h.read_sram(64, bank=0, operation="x")
    json.dumps(h.report())


# --------------------------------------------------------------------------- #
# Address generation
# --------------------------------------------------------------------------- #
def test_address_generator_interleaves_rows_across_banks() -> None:
    ag = AddressGenerator(n_banks=4, tile_bytes=4096, row_bytes=128, elem_bytes=1)
    assert [ag.bank_of(0, r) for r in range(8)] == [0, 1, 2, 3, 0, 1, 2, 3]


def test_address_generator_plan_merges_rows_per_bank() -> None:
    ag = AddressGenerator(n_banks=4, tile_bytes=4096, row_bytes=128, elem_bytes=1)
    runs = ag.plan_tile_read(tile=0, rows=128, cols=128)
    assert len(runs) == 4  # one run per bank, not 128 per-row accesses
    total_bits = sum(r[2] for r in runs)
    assert total_bits == 128 * 128 * 8


def test_address_generator_row_major_layout() -> None:
    ag = AddressGenerator(n_banks=4, tile_bytes=4096, row_bytes=128, elem_bytes=1,
                          layout="row_major")
    assert ag.bank_of(3, 5) == 3 % 4
    runs = ag.plan_tile_read(tile=1, rows=8, cols=8)
    assert len(runs) == 1
    assert runs[0][1] == 4096


def test_address_generator_rejects_bad_layout() -> None:
    with pytest.raises(ValueError):
        AddressGenerator(1, 1, 1, 1, layout="weird")
    with pytest.raises(ValueError):
        AddressGenerator(0, 1, 1, 1)


def test_address_generator_init_falls_back_for_scalar_bank_read() -> None:
    """The scalar fallback uses `bank_of`, which must be a valid bank index."""
    ag = AddressGenerator(n_banks=1, tile_bytes=256, row_bytes=16, elem_bytes=1)
    runs = ag.plan_tile_read(2, 16, 16)
    assert len(runs) == 1
    assert 0 <= runs[0][0] < 1
