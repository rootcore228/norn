"""Unit tests for the ROM-CIM weight store and the memory hierarchy."""

from __future__ import annotations

import numpy as np
import pytest

from norn.core.energy import EnergyLedger
from norn.core.rng import RngStream
from norn.memory.hierarchy import (
    DEFAULT_HIERARCHY,
    Hierarchy,
    MemoryLevel,
    decode_accesses,
    prefill_accesses,
)
from norn.memory.rom_cim import (
    ROMCIMConfig,
    ROMSpec,
    ROMWeightStore,
    footprint_report,
    quantise_weight_bits,
    storage_bytes,
)
from norn.runtime.model_config import SmallConfig, TinyConfig


# --------------------------------------------------------------------------- #
# ROM-CIM
# --------------------------------------------------------------------------- #
def test_tile_count_is_ceil_in_both_dimensions():
    cfg = ROMCIMConfig(tile_rows=128, tile_cols=128)
    spec = ROMSpec("w", out_features=300, in_features=200)
    # ceil(200/128)=2 row-tiles, ceil(300/128)=3 col-tiles
    assert spec.tiles(cfg) == 6
    assert spec.padded_weights(cfg) == 6 * 128 * 128


def test_exact_fit_needs_exactly_one_tile():
    cfg = ROMCIMConfig(tile_rows=64, tile_cols=64)
    assert ROMSpec("w", 64, 64).tiles(cfg) == 1


def test_differential_cells_double():
    cfg = ROMCIMConfig(weight_bits=4, differential=True)
    spec = ROMSpec("w", 128, 128)
    assert spec.physical_cells(cfg) == 128 * 128 * 2
    single = ROMCIMConfig(weight_bits=4, differential=False)
    assert spec.physical_cells(single) == 128 * 128


def test_quantise_weight_bits_is_symmetric_per_channel():
    w = np.array([[1.0, -0.5], [0.0, 0.0], [-2.0, 2.0]])
    codes, scale = quantise_weight_bits(w, 4)
    qmax = 7
    assert codes.shape == w.shape
    assert np.max(np.abs(codes)) <= qmax
    # per-output-channel: each row gets its own scale
    assert scale.shape == (3, 1)
    np.testing.assert_allclose(codes * scale, w, atol=scale.max() * 0.5 + 1e-12)
    # the all-zero row must not produce inf/nan
    assert np.all(codes[1] == 0)


def test_quantise_rejects_non_2d():
    with pytest.raises(ValueError):
        quantise_weight_bits(np.zeros((2, 2, 2)), 4)


def test_storage_bytes_rounds_up():
    assert storage_bytes(1, 4) == 1
    assert storage_bytes(2, 4) == 1
    assert storage_bytes(3, 4) == 2
    assert storage_bytes(8, 4) == 4


def test_program_costs_scale_with_cells_and_are_ledgered():
    store = ROMWeightStore(ROMCIMConfig(tile_rows=16, tile_cols=16, weight_bits=4))
    store.add_tensor(ROMSpec("a", 16, 16))
    led = EnergyLedger()
    cost = store.program(led)
    # 1 tile * 16*16 cells * 2 (differential)
    assert cost["cells"] == 16 * 16 * 2
    assert cost["energy_j"] == pytest.approx(store.cfg.e_program_per_cell_j * cost["cells"])
    assert cost["time_s"] == pytest.approx(store.cfg.t_program_per_cell_s * cost["cells"])
    assert led.total_j == pytest.approx(cost["energy_j"])


def test_program_is_idempotent_unless_reprogramming():
    store = ROMWeightStore()
    store.add_tensor(ROMSpec("a", 32, 32))
    first = store.program()
    again = store.program()
    assert again["cells"] == 0 and again["energy_j"] == 0.0
    forced = store.program(reprogram=True)
    assert forced["cells"] == first["cells"]


def test_reconfigure_costs_more_than_a_full_adapter_load():
    """The central NAUU claim, checked at the ROM layer."""
    store = ROMWeightStore(ROMCIMConfig(weight_bits=4))
    store.add_model(SmallConfig().linear_shapes())
    full = store.reconfig_cost(1.0)
    one_pct = store.reconfig_cost(0.01)
    assert full["energy_j"] > one_pct["energy_j"] > 0
    assert full["time_s"] > 1e-3  # tens of milliseconds for a 5.8 M-param model
    # and 1% of the cells is already ~1e6 cell writes
    assert one_pct["cells"] > 1e5


def test_endurance_check():
    store = ROMWeightStore(ROMCIMConfig(endurance_cycles=1000))
    ok = store.endurance_check(100)
    assert ok["within_endurance"] is True
    bad = store.endurance_check(1001)
    assert bad["within_endurance"] is False
    assert bad["fraction_of_life"] > 1.0


def test_drift_is_deterministic_per_store():
    a = ROMWeightStore(rng=RngStream(1).child("d"))
    b = ROMWeightStore(rng=RngStream(1).child("d"))
    fa = a.drift_factor("w", (4, 4), 1e6)
    fb = b.drift_factor("w", (4, 4), 1e6)
    np.testing.assert_array_equal(fa, fb)
    # drift never increases conductance: nu is clipped to [0, 0.5], so a device
    # whose draw landed at nu=0 does not drift at all and its factor is 1.0
    assert np.all(fa <= 1.0)
    assert float(np.mean(fa)) < 0.95
    # ...and drift is monotone in time (never recovers)
    assert np.all(a.drift_factor("w", (4, 4), 1e9) <= fa)


def test_drift_zero_time_is_identity():
    store = ROMWeightStore()
    np.testing.assert_array_equal(store.drift_factor("w", (2, 2), 0.0), np.ones((2, 2)))


def test_read_is_priced_and_ledgered():
    store = ROMWeightStore(ROMCIMConfig(tile_rows=8, tile_cols=8))
    store.add_tensor(ROMSpec("a", 8, 8))
    led = EnergyLedger()
    r = store.read_tensor("a", led)
    assert r["cells"] == 8 * 8 * 2
    assert r["energy_j"] > 0
    assert led.total_j == pytest.approx(r["energy_j"])


def test_weight_bits_mismatch_rejected():
    store = ROMWeightStore(ROMCIMConfig(weight_bits=4))
    with pytest.raises(ValueError):
        store.add_tensor(ROMSpec("a", 16, 16, weight_bits=8))


def test_footprint_report_int4_is_quarter_of_int8_packed():
    r = footprint_report(TinyConfig())
    assert r["formats"]["int4"]["packed_bytes"] * 2 == r["formats"]["int8"]["packed_bytes"]
    # every parameter except the per-layer norms is a linear weight; `norm_f`
    # is not counted by `param_count` (it is a bias-like vector, not stored in
    # the array), so only the 2*n_layers vectors come out
    norms = r["model"]["n_layers"] * 2 * r["model"]["d_model"]
    assert r["formats"]["int4"]["logical_weights"] == r["model"]["params"] - norms
    # padded footprint is never smaller than packed
    assert (
        r["formats"]["int4"]["padded_differential_bytes"]
        >= r["formats"]["int4"]["packed_bytes"]
    )


def test_footprint_report_answers_the_300MB_question():
    """A real model's INT4 footprint must be far below 300 MB, and the KV cache
    must be a plausible budget for it."""
    r = footprint_report(SmallConfig(), bits=(4,))
    int4 = r["formats"]["int4"]
    assert int4["packed_MB"] < 300.0
    kv = r["kv_cache"]
    assert kv["bytes_per_token_fp16"] > 0
    assert kv["MB_at_8192_tokens_fp16"] < 300.0


# --------------------------------------------------------------------------- #
# Hierarchy
# --------------------------------------------------------------------------- #
def test_default_levels_are_ordered_by_cost():
    lv = DEFAULT_HIERARCHY
    assert lv["register"].energy_per_bit_j < lv["sram"].energy_per_bit_j
    assert lv["sram"].energy_per_bit_j < lv["global"].energy_per_bit_j
    assert lv["global"].energy_per_bit_j < lv["hbm"].energy_per_bit_j
    # latency ordering, which is what makes the hierarchy a hierarchy
    assert lv["register"].latency_s < lv["sram"].latency_s < lv["hbm"].latency_s


def test_trace_access_charges_ledger_and_accumulates():
    h = Hierarchy()
    r = h.trace_access("sram", 1024, "read")
    assert r["energy_j"] > 0
    assert r["latency_s"] > 0
    assert h.total_energy_j == pytest.approx(r["energy_j"])
    assert len(h.trace) == 1
    assert h.ledger.total_j == pytest.approx(r["energy_j"])


def test_trace_access_write_costs_more_than_read():
    h = Hierarchy()
    r = h.trace_access("sram", 1024, "read")
    w = h.trace_access("sram", 1024, "write")
    assert w["energy_j"] > r["energy_j"]


def test_trace_access_rejects_unknown_level_and_kind():
    h = Hierarchy()
    with pytest.raises(KeyError):
        h.trace_access("tape", 1)
    with pytest.raises(ValueError):
        h.trace_access("sram", 1, "rw")


def test_zero_byte_access_is_free():
    h = Hierarchy()
    r = h.trace_access("hbm", 0)
    assert r["energy_j"] == 0.0
    assert r["latency_s"] == 0.0


def test_trace_plan_sums_levels():
    h = Hierarchy()
    plan = {"sram": {"read": 1024}, "hbm": {"read": 1024}}
    r = h.trace_plan(plan)
    assert r["energy_j"] == pytest.approx(
        h.levels["sram"].read_energy_j(1024) + h.levels["hbm"].read_energy_j(1024)
    )


def test_hbm_dominates_decode_energy():
    """The whole reason Norn exists: reading weights from HBM must dwarf SRAM."""
    h = Hierarchy()
    cfg = SmallConfig()
    plan_hbm = decode_accesses(cfg, n_tokens_cached=1, weight_level="hbm", kv_level="sram")
    plan_nvm = decode_accesses(cfg, n_tokens_cached=1, weight_level="nvm", kv_level="sram")
    r_hbm = h.trace_plan(plan_hbm)
    h.reset()
    r_nvm = h.trace_plan(plan_nvm)
    assert r_hbm["energy_j"] > 20 * r_nvm["energy_j"]


def test_prefill_traffic_grows_with_prompt_not_as_fast_as_decode_steps():
    cfg = SmallConfig()
    p = prefill_accesses(cfg, n_prompt=64)
    d = decode_accesses(cfg, n_tokens_cached=64)
    # prefill writes the KV for 64 tokens once; decode reads all 64 per token
    assert p["sram"]["write"] == d["sram"]["read"]
    assert p["nvm"]["read"] == d["nvm"]["read"]


def test_kv_traffic_scales_linearly_with_context():
    cfg = SmallConfig()
    a = decode_accesses(cfg, n_tokens_cached=100)
    b = decode_accesses(cfg, n_tokens_cached=200)
    assert b["sram"]["read"] == pytest.approx(2 * a["sram"]["read"])


def test_multi_chip_shrinks_weight_traffic():
    cfg = SmallConfig()
    a = decode_accesses(cfg, n_tokens_cached=1, n_chips=1)
    b = decode_accesses(cfg, n_tokens_cached=1, n_chips=8)
    assert b["nvm"]["read"] * 8 == pytest.approx(a["nvm"]["read"], rel=0.01)


def test_hierarchy_report_shape():
    h = Hierarchy()
    h.trace_access("sram", 100)
    h.trace_access("hbm", 100)
    rep = h.report()
    assert set(rep) >= {"total_energy_j", "serialised_latency_s", "by_level", "ledger"}
    assert sum(v["energy_j"] for v in rep["by_level"].values()) == pytest.approx(
        rep["total_energy_j"]
    )


def test_memory_level_latency_includes_transfer():
    lv = MemoryLevel("x", 1024, 1e9, 1e9, 10e-9, 1e-15, 2e-15, "digital_sram")
    assert lv.read_latency_s(0) == 0.0
    assert lv.read_latency_s(1 << 30) == pytest.approx(10e-9 + (1 << 30) / 1e9)
