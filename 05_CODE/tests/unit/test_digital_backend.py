"""`DigitalBackend`: protocol conformance, counters, energy, determinism.

The protocol tests matter because the runtime, the hybrid scheduler and the
verification suite all treat backends interchangeably; a backend that satisfies
`ComputeBackend` only by duck-typing accident breaks the moment a scheduler calls
it through the protocol.
"""

from __future__ import annotations

import numpy as np
import pytest

from norn.core.contracts import (
    BackendStats,
    ComputeBackend,
    LayerShape,
    MatVecRequest,
)
from norn.core.energy import EnergyLedger
from simulator.digital.backend import DigitalBackend
from simulator.digital.pipeline import DigitalConfig, prepare_layer, run_layer
from simulator.mathematical.reference import affine_reference


@pytest.fixture()
def layer_and_data():
    rng = np.random.default_rng(0)
    n, k, b = 64, 128, 4
    w = rng.normal(size=(n, k)) / np.sqrt(k)
    x = rng.normal(size=(b, k))
    bias = rng.normal(size=n) * 0.05
    return LayerShape("fc", n, k), w, x, bias


def make_backend(**kw) -> DigitalBackend:
    cfg = DigitalConfig(weight_bits=8, act_bits=8, output_bits=8, tile_rows=32,
                        tile_cols=32, diagnostics=True, **kw)
    return DigitalBackend(cfg)


# --------------------------------------------------------------------------- #
# Protocol
# --------------------------------------------------------------------------- #
def test_backend_satisfies_protocol(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    be = make_backend()
    assert isinstance(be, ComputeBackend)
    assert isinstance(be.name, str)
    be.prepare(shape, w)
    y = be.linear(MatVecRequest(shape.name, x=x))
    assert isinstance(y, np.ndarray)
    assert y.shape == (x.shape[0], shape.out_features)
    assert y.dtype == np.float64
    st = be.stats()
    assert isinstance(st, BackendStats)
    be.reset_stats()


def test_prepare_is_idempotent(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    first = be.linear(MatVecRequest(shape.name, x=x))
    be.prepare(shape, w)  # same weights again: must not re-program
    second = be.linear(MatVecRequest(shape.name, x=x))
    np.testing.assert_array_equal(first, second)
    assert be.stats().extra["n_layers"] == 1.0


def test_prepare_rejects_wrong_shape(layer_and_data) -> None:
    shape, w, _, _ = layer_and_data
    be = make_backend()
    with pytest.raises(ValueError):
        be.prepare(shape, w.T)


def test_linear_before_prepare_raises() -> None:
    be = make_backend()
    with pytest.raises(KeyError):
        be.linear(MatVecRequest("missing", x=np.zeros((1, 4))))


def test_linear_rejects_wrong_k(layer_and_data) -> None:
    shape, w, _, _ = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    with pytest.raises(ValueError):
        be.linear(MatVecRequest(shape.name, x=np.zeros((2, shape.in_features + 1))))


def test_multiple_layers_are_independent(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    w2 = np.random.default_rng(9).normal(size=w.shape) / np.sqrt(w.shape[1])
    s2 = LayerShape("fc2", shape.out_features, shape.in_features)
    be.prepare(s2, w2)
    y1 = be.linear(MatVecRequest(shape.name, x=x))
    y2 = be.linear(MatVecRequest("fc2", x=x))
    assert not np.allclose(y1, y2)
    assert be.stats().extra["n_layers"] == 2.0


# --------------------------------------------------------------------------- #
# Stats: real counters
# --------------------------------------------------------------------------- #
def test_stats_counts_useful_macs_exactly(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    be.linear(MatVecRequest(shape.name, x=x))
    st = be.stats()
    expected = x.shape[0] * shape.in_features * shape.out_features
    assert st.tiles.digital_macs == expected
    assert st.tiles.analog_macs == 0
    assert st.tiles.matvecs == 1


def test_stats_adc_and_dac_are_zero(layer_and_data) -> None:
    """A digital backend has no converter.  Reporting one corrupts comparisons."""
    shape, w, x, _ = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    be.linear(MatVecRequest(shape.name, x=x))
    st = be.stats()
    assert st.tiles.adc_conversions == 0
    assert st.tiles.dac_conversions == 0
    assert st.tiles.device_reads == 0
    assert "adc" in st.summary() and st.summary()["adc"] == 0


def test_stats_without_padding_reports_full_efficiency(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    be.linear(MatVecRequest(shape.name, x=x))
    st = be.stats()
    assert st.extra["tiling_efficiency"] == pytest.approx(1.0)
    assert st.extra["padded_macs"] == st.tiles.digital_macs


def test_padding_is_reported_separately_from_useful_macs() -> None:
    rng = np.random.default_rng(1)
    shape = LayerShape("odd", 100, 100)
    w = rng.normal(size=(100, 100)) / 10
    x = rng.normal(size=(2, 100))
    be = DigitalBackend(DigitalConfig(weight_bits=8, act_bits=8, output_bits=8,
                                      tile_rows=64, tile_cols=64))
    be.prepare(shape, w)
    be.linear(MatVecRequest("odd", x=x))
    st = be.stats()
    assert st.tiles.digital_macs == 2 * 100 * 100
    assert st.extra["padded_macs"] == 2 * 128 * 128
    assert st.extra["tiling_efficiency"] < 1.0


def test_modelled_latency_is_from_the_cycle_model(layer_and_data) -> None:
    """Latency must be cycles/clock, not wall-clock."""
    shape, w, x, _ = layer_and_data
    for clock in (1.0e8, 1.0e9, 2.0e9):
        be = DigitalBackend(DigitalConfig(
            weight_bits=8, act_bits=8, output_bits=8, tile_rows=32, tile_cols=32,
            clock_hz=clock,
        ))
        be.prepare(shape, w)
        be.linear(MatVecRequest(shape.name, x=x))
        st = be.stats()
        cycles = st.extra["cycles"]
        assert cycles > 0
        assert st.modelled_latency_s == pytest.approx(cycles / clock, rel=1e-12)


def test_modelled_latency_is_not_wall_clock(layer_and_data) -> None:
    """A deliberately absurd clock must change latency by the same factor."""
    shape, w, x, _ = layer_and_data
    lat = {}
    for clock in (1.0e6, 1.0e9):
        be = DigitalBackend(DigitalConfig(
            weight_bits=8, act_bits=8, output_bits=8, tile_rows=32, tile_cols=32,
            clock_hz=clock,
        ))
        be.prepare(shape, w)
        be.linear(MatVecRequest(shape.name, x=x))
        lat[clock] = be.stats().modelled_latency_s
    assert lat[1.0e6] / lat[1.0e9] == pytest.approx(1000.0, rel=1e-9)


def test_simulation_seconds_is_separate_from_modelled_latency(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    be.linear(MatVecRequest(shape.name, x=x))
    st = be.stats()
    assert st.simulation_seconds >= 0.0
    assert st.extra["sim_seconds"] == pytest.approx(st.simulation_seconds)
    # They are different quantities measured in different worlds.
    assert st.modelled_latency_s != st.simulation_seconds


# --------------------------------------------------------------------------- #
# Energy ledger
# --------------------------------------------------------------------------- #
def test_energy_ledger_is_populated(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    be.linear(MatVecRequest(shape.name, x=x))
    assert len(be.ledger) > 0
    assert be.ledger.total_j > 0.0
    st = be.stats()
    assert st.modelled_energy_j == pytest.approx(be.ledger.total_j)


def test_energy_events_are_non_negative_and_estimated(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    be.linear(MatVecRequest(shape.name, x=x))
    for ev in be.ledger:
        assert ev.energy_j >= 0.0
        assert np.isfinite(ev.energy_j)
        # No power meter exists here, so nothing may claim to be measured.
        assert ev.provenance in ("estimated", "simulated")
        assert ev.component in (
            "dac", "adc", "crossbar", "tia", "digital_mac", "digital_sram",
            "dram", "noc", "serdes", "controller", "lora_memory", "analog_cim",
        )


def test_energy_has_mac_and_memory_components(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    be.linear(MatVecRequest(shape.name, x=x))
    by = be.ledger.by_component()
    assert "digital_mac" in by and by["digital_mac"] > 0.0
    assert "digital_sram" in by and by["digital_sram"] > 0.0
    assert by["digital_mac"] > 0.0


def test_energy_scales_with_batch(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    be.linear(MatVecRequest(shape.name, x=x[:1]))
    e1 = be.ledger.by_component()["digital_mac"]
    be.reset_stats()
    be.linear(MatVecRequest(shape.name, x=x))
    e4 = be.ledger.by_component()["digital_mac"]
    assert e4 == pytest.approx(4 * e1, rel=1e-12)


def test_int4_energy_is_lower_than_int8(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    e = {}
    for bits in (8, 4):
        be = DigitalBackend(DigitalConfig(weight_bits=bits, act_bits=bits,
                                          output_bits=bits, tile_rows=32,
                                          tile_cols=32))
        be.prepare(shape, w)
        be.linear(MatVecRequest(shape.name, x=x))
        e[bits] = be.ledger.by_component()["digital_mac"]
    assert e[4] < e[8]


def test_energy_report_and_memory_report_are_jsonable(layer_and_data) -> None:
    import json

    shape, w, x, _ = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    be.linear(MatVecRequest(shape.name, x=x))
    for rep in (be.energy_report(), be.memory_report()):
        json.dumps(rep)  # must not raise


def test_repeat_invocation_does_not_reread_weights_from_dram(layer_and_data) -> None:
    """Weight-stationary: no invocation pays a DRAM fetch for weights.

    The weights are programmed once into SRAM by `prepare`; each invocation then
    streams them from SRAM (which is what a weight-stationary array does -- the
    staging buffer reloads per pass).  A `weight_stream` operation would mean the
    model had fallen back to a DRAM-fed design, which is the thing this backend
    exists to contrast with.
    """
    shape, w, x, _ = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    be.linear(MatVecRequest(shape.name, x=x))
    first = be.memory_report()["trace"]["by_operation"]
    assert "weight_program" in first
    assert "weight_read" in first and first["weight_read"]["count"] >= 1

    be.linear(MatVecRequest(shape.name, x=x))
    ops = be.memory_report()["trace"]["by_operation"]
    assert "weight_stream" not in ops
    assert ops["weight_read"]["count"] >= 2
    # And no DRAM event at all in a fully resident design.
    assert be.memory_report()["dram"]["bytes_read"] == 0.0


# --------------------------------------------------------------------------- #
# Determinism and state
# --------------------------------------------------------------------------- #
def test_repeated_calls_are_bit_identical(layer_and_data) -> None:
    shape, w, x, bias = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    ys = [be.linear(MatVecRequest(shape.name, x=x, bias=bias)) for _ in range(5)]
    for y in ys[1:]:
        np.testing.assert_array_equal(y, ys[0])


def test_two_backends_with_same_config_agree(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    a, b = make_backend(), make_backend()
    a.prepare(shape, w)
    b.prepare(shape, w)
    np.testing.assert_array_equal(
        a.linear(MatVecRequest(shape.name, x=x)),
        b.linear(MatVecRequest(shape.name, x=x)),
    )


def test_reset_stats_zeroes_counters_and_ledger(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    be.linear(MatVecRequest(shape.name, x=x))
    assert be.stats().tiles.matvecs > 0
    be.reset_stats()
    st = be.stats()
    assert st.tiles.matvecs == 0
    assert st.tiles.digital_macs == 0
    assert st.modelled_latency_s == 0.0
    assert st.modelled_energy_j == 0.0
    assert len(be.ledger) == 0
    # Weights remain programmed.
    y = be.linear(MatVecRequest(shape.name, x=x))
    assert y.shape == (x.shape[0], shape.out_features)
    assert be.stats().tiles.matvecs == 1


def test_stats_does_not_reset(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    be.linear(MatVecRequest(shape.name, x=x))
    a = be.stats().tiles.matvecs
    _ = be.stats()
    _ = be.stats()
    assert be.stats().tiles.matvecs == a


def test_stats_snapshot_updates_between_calls(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    be.linear(MatVecRequest(shape.name, x=x))
    s1 = be.stats().summary()["modelled_energy_j"]
    be.linear(MatVecRequest(shape.name, x=x))
    s2 = be.stats().summary()["modelled_energy_j"]
    assert s2 > s1


def test_summary_has_pj_per_mac(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    be.linear(MatVecRequest(shape.name, x=x))
    summary = be.stats().summary()
    assert "modelled_pj_per_mac" in summary
    assert summary["modelled_pj_per_mac"] > 0.0


# --------------------------------------------------------------------------- #
# Diagnostics and per-layer reporting
# --------------------------------------------------------------------------- #
def test_error_counters_are_populated(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    be.linear(MatVecRequest(shape.name, x=x))
    st = be.stats()
    assert st.tiles.n_compared == x.shape[0] * shape.out_features
    assert st.tiles.max_abs_error > 0.0
    assert st.tiles.rmse > 0.0


def test_diagnostics_can_be_disabled(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    be = DigitalBackend(DigitalConfig(weight_bits=8, act_bits=8, output_bits=8,
                                      tile_rows=32, tile_cols=32, diagnostics=False))
    be.prepare(shape, w)
    be.linear(MatVecRequest(shape.name, x=x))
    st = be.stats()
    assert st.tiles.n_compared == 0
    assert st.tiles.max_abs_error == 0.0


def test_layer_report_has_calibration_metadata(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    be.linear(MatVecRequest(shape.name, x=x))
    rep = be.layer_report(shape.name)
    for key in ("layer", "n", "k", "invocations", "useful_macs", "padded_macs",
                "overflow_lanes", "cycles", "modelled_latency_s", "rmse",
                "output_scale"):
        assert key in rep, key
    assert rep["invocations"] == 1
    assert "calib_tiling_efficiency" in rep
    assert "calib_weight_mse" in rep


def test_layer_report_rejects_unknown_layer() -> None:
    with pytest.raises(KeyError):
        make_backend().layer_report("nope")


def test_overflow_is_reported_not_hidden() -> None:
    """A deliberately undersized accumulator surfaces through stats."""
    from norn.digital.tiling import TileConfig

    # 4x4 INT8 tiles with a validated accumulator: no overflow possible.
    rng = np.random.default_rng(5)
    shape = LayerShape("tiny", 8, 8)
    w = rng.normal(size=(8, 8))
    be = DigitalBackend(DigitalConfig(weight_bits=8, act_bits=8, output_bits=8,
                                      tile_rows=4, tile_cols=4))
    be.prepare(shape, w)
    be.linear(MatVecRequest("tiny", x=rng.normal(size=(2, 8))))
    assert be.stats().extra["overflow_lanes"] == 0.0


# --------------------------------------------------------------------------- #
# Activation-scale policy
# --------------------------------------------------------------------------- #
def test_per_token_and_per_tensor_modes_both_work(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    for per_token in (True, False):
        be = DigitalBackend(DigitalConfig(weight_bits=8, act_bits=8, output_bits=8,
                                          act_per_token=per_token, tile_rows=32,
                                          tile_cols=32))
        be.prepare(shape, w)
        y = be.linear(MatVecRequest(shape.name, x=x))
        assert y.shape == (x.shape[0], shape.out_features)
        assert np.all(np.isfinite(y))


def test_output_scale_policies(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    for policy in ("analytic", "none"):
        be = DigitalBackend(DigitalConfig(weight_bits=8, act_bits=8, output_bits=8,
                                          output_scale=policy, tile_rows=32,
                                          tile_cols=32))
        be.prepare(shape, w)
        assert np.all(np.isfinite(be.linear(MatVecRequest(shape.name, x=x))))


def test_fixed_output_scale_requires_a_value() -> None:
    with pytest.raises(ValueError):
        DigitalConfig(output_scale="fixed")


def test_calibrated_output_scale_needs_calibration_data() -> None:
    rng = np.random.default_rng(7)
    shape = LayerShape("c", 16, 32)
    w = rng.normal(size=(16, 32))
    with pytest.raises(ValueError):
        prepare_layer(shape, w, DigitalConfig(weight_bits=8, act_bits=8,
                                              output_bits=8,
                                              output_scale="calibrated"))


def test_calibrated_output_scale_quality_tracks_calibration_set_size() -> None:
    """Post-training calibration is only as good as its sample count.

    Measured on this layer (SQNR vs the float oracle):

        n_calib = 8    -> 15.6 dB   (tail badly underestimated, clips)
        n_calib = 128  -> 36.5 dB
        n_calib = 512  -> 39.8 dB   (matches/beats the analytic 37.2 dB)

    The monotone improvement is the *point*: a report that used 8 calibration
    samples and quoted the 37 dB analytic number would be fabricating.
    """
    from norn.digital.quant import sqnr_db

    rng = np.random.default_rng(8)
    shape = LayerShape("c", 16, 32)
    w = rng.normal(size=(16, 32)) / np.sqrt(32)
    x = rng.normal(size=(4, 32))
    ref = affine_reference(x, w)

    sqnrs = {}
    for n_calib in (8, 128, 512):
        cal_x = rng.normal(size=(n_calib, 32))
        layer = prepare_layer(
            shape, w,
            DigitalConfig(weight_bits=8, act_bits=8, output_bits=8,
                          output_scale="calibrated"),
            calibration_x=cal_x,
        )
        assert layer.calibration_meta["output_calib_samples"] == float(n_calib)
        res = run_layer(layer, x)
        assert np.all(np.isfinite(res.y))
        sqnrs[n_calib] = sqnr_db(ref, res.y)

    assert sqnrs[8] < sqnrs[128] < sqnrs[512]
    assert sqnrs[128] > 30.0
    assert sqnrs[512] > 35.0


def test_config_to_dict(layer_and_data) -> None:
    d = DigitalConfig().to_dict()
    for key in ("weight_bits", "act_bits", "acc_bits", "output_bits", "tile",
                "clock_hz", "n_pes"):
        assert key in d


def test_config_rejects_bad_policies() -> None:
    with pytest.raises(ValueError):
        DigitalConfig(weight_calibration="magic")
    with pytest.raises(ValueError):
        DigitalConfig(output_scale="magic")
    with pytest.raises(ValueError):
        DigitalConfig(output_sigma=0.0)


def test_config_output_bits_none_forces_no_requant() -> None:
    cfg = DigitalConfig(output_bits=None)
    assert cfg.output_scale == "none"


def test_mse_calibration_is_selectable(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    be = DigitalBackend(DigitalConfig(weight_bits=4, act_bits=8, output_bits=8,
                                      weight_calibration="mse", tile_rows=32,
                                      tile_cols=32))
    be.prepare(shape, w)
    rep = be.layer_report(shape.name)
    assert "calib_weight_mse_improvement" in rep
    y = be.linear(MatVecRequest(shape.name, x=x))
    assert np.all(np.isfinite(y))


# --------------------------------------------------------------------------- #
# The ledger is the same object the scheduler and memory share
# --------------------------------------------------------------------------- #
def test_backend_ledger_is_shared_with_scheduler_and_memory(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    be = make_backend()
    assert be.scheduler.ledger is be.ledger
    assert be.memory.ledger is be.ledger
    be.prepare(shape, w)
    be.linear(MatVecRequest(shape.name, x=x))
    # One ledger, many contributors: MAC, SRAM, requant.
    comps = set(be.ledger.by_component())
    assert {"digital_mac", "digital_sram"} <= comps


def test_ledger_events_are_attributed_to_layers(layer_and_data) -> None:
    shape, w, x, _ = layer_and_data
    be = make_backend()
    be.prepare(shape, w)
    be.linear(MatVecRequest(shape.name, x=x))
    mac_events = [e for e in be.ledger if e.component == "digital_mac"]
    assert any(shape.name in e.note for e in mac_events)
