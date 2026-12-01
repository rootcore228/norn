"""Tests for the placement policy and the hybrid backend."""

from __future__ import annotations

import numpy as np
import pytest

from norn.core.contracts import LayerShape, MatVecRequest
from norn.core.energy import EnergyLedger
from norn.runtime.model_config import TinyConfig
from simulator.hybrid.backend import HybridBackend, HybridConfig
from simulator.hybrid.scheduler import (
    ANALOG,
    DIGITAL,
    POLICIES,
    SPLIT,
    make_plan,
)
from simulator.mathematical.reference import ReferenceBackend


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #
def test_accuracy_policy_puts_only_ffn_on_the_crossbar():
    cfg = TinyConfig()
    plan = make_plan(cfg.linear_shapes(), "accuracy")
    for name in plan.analog_layers:
        assert name.split(".")[-1] in ("gate", "up", "down"), name
    for name in plan.digital_layers:
        role = name.split(".")[-1]
        assert role in ("q_proj", "k_proj", "v_proj", "o_proj", "lm_head"), name


def test_energy_policy_puts_everything_on_the_crossbar():
    cfg = TinyConfig()
    plan = make_plan(cfg.linear_shapes(), "energy")
    assert plan.digital_layers == []
    assert plan.analog_fraction() == pytest.approx(1.0)


def test_every_layer_gets_exactly_one_placement_and_a_rationale():
    cfg = TinyConfig()
    shapes = cfg.linear_shapes()
    for policy in POLICIES:
        plan = make_plan(shapes, policy)
        assert set(plan.placements) == {s.name for s in shapes}
        for p in plan.placements.values():
            assert p.backend in (ANALOG, DIGITAL, SPLIT)
            assert p.rationale, f"{p.layer} has no rationale"
            assert p.macs == p.out_features * p.in_features


def test_analog_mac_fraction_is_between_zero_and_one():
    cfg = TinyConfig()
    for policy in POLICIES:
        plan = make_plan(cfg.linear_shapes(), policy)
        f = plan.analog_fraction()
        assert 0.0 <= f <= 1.0
        assert plan.analog_macs() + plan.digital_macs() == plan.total_macs()


def test_ffn_share_of_macs_and_the_lm_head_effect():
    """The architectural fact behind the accuracy policy's cost.

    Per block, with d_ff = 3*d_model and GQA 2:1, the FFN is 3/4 of the linear
    MACs.  Across the whole model it drops to 9/16 because ``lm_head`` is
    ``vocab_size*d_model`` and is itself precision-critical.  That is the
    quantitative reason the accuracy policy only covers ~56% of the MACs: the
    output projection and the lm_head stay digital, and they are big.
    """
    cfg = TinyConfig()
    plan = make_plan(cfg.linear_shapes(), "accuracy")
    frac = plan.analog_fraction()
    assert frac == pytest.approx(0.5625, abs=1e-9)
    # per block the FFN really is 3/4 of the linear MACs
    block = [s for s in cfg.linear_shapes() if s.name.startswith("h0.")]
    ffn = sum(s.macs for s in block if s.name.split(".")[-1] in ("gate", "up", "down"))
    assert ffn / sum(s.macs for s in block) == pytest.approx(0.75)


def test_wide_layers_are_split_not_dropped():
    cfg = TinyConfig()
    plan = make_plan(cfg.linear_shapes(), "energy", analog_dim=32)
    assert any(p.backend == SPLIT for p in plan.placements.values())
    assert any("tile" in n for n in plan.notes)


def test_overrides_beat_the_policy():
    cfg = TinyConfig()
    plan = make_plan(
        cfg.linear_shapes(), "accuracy", analog_layers={"h0.q_proj"}, digital_layers={"h0.gate"}
    )
    assert plan.placements["h0.q_proj"].is_analog
    assert not plan.placements["h0.gate"].is_analog


def test_conflicting_overrides_rejected():
    cfg = TinyConfig()
    with pytest.raises(ValueError):
        make_plan(cfg.linear_shapes(), "accuracy", analog_layers={"h0.gate"}, digital_layers={"h0.gate"})


def test_unknown_policy_rejected():
    with pytest.raises(ValueError):
        make_plan(TinyConfig().linear_shapes(), "vibes")


def test_plan_serialises():
    cfg = TinyConfig()
    d = make_plan(cfg.linear_shapes(), "accuracy").to_dict()
    assert d["policy"] == "accuracy"
    assert "placements" in d and "notes" in d
    assert len(d["placements"]) == len(cfg.linear_shapes())


# --------------------------------------------------------------------------- #
# Backend
# --------------------------------------------------------------------------- #
def _backend(policy="accuracy"):
    cfg = TinyConfig()
    plan = make_plan(cfg.linear_shapes(), policy)
    be = HybridBackend(ReferenceBackend(name="analog-ref"), ReferenceBackend(name="digital-ref"), plan)
    for sh in cfg.linear_shapes():
        w = np.random.default_rng(hash(sh.name) % 2**31).normal(size=(sh.out_features, sh.in_features))
        be.prepare(sh, w)
    return cfg, be


def test_hybrid_requires_both_backends_injected():
    with pytest.raises(ValueError):
        HybridBackend(None, ReferenceBackend())


def test_hybrid_matches_reference_numerically():
    """If both sub-backends are exact, the hybrid must be exact too."""
    cfg, be = _backend()
    ref = ReferenceBackend()
    for sh in cfg.linear_shapes():
        rng = np.random.default_rng(hash(sh.name) % 2**31)
        w = rng.normal(size=(sh.out_features, sh.in_features))
        ref.prepare(sh, w)
    x = np.random.default_rng(7).normal(size=(3, cfg.d_model))
    yh = be.linear(MatVecRequest("h0.gate", x=x))
    yr = ref.linear(MatVecRequest("h0.gate", x=x))
    np.testing.assert_allclose(yh, yr, rtol=1e-13, atol=1e-13)


def test_hybrid_stats_merge_both_domains():
    cfg, be = _backend()
    x = np.random.default_rng(1).normal(size=(2, cfg.d_model))
    # one analog layer and one digital layer
    be.linear(MatVecRequest("h0.gate", x=x))
    be.linear(MatVecRequest("h0.q_proj", x=x))
    st = be.stats()
    assert st.backend == "hybrid"
    assert st.tiles.analog_macs > 0
    assert st.tiles.digital_macs > 0
    assert st.extra["policy"] == "accuracy"
    assert st.extra["analog_mac_fraction"] == pytest.approx(be.plan.analog_fraction())


def test_domain_crossing_is_charged_between_domains_only():
    cfg, be = _backend()
    x = np.random.default_rng(2).normal(size=(2, cfg.d_model))

    be.begin_step()
    be.linear(MatVecRequest("h0.gate", x=x))  # analog
    n_after_analog = be.crossing.n_crossings
    assert n_after_analog == 0  # first layer has no predecessor

    be.linear(MatVecRequest("h0.q_proj", x=x))  # analog -> digital
    assert be.crossing.n_crossings == 1
    assert be.crossing.n_adc == 2 * cfg.d_model
    assert be.crossing.sram_bytes_written == 2 * cfg.d_model * 1

    be.linear(MatVecRequest("h0.o_proj", x=x))  # digital -> digital: free
    assert be.crossing.n_crossings == 1

    be.linear(MatVecRequest("h0.up", x=x))  # digital -> analog
    assert be.crossing.n_crossings == 2
    assert be.crossing.n_dac == 2 * cfg.d_model


def test_crossing_charges_the_ledger():
    cfg, be = _backend()
    x = np.random.default_rng(3).normal(size=(1, cfg.d_model))
    be.begin_step()
    be.linear(MatVecRequest("h0.gate", x=x))
    be.linear(MatVecRequest("h0.q_proj", x=x))
    assert be.crossing.energy_j > 0
    assert be.ledger.total_j == pytest.approx(be.crossing.energy_j)
    comps = set(be.ledger.by_component())
    assert {"adc", "digital_sram", "noc"} <= comps


def test_begin_step_resets_boundary_tracking():
    cfg, be = _backend()
    x = np.random.default_rng(4).normal(size=(1, cfg.d_model))
    be.begin_step()
    be.linear(MatVecRequest("h0.gate", x=x))
    be.linear(MatVecRequest("h0.q_proj", x=x))
    assert be.crossing.n_crossings == 1
    be.begin_step()
    be.linear(MatVecRequest("h0.gate", x=x))
    assert be.crossing.n_crossings == 1  # not a new crossing


def test_unknown_layer_raises():
    cfg, be = _backend()
    x = np.zeros((1, cfg.d_model))
    with pytest.raises(KeyError):
        be.linear(MatVecRequest("nonexistent", x=x))
    with pytest.raises(KeyError):
        be.prepare(LayerShape("nonexistent", 4, 4), np.zeros((4, 4)))


def test_reset_stats_clears_everything():
    cfg, be = _backend()
    x = np.random.default_rng(5).normal(size=(1, cfg.d_model))
    be.linear(MatVecRequest("h0.gate", x=x))
    be.reset_stats()
    st = be.stats()
    assert st.tiles.matvecs == 0
    assert be.crossing.n_crossings == 0


def test_energy_policy_has_fewer_crossings_than_accuracy_policy():
    cfg = TinyConfig()
    results = {}
    for policy in ("accuracy", "energy"):
        plan = make_plan(cfg.linear_shapes(), policy)
        be = HybridBackend(ReferenceBackend(), ReferenceBackend(), plan)
        for sh in cfg.linear_shapes():
            be.prepare(sh, np.random.default_rng(0).normal(size=(sh.out_features, sh.in_features)))
        be.begin_step()
        for sh in cfg.linear_shapes():
            x = np.random.default_rng(6).normal(size=(1, sh.in_features))
            be.linear(MatVecRequest(sh.name, x=x))
        results[policy] = be.crossing
    # all-analog has NO crossings at all; the mixed policy pays for each switch
    assert results["energy"].n_crossings == 0
    assert results["accuracy"].n_crossings > 0


def test_hybrid_runs_a_real_transformer_forward():
    """End-to-end: the hybrid backend must drive a full model forward pass."""
    from norn.runtime.transformer import TinyTransformer

    cfg = TinyConfig(vocab_size=512, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64)
    model = TinyTransformer(cfg, seed=3)
    plan = make_plan(cfg.linear_shapes(), "accuracy")
    be = HybridBackend(ReferenceBackend(), ReferenceBackend(), plan)
    model.attach_backend(be)
    logits = model.forward([1, 2, 3, 4])
    assert logits.shape == (4, cfg.vocab_size)
    assert np.all(np.isfinite(logits))
    st = be.stats()
    assert st.tiles.matvecs == cfg.n_layers * 7 + 1
    assert st.tiles.analog_macs > 0 and st.tiles.digital_macs > 0


def test_hybrid_config_validation():
    with pytest.raises(ValueError):
        HybridConfig(adc_bits=1).validate()
    with pytest.raises(ValueError):
        HybridConfig(dac_bits=20).validate()
    with pytest.raises(ValueError):
        HybridConfig(analog_dim=0).validate()
