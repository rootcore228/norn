"""Phase-2 agent C: prove the analog path is actually invoked.

The claim under test is narrow and mechanical: **the float64 and digital
backends never call the nodal solver; the analog and hybrid backends always do,
the number of calls equals ``batch x sum(ceil(K/r) * ceil(N/c))``, and every
analog code path dies if the solver is removed.**

These tests deliberately do *not* assert accuracy.  An accuracy claim belongs in
`experiments/phase2/c/raw_data/perplexity.json`; a routing claim belongs here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "phase2" / "c"))

from norn.core.contracts import LayerShape, MatVecRequest  # noqa: E402
from norn.runtime.model_config import TransformerConfig  # noqa: E402
from norn.runtime.transformer import TinyTransformer  # noqa: E402
from simulator.analog import backend as analog_backend_module  # noqa: E402
from simulator.analog import solver as analog_solver_module  # noqa: E402
from simulator.analog.backend import AnalogBackend, AnalogConfig  # noqa: E402

from backend_probe import (  # noqa: E402  (added to sys.path above)
    broken_solver,
    count_solves,
    predicted_solves,
)

REFERENCE = "reference"
DIGITAL = "digital"


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def toy_config() -> TransformerConfig:
    """A small geometry: cheap to solve, same shape algebra as the real model."""
    return TransformerConfig(
        vocab_size=64,
        d_model=16,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        d_ff=32,
        max_seq_len=16,
        norm="rmsnorm",
        activation="silu",
        tie_embeddings=True,
    ).validate()


@pytest.fixture(scope="module")
def toy_model(toy_config):
    return TinyTransformer(toy_config, seed=20261113)


def _shapes(cfg):
    return cfg.linear_shapes()


# --------------------------------------------------------------------------- #
# 1. Solve counting is the evidence
# --------------------------------------------------------------------------- #
def test_reference_backend_never_touches_the_solver(toy_model):
    from simulator.mathematical.reference import ReferenceBackend

    be = ReferenceBackend()
    with count_solves() as c:
        toy_model.attach_backend(be)
        assert c.n_calls == 0, "reference prepare must not solve a network"
        toy_model.forward([1, 2, 3])
    assert c.n_calls == 0
    st = be.stats()
    assert st.tiles.adc_conversions == 0
    assert st.tiles.analog_macs == 0


def test_digital_backend_never_touches_the_solver(toy_model):
    from simulator.digital.backend import DigitalBackend
    from simulator.digital.pipeline import DigitalConfig

    be = DigitalBackend(DigitalConfig(weight_bits=8, act_bits=8, output_bits=8))
    with count_solves() as c:
        toy_model.attach_backend(be)
        toy_model.forward([1, 2, 3])
    assert c.n_calls == 0
    st = be.stats()
    # No analog domain exists here, so reporting converters would be a lie.
    assert st.tiles.adc_conversions == 0
    assert st.tiles.dac_conversions == 0
    assert st.tiles.digital_macs > 0


def test_analog_backend_solve_count_matches_the_prediction(toy_model, toy_config):
    cfg = AnalogConfig()
    be = AnalogBackend(cfg)
    shapes = _shapes(toy_config)
    pred1 = predicted_solves(
        toy_config, shapes, batch=1, tile_rows=cfg.tile_rows, tile_cols=cfg.tile_cols
    )
    pred2 = predicted_solves(
        toy_config, shapes, batch=2, tile_rows=cfg.tile_rows, tile_cols=cfg.tile_cols
    )

    with count_solves() as c:
        toy_model.attach_backend(be)
        assert c.n_calls > 0, "prepare must program tiles and measure zero points"
        c.reset_counts()
        toy_model.forward([7])
        assert c.n_calls == pred1["total"], (
            f"{c.n_calls} solves, predicted {pred1['total']}"
        )
        c.reset_counts()
        toy_model.forward([7, 11])
        assert c.n_calls == pred2["total"]
        # Two tokens cost exactly twice as much: the physics is time-multiplexed.
        assert pred2["total"] == 2 * pred1["total"]


def test_analog_solve_shapes_are_the_tile_geometry(toy_model):
    cfg = AnalogConfig()
    be = AnalogBackend(cfg)
    with count_solves() as c:
        toy_model.attach_backend(be)
        c.reset_counts()
        toy_model.forward([1])
    assert c.shapes, "no solves recorded"
    for rows, cols, planes in c.shapes:
        assert rows <= cfg.tile_rows
        assert cols <= cfg.tile_cols
        assert planes == 2, "a differential pair is two device planes"


def test_analog_stats_and_patch_agree(toy_model):
    """The backend's own counter must agree with the patched solver."""
    from simulator.analog.backend import AnalogConfig as AC

    be = AnalogBackend(AC())
    with count_solves() as c:
        toy_model.attach_backend(be)
        c.reset_counts()
        toy_model.forward([1, 2])
    st = be.stats()
    assert int(st.extra["nodal_solves"]) == c.n_calls
    assert st.tiles.adc_conversions > 0
    assert st.tiles.dac_conversions > 0
    assert st.tiles.matvecs == len(_shapes(toy_model.config))


# --------------------------------------------------------------------------- #
# 2. Negative control
# --------------------------------------------------------------------------- #
def test_analog_forward_fails_without_the_solver(toy_model):
    be = AnalogBackend(AnalogConfig())
    toy_model.attach_backend(be)
    with pytest.raises(RuntimeError, match="NEGATIVE CONTROL"):
        with broken_solver():
            toy_model.forward([1])
    # The patch is restored on exit, so the model still works.
    assert np.all(np.isfinite(toy_model.forward([1])))


def test_analog_prepare_fails_without_the_solver():
    be = AnalogBackend(AnalogConfig())
    sh = LayerShape("neg", 16, 16)
    w = np.random.default_rng(0).normal(0.0, 0.05, (16, 16))
    with pytest.raises(RuntimeError, match="NEGATIVE CONTROL"):
        with broken_solver():
            be.prepare(sh, w)


def test_reference_backend_survives_the_negative_control(toy_model):
    """A matmul backend must NOT die when the solver is removed.

    This is the discriminating half of the control: if the reference backend
    also raised, the trap would be measuring something else.
    """
    from simulator.mathematical.reference import ReferenceBackend

    be = ReferenceBackend()
    toy_model.attach_backend(be)
    with broken_solver():
        lg = toy_model.forward([1, 2])
    assert np.all(np.isfinite(lg))


def test_solver_patch_is_undone_after_context_manager():
    real_solver = analog_solver_module.solve_nodal
    real_binding = analog_backend_module.solve_nodal
    with count_solves():
        assert analog_solver_module.solve_nodal is not real_solver
        assert analog_backend_module.solve_nodal is not real_binding
    assert analog_solver_module.solve_nodal is real_solver
    assert analog_backend_module.solve_nodal is real_binding

    with pytest.raises(RuntimeError):
        with broken_solver():
            analog_backend_module.solve_nodal(None, None)
    assert analog_solver_module.solve_nodal is real_solver


# --------------------------------------------------------------------------- #
# 3. Hybrid: both paths must fire
# --------------------------------------------------------------------------- #
def test_hybrid_invokes_both_domains(toy_model, toy_config):
    from simulator.digital.backend import DigitalBackend
    from simulator.digital.pipeline import DigitalConfig
    from simulator.hybrid.backend import HybridBackend
    from simulator.hybrid.scheduler import make_plan

    analog = AnalogBackend(AnalogConfig())
    digital = DigitalBackend(DigitalConfig(), name="digital")
    plan = make_plan(_shapes(toy_config), "accuracy")
    hyb = HybridBackend(analog, digital, plan)

    pred = predicted_solves(
        toy_config,
        [s for s in _shapes(toy_config) if plan.placements[s.name].is_analog],
        batch=3,
        tile_rows=analog.config.tile_rows,
        tile_cols=analog.config.tile_cols,
    )
    assert pred["total"] > 0, "the accuracy policy must place something analog"

    with count_solves() as c:
        toy_model.attach_backend(hyb)
        c.reset_counts()
        toy_model.forward([1, 2, 3])
    assert c.n_calls == pred["total"]

    dstats = digital.stats()
    assert dstats.extra["invocations"] > 0, "digital half never ran"
    assert dstats.tiles.digital_macs > 0
    assert analog.stats().tiles.analog_macs > 0
    merged = hyb.stats()
    assert merged.tiles.analog_macs > 0
    assert merged.tiles.digital_macs > 0
    assert hyb.crossing.n_crossings >= 2, "analog<->digital boundaries were not charged"


def test_hybrid_policy_puts_ffn_analog_and_attention_digital(toy_config):
    from simulator.hybrid.scheduler import make_plan

    plan = make_plan(_shapes(toy_config), "accuracy")
    for name, p in plan.placements.items():
        role = name.split(".")[-1]
        if role in ("gate", "up", "down"):
            assert p.is_analog, f"{name} should be analog under 'accuracy'"
        else:
            assert not p.is_analog, f"{name} should be digital under 'accuracy'"


def test_hybrid_with_dead_solver_fails():
    """The hybrid must not fall back to the digital half when analog breaks."""
    from simulator.digital.backend import DigitalBackend
    from simulator.digital.pipeline import DigitalConfig
    from simulator.hybrid.backend import HybridBackend
    from simulator.hybrid.scheduler import make_plan

    cfg = TransformerConfig(
        vocab_size=32, d_model=8, n_layers=1, n_heads=2, n_kv_heads=1,
        d_ff=16, max_seq_len=8,
    ).validate()
    model = TinyTransformer(cfg, seed=1)
    analog = AnalogBackend(AnalogConfig())
    digital = DigitalBackend(DigitalConfig(), name="digital")
    hyb = HybridBackend(analog, digital, make_plan(cfg.linear_shapes(), "accuracy"))
    model.attach_backend(hyb)
    with pytest.raises(RuntimeError, match="NEGATIVE CONTROL"):
        with broken_solver():
            model.forward([1])


# --------------------------------------------------------------------------- #
# 4. The saved evidence file agrees with the assertions
# --------------------------------------------------------------------------- #
def test_saved_backend_proof_is_consistent():
    import json

    p = ROOT / "experiments" / "phase2" / "c" / "raw_data" / "backend_proof.json"
    if not p.exists():
        pytest.skip("run experiments/phase2/c/run_backend_proof.py first")
    d = json.loads(p.read_text())
    runs = d["runs"]
    assert runs["reference"]["solves_during_forward"] == 0
    assert runs["digital"]["solves_during_forward"] == 0
    assert runs["analog"]["solves_one_token"] > 0
    assert runs["analog"]["match_one_token"]
    assert runs["analog"]["match_two_tokens"]
    assert runs["analog"]["scales_with_tokens"]
    assert runs["hybrid"]["solves_during_forward"] > 0
    assert runs["hybrid"]["digital_path_invocations"] > 0
    assert runs["negative_control"]["cases"]["forward_on_prepared_model"]["raised"]
    assert runs["negative_control"]["cases"]["prepare_with_dead_solver"]["raised"]
    assert d["verdict"] == "PASS"
    # Every check must be self-describing: name, verdict, and the numbers.
    assert d["checks"], "checks list is empty"
    for c in d["checks"]:
        assert set(c) == {"name", "passed", "detail"}
        assert c["passed"] is True
        assert c["detail"]
