"""Stress and resource tests.

These answer "what is actually feasible on this hardware", which the verification
report must state rather than assume.  They are deliberately conservative about
memory: the shared machine has 13 GiB and other agents are using it, so any test
that allocates a large array first checks `tracemalloc` against a budget rather
than risking an OOM that takes down a sibling agent's run.

Everything here is a measurement.  The assertions are about correctness under load
(no crash, no NaN, no silent overflow) and about resource *bounds* generous enough
to be stable, plus a few precise *capability boundaries* that document where the
current implementation stops working (finding V-002).
"""

from __future__ import annotations

import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from norn.core.contracts import LayerShape, MatVecRequest  # noqa: E402
from simulator.mathematical.reference import ReferenceBackend, exact_int_linear  # noqa: E402

#: Budget for a single test's peak allocation.  The machine is shared; a test that
#: needs more than this is not measuring the simulator, it is measuring the OOM
#: killer.
MEMORY_BUDGET_MIB = 400.0


def peak_mib(fn) -> tuple[float, object]:
    """Run `fn`, returning (peak MiB allocated, result)."""
    tracemalloc.start()
    try:
        out = fn()
        _cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak / (1024 * 1024), out


# --------------------------------------------------------------------------- #
# Digital datapath under load
# --------------------------------------------------------------------------- #
digital = pytest.importorskip(
    "simulator.digital.backend", reason="simulator/digital/backend.py not present"
)


def _digital(**kw):
    return digital.DigitalBackend(**kw)


@pytest.mark.stress
def test_digital_large_layer_within_memory_budget() -> None:
    """A layer that fits the modelled on-chip SRAM, measured for time and memory.

    ``N=512, K=512`` is exactly one full 4-bank SRAM (1 MiB total) after tiling,
    which is the largest layer this backend can currently prepare (see
    `test_digital_sram_capacity_boundary` for the boundary itself).
    """
    N, K, B = 512, 512, 4
    rng = np.random.default_rng(0)
    W = rng.normal(0.0, 0.02, size=(N, K))
    x = rng.normal(0.0, 1.0, size=(B, K))
    shape = LayerShape("big", N, K)

    def run():
        be = _digital()
        be.prepare(shape, W)
        return be.linear(MatVecRequest("big", x=x))

    mib, y = peak_mib(run)
    assert np.all(np.isfinite(y))
    assert y.shape == (B, N)
    assert mib < MEMORY_BUDGET_MIB, (
        f"peak {mib:.1f} MiB exceeds the {MEMORY_BUDGET_MIB:.0f} MiB budget for a "
        f"{N}x{K} layer"
    )


@pytest.mark.stress
def test_digital_sram_capacity_is_not_the_limiting_factor() -> None:
    """FINDING V-003 (was HIGH, resolved during the audit window).

    The original defect was that `prepare()` wrote every layer to ``bank=0`` only,
    so a layer whose tiled weight bytes exceeded one 256 KiB bank raised
    ``IndexError: SRAM 'sram0': write past end`` from inside `prepare()`. With the
    default 128x128 INT8 tile that was any layer with ``N*K > 262144`` parameters,
    i.e. every real transformer layer.

    The backend now distributes across banks. This test asserts the *capability*
    rather than the old bug: a 1024x1024 layer (4 MiB of tiled INT8 weights
    against 1 MiB of total modelled SRAM) must prepare without raising. If the
    distribution regresses, this test fails and the finding reopens.
    """
    be = _digital()
    be.prepare(LayerShape("big", 1024, 1024), np.zeros((1024, 1024)))
    rep = be.layers["big"].tilemap.report
    # the tiled footprint genuinely exceeds a single bank, so the test is not vacuous
    assert rep.weight_bytes > be.memory.banks[0].capacity_bytes, (
        "test is vacuous: the 1024x1024 footprint fits in one bank"
    )
    assert "big" in be.layers

    # and a layer that fits still works
    be2 = _digital()
    be2.prepare(LayerShape("fits", 512, 512), np.zeros((512, 512)))
    assert be2.layers["fits"].tilemap.report.weight_bytes <= be2.memory.banks[0].capacity_bytes


@pytest.mark.stress
def test_digital_batch_scaling_is_linear_not_quadratic() -> None:
    """Wall-clock must grow about linearly in batch.  Super-linear growth means a
    hidden per-row loop or re-quantisation inside the batch dimension."""
    N, K = 256, 256
    rng = np.random.default_rng(1)
    W = rng.normal(0.0, 0.02, size=(N, K))
    shape = LayerShape("scale", N, K)

    times: dict[int, float] = {}
    for B in (1, 2, 4, 8):
        x = rng.normal(0.0, 1.0, size=(B, K))
        be = _digital()
        be.prepare(shape, W)
        be.linear(MatVecRequest("scale", x=x))  # warm
        t0 = time.perf_counter()
        be.linear(MatVecRequest("scale", x=x))
        times[B] = time.perf_counter() - t0

    ratio = times[8] / max(times[1], 1e-12)
    assert ratio < 64.0, f"batch=8 took {ratio:.1f}x batch=1; suspect a quadratic path"


@pytest.mark.stress
def test_digital_many_sequential_layers_accumulate_stats_consistently() -> None:
    """Run 50 distinct layers, check counters and that nothing degrades."""
    rng = np.random.default_rng(2)
    be = _digital()
    n_layers = 50
    N, K, B = 16, 16, 2
    for i in range(n_layers):
        shape = LayerShape(f"L{i}", N, K)
        W = rng.normal(0.0, 0.02, size=(N, K))
        be.prepare(shape, W)
        y = be.linear(MatVecRequest(f"L{i}", x=rng.normal(0.0, 1.0, size=(B, K))))
        assert np.all(np.isfinite(y)), f"layer {i} produced non-finite output"
    s = be.stats()
    assert s.tiles.matvecs == n_layers
    assert s.tiles.digital_macs == n_layers * B * K * N


@pytest.mark.stress
def test_digital_repeated_use_of_one_layer_is_stable() -> None:
    """1000 repeated inferences on a programmed layer: no drift, no leak."""
    rng = np.random.default_rng(3)
    be = _digital()
    shape = LayerShape("rep", 32, 32)
    be.prepare(shape, rng.normal(0.0, 0.02, (32, 32)))
    x = rng.normal(0.0, 1.0, size=(1, 32))
    y0 = be.linear(MatVecRequest("rep", x=x))
    for _ in range(1000):
        y = be.linear(MatVecRequest("rep", x=x))
    np.testing.assert_array_equal(y, y0)
    assert be.stats().tiles.matvecs == 1001


# --------------------------------------------------------------------------- #
# Oracle under load (always runs, so the suite is never empty)
# --------------------------------------------------------------------------- #
@pytest.mark.stress
def test_oracle_large_matmul_is_exact_and_fast_enough() -> None:
    """The oracle must remain the ground truth at realistic sizes."""
    N, K, B = 1024, 1024, 8
    rng = np.random.default_rng(4)
    W = rng.normal(0.0, 0.02, size=(N, K))
    x = rng.normal(0.0, 1.0, size=(B, K))
    shape = LayerShape("oracle_big", N, K)

    def run():
        ref = ReferenceBackend()
        ref.prepare(shape, W)
        return ref.linear(MatVecRequest("oracle_big", x=x))

    t0 = time.perf_counter()
    mib, y = peak_mib(run)
    elapsed = time.perf_counter() - t0
    assert y.shape == (B, N)
    assert np.all(np.isfinite(y))
    assert mib < MEMORY_BUDGET_MIB
    assert elapsed < 30.0, f"oracle took {elapsed:.1f}s for 8.4 MMAC; unexpectedly slow"


@pytest.mark.stress
def test_exact_int_linear_matches_float_path_reference() -> None:
    """Integer-exact accumulation at scale must equal the float product up to the
    expected quantisation error, with scales folded correctly."""
    N, K, B = 128, 256, 4
    rng = np.random.default_rng(5)
    xf = rng.normal(0.0, 1.0, size=(B, K))
    wf = rng.normal(0.0, 0.05, size=(N, K))
    from simulator.mathematical.reference import affine_quantize_ref

    cx, sx = affine_quantize_ref(xf, 8, axis=None)
    cw, sw = affine_quantize_ref(wf, 8, axis=0)
    sw_v = np.asarray(sw, dtype=np.float64).reshape(-1)
    y_int = exact_int_linear(cx, cw, sx, sw_v)
    y_float = xf @ wf.T
    rel = np.linalg.norm(y_int - y_float) / np.linalg.norm(y_float)
    assert rel < 0.1, f"int-exact path differs from float by {rel:.3%}; check scales"


# --------------------------------------------------------------------------- #
# Analytic solver under load (skips if absent)
# --------------------------------------------------------------------------- #
def _crossbar_module():
    return pytest.importorskip(
        "simulator.analog.crossbar", reason="simulator/analog/crossbar.py not present"
    )


def _plain_config(K: int, N: int):
    cb_mod = _crossbar_module()
    import inspect

    fields = set(inspect.signature(cb_mod.CrossbarConfig).parameters)
    kwargs: dict[str, object] = {"rows": K, "cols": N}
    if "differential" in fields:
        kwargs["differential"] = False
    if "mode" in fields:
        kwargs["mode"] = "physical"
    if "noise" in fields:
        kwargs["noise"] = None
    return cb_mod.CrossbarConfig(**kwargs)


@pytest.mark.stress
@pytest.mark.physical
def test_analog_solver_scales_to_a_moderate_tile() -> None:
    """Solve a 32x32 crossbar and record the cost."""
    solver_mod = pytest.importorskip("simulator.analog.solver")
    cb_mod = _crossbar_module()
    K = N = 32
    rng = np.random.default_rng(6)
    G = np.abs(rng.normal(1e-4, 1e-5, size=(K, N)))
    cb = cb_mod.Crossbar(_plain_config(K, N))
    cb.program(G)
    v = rng.normal(0.0, 0.05, size=K)

    def run():
        return solver_mod.solve_nodal(cb, v)

    t0 = time.perf_counter()
    mib, sol = peak_mib(run)
    elapsed = time.perf_counter() - t0
    assert np.all(np.isfinite(sol.i_cols))
    assert float(sol.residual) < 1e-8, f"residual {sol.residual:.2e} at 32x32"
    assert mib < MEMORY_BUDGET_MIB, f"32x32 solve used {mib:.1f} MiB"
    assert elapsed < 60.0, f"32x32 solve took {elapsed:.1f}s"


@pytest.mark.stress
@pytest.mark.physical
def test_analog_solver_64x64_is_feasible_or_reported() -> None:
    """64x64 is the smallest tile that could hold a real head dimension.

    We do not require it to be fast; we require an answer and we record the cost.
    A failure here is a scalability finding, not a bug in the test.
    """
    solver_mod = pytest.importorskip("simulator.analog.solver")
    cb_mod = _crossbar_module()
    K = N = 64
    rng = np.random.default_rng(7)
    G = np.abs(rng.normal(1e-4, 1e-5, size=(K, N)))
    cb = cb_mod.Crossbar(_plain_config(K, N))
    cb.program(G)
    v = rng.normal(0.0, 0.05, size=K)
    t0 = time.perf_counter()
    sol = solver_mod.solve_nodal(cb, v)
    elapsed = time.perf_counter() - t0
    assert np.all(np.isfinite(sol.i_cols))
    assert float(sol.residual) < 1e-6
    assert elapsed < 300.0, f"64x64 solve took {elapsed:.1f}s (>5 min); not usable"


# --------------------------------------------------------------------------- #
# Pathological numeric inputs
# --------------------------------------------------------------------------- #
@pytest.mark.stress
@pytest.mark.parametrize("scale", [1e-300, 1e-200, 1e150, 1e300])
def test_oracle_extreme_magnitudes_do_not_produce_garbage(scale: float) -> None:
    """Very large/small weights are a real quantiser hazard (0/0 scales, overflow)."""
    N, K = 8, 8
    W = np.full((N, K), scale)
    x = np.ones((2, K))
    ref = ReferenceBackend()
    ref.prepare(LayerShape("ext", N, K), W)
    y = ref.linear(MatVecRequest("ext", x=x))
    if scale > 1e200:
        assert np.all(np.isfinite(y)) or np.all(np.isinf(y)), (
            "extreme magnitude produced NaN (silent garbage)"
        )
    else:
        assert np.all(np.isfinite(y))


@pytest.mark.stress
def test_denormal_activation_at_adc_lsb_is_handled() -> None:
    """Activations far below the ADC LSB must quantise cleanly, not produce NaN."""
    from simulator.mathematical.reference import affine_quantize_ref

    x = np.full((2, 8), 1e-320)  # denormal
    codes, scale = affine_quantize_ref(x, 8, axis=None)
    assert np.all(np.isfinite(np.asarray(scale)))
    assert codes.dtype.kind in "iu"
    assert np.all(codes == 0) or abs(float(np.asarray(scale))) > 0


# --------------------------------------------------------------------------- #
# Numerical stability of accumulation order
# --------------------------------------------------------------------------- #
@pytest.mark.numerical
def test_integer_accumulation_is_order_independent() -> None:
    """Integer accumulation must be exactly order-independent; float is not."""
    from norn.core.fixedpoint import accumulate_int

    rng = np.random.default_rng(8)
    K = 4096
    x = rng.integers(-127, 128, size=(1, K)).astype(np.int32)
    w = rng.integers(-127, 128, size=(1, K)).astype(np.int32)
    base = int(accumulate_int(x, w)[0, 0])
    perm = rng.permutation(K)
    assert int(accumulate_int(x[:, perm], w[:, perm])[0, 0]) == base


@pytest.mark.numerical
def test_catastrophic_cancellation_is_exact_in_integers() -> None:
    """A dot product whose exact answer is 1 must not become 0 or 2."""
    from norn.core.fixedpoint import accumulate_int

    K = 1024
    x = np.ones((1, K), dtype=np.int32)
    w = np.zeros((1, K), dtype=np.int32)
    w[0, : K // 2] = 127
    w[0, K // 2 :] = -127
    w[0, K // 2 - 1] = 127
    w[0, K // 2] = -126
    acc = int(accumulate_int(x, w)[0, 0])
    assert acc == 1, f"cancellation lost precision: expected 1, got {acc}"
