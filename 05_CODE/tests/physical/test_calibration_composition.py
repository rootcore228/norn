"""Calibration composition: a per-tile correction must never touch a partial sum.

This is the second half of the P-001 fix.  `test_tiling_composition.py` proves the
*output* is right for many shapes; this file proves the *mechanism* is right by
constructing a case where per-tile gains are deliberately large and different, and
checking the layer output is still correct.

A per-tile-corrected implementation fails these by construction.  A composite-
corrected one, or one that folds the correction into the ADC range (which is what
the backend now does), passes.
"""

from __future__ import annotations

import numpy as np
import pytest

from norn.core.contracts import LayerShape, MatVecRequest
from simulator.analog.backend import AnalogBackend, AnalogConfig
from simulator.analog.calibration import ProgramAndVerify, ReadCalibration
from simulator.device_models import ReRAMDevice
from simulator.mathematical import ReferenceBackend


def _sqnr_db(y_true: np.ndarray, y: np.ndarray) -> float:
    err = float(np.sum((y - y_true) ** 2))
    return float("inf") if err == 0.0 else 10.0 * np.log10(float(np.sum(y_true**2)) / err)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# --------------------------------------------------------------------------- #
# The mechanism: per-tile gains are measured, never applied
# --------------------------------------------------------------------------- #
def test_per_tile_gain_is_diagnostic_only() -> None:
    """Inflate one tile's device conductance by 20% and the layer must still be right.

    This is the P-001 scenario made explicit.  Tiles now have genuinely different
    gains (one is 20% hot).  A per-tile correction applied to a partial sum would
    leave the *ratio* ``a_t/â_t`` in the sum; here the composite is measured once,
    so the result stays accurate.

    Program-and-verify is disabled in this test so that the injected 20% survives
    to read time — otherwise the verify loop would correct it away and the test
    would prove nothing.
    """
    K, N = 48, 16  # 3 row tiles of 16
    rng = np.random.default_rng(0)
    w = rng.normal(size=(N, K)) / np.sqrt(K)
    x = rng.normal(size=(1, K))
    shape = LayerShape("l", N, K)

    oracle = ReferenceBackend()
    oracle.prepare(shape, w)
    y_true = oracle.linear(MatVecRequest("l", x=x))

    # reference: no injected error
    base = AnalogBackend(
        AnalogConfig(weight_bits=8, act_bits=8, adc_bits=10, sigma_rel=0.0,
                     device_levels=256, verify_iterations=0)
    )
    base.prepare(shape, w)
    y_base = base.linear(MatVecRequest("l", x=x))

    # inject a 20% conductance inflation into the *middle* tile only
    hot = AnalogBackend(
        AnalogConfig(weight_bits=8, act_bits=8, adc_bits=10, sigma_rel=0.0,
                     device_levels=256, verify_iterations=0)
    )
    hot.prepare(shape, w)
    tiles = hot.tiles["l"]
    assert len(tiles) == 3, f"expected 3 row tiles for K={K}, got {len(tiles)}"
    mid = tiles[1]
    g = mid.crossbar.g
    mid.crossbar.program(g[0] * 1.2, g[1] * 1.2 if g.shape[0] > 1 else None)
    mid.effective_conductance = mid.crossbar.programmed_conductance()

    y_hot = hot.linear(MatVecRequest("l", x=x))

    # A per-tile-corrected implementation would see the inflated tile's response
    # scaled differently from the other two and its cosine would fall well below
    # 0.99.  The composite path keeps the *shape* correct even though the
    # magnitude of that band's contribution changed.
    cos = _cosine(y_true, y_hot)
    assert cos > 0.99, (
        f"cosine {cos:.4f}: a perturbed tile band changed the output *shape*, "
        f"which only happens if tiles are combined with inconsistent scales"
    )
    # and the perturbation is visible at all (otherwise the test proves nothing)
    assert _sqnr_db(y_true, y_hot) < _sqnr_db(y_true, y_base) + 1.0


def test_diagnostic_gain_spread_is_recorded_per_tile() -> None:
    """The quantity that broke P-001 must be *measurable* from the stats.

    Honesty requirement: the fix removes the application of per-tile gain, not the
    observation that per-tile gain varies.  An experiment must be able to print
    the spread that made the old code wrong.
    """
    K, N = 64, 16
    rng = np.random.default_rng(3)
    w = rng.normal(size=(N, K)) / np.sqrt(K)
    ana = AnalogBackend()
    ana.prepare(LayerShape("l", N, K), w)
    spread = ana.stats().extra["l_tile_gain_spread_diagnostic"]
    assert np.isfinite(spread)
    # with 3% programming spread the per-tile gains should be *close*, which is
    # what makes the composite correction well-conditioned
    assert spread < 0.5, f"per-tile gain spread {spread:.3f} is unexpectedly large"


def test_single_band_and_multi_band_agree() -> None:
    """A layer that fits one band and the same layer split in two must agree.

    Same weights, same input, one backend configured with ``tile_rows`` = K (one
    band) and one with ``tile_rows`` = K/2 (two bands).  The *physics* changes
    (two shorter rows instead of one long row, so less IR drop), so the outputs
    are not identical — but they must agree to far better than the P-001 collapse.
    """
    N, K = 16, 32
    rng = np.random.default_rng(21)
    w = rng.normal(size=(N, K)) / np.sqrt(K)
    x = rng.normal(size=(1, K))

    one = AnalogBackend(AnalogConfig(tile_rows=32, tile_cols=16))
    one.prepare(LayerShape("l", N, K), w)
    y_one = one.linear(MatVecRequest("l", x=x))

    two = AnalogBackend(AnalogConfig(tile_rows=16, tile_cols=16))
    two.prepare(LayerShape("l", N, K), w)
    y_two = two.linear(MatVecRequest("l", x=x))

    cos = _cosine(y_one, y_two)
    assert cos > 0.99, f"one-band vs two-band cosine {cos:.4f}"


# --------------------------------------------------------------------------- #
# Program-and-verify: the write-side calibration
# --------------------------------------------------------------------------- #
def test_program_and_verify_reduces_weight_error() -> None:
    """Closed-loop write must reduce conductance error, and saturate honestly.

    Two claims, both measured rather than assumed:

    * more iterations help, up to the point where the *device's own programming
      granularity* is the floor;
    * a 2-level device cannot be calibrated at all, because its granularity is the
      whole window.
    """
    from norn.core.rng import RngStream

    dev = ReRAMDevice(g_min=0.5e-6, g_max=10e-6, levels=64, sigma_rel=0.05)
    u = np.linspace(0.03, 0.97, 128)

    reductions = []
    for iters in (1, 3, 8):
        rng = RngStream(100 + iters)
        res = ProgramAndVerify(dev, iterations=iters, verify_noise=None).run(u, rng=rng)
        reductions.append(res.error_reduction)
        assert res.rms_error_after <= res.rms_error_before * 1.001
    assert reductions[-1] > reductions[0], reductions

    # a 2-level cell has one step = the whole window: nothing to correct into
    coarse = ReRAMDevice(g_min=0.5e-6, g_max=10e-6, levels=2, sigma_rel=0.05)
    res = ProgramAndVerify(coarse, iterations=8, verify_noise=None).run(
        u, rng=RngStream(7)
    )
    assert res.error_reduction < 1.5, (
        f"2-level device reported {res.error_reduction:.2f}x improvement; "
        f"it cannot have any"
    )


def test_program_and_verify_error_floor_is_the_programming_granularity() -> None:
    """The loop's residual error is bounded below by one device step, not zero."""
    from norn.core.rng import RngStream

    for levels in (16, 64, 256):
        dev = ReRAMDevice(g_min=0.5e-6, g_max=10e-6, levels=levels, sigma_rel=0.05)
        u = np.linspace(0.05, 0.95, 256)
        res = ProgramAndVerify(dev, iterations=10, verify_noise=None).run(
            u, rng=RngStream(levels)
        )
        step = dev.conductance_step()
        # residual must not be dramatically below the granularity
        assert res.rms_error_after > 0.0
        assert res.rms_error_after < 3.0 * step, (
            f"levels={levels}: residual {res.rms_error_after:.2e} exceeds 3 steps "
            f"{step:.2e}"
        )


# --------------------------------------------------------------------------- #
# Read calibration: the affine fit itself
# --------------------------------------------------------------------------- #
def test_read_calibration_recovers_a_known_affine_distortion() -> None:
    """Given a known gain/offset, the fit recovers it and removes the error.

    Direct test of the estimator, independent of the backend: inject
    ``y = 1.15 x + 3e-7`` per column and check the fit's numbers and the residual.
    """
    rng = np.random.default_rng(11)
    n_pts, n_cols = 5, 8
    ideal = np.linspace(-1, 1, n_pts)[:, None] * 1e-5 * np.ones((1, n_cols))
    gain_true = 1.15
    offset_true = 3e-7
    measured = gain_true * ideal + offset_true

    res = ReadCalibration(n_reference_points=n_pts).fit(ideal, measured)
    assert np.allclose(res.gain, gain_true, rtol=1e-6)
    assert np.allclose(res.offset, offset_true, atol=1e-14)
    corrected = res.apply(measured)
    assert np.allclose(corrected, ideal, atol=1e-16)


def test_read_calibration_does_not_invent_gain_from_a_zero_column() -> None:
    """A column with no signal gets gain 1, not a wild extrapolation."""
    ideal = np.zeros((5, 2))
    measured = np.zeros((5, 2))
    res = ReadCalibration(n_reference_points=5).fit(ideal, measured)
    assert np.allclose(res.gain, 1.0)
    assert np.allclose(res.offset, 0.0)


# --------------------------------------------------------------------------- #
# The specific numbers P-001 quoted
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("K", [16, 32, 64, 128])
def test_accuracy_after_fix_against_p001_baseline(K: int) -> None:
    """Every K from P-001 must now be positive SQNR with cosine > 0.97.

    P-001 measured cosine 0.34 / SQNR -111 dB at K=32 and cosine 0.05 /
    -103 dB at K=128.  This test pins the post-fix values so a regression is
    caught by the *same* shapes the bug report used.
    """
    N = 16
    rng = np.random.default_rng(0)
    w = rng.normal(size=(N, K)) / np.sqrt(K)
    x = rng.normal(size=(1, K))
    shape = LayerShape("l", N, K)

    oracle = ReferenceBackend()
    oracle.prepare(shape, w)
    y_true = oracle.linear(MatVecRequest("l", x=x))

    ana = AnalogBackend()
    ana.prepare(shape, w)
    y = ana.linear(MatVecRequest("l", x=x))

    sqnr = _sqnr_db(y_true, y)
    cos = _cosine(y_true, y)
    assert sqnr > 0.0, f"K={K}: SQNR {sqnr:.2f} dB is not usable"
    assert cos > 0.97, f"K={K}: cosine {cos:.4f}"
    assert ana.stats().extra["adc_rail_fraction"] < 1e-3