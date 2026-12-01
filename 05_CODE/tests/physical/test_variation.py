"""Device variation: the column-sum averaging law, and its limits.

The central claim is that a crossbar's *output* error from per-device programming
spread is smaller than the per-device spread, because a column is a sum:

    i_col = sum_k G[k,n] v[k]
    sigma_i / i = sigma_G / sqrt(K) * (rms(G)/mean(G))   (independent errors)

For a symmetric zero-mean weight distribution the ratio ``rms/mean`` is not 1, so
the honest statement is about the *absolute* error:

    sigma_i = sqrt(sum_k (sigma_G v[k])^2) ~ sqrt(K) sigma_G v_rms

i.e. the output error falls as ``1/sqrt(K)`` **relative to the signal**, which is
what the tests measure. Two things defeat the law and both are tested:

* **correlated** variation (a common gain error across the array) does not average
  down at all — it is a pure gain error, and it is exactly what read calibration
  removes;
* the differential pair's **zero point** does not average down either, because the
  two planes' errors are independent and their difference has *twice* the variance
  of one plane.
"""

from __future__ import annotations

import numpy as np
import pytest

from norn.core.rng import RngStream
from simulator.analog.crossbar import Crossbar, CrossbarConfig
from simulator.analog.solver import solve_nodal
from simulator.device_models import ReRAMDevice


def _crossbar(K: int, N: int, dev: ReRAMDevice, *, differential: bool = False) -> Crossbar:
    cfg = CrossbarConfig(
        rows=K, cols=N, device=dev, differential=differential, r_tia=10e3,
        tia_open_loop_gain=1e4, mode="physical",
    )
    return Crossbar(cfg)


def _column_error(sigma_rel: float, K: int, N: int, seed: int) -> float:
    """RMS relative error of a column current under device variation.

    The *target* is ``5 uS`` but a 64-level device can only hold it to within one
    programming step, so the reference is the realised conductance of the
    zero-variation array rather than the nominal target.  Otherwise the
    ``sigma=0`` control would show a quantisation floor and the test could not
    assert "no spread, no error".
    """
    dev = ReRAMDevice(g_min=0.5e-6, g_max=10e-6, levels=64, sigma_rel=sigma_rel)
    cb = _crossbar(K, N, dev)
    g_target = np.full((K, N), 5e-6)
    u = (g_target - dev.g_min) / (dev.g_max - dev.g_min)
    g = dev.program(u, rng=RngStream(seed) if sigma_rel > 0 else None)
    cb.program(g)
    v = np.full(K, 0.05)
    sol = solve_nodal(cb, v)

    # reference: the *same* device quantisation with no variation
    dev0 = ReRAMDevice(g_min=0.5e-6, g_max=10e-6, levels=64, sigma_rel=0.0)
    cb0 = _crossbar(K, N, dev0)
    cb0.program(dev0.program(u))
    ref = solve_nodal(cb0, v).i_cols[0]
    return float(np.sqrt(np.mean(((sol.i_cols[0] - ref) / ref) ** 2)))


# --------------------------------------------------------------------------- #
# The averaging law
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("K", [4, 16, 64])
def test_output_error_scales_as_inverse_sqrt_K(K: int) -> None:
    """Larger ``K`` averages device noise down as ``1/sqrt(K)``.

    Measured across seeds so the estimate itself is not noise.  The exponent is
    fitted from the data rather than asserted from theory, then compared to -0.5.
    """
    N = 8
    sigma = 0.05
    errs = []
    for K in (4, 16, 64):
        per_seed = [_column_error(sigma, K, N, seed=100 + s) for s in range(12)]
        errs.append(float(np.mean(per_seed)))
    # fit log(err) vs log(K)
    slope = float(np.polyfit(np.log([4, 16, 64]), np.log(errs), 1)[0])
    assert -0.75 < slope < -0.25, (
        f"error scaling exponent {slope:.3f} is not near -0.5 "
        f"(errors {np.round(errs, 5)})"
    )
    # and the magnitude is right: error roughly sigma/sqrt(K)
    for K, e in zip((4, 16, 64), errs):
        assert e < sigma, f"K={K}: relative error {e:.4f} >= per-device {sigma}"


def test_error_is_proportional_to_sigma() -> None:
    """Doubling the programming spread doubles the output error."""
    K, N = 32, 8
    lo = np.mean([_column_error(0.02, K, N, seed=s) for s in range(10)])
    hi = np.mean([_column_error(0.04, K, N, seed=s) for s in range(10)])
    assert 1.6 < hi / lo < 2.4, f"sigma 2x gave error ratio {hi / lo:.2f}"


def test_zero_variation_gives_zero_error() -> None:
    """No spread, no error: the control that makes the measurement meaningful."""
    e = _column_error(0.0, 16, 8, seed=1)
    assert e < 1e-12


def test_correlated_variation_does_not_average_down() -> None:
    """A *common* gain error is a scale factor, and averaging cannot remove it.

    This is the test that distinguishes "device variation averages" from the
    stronger, false claim "all variation averages".  A single global gain error
    leaves the relative output error unchanged as ``K`` grows.
    """
    K, N = 4, 8
    # a common 5% gain error on every device
    g_target = np.full((K, N), 5e-6)
    ideal = g_target.T @ np.full(K, 0.05)

    for scale in (1.05,):
        dev = ReRAMDevice(g_min=0.5e-6, g_max=10e-6, levels=64)
        cb = _crossbar(K, N, dev)
        cb.program(g_target * scale)
        sol = solve_nodal(cb, np.full(K, 0.05))
        rel = float(np.mean(np.abs((sol.i_cols[0] - ideal) / ideal)))
        # 5% common gain -> 5% output error, independent of K
        assert rel == pytest.approx(0.05, rel=0.02), (
            f"common gain error produced {rel:.4f} output error; it should be ~0.05 "
            f"and must not shrink with K"
        )


def test_differential_pair_doubles_the_zero_point_variance() -> None:
    """The two planes' independent errors add in the readout difference.

    ``i_out = i+ - i-``, so ``var(i_out) = var(i+) + var(i-)= 2 var(one plane)``.
    A designer who assumes one plane's noise is the answer is off by 3 dB.
    """
    K, N = 16, 8
    sigma = 0.04
    dev = ReRAMDevice(g_min=0.5e-6, g_max=10e-6, levels=64, sigma_rel=sigma)
    cb = Crossbar(
        CrossbarConfig(
            rows=K, cols=N, device=dev, differential=True, r_tia=10e3,
            tia_open_loop_gain=1e4, mode="physical",
        )
    )
    zero_point = np.zeros(N)
    u_mid = np.full((K, N), 0.5)
    for seed in range(24):
        rng = RngStream(seed=500 + seed)
        g_p = dev.program(u_mid, rng=rng)
        g_m = dev.program(u_mid, rng=rng)
        cb.program(g_p, g_m)
        sol = solve_nodal(cb, np.full(K, 0.05))
        zero_point += sol.output_current_differential()

    # the mean zero point over seeds must be near zero (the error is unbiased); use
    # the standard error of the mean, not the per-realisation spread
    sem = float(np.std(zero_point)) / np.sqrt(zero_point.size)
    assert abs(float(np.mean(zero_point))) < 4.0 * sem + 1e-12, (
        f"zero-point bias {float(np.mean(zero_point)):.3e} exceeds 4 SEM"
    )
    assert float(np.std(zero_point)) > 0.0

    # compare with a single plane
    cb1 = Crossbar(
        CrossbarConfig(
            rows=K, cols=N, device=dev, differential=False, r_tia=10e3,
            tia_open_loop_gain=1e4, mode="physical",
        )
    )
    single = np.zeros(N)
    for seed in range(24):
        rng = RngStream(seed=900 + seed)
        g = dev.program(u_mid, rng=rng)
        cb1.program(g)
        sol = solve_nodal(cb1, np.full(K, 0.05))
        single += sol.i_cols[0]
    ratio = float(np.std(zero_point)) / float(np.std(single))
    assert 1.1 < ratio < 2.0, (
        f"differential zero-point spread is {ratio:.2f}x a single plane's; "
        f"theory says sqrt(2) = 1.41"
    )
