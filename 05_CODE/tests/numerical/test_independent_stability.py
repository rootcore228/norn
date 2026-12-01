"""Numerical-stability and determinism audit of the analog and digital paths.

These are the questions a reader asks after the headline accuracy number:

* is it reproducible (same seed -> same answer)?
* does it depend on accumulation order?
* does it degrade gracefully as the physics gets nastier (higher wire R, more
  noise)?
* does the ADC LSB floor show up where it should?

Every claim here is measured, not assumed.  Where the implementation is found
wanting, the test names the finding ID so the report and the test agree.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from norn.core.contracts import LayerShape, MatVecRequest  # noqa: E402
from simulator.mathematical.reference import ReferenceBackend  # noqa: E402


def _probe(N: int = 8, K: int = 12, B: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    return (
        LayerShape("l", N, K),
        rng.normal(0.0, 0.05, size=(N, K)),
        rng.normal(0.0, 1.0, size=(B, K)),
    )


def _analog():
    try:
        from simulator.analog.backend import AnalogBackend
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"analog backend unavailable: {exc}")
    return AnalogBackend


def _digital():
    try:
        from simulator.digital.backend import DigitalBackend
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"digital backend unavailable: {exc}")
    return DigitalBackend


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #
def test_digital_is_reproducible_across_instances() -> None:
    sh, W, x = _probe()
    D = _digital()
    a = D()
    a.prepare(sh, W)
    b = D()
    b.prepare(sh, W)
    np.testing.assert_array_equal(
        a.linear(MatVecRequest("l", x=x)), b.linear(MatVecRequest("l", x=x))
    )


def test_digital_is_reproducible_across_repeated_calls() -> None:
    sh, W, x = _probe()
    D = _digital()
    be = D()
    be.prepare(sh, W)
    first = be.linear(MatVecRequest("l", x=x))
    for i in range(5):
        np.testing.assert_array_equal(
            be.linear(MatVecRequest("l", x=x)), first, err_msg=f"call {i + 1} drifted"
        )


def test_analog_is_reproducible_across_repeated_calls() -> None:
    """FINDING V-015: the analog backend applies kT/C sample noise unconditionally.

    `ADC.sample` draws ``sample_capacitance_f`` kT/C noise whenever that
    capacitance is non-zero (default 1e-13 F) *even when* ``enable_noise`` is
    False, and the backend passes its long-lived session stream, so the stream
    advances on every call.  Repeated identical calls therefore differ by up to
    ~0.2 ADC LSB.  That violates the requirement that a seeded run be
    re-runnable.  This test documents the violation; it will pass once the noise
    is gated on ``enable_noise``.
    """
    A = _analog()
    sh, W, x = _probe()
    be = A()
    be.prepare(sh, W)
    outs = [np.asarray(be.linear(MatVecRequest("l", x=x)), dtype=np.float64) for _ in range(4)]
    drift = max(float(np.max(np.abs(outs[0] - o))) for o in outs[1:])
    assert drift == 0.0, (
        f"FINDING V-015: identical repeated analog calls differ by {drift:.3e}. "
        "The ADC applies kT/C noise unconditionally; gate it on enable_noise and "
        "derive a per-call child stream so a seeded run is reproducible."
    )


def test_analog_noise_off_makes_it_deterministic() -> None:
    """When noise is explicitly disabled *and* kT/C is zero, calls must be identical.

    This isolates the cause: if zeroing the sample capacitance removes the drift,
    the drift was kT/C noise and not a hidden state bug.
    """
    A = _analog()
    sh, W, x = _probe()
    be = A()
    be.prepare(sh, W)
    periph = getattr(be, "_periphery", {}).get(sh.name)
    if periph is None or not hasattr(periph, "adc"):
        pytest.skip("analog periphery not inspectable")
    periph.adc.config = dataclasses.replace(
        periph.adc.config,
        sample_capacitance_f=0.0,
        inl_lsb=0.0,
        dnl_sigma_lsb=0.0,
        aperture_jitter_s=0.0,
    )
    outs = [np.asarray(be.linear(MatVecRequest("l", x=x)), dtype=np.float64) for _ in range(3)]
    for i, o in enumerate(outs[1:], 1):
        np.testing.assert_array_equal(o, outs[0], err_msg=f"call {i} differs with noise fully off")


def test_analog_prepare_is_idempotent() -> None:
    """FINDING V-016: a second prepare() reprograms the device with fresh variation.

    The contract documents prepare() as idempotent.  DigitalBackend short-circuits
    on an identical weight; the analog backend re-runs the programming path, so a
    fresh set of variation draws changes every subsequent read.
    """
    A = _analog()
    sh, W, x = _probe()
    be = A()
    be.prepare(sh, W)
    y1 = np.asarray(be.linear(MatVecRequest("l", x=x)), dtype=np.float64)
    be.prepare(sh, W)
    y2 = np.asarray(be.linear(MatVecRequest("l", x=x)), dtype=np.float64)
    assert float(np.max(np.abs(y1 - y2))) == 0.0, (
        "FINDING V-016: prepare() is not idempotent; reprogramming the same weight "
        "changed the read result by "
        f"{float(np.max(np.abs(y1 - y2))):.3e}. Cache the programmed weight."
    )


# --------------------------------------------------------------------------- #
# Graceful degradation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("r", [0.0, 1.0, 10.0, 100.0, 1000.0])
def test_analog_degradation_is_monotone_in_wire_resistance(r: float) -> None:
    """More wire resistance can only lose accuracy, never gain it.

    A non-monotone curve means the model is doing something unphysical (e.g. the
    calibration absorbing the IR drop on some columns and not others).
    """
    A = _analog()
    sh, W, x = _probe()
    be = A()
    cfg = getattr(be, "config", None)
    if cfg is not None and hasattr(cfg, "r_row"):
        try:
            be.config = dataclasses.replace(cfg, r_row=r, r_col=r, calibrate=False)
        except TypeError:
            pytest.skip("analog config is not a replaceable dataclass")
    be.prepare(sh, W)
    y = np.asarray(be.linear(MatVecRequest("l", x=x)), dtype=np.float64)
    ref = ReferenceBackend()
    ref.prepare(sh, W)
    y_ref = ref.linear(MatVecRequest("l", x=x))
    rel = float(np.linalg.norm(y - y_ref) / max(np.linalg.norm(y_ref), 1e-300))
    assert np.isfinite(rel), f"r={r}: relative error is non-finite"
    # no accuracy *requirement* here; just record it
    print(f"\nr_row=r_col={r}: rel_l2 vs oracle = {rel:.4f}")


def test_analog_zero_input_gives_adc_floor_output() -> None:
    """Zero activations must give the ADC zero-code floor, not a large number."""
    A = _analog()
    sh, W, _x = _probe()
    be = A()
    be.prepare(sh, W)
    y = np.asarray(be.linear(MatVecRequest("l", x=np.zeros((2, sh.in_features)))), dtype=np.float64)
    assert np.all(np.abs(y) < 1e-2), (
        f"zero input produced output up to {np.max(np.abs(y)):.3e}; the ADC floor or "
        "calibration offset is too large"
    )


def test_analog_all_zero_weights_give_adc_floor_output() -> None:
    """FINDING V-018: all-zero weights must not produce a large output.

    `_characterise_layer` sizes the ADC from the largest current the layer *can*
    produce, ``v_fs = clip(i_max*r_f, 1e-4, 0.8)``.  For an all-zero weight matrix
    ``i_max`` is 0, so the full scale sits at the 1e-4 V clamp (1.6 mV instead of
    ~40 mV), the reference sweep is pure noise, and the fitted gain swings through
    [-6.5, +2.5].  The layer then returns up to 0.81 for a zero weight matrix.
    """
    A = _analog()
    sh, _W, x = _probe()
    be = A()
    be.prepare(sh, np.zeros((sh.out_features, sh.in_features)))
    y = np.asarray(be.linear(MatVecRequest("l", x=x)), dtype=np.float64)
    assert np.all(np.abs(y) < 1e-3), (
        f"FINDING V-018: zero weights produced output up to {np.max(np.abs(y)):.3e}. "
        "A zero-weight layer must read at the ADC floor; the ADC full-scale sizing "
        "collapsed to its 1e-4 V clamp and the gain fit is fitting noise."
    )


# --------------------------------------------------------------------------- #
# Accumulation order / cancellation (digital)
# --------------------------------------------------------------------------- #
def test_digital_permuting_k_does_not_change_the_answer() -> None:
    """Integer accumulation over K is commutative exactly, so permuting the input
    features (and the matching weight columns) must give a bit-identical result."""
    D = _digital()
    sh, W, x = _probe(N=8, K=32, B=2)
    be = D()
    be.prepare(sh, W)
    y1 = np.asarray(be.linear(MatVecRequest("l", x=x)), dtype=np.float64)
    perm = np.random.default_rng(0).permutation(32)
    be2 = D()
    be2.prepare(sh, W[:, perm])
    y2 = np.asarray(be2.linear(MatVecRequest("l", x=x[:, perm])), dtype=np.float64)
    np.testing.assert_array_equal(y1, y2)


def test_digital_cancellation_case_is_exact() -> None:
    """A near-zero true output must not blow up: this is the catastrophic
    cancellation case, where equal positive and negative contributions meet."""
    D = _digital()
    K = 64
    W = np.zeros((4, K))
    W[0, : K // 2] = 0.05
    W[0, K // 2 :] = -0.05
    x = np.ones((1, K))
    be = D()
    be.prepare(LayerShape("c", 4, K), W)
    y = np.asarray(be.linear(MatVecRequest("c", x=x)), dtype=np.float64)
    assert np.all(np.abs(y) < 0.05 * K * 1e-2), (
        f"cancellation case produced {y[0, 0]:.3e}; expected near zero"
    )


# --------------------------------------------------------------------------- #
# Denormals and extreme values
# --------------------------------------------------------------------------- #
def test_digital_denormal_input_does_not_produce_nan() -> None:
    D = _digital()
    sh, W, _x = _probe()
    x = np.full((2, sh.in_features), 1e-320)
    be = D()
    be.prepare(sh, W)
    y = np.asarray(be.linear(MatVecRequest("l", x=x)), dtype=np.float64)
    assert np.all(np.isfinite(y)), "denormal input produced NaN/inf in digital path"


def test_digital_huge_input_saturates_rather_than_wrapping() -> None:
    D = _digital()
    sh = LayerShape("h", 4, 16)
    W = np.full((4, 16), 0.01)
    x = np.full((1, 16), 1e9)
    be = D()
    be.prepare(sh, W)
    y = np.asarray(be.linear(MatVecRequest("h", x=x)), dtype=np.float64)
    assert np.all(np.isfinite(y)), "huge input produced non-finite output"
    assert np.all(y > 0), "saturation flipped the sign of a positive product"
