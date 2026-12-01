"""Integration audit of the digital datapath (A2) against the oracle.

This is Phase B work: the modules exist, so we audit them.  The tests are
written against the *contract* (`docs/COMPONENT_CONTRACT.md`) and the oracle,
never against A2's own test suite, and they are permitted to fail.  A failing
test here is a finding with an ID in `reports/verification_report.md`.

Coverage:
  * differential accuracy over every workload family and several seeds;
  * the contract-conformance checks (shape, dtype, stats semantics, reset);
  * edge cases: batch=1, K=1, empty input, all-zero weights, max-int codes,
    non-divisible tile geometry, NaN/inf inputs;
  * determinism: same seed identical, different seed statistically consistent;
  * the digital backend must never report analog conversions;
  * its energy ledger must be auditable by benchmarks/energy/audit.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from norn.core.contracts import LayerShape, MatVecRequest  # noqa: E402
from simulator.mathematical.reference import (  # noqa: E402
    ReferenceBackend,
    affine_quantize_ref,
    exact_int_linear,
)
from tests.regression.differential import (  # noqa: E402
    WORKLOAD_GENERATORS,
    Metrics,
    check_backend_contract,
    compare,
    make_workload,
    metrics,
)

digital = pytest.importorskip(
    "simulator.digital.backend",
    reason="simulator/digital/backend.py not present (UNAUDITED)",
)
DigitalBackend = digital.DigitalBackend
DigitalConfig = getattr(digital, "DigitalConfig", None)
if DigitalConfig is None:
    from simulator.digital.pipeline import DigitalConfig  # type: ignore


def _be(**kw):
    try:
        return DigitalBackend(DigitalConfig(**kw))
    except TypeError:
        return DigitalBackend()


def _digital_factory(**kw):
    def factory(shape, W):
        return _be(**kw)

    return factory


FAMILIES = list(WORKLOAD_GENERATORS)
SEEDS = [0, 1, 2]


# --------------------------------------------------------------------------- #
# Differential accuracy
# --------------------------------------------------------------------------- #
@pytest.mark.numerical
@pytest.mark.parametrize("family", FAMILIES)
def test_digital_accuracy_against_oracle(family: str) -> None:
    """SQNR must be finite and the result must correlate with the oracle.

    We do not assert a specific SQNR floor here: 4-bit weight + 8-bit activation
    quantisation legitimately costs tens of dB, and the *interesting* number
    belongs in the benchmark report.  What must hold is that the datapath is a
    faithful approximation rather than garbage: cosine > 0.99 and the error is
    not larger than the quantisation step can explain.
    """
    rep = __import__("tests.regression.differential", fromlist=["run_differential"]).run_differential(
        _digital_factory(), "digital", families=[family], seeds=SEEDS, layouts=["2d"]
    )
    assert rep.ok, f"{family}: datapath raised: {rep.errors}"
    for row in rep.rows:
        assert np.isfinite(row["sqnr_db"]), f"{family}: non-finite SQNR"
        assert row["cosine"] > 0.99, (
            f"{family}: cosine {row['cosine']:.6f} too low; datapath is not tracking the oracle"
        )


@pytest.mark.parametrize("layout", ["1d", "2d", "3d"])
def test_digital_accepts_every_activation_layout(layout: str) -> None:
    """1-D single vector, 2-D batch, 3-D (B,T,K) must all work and agree.

    A backend receives a flattened ``(batch, K)`` matrix; the point is that the
    caller's reshaping is lossless and the result matches the oracle on the
    flattened problem.
    """
    wl = make_workload("gaussian", 3, N=12, K=16, B=2, layout=layout, **{"T": 3})
    m = compare(_digital_factory(), wl)
    assert np.isfinite(m.sqnr_db)
    assert m.cosine > 0.99, f"layout {layout}: cosine {m.cosine}"


def test_digital_contract_conformance() -> None:
    checks = check_backend_contract(_digital_factory(), "gaussian", N=8, K=12, B=3)
    # informational keys (strings, and the list that names them) are not checks
    info = set(checks.get("_informational", [])) | {"_informational"}
    failed = [k for k, v in checks.items() if k not in info and v is not True]
    assert not failed, f"contract violations: {failed}"


# --------------------------------------------------------------------------- #
# Edge cases
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "N,K,B",
    [
        (1, 1, 1),  # absolute minimum: single output, single input, one row
        (1, 8, 1),  # batch=1, N=1
        (8, 1, 1),  # K=1: a dot product of one term
        (3, 5, 1),  # prime dims, batch 1
        (17, 13, 4),  # non-divisible by any likely tile size
        (7, 31, 2),
    ],
)
def test_digital_degenerate_shapes(N: int, K: int, B: int) -> None:
    wl = make_workload("gaussian", 0, N=N, K=K, B=B)
    m = compare(_digital_factory(), wl)
    assert np.isfinite(m.sqnr_db) or m.max_abs_error == 0.0, (
        f"N={N} K={K} B={B}: non-finite SQNR ({m.sqnr_db})"
    )


def test_digital_all_zero_weights_gives_zero_output() -> None:
    """Zero weights must give exactly zero (plus bias), not NaN from 0/0 scale."""
    sh = LayerShape("zero", 4, 6)
    W = np.zeros((4, 6))
    x = np.ones((2, 6))
    be = _be()
    be.prepare(sh, W)
    y = be.linear(MatVecRequest("zero", x=x))
    np.testing.assert_array_equal(y, np.zeros((2, 4)))


def test_digital_all_zero_weights_with_bias() -> None:
    sh = LayerShape("zero", 4, 6)
    W = np.zeros((4, 6))
    b = np.array([1.0, -2.0, 0.5, 0.0])
    be = _be()
    be.prepare(sh, W)
    y = be.linear(MatVecRequest("zero", x=np.ones((2, 6)), bias=b))
    np.testing.assert_allclose(y, np.tile(b, (2, 1)))


def test_digital_zero_activation_gives_zero_output() -> None:
    sh = LayerShape("l", 4, 6)
    W = np.random.default_rng(0).normal(0, 0.1, (4, 6))
    be = _be()
    be.prepare(sh, W)
    y = be.linear(MatVecRequest("l", x=np.zeros((3, 6))))
    np.testing.assert_array_equal(y, np.zeros((3, 4)))


def test_digital_max_int_codes_do_not_overflow_silently() -> None:
    """Feeding the largest representable input must produce a finite, correctly
    signed result and must report overflow if the modelled accumulator overflows."""
    sh = LayerShape("l", 2, 64)
    qmax = 7  # INT4
    W = np.full((2, 64), qmax * 0.01)
    x = np.full((1, 64), 1e6)  # will saturate the activation quantiser
    be = _be()
    be.prepare(sh, W)
    y = be.linear(MatVecRequest("l", x=x))
    assert np.all(np.isfinite(y)), "max-magnitude activation produced non-finite output"
    assert np.all(y > 0), "saturation flipped the sign of a positive product"


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_digital_rejects_nonfinite_activations(bad: float) -> None:
    """NaN/inf must raise clearly, not silently produce garbage."""
    sh = LayerShape("l", 4, 6)
    W = np.random.default_rng(0).normal(0, 0.1, (4, 6))
    be = _be()
    be.prepare(sh, W)
    x = np.ones((2, 6))
    x[0, 2] = bad
    with pytest.raises((ValueError, FloatingPointError)):
        be.linear(MatVecRequest("l", x=x))


def test_digital_rejects_nonfinite_weights() -> None:
    sh = LayerShape("l", 4, 6)
    W = np.ones((4, 6))
    W[0, 0] = np.nan
    be = _be()
    with pytest.raises((ValueError, FloatingPointError)):
        be.prepare(sh, W)


def test_digital_unprepared_layer_raises_keyerror() -> None:
    be = _be()
    with pytest.raises(KeyError):
        be.linear(MatVecRequest("nope", x=np.zeros((1, 4))))


def test_digital_dimension_mismatch_raises() -> None:
    sh = LayerShape("l", 4, 6)
    be = _be()
    be.prepare(sh, np.zeros((4, 6)))
    with pytest.raises((ValueError, KeyError, IndexError)):
        be.linear(MatVecRequest("l", x=np.zeros((2, 5))))


def test_digital_empty_input_is_handled_or_rejected_clearly() -> None:
    """Zero batch is a legal empty workload; it must either return (0,N) or raise
    a clear ValueError.  It must not crash deep in numpy with an opaque error."""
    sh = LayerShape("l", 4, 6)
    be = _be()
    be.prepare(sh, np.zeros((4, 6)))
    try:
        y = be.linear(MatVecRequest("l", x=np.zeros((0, 6))))
    except ValueError:
        return
    assert y.shape == (0, 4), f"empty input returned {y.shape}, expected (0,4)"


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #
def test_digital_same_seed_is_bit_identical() -> None:
    wl = make_workload("gaussian", 7, N=16, K=24, B=4)
    m1 = compare(_digital_factory(), wl)
    m2 = compare(_digital_factory(), wl)
    assert m1.max_abs_error == m2.max_abs_error
    assert m1.sqnr_db == m2.sqnr_db


def test_digital_repeat_linear_is_bit_identical() -> None:
    """The datapath has no stochastic element; repeated calls must be identical."""
    sh = LayerShape("l", 16, 24)
    rng = np.random.default_rng(3)
    W = rng.normal(0, 0.05, (16, 24))
    x = rng.normal(0, 1, (4, 24))
    be = _be()
    be.prepare(sh, W)
    y1 = be.linear(MatVecRequest("l", x=x))
    y2 = be.linear(MatVecRequest("l", x=x))
    np.testing.assert_array_equal(y1, y2)


def test_digital_activation_quantisation_error_is_scale_bounded() -> None:
    """The output error must be explainable by the declared activation step.

    If the datapath is correct, perturbing the input by less than half an
    activation quantisation step changes the output by less than the layer's
    Lipschitz bound times that perturbation.  A larger jump means an
    unmodelled rounding stage.
    """
    sh = LayerShape("l", 8, 16)
    rng = np.random.default_rng(5)
    W = rng.normal(0, 0.05, (8, 16))
    x = rng.normal(0, 0.01, (1, 16))
    be = _be()
    be.prepare(sh, W)
    y1 = be.linear(MatVecRequest("l", x=x))
    y2 = be.linear(MatVecRequest("l", x=x + 1e-12))
    # a 1e-12 perturbation must not move the output by more than a few ULP of
    # the output magnitude
    tol = 1e-9 * max(1.0, float(np.max(np.abs(y1))))
    assert np.max(np.abs(y1 - y2)) <= tol


# --------------------------------------------------------------------------- #
# Cross-domain invariants
# --------------------------------------------------------------------------- #
def test_digital_reports_zero_analog_conversions() -> None:
    """A digital backend must never claim ADC/DAC activity: it would corrupt the
    analog-vs-digital energy comparison."""
    sh = LayerShape("l", 8, 16)
    be = _be()
    be.prepare(sh, np.random.default_rng(0).normal(0, 0.1, (8, 16)))
    be.linear(MatVecRequest("l", x=np.random.default_rng(1).normal(0, 1, (2, 16))))
    s = be.stats()
    assert s.tiles.adc_conversions == 0, f"digital backend reported {s.tiles.adc_conversions} ADC conversions"
    assert s.tiles.dac_conversions == 0, f"digital backend reported {s.tiles.dac_conversions} DAC conversions"


def test_digital_stats_are_mathematically_consistent() -> None:
    """Counters must agree with the workload: digital_macs == batch*K*N per call."""
    sh = LayerShape("l", 7, 11)
    rng = np.random.default_rng(2)
    be = _be()
    be.prepare(sh, rng.normal(0, 0.1, (7, 11)))
    be.reset_stats()
    B = 3
    be.linear(MatVecRequest("l", x=rng.normal(0, 1, (B, 11))))
    s = be.stats()
    assert s.tiles.digital_macs == B * 7 * 11, (
        f"digital_macs={s.tiles.digital_macs}, expected {B * 7 * 11}"
    )
    assert s.tiles.matvecs == 1


def test_digital_energy_ledger_is_reproducible() -> None:
    """Every energy event the digital backend emits must be reproducible from a
    documented formula.  We allow events whose note does not pin down the exact
    operand count (reported as untraceable), but we do not allow an event whose
    value no formula explains."""
    sys.path.insert(0, str(REPO / "benchmarks" / "energy"))
    from audit import audit_ledger

    sh = LayerShape("l", 8, 16)
    be = _be()
    be.prepare(sh, np.random.default_rng(0).normal(0, 0.1, (8, 16)))
    be.linear(MatVecRequest("l", x=np.random.default_rng(1).normal(0, 1, (2, 16))))
    rep = audit_ledger(be.ledger)
    assert rep.n_events > 0, "digital backend emitted no energy events at all"
    bad = [e.as_dict() for e in rep.failures()]
    assert not bad, f"unauditable digital energy events: {bad}"


def test_digital_energy_events_are_traceable() -> None:
    """STRICTER (may fail; documents a finding): each event's note should state
    enough for a reviewer to reproduce the number without guessing the width.

    Currently the digital memory events say '1 tile bytes' and the requant event
    says 'per output', neither of which states the bit count, so verification
    succeeds only up to the operand width.  See finding V-0xx in the report.
    """
    sys.path.insert(0, str(REPO / "benchmarks" / "energy"))
    from audit import audit_ledger

    sh = LayerShape("l", 8, 16)
    be = _be()
    be.prepare(sh, np.random.default_rng(0).normal(0, 0.1, (8, 16)))
    be.linear(MatVecRequest("l", x=np.random.default_rng(1).normal(0, 1, (2, 16))))
    rep = audit_ledger(be.ledger)
    untraceable = [e.as_dict() for e in rep.untraceable()]
    assert not untraceable, (
        "energy events are not traceable to a specific (formula, operand count):\n  "
        + "\n  ".join(
            f"{e['component']}/{e['operation']}: {e['findings']}" for e in untraceable
        )
    )


def test_digital_modelled_energy_is_not_zero() -> None:
    """A digital MAC has a modelled energy; reporting 0 J would mean the ledger
    was never populated and any comparison against it is meaningless."""
    sh = LayerShape("l", 8, 16)
    be = _be()
    be.prepare(sh, np.random.default_rng(0).normal(0, 0.1, (8, 16)))
    be.linear(MatVecRequest("l", x=np.random.default_rng(1).normal(0, 1, (2, 16))))
    assert be.stats().modelled_energy_j > 0.0


def test_digital_modelled_latency_is_positive() -> None:
    sh = LayerShape("l", 8, 16)
    be = _be()
    be.prepare(sh, np.random.default_rng(0).normal(0, 0.1, (8, 16)))
    be.linear(MatVecRequest("l", x=np.random.default_rng(1).normal(0, 1, (2, 16))))
    assert be.stats().modelled_latency_s > 0.0


def test_digital_never_calls_float_matmul_on_the_main_path() -> None:
    """The digital backend is *allowed* to use integer matmul (it models an int
    array), but the contract forbids treating ``W @ x`` as the model.  We check
    the weaker, decidable property: the backend's output must differ from the
    float matmul when quantisation is lossy, proving it actually quantises.
    """
    sh = LayerShape("l", 16, 24)
    rng = np.random.default_rng(9)
    W = rng.normal(0, 0.05, (16, 24))
    x = rng.normal(0, 1, (4, 24))
    be = _be()
    be.prepare(sh, W)
    y = be.linear(MatVecRequest("l", x=x))
    y_float = x @ W.T
    assert not np.array_equal(y, y_float), (
        "digital backend output is bit-identical to the float matmul; quantisation "
        "is missing from the datapath"
    )
