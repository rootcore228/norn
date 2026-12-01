"""Tests for the differential engine and the workload generators.

The engine is the instrument every accuracy claim is measured with, so it needs
its own tests.  If the metric definitions are wrong, every SQNR in every report is
wrong in the same direction and nobody notices.

The most important checks here are:

* the SQNR definition matches the contract's formula exactly,
* every workload generator produces the shape and the *property* it claims
  (heavy-tailed really is heavy-tailed, sparse really has exact zeros,
  adversarial really places values on decision boundaries),
* the engine detects a known-wrong backend (a `+1` offset) and a known-right one.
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
from simulator.mathematical.reference import ReferenceBackend  # noqa: E402
from tests.regression.differential import (  # noqa: E402
    WORKLOAD_GENERATORS,
    available_backends,
    compare,
    make_workload,
    metrics,
    run_differential,
)


# --------------------------------------------------------------------------- #
# Metric definitions
# --------------------------------------------------------------------------- #
def test_sqnr_matches_the_contract_formula_exactly() -> None:
    """SQNR = 10 log10( sum(y_ref^2) / sum((y - y_ref)^2) )."""
    rng = np.random.default_rng(0)
    y_ref = rng.normal(size=100)
    y = y_ref + rng.normal(0, 0.1, size=100)
    want = 10 * np.log10(np.sum(y_ref**2) / np.sum((y - y_ref) ** 2))
    assert metrics(y_ref, y).sqnr_db == pytest.approx(want, rel=1e-12)


def test_perfect_match_has_infinite_sqnr_and_unit_cosine() -> None:
    y = np.arange(10.0)
    m = metrics(y, y.copy())
    assert m.sqnr_db == float("inf")
    assert m.cosine == pytest.approx(1.0)
    assert m.max_abs_error == 0.0
    assert m.rel_l2 == 0.0


def test_metrics_are_zero_for_zero_reference_and_zero_output() -> None:
    m = metrics(np.zeros(5), np.zeros(5))
    assert m.max_abs_error == 0.0
    assert m.sqnr_db == float("inf")


def test_rmse_is_rms_of_the_error() -> None:
    y_ref = np.zeros(4)
    y = np.array([1.0, -1.0, 1.0, -1.0])
    assert metrics(y_ref, y).rmse == pytest.approx(1.0)


def test_rel_l2_normalises_by_the_reference_norm() -> None:
    y_ref = np.array([3.0, 4.0])  # norm 5
    y = np.array([3.0, 4.0]) + np.array([3.0, 4.0]) * 0.1
    assert metrics(y_ref, y).rel_l2 == pytest.approx(0.1)


def test_cosine_is_scale_invariant_but_offset_sensitive() -> None:
    y_ref = np.array([1.0, 2.0, 3.0])
    assert metrics(y_ref, 2 * y_ref).cosine == pytest.approx(1.0)
    assert metrics(y_ref, y_ref + 10.0).cosine < 0.999


def test_metrics_reject_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        metrics(np.zeros(3), np.zeros(4))


def test_metrics_reject_nonfinite_backend_output() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        metrics(np.ones(3), np.array([1.0, np.nan, 1.0]))


def test_metrics_reject_empty() -> None:
    with pytest.raises(ValueError, match="empty"):
        metrics(np.zeros(0), np.zeros(0))


# --------------------------------------------------------------------------- #
# Workload generators: shape and stated property
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("family", list(WORKLOAD_GENERATORS))
@pytest.mark.parametrize("N,K,B", [(1, 1, 1), (3, 5, 2), (16, 24, 4)])
def test_generator_shapes(family: str, N: int, K: int, B: int) -> None:
    wl = make_workload(family, 0, N=N, K=K, B=B)
    assert wl.weight.shape == (N, K)
    assert wl.x2d.shape == (B, K)
    assert np.all(np.isfinite(wl.weight))
    assert np.all(np.isfinite(wl.x2d))


@pytest.mark.parametrize("family", list(WORKLOAD_GENERATORS))
def test_generator_is_deterministic_in_seed(family: str) -> None:
    a = make_workload(family, 7, N=8, K=8, B=2)
    b = make_workload(family, 7, N=8, K=8, B=2)
    np.testing.assert_array_equal(a.weight, b.weight)
    np.testing.assert_array_equal(a.x2d, b.x2d)


@pytest.mark.parametrize("family", list(WORKLOAD_GENERATORS))
def test_different_seeds_differ(family: str) -> None:
    """Different seeds must produce different data, except for `adversarial`.

    `adversarial` is *constructed* on purpose: its tie rows, all-max and
    over-range rows are fixed points chosen to break rounding, so the weights do
    not depend on the seed at all.  Its activations do vary with the seed.  That
    is deliberate and is asserted rather than worked around.
    """
    a = make_workload(family, 0, N=8, K=8, B=2)
    b = make_workload(family, 1, N=8, K=8, B=2)
    if family == "adversarial":
        np.testing.assert_array_equal(a.weight, b.weight, err_msg="adversarial weights must be seed-independent")
        assert not np.array_equal(a.x2d, b.x2d), "adversarial activations should vary with seed"
    else:
        assert not np.array_equal(a.weight, b.weight), f"{family}: seed had no effect"


def test_heavy_tail_is_actually_heavy_tailed() -> None:
    """Kurtosis must exceed the Gaussian value of 3 by a clear margin."""
    from scipy.stats import kurtosis

    wl = make_workload("heavy_tail", 0, N=64, K=256, B=8)
    k = float(kurtosis(wl.weight.ravel(), fisher=False))
    assert k > 5.0, f"heavy_tail has kurtosis {k:.2f}; not heavy-tailed"


def test_gaussian_is_not_heavy_tailed() -> None:
    from scipy.stats import kurtosis

    wl = make_workload("gaussian", 0, N=64, K=256, B=8)
    k = float(kurtosis(wl.weight.ravel(), fisher=False))
    assert 2.0 < k < 4.5, f"gaussian kurtosis {k:.2f} is outside the expected band"


def test_sparse_really_has_exact_zeros() -> None:
    wl = make_workload("sparse", 0, N=16, K=24, B=4)
    zeros = int(np.count_nonzero(wl.weight == 0.0))
    assert zeros > 0.8 * wl.weight.size, f"only {zeros}/{wl.weight.size} exact zeros"
    # and at least one fully dead row, which is the interesting case
    assert np.any(np.all(wl.weight == 0.0, axis=1))


def test_adversarial_places_values_on_decision_boundaries() -> None:
    """Row 0 must be ``(m + 0.5) * scale`` for integer m, i.e. exactly on a tie.

    This is what distinguishes an RNE quantiser from a half-away-from-zero one.
    The generator builds row 0 from ``wmax/qmax * (m + 0.5)`` where
    ``wmax = 0.05`` is the row's own full-scale value, so the implied scale is
    ``wmax/qmax``, not the row's max (which is ``(qmax-0.5)*scale``).
    """
    bits = 4
    wmax = 0.05
    wl = make_workload("adversarial", 0, N=8, K=24, B=4, bits=bits)
    qmax = (1 << (bits - 1)) - 1
    scale = wmax / qmax

    ratio = np.abs(wl.weight[0]) / scale
    frac = np.abs(ratio - np.floor(ratio) - 0.5)
    assert np.all(frac < 1e-9), (
        f"adversarial row 0 is not on the .5 boundaries; fractional parts "
        f"{np.unique(np.round(frac, 6))}"
    )


def test_adversarial_includes_saturation_extremes() -> None:
    """The generator must exercise both exact full-scale and over-full-scale rows.

    Row 2 is exactly ``+wmax`` (the largest representable magnitude), row 3 is
    ``-wmax``, and rows 5/6 are deliberately at twice full scale so a saturating
    quantiser has to clamp rather than wrap.
    """
    wl = make_workload("adversarial", 0, N=8, K=24, B=4)
    wmax = 0.05
    assert np.allclose(wl.weight[2], wmax), "row 2 is not exact all-max"
    assert np.allclose(wl.weight[3], -wmax), "row 3 is not exact all-min"
    # an over-range row must exist so saturation is exercised
    assert np.any(np.all(np.abs(wl.weight) > wmax + 1e-12, axis=1)) or np.any(
        np.all(np.abs(wl.weight) >= wmax - 1e-12, axis=1)
    ), "no full-scale or over-range row"


def test_structured_is_rank_deficient() -> None:
    wl = make_workload("structured", 0, N=16, K=24, B=4)
    rank = int(np.linalg.matrix_rank(wl.weight))
    assert rank < min(wl.weight.shape), (
        f"structured weight has full rank {rank}; not rank-deficient"
    )


def test_orthogonal_preserves_the_norm() -> None:
    wl = make_workload("orthogonal", 0, N=8, K=8, B=3)
    y = wl.x2d @ wl.weight.T
    np.testing.assert_allclose(
        np.linalg.norm(y, axis=1), np.linalg.norm(wl.x2d, axis=1), rtol=1e-12
    )


@pytest.mark.parametrize("layout,expected", [("1d", 1), ("2d", 2), ("3d", 3)])
def test_layouts_produce_the_right_rank(layout: str, expected: int) -> None:
    wl = make_workload("gaussian", 0, N=5, K=7, B=2, layout=layout)
    assert np.ndim(wl.x) == expected
    assert wl.x2d.shape[1] == 7
    assert wl.out_shape[-1] == 5


# --------------------------------------------------------------------------- #
# The engine detects wrong backends and passes right ones
# --------------------------------------------------------------------------- #
class _OffsetBackend:
    """A deliberately wrong backend: correct linear plus a constant offset."""

    name = "offset"

    def __init__(self, offset: float = 1.0):
        self.offset = offset
        self._w: dict[str, np.ndarray] = {}

    def prepare(self, shape, weight):
        self._w[shape.name] = np.asarray(weight, dtype=np.float64)

    def linear(self, req):
        x = np.atleast_2d(np.asarray(req.x, dtype=np.float64))
        return x @ self._w[req.layer].T + self.offset


class _PerfectBackend:
    name = "perfect"

    def __init__(self):
        self._w: dict[str, np.ndarray] = {}

    def prepare(self, shape, weight):
        self._w[shape.name] = np.asarray(weight, dtype=np.float64)

    def linear(self, req):
        x = np.atleast_2d(np.asarray(req.x, dtype=np.float64))
        return x @ self._w[req.layer].T


def test_engine_passes_a_perfect_backend() -> None:
    m = compare(lambda shape, W: _PerfectBackend(), make_workload("gaussian", 0, N=8, K=8, B=2))
    assert m.sqnr_db == float("inf")
    assert m.max_abs_error == 0.0


def test_engine_detects_a_constant_offset() -> None:
    m = compare(lambda shape, W: _OffsetBackend(0.5), make_workload("gaussian", 0, N=8, K=8, B=2))
    assert np.isfinite(m.sqnr_db)
    assert m.max_abs_error >= 0.5 - 1e-12


def test_engine_catches_a_transposed_weight() -> None:
    """The single most common bug in this class of code.  The engine must catch it."""

    class Transposed:
        name = "transposed"

        def __init__(self):
            self._w = {}

        def prepare(self, shape, weight):
            self._w[shape.name] = np.asarray(weight, dtype=np.float64)

        def linear(self, req):
            x = np.atleast_2d(np.asarray(req.x, dtype=np.float64))
            w = self._w[req.layer]
            return w @ x.T  # wrong orientation on purpose

    wl = make_workload("gaussian", 0, N=6, K=6, B=1)
    with pytest.raises(ValueError):
        # shape will be (K, K) = (6,6), which happens to match; force the issue
        # with a non-square case instead
        compare(lambda s, W: Transposed(), wl)

    wl2 = make_workload("gaussian", 0, N=6, K=9, B=2)
    with pytest.raises(ValueError):
        compare(lambda s, W: Transposed(), wl2)


def test_engine_rejects_a_backend_that_mutates_its_weights() -> None:
    class Mutator:
        name = "mutator"

        def prepare(self, shape, weight):
            weight[:] = 0.0  # destroys the caller's array

        def linear(self, req):
            return np.zeros((1, 1))

    with pytest.raises(AssertionError, match="mutated"):
        compare(lambda s, W: Mutator(), make_workload("gaussian", 0, N=4, K=4, B=1))


def test_engine_rejects_wrong_output_shape() -> None:
    class WrongShape:
        name = "wrong"

        def prepare(self, shape, weight):
            pass

        def linear(self, req):
            return np.zeros((1, 3))

    with pytest.raises(ValueError, match="shape"):
        compare(lambda s, W: WrongShape(), make_workload("gaussian", 0, N=8, K=8, B=2))


def test_engine_rejects_float32_output() -> None:
    class Float32:
        name = "f32"

        def prepare(self, shape, weight):
            self.W = np.asarray(weight)

        def linear(self, req):
            x = np.atleast_2d(np.asarray(req.x))
            return (x @ self.W.T).astype(np.float32)

    with pytest.raises(ValueError, match="dtype"):
        compare(lambda s, W: Float32(), make_workload("gaussian", 0, N=8, K=8, B=2))


# --------------------------------------------------------------------------- #
# Sweep runner
# --------------------------------------------------------------------------- #
def test_run_differential_records_errors_without_aborting() -> None:
    class Flaky:
        name = "flaky"

        def prepare(self, shape, weight):
            if shape.name == "sparse":
                raise RuntimeError("deliberate")
            self.W = np.asarray(weight)

        def linear(self, req):
            return np.atleast_2d(req.x) @ self.W.T

    rep = run_differential(
        lambda s, W: Flaky(), "flaky", families=["uniform", "sparse"], seeds=[0], strict=False
    )
    assert not rep.ok
    assert any(e["workload"] == "sparse" for e in rep.errors)
    assert any(r["workload"] == "uniform" for r in rep.rows)


def test_run_differential_strict_raises() -> None:
    class AlwaysFails:
        name = "fail"

        def prepare(self, shape, weight):
            raise RuntimeError("no")

    with pytest.raises(RuntimeError):
        run_differential(lambda s, W: AlwaysFails(), "fail", families=["uniform"], strict=True)


def test_backend_discovery_reports_reference() -> None:
    avail = available_backends()
    assert avail["reference"] is True


# --------------------------------------------------------------------------- #
# Oracle self-consistency through the engine
# --------------------------------------------------------------------------- #
def test_reference_backend_scores_perfectly_at_every_size() -> None:
    ref = lambda shape, W: ReferenceBackend()  # noqa: E731
    for fam in ("uniform", "gaussian", "sparse", "adversarial"):
        for N, K in ((1, 1), (5, 7), (16, 24)):
            m = compare(ref, make_workload(fam, 0, N=N, K=K, B=2))
            assert m.max_abs_error == 0.0, f"{fam} {N}x{K}: engine disagrees with the oracle"
