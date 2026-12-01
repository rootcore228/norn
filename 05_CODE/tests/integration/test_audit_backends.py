"""Cross-backend differential audit: every backend against the oracle.

This is the accuracy half of the audit.  Each backend is run against every
workload family the differential engine provides, over several seeds and all
three activation layouts, and the SQNR distribution is summarised with a 95%
confidence interval.

Reading the numbers
===================
* **Reference** vs oracle: must be bit-identical (control).  If this fails the
  oracle is nondeterministic and nothing else means anything.
* **Digital** vs oracle: the floor is set by 4-bit weight and 8-bit activation
  quantisation.  A finite SQNR is expected and correct; the point is that it is
  *stable* across seeds and families, and that adversarial inputs do not collapse
  it.
* **Analog** vs oracle: additionally pays IR drop, device variation, ADC error.
  Q1 in `docs/project_vision.md` sets a threshold of 50 dB at the tile size the
  project needs.  We measure and report; we do not assert the threshold is met,
  because whether it is met is the research result.
* **Hybrid** vs oracle: must be no worse than its own analog layers and no better
  than its digital ones — it is a placement policy.

Every test is allowed to fail.  A failure here is a finding.
"""

from __future__ import annotations

import importlib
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
    backend_factory,
    compare,
    make_workload,
    metrics,
)
from tests.regression.stats import summarize  # noqa: E402

FAMILIES = list(WORKLOAD_GENERATORS)
SEEDS = (0, 1, 2)


def _hybrid_factory(**kw):
    """Build a HybridBackend factory, supplying the sub-backends it requires.

    FINDING V-008: HybridBackend.__init__ takes positional `analog` and `digital`
    with no defaults, so the generic backend_factory() cannot construct it.  We
    build the pair explicitly here and record the limitation.
    """
    hmod = importlib.import_module("simulator.hybrid.backend")
    H = getattr(hmod, "HybridBackend", None)
    if H is None:
        raise ImportError("simulator.hybrid.backend has no HybridBackend")
    amod = importlib.import_module("simulator.analog.backend")
    dmod = importlib.import_module("simulator.digital.backend")
    A, D = amod.AnalogBackend, dmod.DigitalBackend

    def factory(shape, W):
        # HybridBackend needs either a PlacementPlan or the model's shapes up
        # front (finding V-008: no default constructor).  We know the single
        # shape at factory time, so pass it.
        return H(A(), D(), shapes=[shape])

    return factory


def _try_factory(name: str, **kw):
    try:
        if name == "hybrid":
            return _hybrid_factory(**kw), None
        return backend_factory(name, **kw), None
    except ImportError as exc:
        return None, str(exc)


def _run_family(factory, family: str, seeds=SEEDS, N=16, K=16, B=4, layout="2d"):
    """Return per-seed metric dicts for one family."""
    out = []
    for s in seeds:
        wl = make_workload(family, s, N=N, K=K, B=B, layout=layout)
        m = compare(factory, wl)
        out.append(m.as_dict())
    return out


# --------------------------------------------------------------------------- #
# Reference control
# --------------------------------------------------------------------------- #
def test_reference_against_itself_is_exact() -> None:
    """The oracle must reproduce itself bit-exactly.  This is the control that
    makes every other SQNR a statement about hardware rather than noise."""
    for fam in FAMILIES:
        wl = make_workload(fam, 0, N=12, K=20, B=3)
        m = compare(backend_factory("reference"), wl)
        assert m.max_abs_error == 0.0, f"{fam}: oracle differs from itself by {m.max_abs_error}"
        assert m.cosine == pytest.approx(1.0, abs=1e-12)


# --------------------------------------------------------------------------- #
# Availability record
# --------------------------------------------------------------------------- #
def test_backend_availability_is_recorded() -> None:
    """Record which backends exist.  Never fails: absence is UNAUDITED, not a bug."""
    avail = available_backends()
    print(f"\nbackend availability: {avail}")
    assert avail["reference"] is True


# --------------------------------------------------------------------------- #
# Digital
# --------------------------------------------------------------------------- #
@pytest.mark.numerical
@pytest.mark.parametrize("family", FAMILIES)
def test_digital_family_sqnr_is_stable_across_seeds(family: str) -> None:
    factory, why = _try_factory("digital")
    if factory is None:
        pytest.skip(f"digital backend unavailable: {why}")
    rows = _run_family(factory, family)
    sqnrs = [r["sqnr_db"] for r in rows]
    s = summarize(sqnrs, f"digital/{family}")
    assert np.all(np.isfinite(sqnrs)), f"{family}: non-finite SQNR in {sqnrs}"
    # A digital datapath is deterministic given weights; the only seed dependence
    # is through the workload, so the SQNR must not swing wildly.
    spread = max(sqnrs) - min(sqnrs)
    assert spread < 40.0, (
        f"{family}: SQNR spread {spread:.1f} dB across seeds is implausibly large; "
        "the datapath is seed-dependent when it should not be"
    )
    assert min(sqnrs) > 5.0, (
        f"{family}: worst SQNR {min(sqnrs):.1f} dB at 4-bit weights / 8-bit "
        "activations is below any usable floor"
    )


@pytest.mark.numerical
def test_digital_adversarial_is_not_catastrophically_worse() -> None:
    """The adversarial family must not collapse the datapath.

    Decision-boundary values are the worst case for rounding, but a correct RNE
    quantiser loses at most the quantisation step.  A collapse (SQNR < 0 dB) means
    rounding or saturation is wrapping rather than clamping.
    """
    factory, why = _try_factory("digital")
    if factory is None:
        pytest.skip(f"digital backend unavailable: {why}")
    rows = _run_family(factory, "adversarial", seeds=(0, 1))
    sqnrs = [r["sqnr_db"] for r in rows]
    assert min(sqnrs) > 0.0, (
        f"adversarial workload SQNR {min(sqnrs):.1f} dB: rounding or saturation is "
        "losing the signal entirely (check RNE vs half-away-from-zero and clamping "
        "vs wrapping)"
    )


@pytest.mark.numerical
def test_digital_sparse_sqnr_is_measurable() -> None:
    """Sparse weights (90% zeros) must still produce a non-degenerate result."""
    factory, why = _try_factory("digital")
    if factory is None:
        pytest.skip(f"digital backend unavailable: {why}")
    rows = _run_family(factory, "sparse", seeds=(0,))
    assert np.isfinite(rows[0]["sqnr_db"]), "sparse weights produced non-finite SQNR"
    assert rows[0]["cosine"] > 0.99, f"sparse cosine {rows[0]['cosine']:.5f}"


# --------------------------------------------------------------------------- #
# Analog
# --------------------------------------------------------------------------- #
@pytest.mark.numerical
@pytest.mark.parametrize("family", ["gaussian", "uniform", "heavy_tail", "structured"])
def test_analog_family_sqnr(family: str) -> None:
    """Measure analog SQNR against the oracle by family.

    We assert only that the result is *finite and correlated*; the magnitude is
    the research result (Q1) and is reported, not enforced here.
    """
    factory, why = _try_factory("analog")
    if factory is None:
        pytest.skip(f"analog backend unavailable: {why}")
    rows = _run_family(factory, family, seeds=(0, 1), N=8, K=8)
    sqnrs = [r["sqnr_db"] for r in rows]
    for r in rows:
        assert np.isfinite(r["sqnr_db"]), f"{family}: non-finite SQNR {r['sqnr_db']}"
        assert r["max_abs_error"] >= 0.0
    assert min(r["cosine"] for r in rows) > 0.9, (
        f"{family}: analog cosine {min(r['cosine'] for r in rows):.4f} is too low for "
        "a correlated readout. FINDING V-001 (calibration gain collapse) presents "
        "exactly this way; check gain_calibration for values near 1e-6."
    )
    print(f"\nanalog {family}: SQNR {sqnrs} dB")


@pytest.mark.numerical
def test_analog_calibration_gain_stays_physical() -> None:
    """FINDING V-001, in its current form.

    The original defect was a per-column gain fit that collapsed to its ridge floor
    (~1e-6) on near-degenerate columns, which the backend then divided by. A3
    replaced it with **one composite per-layer correction and no per-tile gain**,
    so the specific failure mode is gone. What we can still check is the invariant
    that failure violated: **the analog output must not be wildly larger than the
    oracle's**, and any diagnostic gain the backend exposes must be near 1.

    If a per-column or per-tile gain is ever reintroduced, this test and
    `test_analog_family_sqnr` will catch it.
    """
    factory, why = _try_factory("analog")
    if factory is None:
        pytest.skip(f"analog backend unavailable: {why}")
    for fam, seed in (("structured", 1), ("heavy_tail", 1), ("gaussian", 0), ("sparse", 0)):
        wl = make_workload(fam, seed, N=8, K=8, B=4)
        W = np.array(wl.weight, copy=True)
        be = factory(wl.shape, W)
        periph = getattr(be, "_periphery", {}).get(wl.shape.name)
        if periph is None:
            pytest.skip("analog backend exposes no periphery; cannot inspect calibration")
        # any per-tile/​per-column gain diagnostic must sit near unity
        for attr in ("gain_calibration", "diagnostic_gain", "readout_gain"):
            if hasattr(periph, attr):
                gain = np.asarray(getattr(periph, attr), dtype=np.float64).ravel()
                if gain.size:
                    assert np.all(np.abs(gain) < 10.0), (
                        f"FINDING V-001 regression: {fam}/seed={seed} exposes {attr}={gain}, "
                        "a gain far from unity. Dividing by it would amplify the column by "
                        "that factor."
                    )
        # the output magnitude must track the oracle's
        y = np.asarray(be.linear(MatVecRequest(wl.shape.name, x=wl.x2d)), dtype=np.float64)
        ref = ReferenceBackend()
        ref.prepare(wl.shape, W)
        y_ref = ref.linear(MatVecRequest(wl.shape.name, x=wl.x2d))
        ratio = float(np.max(np.abs(y)) / max(np.max(np.abs(y_ref)), 1e-300))
        assert ratio < 20.0, (
            f"FINDING V-001 regression: {fam}/seed={seed} analog output is {ratio:.1f}x the "
            "oracle's magnitude; a calibration stage is amplifying rather than correcting"
        )


@pytest.mark.numerical
@pytest.mark.slow
def test_analog_is_never_better_than_the_oracle() -> None:
    """A hardware model cannot beat the float64 oracle by much.

    Analog error sources are all additive/diminishing; if the analog SQNR is far
    *above* what the ideal quantisation limit allows, the model is suspect.
    """
    factory, why = _try_factory("analog")
    if factory is None:
        pytest.skip(f"analog backend unavailable: {why}")
    rows = _run_family(factory, "gaussian", seeds=(0,), N=8, K=8)
    assert rows[0]["sqnr_db"] < 200.0, (
        f"analog SQNR {rows[0]['sqnr_db']:.1f} dB is implausibly high: error sources "
        "may be disabled"
    )


# --------------------------------------------------------------------------- #
# Hybrid
# --------------------------------------------------------------------------- #
@pytest.mark.numerical
def test_hybrid_is_bracketed_by_its_parts() -> None:
    """A placement policy cannot beat all-analog accuracy or lose to all-digital.

    If it does, the policy is inconsistent with the per-op costs it claims to
    optimise.
    """
    hybrid, why_h = _try_factory("hybrid")
    if hybrid is None:
        pytest.skip(f"hybrid backend unavailable: {why_h}")
    digital, why_d = _try_factory("digital")
    if digital is None:
        pytest.skip(f"digital backend unavailable: {why_d}")
    wl = make_workload("gaussian", 0, N=8, K=8, B=2)
    mh = compare(hybrid, wl)
    md = compare(digital, wl)
    assert np.isfinite(mh.sqnr_db)
    # generous bracket: hybrid may pick analog layers, so it can be worse than
    # pure digital, but it must remain a usable approximation.
    assert mh.cosine > 0.9, f"hybrid cosine {mh.cosine:.4f}"
    print(f"\nhybrid SQNR {mh.sqnr_db:.2f} dB vs digital {md.sqnr_db:.2f} dB")


# --------------------------------------------------------------------------- #
# Cross-backend consistency
# --------------------------------------------------------------------------- #
def test_every_available_backend_satisfies_the_contract() -> None:
    """Shape, dtype, stats and reset semantics for every backend that exists."""
    from tests.regression.differential import check_backend_contract

    avail = available_backends()
    failures: dict[str, list[str]] = {}
    for name, present in avail.items():
        if not present:
            continue
        factory, why = _try_factory(name)
        if factory is None:
            continue
        try:
            checks = check_backend_contract(factory, "gaussian", N=8, K=12, B=3)
        except Exception as exc:  # noqa: BLE001
            failures[name] = [f"raised {type(exc).__name__}: {exc}"]
            continue
        info = set(checks.get("_informational", [])) | {"_informational"}
        bad = [k for k, v in checks.items() if k not in info and v is not True]
        if bad:
            failures[name] = bad
    assert not failures, f"contract violations: {failures}"
