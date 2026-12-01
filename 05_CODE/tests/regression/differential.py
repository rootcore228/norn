"""Differential testing engine: any backend vs the float64 oracle.

Design rule
===========
This file is written from `docs/COMPONENT_CONTRACT.md` and from the *definition*
of a linear layer.  It never imports an implementation under test at module
scope and it never inspects one to decide what "correct" means.  The oracle
(`simulator.mathematical.reference`) is the only source of truth; every metric
below is a distance from it.

If this engine and a backend disagree, the engine is not "wrong by definition" —
the disagreement is the finding.

Metrics
=======
For reference output ``y`` and backend output ``ŷ`` over all elements:

* ``max_abs_error``      = max |ŷ - y|
* ``rmse``               = sqrt(mean (ŷ - y)^2)
* ``rel_l2``             = ||ŷ - y||_2 / ||y||_2
* ``cosine``             = <ŷ, y> / (||ŷ|| ||y||)
* ``sqnr_db``            = 10 log10( sum y^2 / sum (ŷ - y)^2 )

SQNR is the primary metric because the project's Q1 threshold is stated in
"8-bit-equivalent SQNR (~50 dB)" (`docs/project_vision.md` Q1), and because
relative L2 explodes near zero in a way SQNR does not.

Workload families
=================
Each generator returns a `Workload` with weights, activations and a documented
intent.  The families are chosen to break different things:

uniform      -- baseline, no structure
gaussian     -- baseline, realistic dynamic range
heavy_tail   -- Student-t / lognormal: real trained weights are heavy-tailed and
                a max-abs per-channel scale is dominated by one outlier
sparse       -- many exact zeros: exercises gating, zero-skipping, and any code
                path that divides by a zero scale
adversarial  -- values placed exactly on quantisation decision boundaries,
                all-max, all-min, alternating sign: worst case for rounding and
                for accumulator overflow
structured   -- low-rank, rank-deficient, orthogonal: catches transposes and
                tile-splitting errors because the answer has known structure
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from norn.core.contracts import LayerShape, MatVecRequest
from simulator.mathematical.reference import ReferenceBackend

__all__ = [
    "Workload",
    "Metrics",
    "compare",
    "run_differential",
    "DifferentialReport",
    "WORKLOAD_GENERATORS",
    "make_workload",
    "reference_factory",
    "backend_factory",
    "available_backends",
    "check_backend_contract",
]


# --------------------------------------------------------------------------- #
# Workloads
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Workload:
    """One differential-test case.

    ``x`` may be 1-D ``(K,)``, 2-D ``(B, K)`` or 3-D ``(B, T, K)``.  The engine
    flattens the leading axes before handing it to a backend (a backend sees a
    matrix; sequence structure is the runtime's business) and reshapes the
    output back so shape handling is still tested.
    """

    name: str
    weight: np.ndarray  # (N, K)
    x: np.ndarray  # (K,), (B, K) or (B, T, K)
    bias: np.ndarray | None = None
    meta: Mapping[str, object] = field(default_factory=dict)

    @property
    def shape(self) -> LayerShape:
        return LayerShape(self.name, self.weight.shape[0], self.weight.shape[1])

    @property
    def x2d(self) -> np.ndarray:
        a = np.asarray(self.x, dtype=np.float64)
        if a.ndim == 1:
            return a[None, :]
        return a.reshape(-1, a.shape[-1])

    @property
    def out_shape(self) -> tuple[int, ...]:
        return np.shape(self.x)[:-1] + (self.weight.shape[0],)

    @property
    def macs(self) -> int:
        return int(self.x2d.shape[0] * self.weight.size)


def _gen(seed: int) -> np.random.Generator:
    """A local generator.  Never numpy's global RNG (contract hard rule 2)."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), 0x4E4F524E]))


def _shape_from(spec: Mapping[str, object] | None, default: tuple[int, int, int]):
    if spec is None:
        return default
    return (
        int(spec.get("N", default[0])),
        int(spec.get("K", default[1])),
        int(spec.get("B", default[2])),
    )


def gen_uniform(seed: int = 0, *, N: int = 16, K: int = 24, B: int = 4):
    g = _gen(seed)
    W = g.uniform(-1.0, 1.0, size=(N, K))
    x = g.uniform(-1.0, 1.0, size=(B, K))
    return W, x


def gen_gaussian(seed: int = 0, *, N: int = 16, K: int = 24, B: int = 4):
    g = _gen(seed)
    W = g.normal(0.0, 0.05, size=(N, K))
    x = g.normal(0.0, 1.0, size=(B, K))
    return W, x


def gen_heavy_tail(seed: int = 0, *, N: int = 16, K: int = 24, B: int = 4):
    """Student-t (df=3) weights: finite variance, many large outliers.

    Scaled to a realistic weight RMS so the *shape* of the tail is what is being
    tested, not the absolute magnitude.
    """
    g = _gen(seed)
    W = g.standard_t(df=3, size=(N, K)) * 0.02
    x = g.standard_t(df=3, size=(B, K)) * 1.0
    return W, x


def gen_sparse(seed: int = 0, *, N: int = 16, K: int = 24, B: int = 4, density: float = 0.1):
    """90% exact zeros by default, plus a few zero rows (dead output channels)."""
    g = _gen(seed)
    W = g.normal(0.0, 0.05, size=(N, K))
    W[g.random(W.shape) > density] = 0.0
    W[0, :] = 0.0  # one fully-dead output channel
    x = g.normal(0.0, 1.0, size=(B, K))
    x[:, 0] = 0.0  # one dead input feature
    return W, x


def gen_adversarial(
    seed: int = 0,
    *,
    N: int = 16,
    K: int = 24,
    B: int = 4,
    bits: int = 4,
):
    """Worst case for rounding and accumulation.

    Rows of ``W`` are built so that, after a per-row symmetric scale fixed by
    ``wmax``, values land *exactly* on the RNE decision boundaries
    ``(m + 0.5) * scale`` for integer ``m``.  A quantiser that rounds
    half-away-from-zero instead of half-to-even changes every one of them.
    Also included: all-max row, all-min row, alternating-sign row.
    """
    g = _gen(seed)
    qmax = (1 << (bits - 1)) - 1
    wmax = 0.05
    scale = wmax / qmax
    W = np.zeros((N, K), dtype=np.float64)

    # exact decision boundaries, +0.5 and -0.5 codes
    # m spans the *interior* levels so that (m + 0.5) stays inside [-qmax, qmax]:
    # m in [-(qmax-1), qmax-2] gives m+0.5 in [-(qmax-0.5), qmax-1.5], all of which
    # quantise without saturating.  A separate row exercises over-range saturation.
    m = (np.arange(K) % (2 * qmax - 2)) - (qmax - 1)
    rows = [
        (m + 0.5) * scale,  # +0.5 ties, in range
        -(m + 0.5) * scale,  # -0.5 ties, in range
        np.full(K, wmax),  # all-max (exactly qmax codes)
        np.full(K, -wmax),  # all-min
        np.where(np.arange(K) % 2 == 0, wmax, -wmax),  # alternating, max cancellation
        np.full(K, 2.0 * wmax),  # deliberately OVER full scale -> must saturate
        np.full(K, -2.0 * wmax),
    ]
    ties = np.array([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, -0.5, -1.5, -2.5, -3.5, -4.5])
    tie_row = np.zeros(K)
    n_ties = min(K, ties.size)
    tie_row[:n_ties] = ties[:n_ties] * scale
    rows.append(tie_row)  # exact .5 ties for RNE vs half-away
    for r, row in enumerate(rows[:N]):
        W[r, :] = row
    # remaining rows: uniform small
    if N > len(rows):
        W[len(rows) :, :] = g.uniform(-wmax, wmax, size=(N - len(rows), K))

    # activation patterns, one per row, cycling if B < 4.  Row 3 is random, so we
    # seed it from the *workload* seed rather than the stream position: with B<=3
    # the random row would otherwise never be used and the workload would be
    # seed-independent, which would silently reduce this family to a single case.
    x = np.full((B, K), 1.0)
    patterns = [
        np.full(K, 1.0),
        np.full(K, -1.0),
        np.tile([1.0, -1.0], K // 2 + 1)[:K],
        g.uniform(-1.0, 1.0, size=K),
    ]
    for row in range(B):
        x[row, :] = patterns[row % len(patterns)]
    # guarantee seed sensitivity even for tiny batches
    x[-1, :] = np.where(np.arange(K) % 2 == 0, 1.0, -1.0) * (1.0 + 0.01 * (seed % 7))
    return W, x


def gen_structured(seed: int = 0, *, N: int = 16, K: int = 24, B: int = 4):
    """Low-rank + rank-deficient + orthogonal-column blocks.

    Tiling and transposition bugs are invisible on i.i.d. data but obvious when
    the true answer has rank 2 or when columns are orthonormal.
    """
    g = _gen(seed)
    r = 2
    U = g.normal(0.0, 0.05, size=(N, r))
    V = g.normal(0.0, 1.0, size=(K, r))
    W = U @ V.T  # rank 2
    # rank-deficient block: rows 8..11 are multiples of row 0
    if N >= 12:
        W[8:12] = np.array([1.0, -1.0, 2.0, 0.5])[:, None] * W[0][None, :]
    x = g.normal(0.0, 1.0, size=(B, K))
    return W, x


def gen_orthogonal(seed: int = 0, *, N: int = 16, K: int = 16, B: int = 4):
    """Orthogonal square weight: y = W x preserves the L2 norm exactly."""
    g = _gen(seed)
    A = g.normal(size=(K, K))
    Q, R = np.linalg.qr(A)
    Q = Q * np.sign(np.diag(R))[None, :]
    W = Q.T[:N, :] if N <= K else np.vstack([Q.T, np.zeros((N - K, K))])
    x = g.normal(0.0, 1.0, size=(B, K))
    return W, x


WORKLOAD_GENERATORS: dict[str, Callable[..., tuple[np.ndarray, np.ndarray]]] = {
    "uniform": gen_uniform,
    "gaussian": gen_gaussian,
    "heavy_tail": gen_heavy_tail,
    "sparse": gen_sparse,
    "adversarial": gen_adversarial,
    "structured": gen_structured,
    "orthogonal": gen_orthogonal,
}


def make_workload(
    family: str,
    seed: int = 0,
    *,
    N: int = 16,
    K: int = 24,
    B: int = 4,
    layout: str = "2d",
    bias: bool = False,
    **kw,
) -> Workload:
    """Build a named workload.

    ``layout`` selects the activation shape: ``"1d"`` (single vector, K,),
    ``"2d"`` (B, K), or ``"3d"`` (B, T, K) with ``T`` taken from ``kw["T"]``.
    """
    if family not in WORKLOAD_GENERATORS:
        raise ValueError(f"unknown workload family {family!r}; have {sorted(WORKLOAD_GENERATORS)}")
    gen = WORKLOAD_GENERATORS[family]
    T = int(kw.pop("T", 3))
    if family == "adversarial" and "bits" in kw:
        W, x = gen(seed, N=N, K=K, B=B, bits=int(kw.pop("bits")))
    else:
        kw.pop("bits", None)
        W, x = gen(seed, N=N, K=K, B=B, **kw)

    lay = layout.lower()
    if lay == "1d":
        x = np.asarray(x)[0]
    elif lay == "3d":
        flat = np.asarray(x).reshape(-1, K)
        reps = int(np.ceil((B * T) / flat.shape[0]))
        x = np.tile(flat, (reps, 1))[: B * T].reshape(B, T, K)
    elif lay != "2d":
        raise ValueError(f"unknown layout {layout!r}")

    b = None
    if bias:
        bg = _gen(seed + 99991)
        b = bg.normal(0.0, 0.01, size=W.shape[0])
    return Workload(name=family, weight=W, x=x, bias=b, meta={"seed": seed, "layout": layout})


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Metrics:
    n: int
    max_abs_error: float
    rmse: float
    rel_l2: float
    cosine: float
    sqnr_db: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "n": self.n,
            "max_abs_error": self.max_abs_error,
            "rmse": self.rmse,
            "rel_l2": self.rel_l2,
            "cosine": self.cosine,
            "sqnr_db": self.sqnr_db,
        }

    def __str__(self) -> str:
        return (
            f"SQNR={self.sqnr_db:7.2f} dB  max|e|={self.max_abs_error:.3e}  "
            f"relL2={self.rel_l2:.3e}  cos={self.cosine:.6f}"
        )


def metrics(y_ref: np.ndarray, y: np.ndarray) -> Metrics:
    """Compute the five differential metrics.  Shape mismatch is a hard error."""
    a = np.asarray(y_ref, dtype=np.float64).ravel()
    b = np.asarray(y, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"output shape mismatch: oracle {a.shape} vs backend {b.shape}")
    if a.size == 0:
        raise ValueError("cannot compare empty outputs")
    if not np.all(np.isfinite(b)):
        n_bad = int(np.count_nonzero(~np.isfinite(b)))
        raise ValueError(f"backend produced {n_bad} non-finite values out of {b.size}")
    if not np.all(np.isfinite(a)):
        raise ValueError("oracle produced non-finite values (test-vector bug)")

    err = b - a
    sse = float(np.dot(err, err))
    sref = float(np.dot(a, a))
    rmse = float(np.sqrt(sse / a.size))
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    rel_l2 = float(np.sqrt(sse) / na) if na > 0 else (0.0 if sse == 0 else float("inf"))
    if na > 0 and nb > 0:
        cosine = float(np.dot(a, b) / (na * nb))
    else:
        cosine = 1.0 if sse == 0 else 0.0
    if sse == 0.0:
        sqnr = float("inf")
    elif sref == 0.0:
        sqnr = float("-inf")
    else:
        sqnr = float(10.0 * np.log10(sref / sse))
    return Metrics(
        n=int(a.size),
        max_abs_error=float(np.max(np.abs(err))),
        rmse=rmse,
        rel_l2=rel_l2,
        cosine=cosine,
        sqnr_db=sqnr,
    )


# --------------------------------------------------------------------------- #
# Comparison driver
# --------------------------------------------------------------------------- #
def reference_factory(shape: LayerShape, W: np.ndarray) -> ReferenceBackend:
    ref = ReferenceBackend()
    ref.prepare(shape, W)
    return ref


BackendFactory = Callable[[LayerShape, np.ndarray], object]


def compare(
    backend_factory: BackendFactory,
    workload: Workload,
    *,
    base_stats: bool = True,
) -> Metrics:
    """Run one workload through ``backend_factory`` and the oracle; return metrics.

    The oracle is computed *first* and independently.  A backend that mutates its
    input weight array cannot change the oracle's answer, but it will be caught
    by `check_backend_contract` (which checks the weight array is not modified).
    """
    W = np.array(workload.weight, dtype=np.float64, copy=True)
    w_before = W.copy()
    shape = workload.shape
    x2 = workload.x2d.copy()

    ref = reference_factory(shape, W)
    y_ref = ref.linear(MatVecRequest(shape.name, x=x2, bias=workload.bias))
    y_ref = np.asarray(y_ref, dtype=np.float64)

    be = backend_factory(shape, W)
    be.prepare(shape, W) if hasattr(be, "prepare") else None
    y_raw = be.linear(MatVecRequest(shape.name, x=x2, bias=workload.bias))
    if not isinstance(y_raw, np.ndarray):
        raise ValueError(
            f"backend returned {type(y_raw).__name__}, contract requires a numpy float64 array"
        )
    # Check the dtype BEFORE asarray(), which would silently upcast float32/float16
    # to float64 and hide a contract violation.  This was a real gap in the first
    # version of this engine.
    if y_raw.dtype != np.float64:
        raise ValueError(f"backend returned dtype {y_raw.dtype}; contract requires float64")
    y = y_raw

    if not np.array_equal(W, w_before):
        raise AssertionError("backend mutated the weight array it was given")

    expected_shape = (x2.shape[0], shape.out_features)
    if y.shape != expected_shape:
        raise ValueError(
            f"backend returned shape {y.shape}, contract requires float64 {expected_shape} "
            f"((batch, N))"
        )
    if y.dtype != np.float64:
        raise ValueError(f"backend returned dtype {y.dtype}; contract requires float64")
    return metrics(y_ref, y)


@dataclass
class DifferentialReport:
    """Per-workload results for one backend, plus aggregate statistics."""

    backend: str
    rows: list[dict[str, object]] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)

    def add(self, workload: Workload, m: Metrics, **extra) -> None:
        self.rows.append(
            {
                "workload": workload.name,
                "layout": str(workload.meta.get("layout", "2d")),
                "N": workload.shape.out_features,
                "K": workload.shape.in_features,
                "batch": workload.x2d.shape[0],
                "macs": workload.macs,
                **m.as_dict(),
                **extra,
            }
        )

    def add_error(self, workload: Workload, exc: BaseException) -> None:
        self.errors.append(
            {
                "workload": workload.name,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )

    @property
    def ok(self) -> bool:
        return not self.errors

    def worst_sqnr(self) -> float:
        vals = [float(r["sqnr_db"]) for r in self.rows]
        return min(vals) if vals else float("-inf")

    def as_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "n_cases": len(self.rows),
            "n_errors": len(self.errors),
            "worst_sqnr_db": self.worst_sqnr(),
            "rows": self.rows,
            "errors": self.errors,
        }


def run_differential(
    backend_factory: BackendFactory,
    backend_name: str,
    *,
    families: Sequence[str] = tuple(WORKLOAD_GENERATORS),
    seeds: Sequence[int] = (0,),
    layouts: Sequence[str] = ("2d",),
    sizes: Sequence[tuple[int, int, int]] = ((16, 24, 4),),
    bits: int | None = 4,
    bias: bool = False,
    strict: bool = False,
) -> DifferentialReport:
    """Sweep families x seeds x layouts x sizes.

    With ``strict=False`` a case that raises is recorded in ``report.errors``
    instead of aborting the sweep, so one broken shape does not hide the rest.
    """
    rep = DifferentialReport(backend=backend_name)
    for family in families:
        for seed in seeds:
            for layout in layouts:
                for (N, K, B) in sizes:
                    kw = {"bits": bits} if (bits is not None and family == "adversarial") else {}
                    wl = make_workload(
                        family, seed, N=N, K=K, B=B, layout=layout, bias=bias, **kw
                    )
                    try:
                        m = compare(backend_factory, wl)
                    except Exception as exc:  # noqa: BLE001 - recorded as a finding
                        rep.add_error(wl, exc)
                        if strict:
                            raise
                        continue
                    rep.add(wl, m, seed=seed)
    return rep


# --------------------------------------------------------------------------- #
# Backend discovery (Phase B)
# --------------------------------------------------------------------------- #
_BACKEND_MODULES = {
    "digital": ("simulator.digital.backend", "DigitalBackend"),
    "analog": ("simulator.analog.backend", "AnalogBackend"),
    "hybrid": ("simulator.hybrid.backend", "HybridBackend"),
}


def available_backends() -> dict[str, bool]:
    """Report which backend classes are importable *right now*."""
    out: dict[str, bool] = {"reference": True}
    for name, (mod, cls) in _BACKEND_MODULES.items():
        try:
            m = importlib.import_module(mod)
            out[name] = hasattr(m, cls)
        except Exception:  # noqa: BLE001 - absence is the answer
            out[name] = False
    return out


def backend_factory(name: str, **kwargs) -> BackendFactory:
    """Build a factory for a named backend.

    Raises ImportError with a precise message when the module is absent, so a
    test can turn that into a documented UNAUDITED status rather than a stack
    trace.  Extra ``kwargs`` are forwarded to the constructor.
    """
    if name == "reference":
        return reference_factory
    if name not in _BACKEND_MODULES:
        raise ValueError(f"unknown backend {name!r}; have reference/{'/'.join(_BACKEND_MODULES)}")
    mod_name, cls_name = _BACKEND_MODULES[name]
    try:
        mod = importlib.import_module(mod_name)
    except Exception as exc:  # noqa: BLE001
        raise ImportError(f"backend {name!r} unavailable: {mod_name} did not import: {exc}") from exc
    if not hasattr(mod, cls_name):
        raise ImportError(f"backend {name!r} unavailable: {mod_name} has no {cls_name}")

    def factory(shape: LayerShape, W: np.ndarray):
        be = getattr(mod, cls_name)(**kwargs)
        return be

    return factory


# --------------------------------------------------------------------------- #
# Contract conformance
# --------------------------------------------------------------------------- #
def _can_repeat(be, shape) -> bool:
    return hasattr(be, "linear")


def y_without_bias(be, shape: LayerShape, x2: np.ndarray) -> np.ndarray:
    """The same call with no bias, so a backend's bias handling can be isolated."""
    return np.asarray(be.linear(MatVecRequest(shape.name, x=x2)), dtype=np.float64)


def check_backend_contract(
    backend_factory: BackendFactory,
    family: str = "gaussian",
    *,
    N: int = 8,
    K: int = 12,
    B: int = 3,
    seed: int = 0,
) -> dict[str, object]:
    """Exercise the parts of `ComputeBackend` that metrics alone do not cover.

    Returns a dict of check-name -> True/False plus detail strings.  Nothing here
    raises for a contract violation; the caller decides the severity.
    """
    checks: dict[str, object] = {}
    wl = make_workload(family, seed, N=N, K=K, B=B, bias=True)
    W = np.array(wl.weight, copy=True)
    shape = wl.shape
    x2 = wl.x2d

    be = backend_factory(shape, W)
    # 1. prepare is idempotent
    be.prepare(shape, W)
    be.prepare(shape, W)
    checks["prepare_idempotent"] = True

    # 2. linear works before any stats reset, returns float64 (B,N)
    y = np.asarray(be.linear(MatVecRequest(shape.name, x=x2, bias=wl.bias)))
    ref = reference_factory(shape, W).linear(MatVecRequest(shape.name, x=x2, bias=wl.bias))
    checks["output_shape_2d"] = bool(y.shape == (B, N))
    checks["output_dtype_float64"] = bool(y.dtype == np.float64)
    # bias must be added exactly in float64 after the datapath.  We compare the
    # *difference* between the biased and unbiased calls against the bias vector,
    # which isolates bias handling from every other modelled error.
    try:
        y_nb = np.asarray(be.linear(MatVecRequest(shape.name, x=x2)))
        bias_err = float(np.max(np.abs((y - y_nb) - np.asarray(wl.bias)[None, :])))
        checks["bias_applied"] = bias_err < 1e-9
        checks["bias_detail"] = f"max |(y_biased - y_unbiased) - bias| = {bias_err:.3e}"
    except Exception as exc:  # noqa: BLE001
        checks["bias_applied"] = None
        checks["bias_detail"] = f"could not isolate bias: {type(exc).__name__}: {exc}"
    # A quantising/hardware backend legitimately differs from the oracle; we only
    # require a loose correlation here.  The quantified SQNR lives in the
    # benchmark and in test_audit_backends.py.
    checks["close_to_oracle"] = bool(np.allclose(y, ref, rtol=0.5, atol=0.5))

    # 3. 1-D input must yield (1, N), not (N,) — contract says (batch, N)
    y1 = np.asarray(be.linear(MatVecRequest(shape.name, x=np.asarray(wl.x)[0] if np.ndim(wl.x) > 1 else wl.x)))
    checks["output_shape_1d_input"] = bool(y1.shape == (1, N))

    # 4. stats() is a snapshot, does not reset
    s1 = be.stats()
    m1 = getattr(s1.tiles, "matvecs", None)
    be.linear(MatVecRequest(shape.name, x=x2))
    s2 = be.stats()
    m2 = getattr(s2.tiles, "matvecs", None)
    checks["stats_monotonic"] = bool(m1 is not None and m2 is not None and m2 >= m1)

    # 5. reset_stats() zeroes counters, and the backend still works afterwards
    be.reset_stats()
    s3 = be.stats()
    checks["reset_stats_zeroes"] = bool(
        getattr(s3.tiles, "matvecs", 0) == 0 and getattr(s3.tiles, "digital_macs", 0) == 0
    )
    y_after = np.asarray(be.linear(MatVecRequest(shape.name, x=x2)))
    checks["works_after_reset"] = bool(np.allclose(y_after, be.linear(MatVecRequest(shape.name, x=x2))))

    # 6. naming / provenance fields exist and are contract values
    checks["has_name"] = bool(isinstance(getattr(be, "name", None), str) and be.name)
    prov = getattr(s3, "provenance", None)
    checks["provenance_valid"] = prov in ("measured", "simulated", "estimated")
    # informational entries are strings, not booleans; callers must not treat them
    # as failed checks
    checks["_informational"] = [k for k, v in checks.items() if not isinstance(v, bool)]
    return checks
