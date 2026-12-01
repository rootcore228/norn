"""Independent statistics for Norn verification.

Why this file exists
====================
Every accuracy claim in a report is a comparison between two noisy processes.
A single run of a stochastic backend (device variation, ADC noise, seed) is not
a result.  This module supplies the two things a reviewer needs in order to
believe a number:

* a **multi-seed protocol** that refuses to call one run conclusive, and
* **confidence intervals** on the mean, both parametric (Student-t) and
  non-parametric (percentile bootstrap).

Attribution (be precise about what is ours)
===========================================
Implemented here, in numpy, from the textbook definitions:

* Welch's unequal-variance t statistic and its Welch-Satterthwaite degrees of
  freedom (Welch 1947).
* the percentile bootstrap for the sample mean, with a seeded generator so the
  interval is reproducible (Efron 1979).
* the Student-t confidence interval ``mean +/- t_{1-a/2, n-1} * s/sqrt(n)``.

Not implemented here, cited as a library call:

* The Student-t tail probability / quantile need the regularised incomplete
  beta function ``I_x(a, b)``.  We call ``scipy.special.betainc`` for it rather
  than re-deriving a continued fraction.  This is a library call and is named
  as one; it is *not* an in-house implementation.  The relation used is
  ``P(|T| > t) = I_{nu/(nu+t^2)}(nu/2, 1/2)`` for ``T ~ t_nu``.

Nothing here touches ``scipy.stats``; the test for this module checks that.

The "refuse to be conclusive" rule
==================================
``Summary.conclusive`` is False for a single seed, and
``Summary.assert_conclusive()`` raises.  There is no code path that silently
turns one run into a headline number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
from scipy.special import betainc

__all__ = [
    "welch_t_test",
    "student_t_sf",
    "student_t_ppf",
    "bootstrap_ci",
    "mean_ci",
    "Summary",
    "MultiSeedResult",
    "run_multiseed",
]


# --------------------------------------------------------------------------- #
# Student-t distribution helpers (scipy.special.betainc for the incomplete beta)
# --------------------------------------------------------------------------- #
def student_t_sf(t: float, df: float) -> float:
    """Two-sided tail probability ``P(|T| >= |t|)`` for ``T ~ t_df``.

    Uses ``P(|T| >= t) = I_{df/(df+t^2)}(df/2, 1/2)``.  ``betainc`` is a
    ``scipy.special`` library call (see module docstring).
    """
    t = float(t)
    df = float(df)
    if not np.isfinite(df) or df <= 0:
        raise ValueError(f"df must be positive and finite, got {df}")
    if not np.isfinite(t):
        return 0.0
    x = df / (df + t * t)
    return float(np.clip(betainc(df / 2.0, 0.5, x), 0.0, 1.0))


def student_t_ppf(q: float, df: float) -> float:
    """Quantile of ``t_df`` for ``q`` in (0.5, 1), by bisection on `student_t_sf`.

    We only need upper-tail quantiles (0.9 .. 0.9999), which are well behaved.
    """
    q = float(q)
    df = float(df)
    if not 0.5 < q < 1.0:
        raise ValueError("student_t_ppf is implemented for 0.5 < q < 1")
    # P(T <= t) = q  <=>  P(|T| >= t) = 2*(1-q)
    target = 2.0 * (1.0 - q)
    lo, hi = 0.0, 1.0
    while student_t_sf(hi, df) > target:
        hi *= 2.0
        if hi > 1e12:  # pragma: no cover - defensive
            raise RuntimeError("failed to bracket t quantile")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if student_t_sf(mid, df) > target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-14 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------- #
# Welch's t-test
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class WelchResult:
    """Result of Welch's unequal-variance t-test."""

    t: float
    df: float
    p_value: float
    mean_a: float
    mean_b: float
    n_a: int
    n_b: int
    diff: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "t": self.t,
            "df": self.df,
            "p_value": self.p_value,
            "mean_a": self.mean_a,
            "mean_b": self.mean_b,
            "n_a": self.n_a,
            "n_b": self.n_b,
            "diff": self.diff,
        }

    def significant(self, alpha: float = 0.05) -> bool:
        return self.p_value < alpha


def welch_t_test(a: Sequence[float], b: Sequence[float]) -> WelchResult:
    """Welch's t-test for a difference in means without assuming equal variance.

    ``t = (ma - mb) / sqrt(sa^2/na + sb^2/nb)``
    ``df = (sa^2/na + sb^2/nb)^2 / ((sa^2/na)^2/(na-1) + (sb^2/nb)^2/(nb-1))``

    Degenerate cases are explicit, not silently mis-reported:

    * both samples constant and equal   -> t = 0, p = 1
    * both samples constant, unequal    -> t = +/-inf, p = 0
    * one sample constant                -> variance of that arm is 0; the
      standard formula still applies, so we let it through.
    * n < 2 in either arm               -> ValueError (no test is possible)
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 2 or b.size < 2:
        raise ValueError(
            f"Welch's t-test needs n>=2 per arm, got n_a={a.size}, n_b={b.size}. "
            "A single seed cannot support a test."
        )
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Welch's t-test received non-finite observations")

    na, nb = a.size, b.size
    ma, mb = float(a.mean()), float(b.mean())
    va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
    se2 = va / na + vb / nb
    diff = ma - mb

    if se2 == 0.0:
        if diff == 0.0:
            return WelchResult(0.0, float(na + nb - 2), 1.0, ma, mb, na, nb, diff)
        return WelchResult(
            float(np.sign(diff) * np.inf), float(na + nb - 2), 0.0, ma, mb, na, nb, diff
        )

    t = diff / np.sqrt(se2)
    df_num = se2**2
    df_den = (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
    df = df_num / df_den if df_den > 0 else float(na + nb - 2)
    return WelchResult(float(t), float(df), student_t_sf(t, df), ma, mb, na, nb, diff)


# --------------------------------------------------------------------------- #
# Confidence intervals
# --------------------------------------------------------------------------- #
def bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    statistic: Callable[..., np.ndarray] = np.mean,
) -> tuple[float, float]:
    """Percentile bootstrap CI for `statistic` (default: the mean).

    Resampling is done with a seeded ``numpy.random.Generator`` so the interval
    is reproducible; it is *not* the global RNG (contract hard rule 2).
    """
    x = np.asarray(values, dtype=np.float64).ravel()
    if x.size < 2:
        raise ValueError("bootstrap_ci needs at least 2 observations")
    if not np.all(np.isfinite(x)):
        raise ValueError("bootstrap_ci received non-finite observations")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0,1)")
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, x.size, size=(int(n_boot), x.size))
    stats = statistic(x[idx], axis=1)
    lo, hi = np.quantile(stats, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def mean_ci(
    values: Sequence[float],
    *,
    alpha: float = 0.05,
    method: str = "auto",
    n_boot: int = 10_000,
    seed: int = 0,
) -> tuple[float, float, str]:
    """Confidence interval for the mean.

    ``method="auto"`` uses the Student-t interval for n < 20 (small samples are
    the normal case for a multi-seed simulator run, where the bootstrap has too
    few distinct resamples to be informative) and the percentile bootstrap
    otherwise.

    Returns ``(low, high, method_used)``.
    """
    x = np.asarray(values, dtype=np.float64).ravel()
    if x.size < 2:
        raise ValueError(
            "mean_ci needs >= 2 seeds; a single seed has no estimable interval "
            "and must not be reported as conclusive"
        )
    m = str(method).lower()
    if m == "auto":
        m = "t" if x.size < 20 else "bootstrap"
    if m == "t":
        n = x.size
        s = float(x.std(ddof=1))
        sem = s / np.sqrt(n)
        tq = student_t_ppf(1.0 - alpha / 2.0, n - 1)
        mu = float(x.mean())
        return mu - tq * sem, mu + tq * sem, "student-t"
    if m == "bootstrap":
        lo, hi = bootstrap_ci(x, n_boot=n_boot, alpha=alpha, seed=seed)
        return lo, hi, "percentile-bootstrap"
    raise ValueError(f"unknown CI method {method!r}")


# --------------------------------------------------------------------------- #
# Summaries and the multi-seed protocol
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Summary:
    """A multi-seed summary.  Never hides how many seeds produced it."""

    name: str
    n_seeds: int
    mean: float
    std: float
    sem: float
    ci_low: float
    ci_high: float
    ci_method: str
    alpha: float
    values: tuple[float, ...] = field(default=(), repr=False)

    @property
    def ci_halfwidth(self) -> float:
        return 0.5 * (self.ci_high - self.ci_low)

    @property
    def conclusive(self) -> bool:
        """A result is conclusive only with at least 2 independent seeds."""
        return self.n_seeds >= 2

    @property
    def strength(self) -> str:
        if self.n_seeds < 2:
            return "none"
        if self.n_seeds < 5:
            return "weak"
        return "ok"

    def assert_conclusive(self) -> "Summary":
        if not self.conclusive:
            raise ValueError(
                f"result {self.name!r} is based on {self.n_seeds} seed(s); "
                "Norn refuses to report a single-seed result as conclusive"
            )
        return self

    def format(self, unit: str = "") -> str:
        u = f" {unit}" if unit else ""
        return (
            f"{self.name}: {self.mean:.6g}{u} "
            f"[{self.ci_low:.6g}, {self.ci_high:.6g}] "
            f"(95% CI, {self.ci_method}, n={self.n_seeds}, "
            f"sd={self.std:.3g}, strength={self.strength})"
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "n_seeds": self.n_seeds,
            "mean": self.mean,
            "std": self.std,
            "sem": self.sem,
            "ci95_low": self.ci_low,
            "ci95_high": self.ci_high,
            "ci_method": self.ci_method,
            "alpha": self.alpha,
            "conclusive": self.conclusive,
            "strength": self.strength,
        }


def summarize(
    values: Sequence[float],
    name: str = "metric",
    *,
    alpha: float = 0.05,
    ci_method: str = "auto",
    n_boot: int = 10_000,
    seed: int = 0,
) -> Summary:
    """Summarise one metric across seeds, refusing n=1 as conclusive."""
    x = np.asarray(values, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError(f"no observations for {name!r}")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"non-finite observations for {name!r}")
    n = int(x.size)
    mu = float(x.mean())
    if n == 1:
        return Summary(
            name=name,
            n_seeds=1,
            mean=mu,
            std=0.0,
            sem=0.0,
            ci_low=mu,
            ci_high=mu,
            ci_method="none",
            alpha=alpha,
            values=tuple(float(v) for v in x),
        )
    lo, hi, used = mean_ci(x, alpha=alpha, method=ci_method, n_boot=n_boot, seed=seed)
    return Summary(
        name=name,
        n_seeds=n,
        mean=mu,
        std=float(x.std(ddof=1)),
        sem=float(x.std(ddof=1) / np.sqrt(n)),
        ci_low=float(lo),
        ci_high=float(hi),
        ci_method=used,
        alpha=alpha,
        values=tuple(float(v) for v in x),
    )


@dataclass
class MultiSeedResult:
    """Per-seed metric values plus one `Summary` per metric."""

    seeds: tuple[int, ...]
    per_seed: tuple[dict[str, float], ...]
    summaries: dict[str, Summary]
    errors: tuple[str, ...] = ()

    @property
    def n_seeds(self) -> int:
        return len(self.seeds)

    def summary(self) -> dict[str, object]:
        return {k: v.as_dict() for k, v in self.summaries.items()}

    def format(self) -> str:
        return "\n".join(s.format() for s in self.summaries.values())


def run_multiseed(
    fn: Callable[[int], Mapping[str, float] | float],
    seeds: Iterable[int],
    *,
    alpha: float = 0.05,
    ci_method: str = "auto",
    strict: bool = True,
) -> MultiSeedResult:
    """Run ``fn(seed)`` for each seed and summarise every returned metric.

    ``fn`` may return a float (a single unnamed metric) or a mapping of
    metric-name -> float.  If a seed raises, the error is recorded; with
    ``strict=True`` (default) the exception is re-raised after all seeds are
    attempted, because a backend that crashes on some seeds has not produced a
    result at all.
    """
    seed_list = tuple(int(s) for s in seeds)
    if not seed_list:
        raise ValueError("run_multiseed requires at least one seed")

    per_seed: list[dict[str, float]] = []
    errors: list[str] = []
    for s in seed_list:
        try:
            out = fn(s)
        except Exception as exc:  # noqa: BLE001 - recorded, then re-raised
            errors.append(f"seed {s}: {type(exc).__name__}: {exc}")
            continue
        if isinstance(out, Mapping):
            rec = {str(k): float(v) for k, v in out.items()}
        else:
            rec = {"value": float(out)}
        rec["seed"] = float(s)
        per_seed.append(rec)

    if errors and strict:
        raise RuntimeError(
            "run_multiseed: some seeds failed:\n  " + "\n  ".join(errors)
        )

    names: list[str] = []
    for rec in per_seed:
        for k in rec:
            if k not in names:
                names.append(k)
    summaries: dict[str, Summary] = {}
    for name in names:
        vals = [rec[name] for rec in per_seed if name in rec]
        if vals:
            summaries[name] = summarize(
                vals, name, alpha=alpha, ci_method=ci_method, seed=seed_list[0]
            )
    return MultiSeedResult(
        seeds=seed_list, per_seed=tuple(per_seed), summaries=summaries, errors=tuple(errors)
    )
