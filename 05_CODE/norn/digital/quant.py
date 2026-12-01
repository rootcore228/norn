"""Fixed-point quantisation of weights and activations.

The model is symmetric affine quantisation (COMPONENT_CONTRACT.md §3)::

    qmax  = 2**(bits-1) - 1                 # symmetric: -2**(bits-1) is unused
    scale = max|x| / qmax                   # per-tensor, or per slice along `axis`
    code  = clip(RNE(x / scale), -qmax, qmax)      <- the only rounding in the datapath
    x_hat = code * scale

Everything here is *declared hardware behaviour*: the scale is stored in a
register, the reciprocal multiply is an integer/FP constant in a real
accelerator, and the rounding is round-to-nearest-even because that is one XOR
on the LSB of a binary multiplier (see `norn.core.fixedpoint`).  The
accumulator never rounds; see `norn.digital.mac` and `norn.digital.requant`.

Three calibration strategies are provided, in increasing cost and accuracy:

``max-abs`` (`QuantCalibration.from_tensor`)
    The textbook choice the oracle uses (`affine_quantize_ref`).  The scale is
    set so the single largest magnitude exactly hits ``qmax``.  Cheap (one
    reduction) and it never clips a value, but it spends its range on the
    extreme tail: for a heavy-tailed weight row, 99% of the codes are crowded
    into a fraction of the levels.

``mse-search`` (`QuantCalibration.from_mse_search`)
    Chooses the scale that *minimises reconstruction MSE*, which is the right
    objective because the next layer consumes ``sum_k w_hat[k] x[k]``, and the
    error that matters is the L2 error of the weights, not the max.  Because the
    quantiser clips, the MSE is not monotone in the scale and the optimum is
    strictly below ``max|x|/qmax`` when the tail is sparse.  We measure this
    (tests/unit/test_digital_quant.py, experiments/a2/raw_data/digital_sweep.json).

``per-group`` (`quantize_per_group`)
    One scale per ``group_size`` contiguous weights along K, which is what every
    production INT4 accelerator does (GPTQ/AWQ block sizes 32–128).  The error
    variance of a uniform quantiser is ``Delta**2/12`` with ``Delta =
    2*max|w_group|/qmax``, so halving the group's dynamic range quarters the
    error power.  Grouping is therefore the single largest accuracy lever at
    4 bits; its cost is one scale per group (``K/group_size`` extra multiplies
    per output, done after accumulation) and it breaks the "fold the weight
    scale into the accumulator" trick, so the datapath must accumulate per
    group -- which `simulator.digital.pipeline` models.

Activation quantisation has no calibration data at run time, so the scale is
computed from the current token batch: per-tensor (one scale for the whole
``(B, K)`` tile) or per-token (one scale per row).  Per-token is what real
serving stacks use because activation outliers are *token*-localised; it costs
``B`` scalars and a per-row accumulator multiply.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from norn.core.contracts import QuantSpec, QuantTensor
from norn.core.fixedpoint import saturate_int

__all__ = [
    "quantize",
    "dequantize",
    "QuantCalibration",
    "quantize_activations",
    "quantize_per_group",
    "GroupedQuantTensor",
    "normalize_axis",
    "broadcast_scale",
    "sqnr_db",
    "max_abs_error",
    "cosine_similarity",
    "error_report",
]


# --------------------------------------------------------------------------- #
# Axis / scale plumbing
# --------------------------------------------------------------------------- #
def normalize_axis(axis: int | None, ndim: int) -> int | None:
    """Validate and canonicalise a scale axis for an ``ndim``-D tensor."""
    if axis is None:
        return None
    if ndim == 0:
        raise ValueError("cannot use a per-axis scale on a 0-D tensor")
    if not -ndim <= axis < ndim:
        raise ValueError(f"axis={axis} out of range for a {ndim}-D tensor")
    return axis % ndim


def broadcast_scale(scale, ndim: int, axis: int | None) -> np.ndarray:
    """Reshape a per-axis scale vector so numpy broadcasts it along `axis`.

    A per-channel scale of shape ``(N,)`` must multiply the *first* axis of an
    ``(N, K)`` code array, which plain broadcasting would do along the last
    axis.  Every place that applies a scale goes through this helper so the
    orientation bug cannot reappear.  (This is the same reshape
    `QuantTensor.dequantize` performs.)
    """
    s = np.asarray(scale, dtype=np.float64)
    if axis is None or s.ndim == 0:
        return s.reshape(())
    if s.ndim != 1:
        raise ValueError(f"per-axis scale must be 1-D, got shape {s.shape}")
    shape = [1] * ndim
    shape[axis] = s.shape[0]
    return s.reshape(shape)


def _maxabs_scale(a: np.ndarray, spec: QuantSpec):
    """The oracle's rule: ``max|x| / qmax``, with 1.0 for an all-zero slice."""
    qmax = spec.qmax
    if spec.axis is None:
        amax = float(np.max(np.abs(a))) if a.size else 0.0
        return amax / qmax if amax > 0.0 else 1.0
    red = tuple(i for i in range(a.ndim) if i != spec.axis)
    if a.size == 0:
        return np.ones(a.shape[spec.axis], dtype=np.float64)
    amax = np.max(np.abs(a), axis=red)
    return np.where(amax > 0.0, amax / qmax, 1.0).astype(np.float64)


# --------------------------------------------------------------------------- #
# Core quantise / dequantise
# --------------------------------------------------------------------------- #
def quantize(
    x,
    spec: QuantSpec,
    scale=None,
) -> QuantTensor:
    """Quantise ``x`` to ``spec`` (symmetric, RNE, saturating).

    Parameters
    ----------
    x
        Float array.  Unquantised values in the layer's real units.
    spec
        Declares the code width and the scale axis (``None`` for per-tensor,
        ``0`` for per-output-channel on an ``(N, K)`` weight, ``0`` for
        per-token on a ``(B, K)`` activation batch).
    scale
        Optional pre-computed scale (scalar or length ``x.shape[axis]``).
        Passing a calibrated scale is what separates *calibration* (offline,
        weight-dependent) from *execution* (identical for every call).  When
        omitted the max-abs rule is used, which reproduces
        `simulator.mathematical.reference.affine_quantize_ref` exactly.

    Rounding happens exactly once, here, in `saturate_int`: RNE then clamp to
    ``[-qmax, qmax]``.  Clamping is saturation, never wraparound: a weight that
    is 2% too large must not flip sign.
    """
    a = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError("quantize received non-finite input")
    axis = normalize_axis(spec.axis, a.ndim)

    if scale is None:
        s = _maxabs_scale(a, spec)
        s_out: float | np.ndarray = s
    else:
        s = np.asarray(scale, dtype=np.float64)
        if np.any(~np.isfinite(s)):
            raise ValueError("scale must be finite")
        if np.any(s <= 0.0):
            raise ValueError("symmetric quantisation requires scale > 0")
        if axis is None:
            if s.size != 1:
                raise ValueError("per-tensor quantisation needs a scalar scale")
            s = s.reshape(())
            s_out = float(s)
        else:
            if s.shape != (a.shape[axis],):
                raise ValueError(
                    f"scale for axis={axis} must have shape ({a.shape[axis]},), got {s.shape}"
                )
            s_out = s.astype(np.float64)
    s_b = broadcast_scale(s, a.ndim, axis)
    codes = saturate_int(a / s_b, spec.bits)
    return QuantTensor(codes=codes, scale=s_out, spec=spec)


def dequantize(qt: QuantTensor) -> np.ndarray:
    """Real-valued tensor approximated by `qt` (delegates to the contract type)."""
    return qt.dequantize()


def quantize_activations(x, bits: int, per_token: bool = True) -> QuantTensor:
    """Quantise an activation batch ``(B, K)`` with a per-token or per-tensor scale.

    ``per_token=True`` gives one scale per row (one per token), which is the
    standard serving choice: activation outliers are concentrated in a few
    tokens, and a single per-tensor scale lets one outlier token destroy the
    resolution of every other token.  ``per_token=False`` is the cheap path
    (one scalar register, and the scale folds into a single output multiply).
    """
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    if a.ndim != 2:
        raise ValueError(f"activations must be (B, K), got {a.shape}")
    axis = 0 if per_token else None
    return quantize(a, QuantSpec(bits=bits, axis=axis))


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def _rows_view(a: np.ndarray, axis: int | None) -> tuple[np.ndarray, tuple]:
    """Collapse everything except `axis` so each row is an independent slice."""
    if axis is None:
        return a.reshape(1, -1), a.shape
    moved = np.moveaxis(a, axis, 0)
    return moved.reshape(moved.shape[0], -1), a.shape


def _mse_rows(rows: np.ndarray, scale_col: np.ndarray, qmax: int) -> np.ndarray:
    """Per-row MSE of the symmetric uniform quantiser at ``scale_col``."""
    codes = np.clip(np.rint(rows / scale_col), -qmax, qmax)
    d = rows - codes * scale_col
    return np.einsum("ij,ij->i", d, d)


@dataclass(frozen=True)
class QuantCalibration:
    """A scale plus the format it belongs to.

    ``objective`` is the mean reconstruction MSE at the chosen scale and
    ``baseline_objective`` the same quantity for the max-abs scale, so an
    experiment can state *how much* MSE search bought instead of asserting that
    it is better.
    """

    spec: QuantSpec
    scale: float | np.ndarray
    method: str = "maxabs"
    objective: float = 0.0
    baseline_objective: float = 0.0

    # -- constructors ------------------------------------------------------- #
    @classmethod
    def from_tensor(cls, w, bits: int, axis: int | None = None) -> "QuantCalibration":
        """Max-abs calibration: the scale the oracle uses."""
        a = np.asarray(w, dtype=np.float64)
        axis = normalize_axis(axis, a.ndim)
        spec = QuantSpec(bits=bits, axis=axis)
        s = _maxabs_scale(a, spec)
        rows, _ = _rows_view(a, axis)
        sb = np.asarray(s, dtype=np.float64).reshape(-1, 1) if axis is not None else float(s)
        obj = float(np.mean(_mse_rows(rows, sb, spec.qmax))) if a.size else 0.0
        return cls(spec=spec, scale=s, method="maxabs", objective=obj, baseline_objective=obj)

    @classmethod
    def from_mse_search(
        cls,
        w,
        bits: int,
        axis: int | None = None,
        *,
        n_grid: int = 40,
        n_refine: int = 4,
        refine_points: int = 9,
        seed_fraction: float = 1.0 / 8.0,
    ) -> "QuantCalibration":
        """MSE-minimising scale search (coarse geometric grid + local refinement).

        The admissible region is ``(0, max|w|/qmax]``: above it nothing clips,
        and the error is strictly increasing in the scale because
        ``sum_i (w_i - s*round(w_i/s))**2`` grows with ``s`` once every value
        lands in the same code.  Below it, clipping trades tail error against
        finer steps.  The function is piecewise smooth with many local minima
        (every time a code boundary crosses a sample), so a golden-section
        search is not safe; we scan a geometric grid ``max|w|/qmax *
        [seed_fraction, 1]`` and then refine geometrically around the best
        point, which is deterministic, vectorised and ~60 evaluations per
        channel.

        Cost is ``n_evaluations * numel`` float ops, chunked over channels so
        peak memory stays ``O(chunk * grid * group_size)``.
        """
        a = np.asarray(w, dtype=np.float64)
        axis = normalize_axis(axis, a.ndim)
        spec = QuantSpec(bits=bits, axis=axis)
        qmax = spec.qmax
        rows, _ = _rows_view(a, axis)
        n_rows, m = rows.shape

        amax = np.max(np.abs(rows), axis=1) if m else np.zeros(n_rows)
        base = np.where(amax > 0.0, amax / qmax, 1.0)
        zero = amax <= 0.0

        # Candidate multipliers, geometric from seed_fraction to 1.0.
        t_grid = np.geomspace(seed_fraction, 1.0, n_grid)

        # Chunk rows so that chunk * n_grid * m stays bounded (4M elements).
        chunk = max(1, min(n_rows, int(4_000_000 // max(1, n_grid * max(m, 1)))))
        best_t = np.ones(n_rows)
        best_err = np.full(n_rows, np.inf)
        for lo in range(0, n_rows, chunk):
            hi = min(n_rows, lo + chunk)
            r = rows[lo:hi]
            s_base = base[lo:hi, None]
            # (chunk, n_grid)
            err = np.empty((hi - lo, n_grid))
            for j, t in enumerate(t_grid):
                err[:, j] = _mse_rows(r, s_base * t, qmax)
            j_best = np.argmin(err, axis=1)
            best_t[lo:hi] = t_grid[j_best]
            best_err[lo:hi] = err[np.arange(hi - lo), j_best]

        # Local geometric refinement around the coarse winner.
        span = (1.0 - seed_fraction) / (n_grid - 1)
        for _ in range(n_refine):
            lo_t = np.maximum(best_t * (1.0 - span), 1e-6)
            hi_t = np.minimum(best_t * (1.0 + span), 1.0)
            offsets = np.linspace(-1.0, 1.0, refine_points)
            for lo in range(0, n_rows, chunk):
                hi = min(n_rows, lo + chunk)
                r = rows[lo:hi]
                s_base = base[lo:hi, None]
                cand = (lo_t[lo:hi, None] + (hi_t - lo_t)[lo:hi, None] *
                        (offsets[None, :] + 1.0) / 2.0)
                err = np.empty((hi - lo, refine_points))
                for j in range(refine_points):
                    err[:, j] = _mse_rows(r, s_base * cand[:, j:j + 1], qmax)
                j_best = np.argmin(err, axis=1)
                improved = err[np.arange(hi - lo), j_best] < best_err[lo:hi]
                sel = np.where(improved)
                best_t[lo:hi][sel] = cand[sel[0], j_best[sel]]
                best_err[lo:hi][sel] = err[sel[0], j_best[sel]]
            span *= 0.3

        best_t = np.where(zero, 1.0, best_t)
        scales = base * best_t
        # Report the objective at the max-abs scale for comparison.
        sb_max = np.where(zero, 1.0, base)[:, None]
        base_err = _mse_rows(rows, sb_max, qmax)

        if axis is None:
            return cls(
                spec=spec,
                scale=float(scales[0]),
                method="mse",
                objective=float(best_err[0]),
                baseline_objective=float(base_err[0]),
            )
        return cls(
            spec=spec,
            scale=scales,
            method="mse",
            objective=float(np.mean(best_err)),
            baseline_objective=float(np.mean(base_err)),
        )

    # -- use ---------------------------------------------------------------- #
    def quantize(self, x) -> QuantTensor:
        """Apply this calibration to any tensor with the same axis length."""
        return quantize(x, self.spec, scale=self.scale)

    @property
    def improvement(self) -> float:
        """Fractional MSE reduction vs max-abs (0.0 when identical)."""
        if self.baseline_objective <= 0.0:
            return 0.0
        return 1.0 - self.objective / self.baseline_objective

    def to_dict(self) -> dict:
        return {
            "bits": self.spec.bits,
            "axis": self.spec.axis,
            "method": self.method,
            "objective": self.objective,
            "baseline_objective": self.baseline_objective,
            "improvement": self.improvement,
        }


# --------------------------------------------------------------------------- #
# Grouped quantisation (block-wise INT4)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GroupedQuantTensor:
    """Codes with one scale per (slice along ``axes[:-1]``, group along K).

    ``scales`` has shape ``(*batch_shape, n_groups)``.  Grouping is along the
    last axis, which is K for both ``(N, K)`` weights and ``(B, K)``
    activations, so the same object serves both.
    """

    codes: np.ndarray  # int32, (*batch_shape, K_padded)
    scales: np.ndarray  # float64, (*batch_shape, n_groups)
    bits: int
    group_size: int
    k: int  # true K (before padding)

    @property
    def qmax(self) -> int:
        return (1 << (self.bits - 1)) - 1

    @property
    def n_groups(self) -> int:
        return int(self.scales.shape[-1])

    def dequantize(self) -> np.ndarray:
        d = self.codes.astype(np.float64).reshape(*self.codes.shape[:-1], self.n_groups,
                                                   self.group_size)
        out = d * self.scales[..., None]
        return out.reshape(*self.codes.shape[:-1], self.n_groups * self.group_size)[..., : self.k]

    @property
    def padded_fraction(self) -> float:
        return 1.0 - self.k / float(self.codes.shape[-1])


def quantize_per_group(x, bits: int, group_size: int) -> GroupedQuantTensor:
    """Block-wise symmetric quantisation along the last (K) axis.

    Why grouping helps, quantitatively: a uniform quantiser's error power is
    ``Delta^2/12`` with step ``Delta = 2*max|w_group|/qmax``.  The step is set
    by the *largest* magnitude in the group, so shrinking the group shrinks the
    effective dynamic range.  For weights whose log-magnitudes vary by ~2x
    across K (typical of a trained transformer), 128-element groups at INT4
    recover several dB of SQNR versus one scale per row, and 32-element groups
    recover more; the price is ``K/group_size`` scale multiplies per output
    value, which is why block size is an area/accuracy knob, not a free win.

    K is zero-padded up to a multiple of ``group_size``; ``.k`` records the true
    length so dequantisation drops the padding.
    """
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 0:
        raise ValueError("quantize_per_group needs at least 1-D input")
    if group_size < 1:
        raise ValueError("group_size must be >= 1")
    if not 2 <= bits <= 32:
        raise ValueError(f"unsupported bit width {bits}")
    qmax = (1 << (bits - 1)) - 1
    k = a.shape[-1]
    n_groups = -(-k // group_size)
    k_pad = n_groups * group_size
    if k_pad != k:
        a = np.concatenate([a, np.zeros((*a.shape[:-1], k_pad - k))], axis=-1)
    blocks = a.reshape(*a.shape[:-1], n_groups, group_size)
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    scales = np.where(amax > 0.0, amax / qmax, 1.0)
    codes = np.clip(np.rint(blocks / scales), -qmax, qmax).astype(np.int32)
    flat = codes.reshape(*a.shape[:-1], k_pad)
    return GroupedQuantTensor(
        codes=flat,
        scales=np.asarray(scales[..., 0], dtype=np.float64),
        bits=bits,
        group_size=group_size,
        k=k,
    )


# --------------------------------------------------------------------------- #
# Metrics (evaluation only -- not part of the datapath)
# --------------------------------------------------------------------------- #
def sqnr_db(ref, est) -> float:
    """Signal-to-quantisation-noise ratio in dB (``inf`` for a zero error)."""
    r = np.asarray(ref, dtype=np.float64)
    e = np.asarray(est, dtype=np.float64)
    sig = float(np.sum(r * r))
    noise = float(np.sum((r - e) ** 2))
    if noise <= 0.0:
        return float("inf")
    if sig <= 0.0:
        return float("-inf")
    return 10.0 * np.log10(sig / noise)


def max_abs_error(ref, est) -> float:
    return float(np.max(np.abs(np.asarray(ref, float) - np.asarray(est, float))))


def cosine_similarity(ref, est) -> float:
    r = np.asarray(ref, dtype=np.float64).ravel()
    e = np.asarray(est, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(r) * np.linalg.norm(e))
    if denom == 0.0:
        return 1.0 if np.allclose(r, e) else 0.0
    return float(np.dot(r, e) / denom)


def error_report(ref, est) -> dict[str, float]:
    """The three metrics every accuracy table in experiments/a2 reports."""
    return {
        "sqnr_db": sqnr_db(ref, est),
        "max_abs_error": max_abs_error(ref, est),
        "cosine": cosine_similarity(ref, est),
    }
