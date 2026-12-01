"""Digital-domain numeric primitives for Norn's transformer runtime.

Everything the model does that is *not* a linear layer lives here: softmax,
normalisation, activations, RoPE, the causal mask and sampling.  In Norn's
architecture these are explicitly Digital Domain operations — no variant of the
design proposes doing softmax or LayerNorm in a crossbar — so this module is
plain float64 numpy and is never routed through a `ComputeBackend`.

Conventions that the rest of the runtime relies on
-------------------------------------------------
*Softmax masking.*  Masked positions are represented by ``-inf`` in the logits,
and the result at those positions is **exactly** ``0.0`` (``exp(-inf) == 0``).
A row that is entirely ``-inf`` (fully masked query) returns all zeros rather
than NaN; the transformer never produces such a row, but the definition is
documented and tested so that a caller can rely on it.

*RoPE.*  The **split-half** convention is used (GPT-NeoX / Llama style), not the
interleaved GPT-2 convention: a head vector ``x`` of width ``d`` is split into
``x1 = x[..., :d/2]`` and ``x2 = x[..., d/2:]``, and position ``t`` rotates the
pair by ``theta_i = t * rope_theta**(-2i/d)``::

    x1' = x1*cos(theta) - x2*sin(theta)
    x2' = x2*cos(theta) + x1*sin(theta)

Because this is an orthogonal rotation whose angle depends only on the absolute
position, ``<rope(q, i), rope(k, j)>`` depends only on ``i - j`` — that property
is tested in ``tests/unit/test_runtime_ops.py``.

*Ties.*  `argmax` returns the lowest index on ties; sampling sorts by
`(-logit, index)` so results are exactly reproducible for a given RNG stream.

No function here touches numpy's global RNG.  Sampling takes an `RngStream`.
"""

from __future__ import annotations

from math import pi, sqrt

import numpy as np
from scipy.special import erf as _erf

from norn.core.rng import RngStream

__all__ = [
    "softmax",
    "softmax_backward",
    "layer_norm",
    "layer_norm_backward",
    "rms_norm",
    "rms_norm_backward",
    "gelu",
    "gelu_backward",
    "silu",
    "silu_backward",
    "sigmoid",
    "rope",
    "rope_backward",
    "rope_frequencies",
    "causal_mask",
    "argmax",
    "top_k_filter",
    "top_p_filter",
    "sample",
    "NEG_INF",
]

NEG_INF = -np.inf
_INV_SQRT2 = 1.0 / sqrt(2.0)
_INV_SQRT_2PI = 1.0 / sqrt(2.0 * pi)


# --------------------------------------------------------------------------- #
# Softmax
# --------------------------------------------------------------------------- #
def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax; ``-inf`` inputs map to exactly ``0.0``.

    The max-subtraction uses ``0`` for a fully masked row (max is ``-inf``),
    which is the only way to keep ``nan`` out of the result: every entry then
    stays ``-inf``, ``exp`` turns it into ``0``, and the normaliser is replaced
    by ``1`` (giving a row of zeros rather than ``0/0``).
    """
    a = np.asarray(x, dtype=np.float64)
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    e = np.exp(a - m)
    s = np.sum(e, axis=axis, keepdims=True)
    safe = np.where(s > 0.0, s, 1.0)
    return e / safe


def softmax_backward(p: np.ndarray, dp: np.ndarray, axis: int = -1) -> np.ndarray:
    """Gradient of softmax given its output ``p`` and upstream grad ``dp``."""
    return p * (dp - np.sum(dp * p, axis=axis, keepdims=True))


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #
def _norm_axes(x: np.ndarray) -> tuple[int, ...]:
    return (x.ndim - 1,)


def layer_norm(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray | None = None,
    eps: float = 1e-5,
) -> np.ndarray:
    """LayerNorm over the last axis: ``(x-mu)/sqrt(var+eps)*gamma + beta``."""
    a = np.asarray(x, dtype=np.float64)
    mu = np.mean(a, axis=-1, keepdims=True)
    var = np.mean((a - mu) ** 2, axis=-1, keepdims=True)
    xh = (a - mu) / np.sqrt(var + eps)
    out = xh * gamma
    if beta is not None:
        out = out + beta
    return out


def layer_norm_backward(
    x: np.ndarray,
    gamma: np.ndarray,
    dy: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(dx, dgamma)`` for `layer_norm` with ``beta=None``."""
    a = np.asarray(x, dtype=np.float64)
    n = a.shape[-1]
    mu = np.mean(a, axis=-1, keepdims=True)
    var = np.mean((a - mu) ** 2, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xh = (a - mu) * inv
    gy = dy * gamma
    dgamma = np.sum(dy * xh, axis=tuple(range(dy.ndim - 1)))
    dxh = gy
    dvar = np.sum(dxh * (a - mu) * -0.5 * inv**3, axis=-1, keepdims=True)
    dmu = np.sum(-dxh * inv, axis=-1, keepdims=True) + dvar * np.mean(
        -2.0 * (a - mu), axis=-1, keepdims=True
    )
    dx = dxh * inv + dvar * 2.0 * (a - mu) / n + dmu / n
    return dx, dgamma


def rms_norm(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """RMSNorm: ``x / sqrt(mean(x^2)+eps) * gamma`` (no mean subtraction)."""
    a = np.asarray(x, dtype=np.float64)
    r = 1.0 / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + eps)
    return a * r * gamma


def rms_norm_backward(
    x: np.ndarray, gamma: np.ndarray, dy: np.ndarray, eps: float = 1e-5
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(dx, dgamma)`` for `rms_norm`."""
    a = np.asarray(x, dtype=np.float64)
    n = a.shape[-1]
    ms = np.mean(a * a, axis=-1, keepdims=True)
    r = 1.0 / np.sqrt(ms + eps)
    xh = a * r
    gy = dy * gamma
    dgamma = np.sum(dy * xh, axis=tuple(range(dy.ndim - 1)))
    # dx = r*gy - r^3 * x * mean(gy*x)
    dx = r * gy - (r**3) * a * np.mean(gy * a, axis=-1, keepdims=True)
    return dx, dgamma


# --------------------------------------------------------------------------- #
# Activations
# --------------------------------------------------------------------------- #
def sigmoid(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    # tanh form avoids overflow for large |x|
    return 0.5 * (1.0 + np.tanh(0.5 * a))


def gelu(x: np.ndarray) -> np.ndarray:
    """Exact GELU: ``0.5*x*(1+erf(x/sqrt(2)))``.

    numpy has no ``erf``; ``scipy.special.erf`` is vectorised and correctly
    rounded, and scipy is a declared dependency of the project.
    """
    a = np.asarray(x, dtype=np.float64)
    return 0.5 * a * (1.0 + _erf(a * _INV_SQRT2))


def gelu_backward(x: np.ndarray, dy: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    cdf = 0.5 * (1.0 + _erf(a * _INV_SQRT2))
    pdf = np.exp(-0.5 * a * a) * _INV_SQRT_2PI
    return dy * (cdf + a * pdf)


def silu(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    s = sigmoid(a)
    return a * s


def silu_backward(x: np.ndarray, dy: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    s = sigmoid(a)
    return dy * (s + a * s * (1.0 - s))


# --------------------------------------------------------------------------- #
# Rotary position embedding
# --------------------------------------------------------------------------- #
def rope_frequencies(head_dim: int, theta: float = 10000.0) -> np.ndarray:
    """Return the ``head_dim/2`` inverse frequencies for split-half RoPE."""
    if head_dim % 2:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    i = np.arange(head_dim // 2, dtype=np.float64)
    return theta ** (-2.0 * i / head_dim)


def rope(x: np.ndarray, positions: np.ndarray, theta: float = 10000.0) -> np.ndarray:
    """Apply split-half RoPE to ``x`` of shape ``(..., T, H, head_dim)``.

    The rotation acts on the last axis; ``T`` is the axis immediately before
    the head axis, and ``positions`` is a length-``T`` array broadcast over any
    leading batch dimensions.  Requiring ``T`` to sit next to ``H`` removes the
    need for a shape-guessing heuristic (the usual source of silent RoPE bugs).
    """
    a = np.asarray(x, dtype=np.float64)
    if a.ndim < 3:
        raise ValueError("RoPE expects (..., T, H, head_dim)")
    d = a.shape[-1]
    if d % 2:
        raise ValueError("RoPE needs an even head dimension")
    half = d // 2
    T = a.shape[-3]
    pos = np.asarray(positions, dtype=np.float64).reshape(-1)
    if pos.shape[0] != T:
        raise ValueError(f"positions length {pos.shape[0]} != sequence length {T}")
    ang = pos[:, None] * rope_frequencies(d, theta)[None, :]  # (T, d/2)
    bshape = (1,) * (a.ndim - 3) + (T, 1, half)
    cos = np.cos(ang).reshape(bshape)
    sin = np.sin(ang).reshape(bshape)
    x1 = a[..., :half]
    x2 = a[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def rope_backward(dy: np.ndarray, positions: np.ndarray, theta: float = 10000.0) -> np.ndarray:
    """Inverse rotation (RoPE's Jacobian is its own transpose)."""
    a = np.asarray(dy, dtype=np.float64)
    d = a.shape[-1]
    half = d // 2
    T = a.shape[-3]
    pos = np.asarray(positions, dtype=np.float64).reshape(-1)
    if pos.shape[0] != T:
        raise ValueError(f"positions length {pos.shape[0]} != sequence length {T}")
    ang = pos[:, None] * rope_frequencies(d, theta)[None, :]
    bshape = (1,) * (a.ndim - 3) + (T, 1, half)
    cos = np.cos(ang).reshape(bshape)
    sin = np.sin(ang).reshape(bshape)
    x1 = a[..., :half]
    x2 = a[..., half:]
    return np.concatenate([x1 * cos + x2 * sin, -x1 * sin + x2 * cos], axis=-1)


# --------------------------------------------------------------------------- #
# Masking
# --------------------------------------------------------------------------- #
def causal_mask(seq_len: int, offset: int = 0) -> np.ndarray:
    """Additive causal mask of shape ``(seq_len, offset+seq_len)``.

    Query ``i`` (absolute position ``offset+i``) may attend to keys
    ``j <= offset+i``.  Disallowed entries are ``-inf``:
    ``mask[i, j] = 0.0 if j <= offset+i else -inf``.
    """
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    if offset < 0:
        raise ValueError("offset must be non-negative")
    total = offset + seq_len
    q = np.arange(seq_len)[:, None] + offset
    k = np.arange(total)[None, :]
    return np.where(k <= q, 0.0, NEG_INF)


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #
def argmax(x: np.ndarray) -> int:
    """Lowest-index argmax (ties broken deterministically)."""
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    if a.size == 0:
        raise ValueError("argmax of empty array")
    return int(np.argmax(a))


def top_k_filter(logits: np.ndarray, k: int) -> np.ndarray:
    """Set all but the ``k`` largest logits to ``-inf``.

    Ties are broken by index (lowest index wins), so the filtered set is a
    deterministic function of the input.
    """
    a = np.asarray(logits, dtype=np.float64).reshape(-1)
    if k <= 0:
        raise ValueError("k must be >= 1")
    if k >= a.size:
        return a.copy()
    order = np.argsort(-a, kind="stable")
    out = np.full_like(a, NEG_INF)
    out[order[:k]] = a[order[:k]]
    return out


def top_p_filter(logits: np.ndarray, p: float) -> np.ndarray:
    """Nucleus filter: keep the shortest prefix of the sorted distribution
    whose cumulative probability reaches ``p`` (the crossing token is kept)."""
    if not 0.0 < p <= 1.0:
        raise ValueError("p must be in (0, 1]")
    a = np.asarray(logits, dtype=np.float64).reshape(-1)
    order = np.argsort(-a, kind="stable")
    probs = softmax(a)[order]
    cum = np.cumsum(probs)
    # first index where cum >= p
    keep_n = int(np.searchsorted(cum, p, side="left")) + 1
    keep_n = min(keep_n, a.size)
    out = np.full_like(a, NEG_INF)
    out[order[:keep_n]] = a[order[:keep_n]]
    return out


def sample(
    logits: np.ndarray,
    rng: RngStream,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> int:
    """Sample one token id from ``logits`` using an explicit `RngStream`.

    Order of operations: temperature → top-k → top-p → renormalise → draw.
    ``temperature == 0`` is greedy and consumes no randomness.
    """
    a = np.asarray(logits, dtype=np.float64).reshape(-1)
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if temperature == 0.0:
        return argmax(a)
    a = a / temperature
    if top_k is not None:
        a = top_k_filter(a, top_k)
    if top_p is not None:
        a = top_p_filter(a, top_p)
    probs = softmax(a)
    total = float(probs.sum())
    if total <= 0.0:
        return argmax(logits)
    probs = probs / total
    u = float(rng.uniform())
    cum = np.cumsum(probs)
    idx = int(np.searchsorted(cum, u, side="right"))
    return int(min(idx, a.size - 1))
