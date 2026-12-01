"""LoRA adapters: the data structure, its cost, and its identity.

Math
----
Low-Rank Adaptation (Hu et al., 2021) freezes the base weight ``W : (N, K)``
and learns two thin matrices ``A : (r, K)`` and ``B : (N, r)`` with
``r << min(N, K)``.  The adapted layer is

    W_eff = W + scale * B @ A,      scale = alpha / r

so the forward pass is ``x @ W.T + scale * (x @ A.T) @ B.T``.  ``A`` is
initialised from a narrow distribution and ``B`` at zero, so the adapter is a
no-op at ``t=0`` and training starts from the base model's behaviour.

Why this matters for Norn
-------------------------
The base weights live in a ROM-CIM array and must never be reprogrammed (see
`norn.memory.rom_cim`).  LoRA changes behaviour without touching ``W``: only the
adapter bytes move.  The central claim of the adaptive update unit is that

    bytes(adapter)  <<  bytes(base weights)      and
    update(adapter) <<  update(base weights)

in both energy and time.  `experiments/a4/run_lora.py` measures both.

Fingerprint
-----------
An adapter is only valid for the exact base model it was trained on.  The
fingerprint is a SHA-256 over the model *config* (geometry) **and** a checksum
of the base weights.  Two models with identical geometry but different trained
weights are different base models, and an adapter trained on one must be
rejected by the other.  `LoRAAdapter.compatible_with` performs that check.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["LoRAAdapter", "LoRAConfig", "adapter_bytes", "merge_lora"]


@dataclass(frozen=True)
class LoRAConfig:
    """Hyper-parameters of one adapter set."""

    rank: int = 8
    alpha: float = 16.0
    #: Only these layers get an adapter; ``None`` means every linear layer.
    target_layers: tuple[str, ...] | None = None
    #: Storage format of the adapter memory (bfloat16 is the usual choice).
    dtype_bytes: int = 2
    dtype_name: str = "bf16"

    @property
    def scale(self) -> float:
        return self.alpha / self.rank

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> "LoRAConfig":
        if self.rank <= 0:
            raise ValueError("rank must be positive")
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
        if self.dtype_bytes not in (1, 2, 4):
            raise ValueError("dtype_bytes must be 1 (int8), 2 (fp16/bf16) or 4 (fp32)")
        return self


@dataclass(frozen=True)
class LoRAAdapter:
    """Frozen ``(A, B)`` pair for one layer, with its identity and size."""

    layer: str
    A: np.ndarray  # (r, K)
    B: np.ndarray  # (N, r)
    alpha: float
    base_fingerprint: str
    dtype_bytes: int = 2
    dtype_name: str = "bf16"
    metadata: dict = field(default_factory=dict, hash=False, compare=False)

    def __post_init__(self) -> None:
        a = np.asarray(self.A, dtype=np.float64)
        b = np.asarray(self.B, dtype=np.float64)
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError(f"{self.layer}: A and B must be 2-D")
        if a.shape[0] != b.shape[1]:
            raise ValueError(
                f"{self.layer}: rank mismatch, A is {a.shape} and B is {b.shape}"
            )
        if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
            raise ValueError(f"{self.layer}: adapter contains NaN or inf")
        object.__setattr__(self, "A", a)
        object.__setattr__(self, "B", b)
        if self.alpha <= 0:
            raise ValueError(f"{self.layer}: alpha must be positive")

    # -- geometry ---------------------------------------------------------- #
    @property
    def rank(self) -> int:
        return int(self.A.shape[0])

    @property
    def out_features(self) -> int:
        return int(self.B.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.A.shape[1])

    @property
    def scale(self) -> float:
        return self.alpha / self.rank

    def n_parameters(self) -> int:
        return int(self.A.size + self.B.size)

    def n_bytes(self) -> int:
        return self.n_parameters() * self.dtype_bytes

    def delta(self) -> np.ndarray:
        """The effective weight change ``scale * B @ A``, shape ``(N, K)``."""
        return self.scale * (self.B @ self.A)

    def forward_residual(self, x: np.ndarray) -> np.ndarray:
        """``scale * x @ (B@A).T`` for ``x : (batch, K)``."""
        xa = np.atleast_2d(np.asarray(x, dtype=np.float64)) @ self.A.T
        return self.scale * (xa @ self.B.T)

    def residual_macs(self, batch: int) -> int:
        """MACs to apply this adapter: ``2 * batch * r * (K + N)``."""
        return 2 * batch * self.rank * (self.in_features + self.out_features)

    # -- identity ---------------------------------------------------------- #
    def checksum(self) -> str:
        h = hashlib.sha256()
        h.update(self.layer.encode())
        h.update(np.ascontiguousarray(self.A, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(self.B, dtype=np.float64).tobytes())
        return h.hexdigest()[:32]

    def compatible_with(self, base_fingerprint: str) -> bool:
        """True only for the exact base model this adapter was trained on."""
        return self.base_fingerprint == base_fingerprint

    def require_compatible(self, base_fingerprint: str) -> None:
        if not self.compatible_with(base_fingerprint):
            raise IncompatibleAdapterError(
                f"adapter for {self.layer} was trained for base "
                f"{self.base_fingerprint[:12]}..., but the loaded model is "
                f"{base_fingerprint[:12]}..."
            )

    def with_fingerprint(self, fingerprint: str) -> "LoRAAdapter":
        return LoRAAdapter(
            self.layer, self.A, self.B, self.alpha, fingerprint,
            self.dtype_bytes, self.dtype_name, dict(self.metadata),
        )

    def to_dict(self) -> dict:
        return {
            "layer": self.layer,
            "rank": self.rank,
            "alpha": self.alpha,
            "scale": self.scale,
            "out_features": self.out_features,
            "in_features": self.in_features,
            "n_parameters": self.n_parameters(),
            "n_bytes": self.n_bytes(),
            "dtype": self.dtype_name,
            "base_fingerprint": self.base_fingerprint,
            "checksum": self.checksum(),
            "row_norm_max": float(np.max(np.abs(self.A))),
            "b_norm_max": float(np.max(np.abs(self.B))),
        }


class IncompatibleAdapterError(ValueError):
    """Raised when an adapter's base-model fingerprint does not match."""


def adapter_bytes(shapes, rank: int, dtype_bytes: int = 2, layers=None) -> int:
    """Total adapter bytes for a model with ``shapes`` (`LayerShape` list).

    ``rank * (N + K)`` parameters per targeted linear layer.
    """
    total = 0
    for s in shapes:
        if layers is not None and s.name not in layers:
            continue
        total += rank * (s.out_features + s.in_features) * dtype_bytes
    return int(total)


def merge_lora(w: np.ndarray, adapter: LoRAAdapter) -> np.ndarray:
    """Return ``W + scale * B @ A`` (for bit-exactness tests only)."""
    w = np.asarray(w, dtype=np.float64)
    if w.shape != (adapter.out_features, adapter.in_features):
        raise ValueError(f"shape {w.shape} does not match adapter geometry")
    return w + adapter.delta()


def adapter_from_arrays(
    layer: str,
    A: np.ndarray,
    B: np.ndarray,
    alpha: float,
    base_fingerprint: str,
    *,
    dtype_bytes: int = 2,
    dtype_name: str = "bf16",
) -> LoRAAdapter:
    return LoRAAdapter(layer, A, B, alpha, base_fingerprint, dtype_bytes, dtype_name)


def zero_adapter(
    layer: str,
    in_features: int,
    out_features: int,
    rank: int,
    alpha: float,
    base_fingerprint: str,
    *,
    rng=None,
    dtype_bytes: int = 2,
    dtype_name: str = "bf16",
) -> LoRAAdapter:
    """Kaiming-ish ``A`` and exactly-zero ``B``: the adapter starts as a no-op."""
    if rng is None:
        raise ValueError("pass an RngStream; Norn forbids the global RNG")
    A = rng.normal(0.0, 1.0 / math.sqrt(in_features), (rank, in_features))
    B = np.zeros((out_features, rank))
    return LoRAAdapter(layer, A, B, alpha, base_fingerprint, dtype_bytes, dtype_name)
