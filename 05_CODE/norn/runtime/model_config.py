"""Model geometry for Norn's transformer runtime.

`TransformerConfig` is the *shape* contract between the runtime, the memory
model (which needs per-layer footprints), the NAUU (which needs a compatible-
model fingerprint) and the hybrid scheduler (which needs per-op shapes).

Deliberate choices
------------------
* **LLaMA-style block.**  Pre-norm RMSNorm, SwiGLU FFN (`gate`/`up`/`down`),
  RoPE on q/k, no bias vectors, tied embeddings.  This is what production
  CIM accelerators target, and it removes two linear layers per block that
  would otherwise have to be modelled.
* **GQA is first class.**  ``n_kv_heads < n_heads`` shrinks the KV cache by
  ``n_heads/n_kv_heads`` and is the reason the KV cache model is interesting.
* **Both norms and both activations exist** because ablation needs them; the
  presets pick RMSNorm + SiLU.

Everything here is pure metadata; no numpy arrays.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace

from norn.core.contracts import LayerShape

__all__ = ["TransformerConfig", "TinyConfig", "SmallConfig"]


@dataclass(frozen=True)
class TransformerConfig:
    """Geometry of a decoder-only transformer.

    Shapes follow the frozen PyTorch orientation of
    `docs/COMPONENT_CONTRACT.md` §2: a linear layer with ``N`` outputs and
    ``K`` inputs owns ``W : (N, K)``.
    """

    vocab_size: int = 2048
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 384
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    norm: str = "rmsnorm"  # "rmsnorm" | "layernorm"
    activation: str = "silu"  # "silu" | "gelu"

    # -- derived geometry -------------------------------------------------- #
    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def n_rep(self) -> int:
        """How many query heads share one KV head (GQA repeat factor)."""
        return self.n_heads // self.n_kv_heads

    def validate(self) -> "TransformerConfig":
        """Raise ``ValueError`` if the geometry is inconsistent; returns self."""
        if self.d_model <= 0 or self.n_layers <= 0 or self.d_ff <= 0:
            raise ValueError("d_model, n_layers and d_ff must be positive")
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        # NOTE: the byte-level BPE tokenizer in `norn.runtime.tokenizer` enforces
        # vocab_size >= 256 itself; the model config does not couple to it, so
        # tests can use a toy vocabulary of a few dozen ids.
        if self.n_heads <= 0 or self.n_kv_heads <= 0:
            raise ValueError("n_heads and n_kv_heads must be positive")
        if self.d_model % self.n_heads:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_heads % self.n_kv_heads:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads "
                f"({self.n_kv_heads}) for GQA"
            )
        if self.head_dim % 2:
            raise ValueError(f"head_dim must be even for RoPE, got {self.head_dim}")
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        if self.rope_theta <= 0:
            raise ValueError("rope_theta must be positive")
        if self.norm not in ("rmsnorm", "layernorm"):
            raise ValueError(f"unknown norm {self.norm!r}")
        if self.activation not in ("silu", "gelu"):
            raise ValueError(f"unknown activation {self.activation!r}")
        return self

    # -- footprints -------------------------------------------------------- #
    def linear_shapes(self) -> list[LayerShape]:
        """Every linear layer in execution order, with hardware geometry.

        Names are stable and used as keys everywhere: a backend programs these
        names, the NAUU attaches adapters to them, the scheduler assigns each
        one to analog or digital.
        """
        out: list[LayerShape] = []
        d, kv = self.d_model, self.kv_dim
        for i in range(self.n_layers):
            p = f"h{i}."
            out += [
                LayerShape(p + "q_proj", d, d),
                LayerShape(p + "k_proj", kv, d),
                LayerShape(p + "v_proj", kv, d),
                LayerShape(p + "o_proj", d, d),
                LayerShape(p + "gate", self.d_ff, d),
                LayerShape(p + "up", self.d_ff, d),
                LayerShape(p + "down", d, self.d_ff),
            ]
        out.append(LayerShape("lm_head", self.vocab_size, d))
        return out

    def linear_layer_names(self) -> list[str]:
        return [s.name for s in self.linear_shapes()]

    def shape_of(self, name: str) -> LayerShape:
        for s in self.linear_shapes():
            if s.name == name:
                return s
        raise KeyError(f"no linear layer {name!r} in this config")

    def param_count(self) -> int:
        """Number of scalar parameters (excluding tied embedding duplication)."""
        n = sum(s.macs for s in self.linear_shapes())
        if not self.tie_embeddings:
            n += self.vocab_size * self.d_model
        # every block has two norms over d_model
        n += self.n_layers * 2 * self.d_model
        return n

    def act_elems_per_layer(self) -> int:
        """Analytic activation elements per token per block.

        Used by the digital-domain energy estimate in `ops`/`hierarchy`:
        two norms (2*d), the q/k rope (d + kv), attention scores/probs over
        the whole context, the residual adds, and the SwiGLU multiply (d_ff).
        Hands out the count without depending on the sequence length; attention
        terms are added by the caller because they scale with T.
        """
        return 2 * self.d_model + self.d_model + self.kv_dim + 3 * self.d_model + self.d_ff

    def kv_bytes_per_token(self, dtype_bytes: int = 2) -> int:
        """KV cache bytes per token: 2 (K and V) * n_layers * kv_dim * dtype."""
        return 2 * self.n_layers * self.kv_dim * dtype_bytes

    # -- identity ---------------------------------------------------------- #
    def fingerprint(self) -> str:
        """Stable hash of the geometry.  The NAUU uses it to reject adapters
        trained for a different base model."""
        blob = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:32]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TransformerConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known}).validate()

    def replace(self, **kw) -> "TransformerConfig":
        return replace(self, **kw).validate()


def TinyConfig(**overrides) -> TransformerConfig:
    """Preset that trains in minutes on 4 CPU cores (~1.0 M parameters).

    d_model=128, 4 layers, 4 heads / 2 KV heads (GQA 2:1), SwiGLU with
    d_ff=384, tied embeddings, 2048-token BPE vocabulary.
    """
    base = dict(
        vocab_size=2048,
        d_model=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        d_ff=384,
        max_seq_len=256,
        rope_theta=10000.0,
        norm_eps=1e-5,
        tie_embeddings=True,
        norm="rmsnorm",
        activation="silu",
    )
    base.update(overrides)
    return TransformerConfig(**base).validate()


def SmallConfig(**overrides) -> TransformerConfig:
    """Preset for the non-trained comparison model (~10 M parameters).

    Used by the memory-footprint and multi-chip experiments where absolute
    weight size matters; it is *not* trained here (stated in the docs).
    """
    base = dict(
        vocab_size=4096,
        d_model=256,
        n_layers=6,
        n_heads=8,
        n_kv_heads=4,
        d_ff=768,
        max_seq_len=512,
        rope_theta=10000.0,
        norm_eps=1e-5,
        tie_embeddings=True,
        norm="rmsnorm",
        activation="silu",
    )
    base.update(overrides)
    return TransformerConfig(**base).validate()
