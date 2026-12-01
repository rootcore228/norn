"""Norn runtime: tokenizer, transformer, ops, KV cache.

Everything the model does that is *not* a linear layer lives in `ops` and is
plain float64 numpy; every linear layer goes through a `ComputeBackend`.
"""

from .kv_cache import KVAccess, KVStats, PagedKVCache, SequenceKV
from .model_config import SmallConfig, TinyConfig, TransformerConfig
from .tokenizer import ByteBPETokenizer, train_bpe
from .transformer import (
    Adam,
    GenerationResult,
    SamplingConfig,
    TinyTransformer,
    generate,
    train,
)

__all__ = [
    "Adam",
    "ByteBPETokenizer",
    "GenerationResult",
    "KVAccess",
    "KVStats",
    "PagedKVCache",
    "SamplingConfig",
    "SequenceKV",
    "SmallConfig",
    "TinyConfig",
    "TinyTransformer",
    "TransformerConfig",
    "generate",
    "train",
    "train_bpe",
]
