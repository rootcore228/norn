"""Norn adaptive update unit: LoRA adapters with atomic, rollback-safe swaps."""

from .lora import (
    IncompatibleAdapterError,
    LoRAAdapter,
    LoRAConfig,
    adapter_bytes,
    merge_lora,
    zero_adapter,
)
from .nauu import (
    NAUU,
    NAUUConfig,
    AdapterMemoryFull,
    AdapterSet,
    UpdateCost,
    make_adapter_set,
)

__all__ = [
    "AdapterMemoryFull",
    "AdapterSet",
    "IncompatibleAdapterError",
    "LoRAAdapter",
    "LoRAConfig",
    "NAUU",
    "NAUUConfig",
    "UpdateCost",
    "adapter_bytes",
    "make_adapter_set",
    "merge_lora",
    "zero_adapter",
]
