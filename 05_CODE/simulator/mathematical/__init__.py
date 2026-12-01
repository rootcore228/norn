"""Level 1: mathematical reference model — the float64 oracle.

This package must not import any hardware model. `tests/regression/test_oracle_isolation.py`
enforces that by AST inspection, because if the oracle shared arithmetic with the
thing under test, every differential comparison in this project would be worthless.
"""

from __future__ import annotations

from .reference import (
    ReferenceBackend,
    affine_quantize_ref,
    affine_reference,
    exact_int_linear,
)

__all__ = [
    "ReferenceBackend",
    "affine_quantize_ref",
    "affine_reference",
    "exact_int_linear",
]
