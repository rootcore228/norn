"""Norn: a research platform for hybrid analog/digital compute-in-memory LLMs.

Public entry points
-------------------
    from norn.core import LayerShape, MatVecRequest, EnergyLedger, RngStream
    from simulator.mathematical import ReferenceBackend
    from norn.runtime import TinyTransformer

Subsystem map
-------------
``norn.core``           frozen contracts, SI units, energy ledger, RNG, fixed point
``norn.digital``        quantisation, integer MAC, tiling, requant, memory, scheduler
``norn.analog``         analog-domain helpers (programming, calibration glue)
``norn.memory``         ROM-CIM weight store and the memory hierarchy
``norn.adaptive_update``NAUU: LoRA adapters, atomic commit, rollback
``norn.controller``     request-level controller
``norn.interconnect``   on-chip NoC and chip-to-chip links
``norn.runtime``        transformer, tokenizer, KV cache, generation
``simulator.mathematical`` float64 oracle (imports no hardware model)
``simulator.digital``    digital backend
``simulator.analog``     nodal-analysis crossbar backend
``simulator.hybrid``     analog/digital placement + domain crossing
``simulator.system``     whole-machine assembly
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
