"""Digital compute-in-memory models: quantisation, integer MAC, tiling, requant.

Everything here is *declared hardware behaviour*: integer datapaths, explicit
rounding points, explicit accumulator widths and a cycle-based timing model.  See
`docs/digital_cim.md` and `norn/digital/quant.py`.

The three port-level contracts live beside the datapath models:

* `protocol` — the ``valid``/``ready`` handshake (P1 stability, P2 no
  combinational dependence on ``valid``) and a cycle simulator that enforces both.
* `reset` — active-low ``rst_ni``, asynchronous assert / synchronous deassert, the
  deterministic register table and the post-reset invariant.
* `errors` — in-band error codes, sticky first-fault latching, and the boundary
  checks (non-finite, out-of-range, parity) a simulator needs.
"""

from norn.digital import errors, mac, memory, protocol, quant, requant, reset, scheduler, tiling

__all__ = [
    "errors",
    "mac",
    "memory",
    "protocol",
    "quant",
    "requant",
    "reset",
    "scheduler",
    "tiling",
]
