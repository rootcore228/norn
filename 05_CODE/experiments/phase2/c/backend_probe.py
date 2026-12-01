"""Instrumentation that proves which backend actually executed a linear layer.

Why this exists
---------------
A backend's ``name`` attribute is not evidence.  ``AnalogBackend.name == "analog"``
is a string; a fake matmul backend could set it too.  The only thing that proves
the electrical model ran is that the **nodal solver** ran, with a plausible
number of calls at plausible tile geometries.

This module therefore monkeypatches ``solve_nodal`` — in both places it is bound:

* ``simulator.analog.solver.solve_nodal`` (the defining module), and
* ``simulator.analog.backend.solve_nodal`` (``backend.py`` does
  ``from .solver import solve_nodal``, which binds the function object into the
  backend module's namespace; patching only the former would not affect the
  backend's call site).

Nothing in ``simulator/`` is modified; the patch lives entirely in this
experiment-side module and is undone on exit.

Counters captured per run
-------------------------
``nodal_solves``      number of ``solve_nodal`` invocations
``solve_shapes``      ``(rows, cols, planes)`` per invocation, from the crossbar
``matvecs``           ``BackendStats.tiles.matvecs``
``adc_conversions``   ``BackendStats.tiles.adc_conversions``
``dac_conversions``   ``BackendStats.tiles.dac_conversions``
``analog_tiles``      number of programmed tiles across all layers
``solve_seconds``     host wall-clock spent inside the solver
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

import simulator.analog.backend as analog_backend_module
import simulator.analog.solver as analog_solver_module

__all__ = ["SolveCounter", "count_solves", "raising_solver"]


@dataclass
class SolveCounter:
    """Callable wrapper around the real solver that tallies every invocation."""

    inner: Callable[..., Any]
    n_calls: int = 0
    shapes: list[tuple[int, int, int]] = field(default_factory=list)
    seconds: float = 0.0
    #: Depth of the prepare phase, so a caller can separate programming from
    #: inference solves.  ``prepare`` sets ``in_prepare=True`` around itself.
    in_prepare: bool = False
    n_calls_prepare: int = 0
    n_calls_inference: int = 0

    def __call__(self, crossbar, v_rows, *a, **kw):
        self.n_calls += 1
        if self.in_prepare:
            self.n_calls_prepare += 1
        else:
            self.n_calls_inference += 1
        cfg = crossbar.config
        self.shapes.append(
            (int(cfg.rows), int(cfg.cols), 1 + int(bool(cfg.differential)))
        )
        t0 = time.perf_counter()
        out = self.inner(crossbar, v_rows, *a, **kw)
        self.seconds += time.perf_counter() - t0
        return out

    # -- summaries --------------------------------------------------------- #
    def shape_histogram(self) -> dict[str, int]:
        hist: dict[str, int] = {}
        for r, c, p in self.shapes:
            key = f"{r}x{c}x{p}"
            hist[key] = hist.get(key, 0) + 1
        return dict(sorted(hist.items()))

    def reset_counts(self) -> None:
        self.n_calls = 0
        self.shapes.clear()
        self.seconds = 0.0
        self.n_calls_prepare = 0
        self.n_calls_inference = 0

    def summary(self) -> dict[str, Any]:
        return {
            "nodal_solves": self.n_calls,
            "nodal_solves_prepare": self.n_calls_prepare,
            "nodal_solves_inference": self.n_calls_inference,
            "tile_shapes": self.shape_histogram(),
            "solve_seconds": round(self.seconds, 4),
        }


@contextlib.contextmanager
def count_solves():
    """Patch both solver bindings with a counting wrapper for the block."""
    real = analog_solver_module.solve_nodal
    counter = SolveCounter(real)
    analog_solver_module.solve_nodal = counter
    analog_backend_module.solve_nodal = counter
    try:
        yield counter
    finally:
        analog_solver_module.solve_nodal = real
        analog_backend_module.solve_nodal = real


def raising_solver(*_a, **_kw):
    """Negative control: any attempt to solve the network raises."""
    raise RuntimeError("NEGATIVE CONTROL: nodal solver disabled")


@contextlib.contextmanager
def broken_solver():
    """Replace the solver with a function that raises, for the negative control."""
    real_solver = analog_solver_module.solve_nodal
    real_backend_binding = analog_backend_module.solve_nodal
    analog_solver_module.solve_nodal = raising_solver
    analog_backend_module.solve_nodal = raising_solver
    try:
        yield
    finally:
        analog_solver_module.solve_nodal = real_solver
        analog_backend_module.solve_nodal = real_backend_binding


# --------------------------------------------------------------------------- #
# Predicted solve counts
# --------------------------------------------------------------------------- #
def predicted_solves(config, layer_shapes, *, batch: int, tile_rows: int, tile_cols: int) -> dict:
    """Solves one forward pass must perform: batch x row_tiles x col_tiles per layer.

    ``AnalogBackend.linear`` loops ``for tile in tiles: for b in range(batch)`` and
    calls the solver once per (tile, batch element).  A layer with ``K`` inputs and
    ``N`` outputs is cut into ``ceil(K/tile_rows) * ceil(N/tile_cols)`` tiles.
    """
    per_layer = {}
    total = 0
    for sh in layer_shapes:
        rt = -(-sh.in_features // tile_rows)
        ct = -(-sh.out_features // tile_cols)
        n = batch * rt * ct
        per_layer[sh.name] = {
            "row_tiles": rt,
            "col_tiles": ct,
            "solves": n,
        }
        total += n
    return {"batch": batch, "per_layer": per_layer, "total": total}
