"""Per-layer error capture: record every backend's output for every linear op.

The transformer only exposes `forward`; the layer-wise analysis needs the input
and output of each ``q/k/v/o/gate/up/down/lm_head`` call.  This module wraps a
backend's `linear` method so each call's ``(x, y)`` is captured *as the model
ran it*, which is the only honest way to attribute error: a replayed forward
would be a different computation.

Reference, digital and analog outputs are captured from three separate forwards
on the identical token sequence, then joined by call order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["LayerRecorder", "record_layers", "error_metrics", "sqnr_db"]


def sqnr_db(ref: np.ndarray, err: np.ndarray) -> float:
    """Signal-to-quantisation-noise ratio, dB, on the reference's own energy."""
    r = np.asarray(ref, dtype=np.float64)
    e = np.asarray(err, dtype=np.float64)
    sig = float(np.sum(r * r))
    noise = float(np.sum(e * e))
    if noise <= 0.0:
        return float("inf")
    if sig <= 0.0:
        return float("-inf")
    return 10.0 * float(np.log10(sig / noise))


def error_metrics(ref: np.ndarray, got: np.ndarray) -> dict[str, Any]:
    r = np.asarray(ref, dtype=np.float64)
    g = np.asarray(got, dtype=np.float64)
    err = g - r
    rf = r.reshape(-1)
    gf = g.reshape(-1)
    denom = float(np.linalg.norm(rf))
    return {
        "sqnr_db": sqnr_db(r, err),
        "max_abs_error": float(np.max(np.abs(err))) if err.size else 0.0,
        "rmse": float(np.sqrt(np.mean(err * err))) if err.size else 0.0,
        "mean_abs_error": float(np.mean(np.abs(err))) if err.size else 0.0,
        "relative_l2": float(np.linalg.norm(err.reshape(-1)) / denom)
        if denom > 0
        else float("inf"),
        "cosine_similarity": float(
            np.dot(rf, gf) / (np.linalg.norm(rf) * np.linalg.norm(gf))
        )
        if denom > 0 and np.linalg.norm(gf) > 0
        else float("nan"),
        "ref_rms": float(np.sqrt(np.mean(rf * rf))) if rf.size else 0.0,
        "n_elements": int(err.size),
        "n_nonfinite": int(np.count_nonzero(~np.isfinite(err))),
    }


@dataclass
class LayerRecorder:
    """Wrap a backend so each `linear` call's input and output are kept."""

    inner: Any
    name: str = "wrapped"
    calls: list[dict] = field(default_factory=list)

    def __getattr__(self, item):  # delegate everything else to the real backend
        return getattr(self.inner, item)

    def prepare(self, shape, weight):
        self.inner.prepare(shape, weight)

    def linear(self, req):
        x = np.array(req.x, dtype=np.float64, copy=True)
        y = self.inner.linear(req)
        self.calls.append({"layer": req.layer, "x": x, "y": np.array(y, copy=True)})
        return y

    def stats(self):
        return self.inner.stats()

    def reset_stats(self):
        self.inner.reset_stats()

    def by_layer(self) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = {}
        for c in self.calls:
            out.setdefault(c["layer"], []).append(c)
        return out


def record_layers(model, backend, tokens, *, name: str = "backend") -> LayerRecorder:
    """Run one forward through ``backend`` and return the captured calls."""
    rec = LayerRecorder(backend, name=name)
    model.attach_backend(rec)
    out = model.forward(tokens)
    rec.output = np.asarray(out, dtype=np.float64)
    return rec


@dataclass
class SqnrTap:
    """Wrap a backend so ``last_sqnr_db()`` is snapshotted after every call.

    `AnalogBackend` exposes the SQNR of *the call it just made* and overwrites it
    on the next call.  A forward pass is 29 calls, so the per-layer numbers only
    survive if they are read at the right moment.
    """

    inner: Any
    values: list[dict] = field(default_factory=list)

    def __getattr__(self, item):
        return getattr(self.inner, item)

    def prepare(self, shape, weight):
        self.inner.prepare(shape, weight)

    def linear(self, req):
        y = self.inner.linear(req)
        self.values.append(
            {
                "layer": req.layer,
                "batch": int(np.atleast_2d(req.x).shape[0]),
                "sqnr_db": float(self.inner.last_sqnr_db()),
                "adc_rail_fraction": float(self.inner.adc_rail_fraction()),
            }
        )
        return y

    def stats(self):
        return self.inner.stats()

    def reset_stats(self):
        self.inner.reset_stats()

    def by_layer(self) -> dict[str, float]:
        """First-call SQNR per layer name (prefill order is stable)."""
        out: dict[str, float] = {}
        for v in self.values:
            out.setdefault(v["layer"], v["sqnr_db"])
        return out

