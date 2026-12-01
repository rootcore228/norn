"""Shared, prepared backend bundle for the phase-2 LLM validation.

Programming the full 1.05M model into `AnalogBackend` costs ~8 minutes (24 576
nodal solves for program-and-verify plus the characterisation sweep).  Every
experiment needs the same four backends, so they are built **once** here and
passed to the four experiment modules.

Nothing here changes arithmetic: `prepare` is contractually idempotent and the
device variation is a deterministic function of ``(layer, tile_id)``
(`_program_tile` uses ``RngStream.derive``), so preparing once and reusing is
the same computation as preparing four times.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field

import numpy as np

import common

from simulator.analog.backend import AnalogBackend, AnalogConfig

__all__ = ["Runtime", "build", "memoize_prepare"]


def memoize_prepare(backend):
    """Skip re-programming a layer whose weights are byte-identical.

    ``ComputeBackend.prepare`` is contractually idempotent, and
    ``AnalogBackend._program_tile`` derives its device variation from
    ``(layer, tile_id)`` only, so a second prepare of the same weights is the
    *same computation* repeated.  It costs ~8 minutes for the 1.05M model.

    The transformer re-prepares whenever the attached backend *object* changes,
    which happens every time an experiment switches from reference to analog and
    back.  Without this wrapper a four-backend sweep would pay the analog
    prepare once per switch.  This is experiment-side cost control; the
    arithmetic and the stored state are identical.
    """
    real = backend.prepare
    seen: dict[str, str] = {}

    def prepare(shape, weight):
        h = hashlib.sha256(
            np.ascontiguousarray(np.asarray(weight, dtype=np.float64)).tobytes()
        ).hexdigest()
        key = shape.name
        if seen.get(key) == h:
            return
        real(shape, weight)
        seen[key] = h

    prepare._memoized = True  # type: ignore[attr-defined]
    backend.prepare = prepare
    return backend


@dataclass
class Runtime:
    model: object
    reference: object
    digital: object
    analog: AnalogBackend
    hybrid: object
    plan: object
    corpus: object
    prepare_seconds: dict = field(default_factory=dict)

    @property
    def shapes(self):
        return self.model.config.linear_shapes()

    def log(self, msg: str) -> None:
        print(msg, flush=True)


def build(*, policy: str = "accuracy", analog_config=None, corpus_tokens: int = None) -> Runtime:
    t_all = time.perf_counter()
    model = common.load_model()
    corpus = common.eval_corpus(corpus_tokens or common.EVAL_TOKENS)
    times: dict[str, float] = {}

    t0 = time.perf_counter()
    ref = common.make_reference()
    model.attach_backend(ref)
    times["reference"] = time.perf_counter() - t0
    print(f"[runtime] reference prepared in {times['reference']:.2f}s", flush=True)

    t0 = time.perf_counter()
    dig = common.make_digital()
    model.attach_backend(dig)
    times["digital"] = time.perf_counter() - t0
    print(f"[runtime] digital prepared in {times['digital']:.2f}s", flush=True)

    t0 = time.perf_counter()
    ana = AnalogBackend(analog_config or AnalogConfig.defaults())
    memoize_prepare(ana)
    model.attach_backend(ana)
    times["analog"] = time.perf_counter() - t0
    n_layers = len(model.config.linear_shapes())
    print(
        f"[runtime] analog prepared in {times['analog']:.1f}s "
        f"({n_layers} layers programmed; program-and-verify + characterisation "
        f"solves are not counted in BackendStats, which tracks inference only)",
        flush=True,
    )

    t0 = time.perf_counter()
    hyb = common.make_hybrid(ana, dig, model.config.linear_shapes(), policy=policy)
    memoize_prepare(hyb)
    model.attach_backend(hyb)
    times["hybrid"] = time.perf_counter() - t0
    print(f"[runtime] hybrid prepared in {times['hybrid']:.1f}s", flush=True)

    print(f"[runtime] total prepare {time.perf_counter() - t_all:.1f}s", flush=True)
    return Runtime(
        model=model,
        reference=ref,
        digital=dig,
        analog=ana,
        hybrid=hyb,
        plan=hyb.plan,
        corpus=corpus,
        prepare_seconds=times,
    )
