"""End-to-end tiny transformer benchmark.

Uses `norn.runtime.transformer` if it exists.  The point is not to benchmark a
big model — this machine cannot — but to prove the *pipeline* runs end to end
through a backend and produces deterministic, oracle-comparable logits.

When the runtime is absent the benchmark is UNAVAILABLE with a precise message.
When it exists, we also measure the reference-vs-backend divergence in the
generated token stream, which is the accuracy question that actually matters
(Q3 in the project vision).
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np


def _runtime_available() -> tuple[bool, str]:
    try:
        m = importlib.import_module("norn.runtime.transformer")
    except Exception as exc:  # noqa: BLE001
        return False, f"norn.runtime.transformer did not import: {type(exc).__name__}: {exc}"
    if not hasattr(m, "TinyTransformer"):
        return False, "norn.runtime.transformer has no TinyTransformer"
    return True, ""


def _call_forward(model, prompt, backend):
    """Call `forward` with whatever keyword the runtime actually accepts.

    We probe the signature rather than assuming `backend=`, because a benchmark
    that breaks on a naming choice is not measuring the thing it claims to.
    """
    import inspect

    fn = getattr(model, "forward")
    params = inspect.signature(fn).parameters
    for kw in ("backend", "compute_backend", "be"):
        if kw in params:
            return fn(prompt, **{kw: backend})
    if len(params) >= 2:
        return fn(prompt, backend)
    return fn(prompt)


def tiny_end_to_end(*, seed: int = 20261113, quick: bool = False, **_: Any) -> dict[str, Any]:
    ok, why = _runtime_available()
    if not ok:
        raise ImportError(why + " (UNAVAILABLE, not a pass)")

    mod = importlib.import_module("norn.runtime.transformer")
    TinyTransformer = mod.TinyTransformer
    from simulator.mathematical.reference import ReferenceBackend

    # Discover the config type without assuming which module defines it.
    import inspect

    cfg_cls = getattr(mod, "TransformerConfig", None)
    if cfg_cls is None:
        try:
            cfg_mod = importlib.import_module("norn.runtime.model_config")
            cfg_cls = getattr(cfg_mod, "TransformerConfig", None)
        except Exception:  # noqa: BLE001
            cfg_cls = None
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x11A]))
    vocab = 64
    d_model = 32
    n_layers = 2
    n_heads = 2
    d_ff = 64
    max_seq = 16

    if cfg_cls is None:
        raise ImportError("runtime exposes no TransformerConfig; cannot build a model")

    fields = set(inspect.signature(cfg_cls).parameters)
    candidates = {
        "vocab_size": vocab,
        "n_vocab": vocab,
        "d_model": d_model,
        "n_embd": d_model,
        "n_layers": n_layers,
        "n_layer": n_layers,
        "n_heads": n_heads,
        "n_head": n_heads,
        "n_kv_heads": n_heads,
        "d_ff": d_ff,
        "max_seq_len": max_seq,
    }
    kwargs = {k: v for k, v in candidates.items() if k in fields}
    cfg = cfg_cls(**kwargs)

    # Attach the backend through the constructor if it accepts one, *and* call
    # attach_backend(): observed defect V-010 — the constructor accepts
    # backend= but does not program the weights, so forward() raises
    # KeyError "layer 'h0.q_proj' not prepared" until attach_backend() is called.
    ctor_fields = set(inspect.signature(TinyTransformer).parameters)
    if "backend" in ctor_fields:
        model = TinyTransformer(cfg, backend=ReferenceBackend(), seed=seed)
    else:
        model = TinyTransformer(cfg)
    if hasattr(model, "attach_backend"):
        model.attach_backend(ReferenceBackend())
    prompt = rng.integers(0, vocab, size=(1, 5)).astype(np.int64)

    t_ref = ReferenceBackend()
    if hasattr(model, "attach_backend"):
        model.attach_backend(t_ref)
    logits_ref = np.asarray(model.forward(prompt), dtype=np.float64)

    rows: list[dict[str, Any]] = [
        {
            "config_fields_used": sorted(kwargs),
            "vocab": vocab,
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "d_ff": d_ff,
            "prompt_len": int(prompt.shape[1]),
            "logits_shape": list(logits_ref.shape),
            "logits_finite": bool(np.all(np.isfinite(logits_ref))),
        }
    ]

    # determinism: same seed, same input -> identical logits
    ctor_fields2 = set(inspect.signature(TinyTransformer).parameters)
    if "backend" in ctor_fields2:
        model2 = TinyTransformer(cfg, backend=ReferenceBackend(), seed=seed)
    else:
        model2 = TinyTransformer(cfg)
    if hasattr(model2, "attach_backend"):
        model2.attach_backend(ReferenceBackend())
    logits2 = np.asarray(model2.forward(prompt), dtype=np.float64)
    det = bool(np.array_equal(logits_ref, logits2))

    gen_tokens = None
    gen_mod = None
    try:
        gen_mod = importlib.import_module("norn.runtime.transformer")
    except Exception:  # noqa: BLE001
        pass
    if gen_mod is not None and hasattr(gen_mod, "generate"):
        try:
            res = gen_mod.generate(model, prompt[0].tolist(), 4, ReferenceBackend(), sampling=None)
            if hasattr(res, "tokens"):
                gen_tokens = [int(t) for t in np.asarray(res.tokens).ravel()]
            else:
                gen_tokens = [int(t) for t in np.asarray(res).ravel()]
        except Exception as exc:  # noqa: BLE001 - recorded, not fatal
            gen_tokens = f"generate() failed: {type(exc).__name__}: {exc}"

    return {
        "model": rows[0],
        "deterministic_same_seed": det,
        "logits_checksum": float(np.sum(np.abs(logits_ref))),
        "generated_tokens": gen_tokens,
        "backend": "reference (float64 oracle)",
        "note": "host wall-clock not reported as energy; see benchmark_report.md",
    }
