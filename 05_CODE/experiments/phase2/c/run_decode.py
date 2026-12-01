#!/usr/bin/env python
"""Autoregressive greedy decode with the KV cache: reference vs hybrid.

Run::

    cd /home/meth/norn && ./py experiments/phase2/c/run_decode.py

Both backends decode greedily (``temperature=0``) from the same prompt with the
same paged KV cache geometry, so the sampled sequence is a deterministic
function of the arithmetic.  What is recorded per step:

* token id,
* a digest of the full logit vector plus the top-5 ids and their logits,
* which domain each of the 29 linear ops was routed to,
* the KV cache's byte accounting.

The interesting output is the **first divergence index**: the first generated
token where the hybrid's greedy choice differs from the reference's.  A model
that survives one forward but diverges at token 3 is not a model that "works".
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import runtime  # noqa: E402
from backend_probe import count_solves  # noqa: E402

from norn.runtime.kv_cache import PagedKVCache  # noqa: E402
from norn.runtime.transformer import SamplingConfig, generate  # noqa: E402

PROMPT_TEXT = "To be or not to be"
N_NEW = 10
#: Determinism check: same code path, same seed, shorter sequence (cost).
REPRO_NEW = 2
#: Domain of each layer under the hybrid plan, resolved once.
DOMAINS = None


def digest_logits(lg: np.ndarray) -> str:
    a = np.ascontiguousarray(np.asarray(lg, dtype=np.float64))
    return hashlib.sha256(a.tobytes()).hexdigest()[:24]


def top5(lg: np.ndarray) -> dict:
    order = np.argsort(lg)[::-1][:5]
    return {
        "ids": [int(i) for i in order],
        "logits": [float(lg[i]) for i in order],
        "margin": float(lg[order[0]] - lg[order[1]]),
    }


def decode_once(model, backend, prompt, n_new, *, label, domains):
    """Greedy decode with a real paged KV cache; capture per-step detail."""
    pool = PagedKVCache(
        model.config, n_blocks=8, block_size=16, dtype_bytes=2, eviction_policy="none"
    )
    model.attach_backend(backend)
    if hasattr(backend, "begin_step"):
        backend.begin_step()

    steps: list[dict] = []
    with count_solves() as c:
        t0 = __import__("time").perf_counter()
        res = generate(
            model,
            prompt,
            n_new,
            backend=backend,
            sampling=SamplingConfig(temperature=0.0, greedy=True, seed=common.SEED),
            kv_cache=pool,
        )
        wall = __import__("time").perf_counter() - t0
        total_solves = c.n_calls
    stats = backend.stats()
    kv = res.kv_stats or {}
    kv["bytes_per_token_fp16"] = int(model.config.kv_bytes_per_token(2))
    kv["n_generated_plus_prompt"] = int(len(prompt) + len(res.tokens))

    for i, (tok, lg, ent) in enumerate(
        zip(res.tokens, res.per_step_logits, res.per_step_entropy)
    ):
        steps.append(
            {
                "step": i,
                "token": int(tok),
                "token_text": common.load_tokenizer().decode([int(tok)]),
                "logits_digest": digest_logits(lg),
                "logits_norm": float(np.linalg.norm(lg)),
                "logits_max": float(np.max(lg)),
                "top5": top5(lg),
                "entropy_nats": float(ent),
            }
        )
    return {
        "backend": label,
        "prompt_text": PROMPT_TEXT,
        "prompt_tokens": [int(t) for t in res.prompt_tokens],
        "generated_tokens": [int(t) for t in res.tokens],
        "generated_text": common.load_tokenizer().decode(res.tokens),
        "steps": steps,
        "wall_seconds": round(wall, 2),
        "seconds_per_token": round(wall / max(len(res.tokens), 1), 2),
        "nodal_solves": int(total_solves),
        "latency_modelled_s": float(res.latency_modelled_s),
        "energy_modelled_j": float(res.energy_j),
        "modelled_energy_j": float(stats.modelled_energy_j),
        "modelled_latency_s": float(stats.modelled_latency_s),
        "kv_cache": kv,
        "routing": domains,
    }


def main(rt: "runtime.Runtime | None" = None) -> int:
    print("=" * 72)
    print("phase-2 agent C: greedy autoregressive decode, reference vs hybrid")
    print("=" * 72)
    if rt is None:
        rt = runtime.build()
    model = rt.model
    tok = common.load_tokenizer()
    prompt = tok.encode(PROMPT_TEXT)
    print(f"prompt: {PROMPT_TEXT!r} -> {len(prompt)} tokens {prompt}")

    domains = {n: ("analog" if p.is_analog else "digital")
               for n, p in rt.plan.placements.items()}
    routing_summary = {
        "policy": rt.plan.policy,
        "per_layer": domains,
        "analog_layers": rt.plan.analog_layers,
        "digital_layers": rt.plan.digital_layers,
        "analog_mac_fraction": rt.plan.analog_fraction(),
    }

    print("\n[1/2] reference decode")
    ref = decode_once(model, rt.reference, prompt, N_NEW, label="reference",
                      domains={"all": "reference (float64, no hardware model)"})
    print(f"    {ref['seconds_per_token']} s/token, text: {ref['generated_text']!r}")

    print(f"\n[2/2] hybrid decode ({routing_summary['analog_mac_fraction']:.1%} of MACs analog)")
    hyb = decode_once(model, rt.hybrid, prompt, N_NEW, label="hybrid", domains=domains)
    print(f"    {hyb['seconds_per_token']} s/token, text: {hyb['generated_text']!r}")

    # ---- divergence ---------------------------------------------------- #
    n = min(len(ref["generated_tokens"]), len(hyb["generated_tokens"]))
    first_div = None
    per_step = []
    for i in range(n):
        a = ref["generated_tokens"][i]
        b = hyb["generated_tokens"][i]
        same = a == b
        if not same and first_div is None:
            first_div = i
        rs, hs = ref["steps"][i], hyb["steps"][i]
        gap = abs(rs["top5"]["logits"][0] - hs["top5"]["logits"][0])
        per_step.append(
            {
                "step": i,
                "reference_token": a,
                "hybrid_token": b,
                "agree": same,
                "logit_digest_equal": rs["logits_digest"] == hs["logits_digest"],
                "top1_logit_reference": rs["top5"]["logits"][0],
                "top1_logit_hybrid": hs["top5"]["logits"][0],
                "top1_logit_abs_gap": float(gap),
                "hybrid_top1_in_reference_top5": b in rs["top5"]["ids"],
                "entropy_reference": rs["entropy_nats"],
                "entropy_hybrid": hs["entropy_nats"],
            }
        )
    agree = sum(1 for p in per_step if p["agree"])
    # Logit-level divergence happens before token divergence and is the better
    # early-warning signal, so report both.
    first_logit_drift = next(
        (p["step"] for p in per_step if not p["logit_digest_equal"]), None
    )
    # Relative divergence: mean |Δ logit| / |logit| across steps is not available
    # per-element, so the top-1 gap is the recorded proxy.

    # ---- bit-identical reproducibility --------------------------------- #
    print("\nreproducibility: re-running the hybrid decode with the same seed")
    hyb2 = decode_once(model, rt.hybrid, prompt, REPRO_NEW, label="hybrid",
                       domains=domains)
    hyb4 = decode_once(model, rt.hybrid, prompt, REPRO_NEW, label="hybrid",
                       domains=domains)
    reproducible = hyb2["generated_tokens"] == hyb4["generated_tokens"] and all(
        a["logits_digest"] == b["logits_digest"]
        for a, b in zip(hyb2["steps"], hyb4["steps"])
    )

    report = {
        "experiment": "phase2_decode",
        "model": {
            "n_parameters": model.n_parameters,
            "config": model.config.to_dict(),
            "fingerprint": model.config.fingerprint(),
        },
        "sampling": {"temperature": 0.0, "greedy": True, "top_k": None, "seed": common.SEED},
        "n_new": N_NEW,
        "routing": routing_summary,
        "reference": ref,
        "hybrid": hyb,
        "comparison": {
            "n_compared": n,
            "first_divergence_index": first_div,
            "first_divergence_token_reference": None
            if first_div is None
            else ref["generated_tokens"][first_div],
            "first_divergence_token_hybrid": None
            if first_div is None
            else hyb["generated_tokens"][first_div],
            "divergence_rate": 1.0 - agree / n if n else None,
            "agreement_rate": agree / n if n else None,
            "first_logit_drift_index": first_logit_drift,
            "mean_top1_logit_abs_gap": float(
                np.mean([p["top1_logit_abs_gap"] for p in per_step])
            ),
            "max_top1_logit_abs_gap": float(
                np.max([p["top1_logit_abs_gap"] for p in per_step])
            ),
            "hybrid_top1_still_in_reference_top5_rate": float(
                np.mean([p["hybrid_top1_in_reference_top5"] for p in per_step])
            ),
            "per_step": per_step,
        },
        "reproducibility": {
            "same_seed_tokens_identical": bool(reproducible),
            "n_new_per_run": REPRO_NEW,
            "runs": [hyb2["generated_tokens"], hyb4["generated_tokens"]],
            "logit_digests": [
                [s["logits_digest"] for s in hyb2["steps"]],
                [s["logits_digest"] for s in hyb4["steps"]],
            ],
        },
        "environment": common.env(),
    }

    p = common.write_json("decode.json", report)
    print("\n" + "=" * 72)
    print(f"first divergence at token index {first_div} "
          f"(first logit drift at index {first_logit_drift})")
    print(f"agreement {agree}/{n} = {agree / n:.3f}, "
          f"divergence rate {1 - agree / n:.3f}")
    print(f"reference: {ref['generated_text']!r}")
    print(f"hybrid   : {hyb['generated_text']!r}")
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
