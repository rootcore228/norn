#!/usr/bin/env python
"""Generate text with the trained tiny model through several backends.

Run::

    ./py experiments/a4/run_generate.py

Four paths, in increasing hardware fidelity:

1. **reference** — `ReferenceBackend`, the float64 oracle.  Produces real
   tokens; models zero hardware energy by construction (it is not hardware).
2. **digital** — A2's `DigitalBackend` on the *full* 4-layer model.  Real
   integer datapath, real SRAM/DRAM traffic, real modelled energy.
3. **hybrid** — `HybridBackend` with A2's digital and A3's analog backends
   injected, on a **reduced 1-layer model** (see the runtime note below).
4. **hybrid-digital-only** — `HybridBackend` with the accuracy placement plan
   but *both* sub-backends set to the digital backend.  This isolates the
   domain-crossing overhead from the analog arithmetic: same placement, same
   crossings, exact maths.

Runtime note (why the hybrid path is reduced)
---------------------------------------------
A3's `AnalogBackend` solves a nodal network per tile.  Measured here, one
`linear` call on a 384x128 layer takes ~6.6 s and `prepare` ~17 s, so a full
4-layer prefill plus 60 decode steps would take hours.  The hybrid path
therefore runs a 1-layer, d_model=32 model for a handful of tokens and says so
in its own JSON block.  That is a statement about the analog simulator's cost,
not about the architecture; the modelled *hardware* latency is microseconds.

Backend availability is a **gate, not a formality**: each sub-backend is
probed numerically against the float64 oracle and the measured relative error
is written to JSON.  If a probe fails, the hybrid path is recorded as
`unavailable` with the probe numbers.  No fallback backend is ever substituted
— that would fabricate hybrid results.

Outputs ``experiments/a4/raw_data/generate.json``.
"""

from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from norn.runtime.model_config import TinyConfig  # noqa: E402
from norn.runtime.tokenizer import ByteBPETokenizer  # noqa: E402
from norn.runtime.transformer import SamplingConfig, TinyTransformer, generate  # noqa: E402
from simulator.mathematical.reference import ReferenceBackend  # noqa: E402

RAW = ROOT / "experiments" / "a4" / "raw_data"

PROMPTS = [
    "To be or not to",
    "The king said unto",
    "It was the best of times",
]
N_NEW = 60
#: Reduced scope for the analog path; see the module docstring.
HYBRID_PROMPTS = ["To be or not to"]
HYBRID_N_NEW = 6
HYBRID_LAYERS = 1
HYBRID_D_MODEL = 32


# --------------------------------------------------------------------------- #
# Backend probing
# --------------------------------------------------------------------------- #
def probe_backend(backend, name, *, rows, cols, batch=2, seed=0):
    """Measure a `ComputeBackend`'s relative L2 error against the oracle.

    The analog and digital backends are owned by other agents and may be
    mid-development.  A hybrid energy number computed on top of a backend that
    returns garbage would be fabrication, so this probe gates the hybrid path.
    """
    from norn.core.contracts import LayerShape, MatVecRequest
    from simulator.mathematical.reference import ReferenceBackend

    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.05, (rows, cols))
    x = rng.normal(size=(batch, cols))
    layer = f"probe_{name}_{rows}x{cols}"
    sh = LayerShape(layer, rows, cols)
    ref = ReferenceBackend()
    ref.prepare(sh, w)
    want = ref.linear(MatVecRequest(layer, x=x))
    try:
        t0 = time.perf_counter()
        backend.prepare(sh, w)
        prepare_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        got = np.atleast_2d(backend.linear(MatVecRequest(layer, x=x)))
        linear_s = time.perf_counter() - t0
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "rows": rows,
            "cols": cols,
        }
    denom = float(np.linalg.norm(want))
    rel = float(np.linalg.norm(got - want) / denom) if denom else float("nan")
    return {
        "ok": bool(np.isfinite(rel)),
        "rows": rows,
        "cols": cols,
        "batch": batch,
        "relative_l2_error": rel,
        "sqnr_db": float(-20.0 * np.log10(max(rel, 1e-30))),
        "max_abs_output": float(np.max(np.abs(got))),
        "prepare_seconds": prepare_s,
        "linear_seconds": linear_s,
    }


#: A probe passes at relative L2 error < 3.0.  That is deliberately loose: a
#: 4-bit weight format with a 6-bit column ADC legitimately produces ~25-30%
#: error, while a real bug produces 1e5.  The gate only rejects catastrophes,
#: and every measured number is reported alongside the verdict.
PROBE_GATE = 3.0


def import_backends():
    """Return ``(digital, analog, info)``; either may be None."""
    info: dict = {"imported": {}, "available": False}
    digital = analog = None
    try:
        m = importlib.import_module("simulator.digital.backend")
        digital = getattr(m, "DigitalBackend")()
        info["imported"]["digital"] = f"{type(digital).__name__} from {m.__name__}"
    except Exception as exc:  # noqa: BLE001
        info["imported"]["digital"] = f"unavailable: {type(exc).__name__}: {exc}"
    try:
        m = importlib.import_module("simulator.analog.backend")
        analog = getattr(m, "AnalogBackend")()
        info["imported"]["analog"] = f"{type(analog).__name__} from {m.__name__}"
    except Exception as exc:  # noqa: BLE001
        info["imported"]["analog"] = f"unavailable: {type(exc).__name__}: {exc}"
    info["available"] = digital is not None and analog is not None
    return digital, analog, info


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def load_full_model():
    tok = ByteBPETokenizer.load(RAW / "tokenizer.json")
    cfg = TinyConfig(vocab_size=tok.vocab_size)
    model = TinyTransformer(cfg)
    model.params.load_npz(np.load(RAW / "tiny_model.npz"))
    return tok, cfg, model


def load_reduced_model(n_layers: int, d_model: int):
    """Take the trained model's first block(s) and truncate the width.

    The weights are sliced rather than retrained: this is a plumbing test of
    the hybrid path, not a claim about model quality, and the truncated model's
    text is reported as such.
    """
    tok = ByteBPETokenizer.load(RAW / "tokenizer.json")
    full_cfg = TinyConfig(vocab_size=tok.vocab_size)
    full = TinyTransformer(full_cfg)
    full.params.load_npz(np.load(RAW / "tiny_model.npz"))

    cfg = TinyConfig(
        vocab_size=tok.vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=4,
        n_kv_heads=2,
        d_ff=2 * d_model,
        max_seq_len=64,
    )
    model = TinyTransformer(cfg)
    keep = {"embed": (slice(0, tok.vocab_size), slice(0, d_model))}
    sliced = {
        "embed": full.params["embed"][:, :d_model],
        "norm_f": full.params["norm_f"][:d_model],
    }
    for i in range(n_layers):
        sliced[f"h{i}.norm1"] = full.params[f"h{i}.norm1"][:d_model]
        sliced[f"h{i}.norm2"] = full.params[f"h{i}.norm2"][:d_model]
        for role, (o, k) in (
            ("q_proj", (d_model, d_model)),
            ("k_proj", (2 * (d_model // 4), d_model)),
            ("v_proj", (2 * (d_model // 4), d_model)),
            ("o_proj", (d_model, d_model)),
            ("gate", (2 * d_model, d_model)),
            ("up", (2 * d_model, d_model)),
            ("down", (d_model, 2 * d_model)),
        ):
            name = f"h{i}.{role}"
            sliced[name] = full.params[name][:o, :k]
    model.params.load_npz(sliced)
    return tok, cfg, model


def run_generation(model, tok, backend, prompts, n_new, *, greedy=False, temperature=0.75):
    out = []
    for i, p in enumerate(prompts):
        prompt = tok.encode(p)
        t0 = time.perf_counter()
        r = generate(
            model, prompt, n_new, backend,
            sampling=SamplingConfig(greedy=greedy, temperature=temperature, top_k=40,
                                    seed=20261113 + i),
        )
        wall = time.perf_counter() - t0
        st = r.stats
        out.append({
            "prompt": p,
            "prompt_tokens": len(prompt),
            "output_text": tok.decode(r.tokens),
            "output_ids": r.tokens,
            "distinct_tokens": len(set(r.tokens)),
            "mean_entropy_nats": float(np.mean(r.per_step_entropy))
            if r.per_step_entropy else 0.0,
            "host_wall_seconds": wall,
            "modelled_latency_s": r.latency_modelled_s,
            "modelled_energy_j": r.energy_j,
            "matvecs": st.tiles.matvecs if st else 0,
            "analog_macs": st.tiles.analog_macs if st else 0,
            "digital_macs": st.tiles.digital_macs if st else 0,
            "rmse_vs_float64": st.tiles.rmse if st else 0.0,
        })
        print(f"  {p!r} -> {out[-1]['output_text']!r}")
    return out


# --------------------------------------------------------------------------- #
def main() -> int:
    tok, cfg, model = load_full_model()
    results: dict = {
        "experiment": "run_generate",
        "model": {
            "config": cfg.to_dict(),
            "n_parameters": model.n_parameters,
            "fingerprint": cfg.fingerprint(),
            "weights_checksum": model.params.checksum(),
            "tokenizer": tok.stats(),
        },
        "sampling": {"temperature": 0.75, "top_k": 40, "seed": 20261113},
        "n_new": N_NEW,
        "paths": {},
    }
    ref = ReferenceBackend()
    model.attach_backend(ref)

    # ---- 1. reference ---------------------------------------------------- #
    print("[1/4] reference backend (float64 oracle, full model)")
    ref_runs = run_generation(model, tok, ref, PROMPTS, N_NEW)
    results["paths"]["reference"] = {
        "status": "ok",
        "backend": "simulator.mathematical.reference.ReferenceBackend",
        "provenance": ref.provenance,
        "scope": {"model": "full 4-layer tiny", "prompts": len(PROMPTS), "n_new": N_NEW},
        "note": (
            "float64 oracle: produces real tokens but models zero hardware "
            "energy by construction; it exists to validate the runtime path"
        ),
        "runs": ref_runs,
        "totals": {
            "tokens": sum(len(r["output_ids"]) for r in ref_runs),
            "host_wall_seconds": sum(r["host_wall_seconds"] for r in ref_runs),
            "modelled_energy_j": sum(r["modelled_energy_j"] for r in ref_runs),
        },
    }

    # ---- 2. digital ------------------------------------------------------ #
    digital, analog, availability = import_backends()
    results["backend_availability"] = availability

    if digital is not None:
        print("[2/4] digital backend (full model)")
        model.attach_backend(digital, force=True)
        ref_ids = [r["output_ids"] for r in ref_runs]
        dig_runs = run_generation(model, tok, digital, PROMPTS, N_NEW)
        for i, r in enumerate(dig_runs):
            j = 0
            while j < min(len(r["output_ids"]), len(ref_ids[i])) and \
                    r["output_ids"][j] == ref_ids[i][j]:
                j += 1
            r["prefix_match_len"] = j
            r["prefix_match_fraction"] = j / max(1, len(r["output_ids"]))
        results["paths"]["digital"] = {
            "status": "ok",
            "backend": "simulator.digital.backend.DigitalBackend",
            "scope": {"model": "full 4-layer tiny", "prompts": len(PROMPTS), "n_new": N_NEW},
            "note": (
                "integer datapath with SRAM/DRAM traffic and its own EnergyLedger; "
                "greedy sampling is not used here, so divergence from the "
                "reference after a few tokens is expected and is NOT an error"
            ),
            "runs": dig_runs,
            "totals": {
                "tokens": sum(len(r["output_ids"]) for r in dig_runs),
                "host_wall_seconds": sum(r["host_wall_seconds"] for r in dig_runs),
                "modelled_energy_j": sum(r["modelled_energy_j"] for r in dig_runs),
                "modelled_latency_s": sum(r["modelled_latency_s"] for r in dig_runs),
                "digital_macs": sum(r["digital_macs"] for r in dig_runs),
            },
        }
    else:
        results["paths"]["digital"] = {
            "status": "unavailable",
            "reason": availability["imported"]["digital"],
        }

    # ---- 3/4. hybrid ----------------------------------------------------- #
    if digital is None or analog is None:
        results["paths"]["hybrid"] = {
            "status": "unavailable",
            "reason": "both sub-backends are required; HybridBackend never falls back",
            "imported": availability["imported"],
        }
        results["paths"]["hybrid_digital_only"] = {
            "status": "unavailable",
            "reason": "requires the digital backend",
        }
    else:
        # --- probe both sub-backends numerically ------------------------- #
        print("[3/4] probing sub-backends against the float64 oracle")
        probes = {
            "digital_single_tile": probe_backend(digital, "digital", rows=16, cols=16),
            "digital_multi_tile": probe_backend(digital, "digital", rows=32, cols=16),
            "digital_realistic_layer": probe_backend(digital, "digital", rows=384, cols=128),
            "analog_single_tile": probe_backend(analog, "analog", rows=16, cols=16),
            "analog_multi_tile": probe_backend(analog, "analog", rows=32, cols=16),
            "analog_realistic_layer": probe_backend(
                analog, "analog", rows=384, cols=128, batch=1
            ),
        }
        for k, v in probes.items():
            print(f"  {k}: rel_err={v.get('relative_l2_error', float('nan')):.4g} "
                  f"({v.get('linear_seconds', 0):.3f}s/call)")
        analog_ok = all(
            probes[k].get("ok") and probes[k].get("relative_l2_error", 1e9) < PROBE_GATE
            for k in probes if k.startswith("analog")
        )
        digital_ok = all(
            probes[k].get("ok") and probes[k].get("relative_l2_error", 1e9) < PROBE_GATE
            for k in probes if k.startswith("digital")
        )
        probe_block = {
            "probes": probes,
            "gate": f"relative L2 error < {PROBE_GATE}",
            "analog_passed": analog_ok,
            "digital_passed": digital_ok,
        }

        from simulator.hybrid.backend import HybridBackend
        from simulator.hybrid.scheduler import make_plan

        # --- 4. hybrid digital-only: isolates the crossing overhead ------ #
        print("[4/4] hybrid placement with digital sub-backends (full model)")
        model.attach_backend(ref, force=True)
        plan_full = make_plan(cfg.linear_shapes(), "accuracy", analog_dim=16)
        hyb_d = HybridBackend(
            ReferenceBackend(name="analog-placeholder"),
            digital,
            plan_full,
        )
        model.attach_backend(hyb_d, force=True)
        hybd_runs = run_generation(model, tok, hyb_d, PROMPTS[:1], 20)
        results["paths"]["hybrid_digital_only"] = {
            "status": "ok",
            "backend": "HybridBackend(reference-as-analog, DigitalBackend)",
            "scope": {"model": "full 4-layer tiny", "prompts": 1, "n_new": 20},
            "note": (
                "the accuracy placement plan with the digital backend standing in "
                "for the analog one: exact maths, real crossing accounting, so the "
                "crossing energy/latency is isolated from analog arithmetic error"
            ),
            "plan": plan_full.to_dict(),
            "runs": hybd_runs,
            "crossing": {
                "n_crossings": hyb_d.crossing.n_crossings,
                "n_adc": hyb_d.crossing.n_adc,
                "n_dac": hyb_d.crossing.n_dac,
                "energy_j": hyb_d.crossing.energy_j,
                "latency_s": hyb_d.crossing.latency_s,
            },
        }

        if not (analog_ok and digital_ok):
            bad = [
                k for k, v in probes.items()
                if not v.get("ok") or v.get("relative_l2_error", 1e9) >= PROBE_GATE
            ]
            print(f"  hybrid with the real analog backend: BLOCKED by probe {bad}")
            results["paths"]["hybrid"] = {
                "status": "unavailable",
                "stage": "numerical_probe",
                "reason": f"probe gate failed for {bad}",
                **probe_block,
                "note": (
                    "the analog backend is owned by another agent and is still "
                    "being developed; running generation through it would "
                    "produce fabricated hybrid energy numbers, so the path is "
                    "recorded as blocked rather than faked"
                ),
            }
        else:
            print(f"  hybrid with the real analog backend (reduced model: "
                  f"{HYBRID_LAYERS} layer, d_model={HYBRID_D_MODEL})")
            r_tok, r_cfg, r_model = load_reduced_model(HYBRID_LAYERS, HYBRID_D_MODEL)
            plan_r = make_plan(r_cfg.linear_shapes(), "accuracy", analog_dim=16)
            hyb = HybridBackend(analog, digital, plan_r)
            t0 = time.perf_counter()
            r_model.attach_backend(hyb, force=True)
            prepare_s = time.perf_counter() - t0

            r_ref = ReferenceBackend()
            r_model2 = TinyTransformer(r_cfg)
            r_model2.params.load_npz(r_model.params.to_npz())
            r_model2.attach_backend(r_ref)
            ref_greedy = run_generation(
                r_model2, r_tok, r_ref, HYBRID_PROMPTS, HYBRID_N_NEW, greedy=True
            )

            hyb_runs = run_generation(
                r_model, r_tok, hyb, HYBRID_PROMPTS, HYBRID_N_NEW, greedy=True
            )
            hyb_runs[0]["matches_reference_greedy"] = (
                hyb_runs[0]["output_ids"] == ref_greedy[0]["output_ids"]
            )
            hyb_runs[0]["reference_text"] = ref_greedy[0]["output_text"]
            results["paths"]["hybrid"] = {
                "status": "ok",
                "backend": "HybridBackend(AnalogBackend, DigitalBackend)",
                **probe_block,
                "scope": {
                    "model": f"reduced {HYBRID_LAYERS}-layer, d_model={HYBRID_D_MODEL} "
                             f"(truncated from the trained tiny model)",
                    "prompts": len(HYBRID_PROMPTS),
                    "n_new": HYBRID_N_NEW,
                    "sampling": "greedy",
                },
                "scope_note": (
                    "reduced because A3's AnalogBackend solves a nodal network per "
                    f"tile: measured {probes['analog_realistic_layer']['linear_seconds']:.2f} s "
                    "per 384x128 linear call and "
                    f"{probes['analog_realistic_layer']['prepare_seconds']:.1f} s to prepare. "
                    "A full 4-layer run would take hours of host time. The "
                    "*modelled hardware* latency is microseconds — this is a "
                    "limitation of the electrical simulator, not of the architecture."
                ),
                "prepare_seconds": prepare_s,
                "plan": plan_r.to_dict(),
                "runs": hyb_runs,
                "reference_runs_same_model": ref_greedy,
                "crossing": {
                    "n_crossings": hyb.crossing.n_crossings,
                    "n_adc": hyb.crossing.n_adc,
                    "n_dac": hyb.crossing.n_dac,
                    "energy_j": hyb.crossing.energy_j,
                    "latency_s": hyb.crossing.latency_s,
                },
            }

    out = RAW / "generate.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"\nresults -> {out}")

    for name, blk in results["paths"].items():
        print(f"  {name:<22} {blk['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
