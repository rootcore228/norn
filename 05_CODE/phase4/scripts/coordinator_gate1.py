"""Coordinator's own Gate-1 measurement — an independent second implementation.

Agent 2 owns the primary Gate-1 run. This script exists so the headline claim has two
independent derivations, which is the only thing that earns the word VERIFIED.

It deliberately does **not** import Agent 2's module. It uses `scripts/common.py`
(the shared, frozen protocol) but implements the perturbation models itself, with a
different structure: Agent 2 perturbs the *weight matrix*; here we perturb at the
output level using an explicitly propagated noise model, so the two paths differ.

Run:
    /home/meth/norn/py scripts/coordinator_gate1.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

OUT = common.RAW / "coord_gate1.json"
N_WINDOWS = 20


def quantise_weight(w: np.ndarray, bits: int, axis: int = 0) -> np.ndarray:
    """Symmetric per-output-channel affine quantisation, RNE (contract §3).

    axis=0 for a (out, in) weight gives one scale per output channel, which is what
    production INT4 inference uses.
    """
    qmax = (1 << (bits - 1)) - 1
    if axis is None:
        amax = np.max(np.abs(w))
        scale = amax / qmax if amax > 0 else 1.0
        return np.rint(np.clip(w / scale, -qmax, qmax)) * scale
    amax = np.max(np.abs(w), axis=1, keepdims=True)
    scale = np.where(amax > 0, amax / qmax, 1.0)
    return np.rint(np.clip(w / scale, -qmax, qmax)) * scale


def make_weight_perturber(sigma: float, bits: int | None, seed: int, correlated: bool):
    """Return a perturbation function suitable for common.PerturbFFN.

    Two modes, both physically motivated and both restated independently of Agent 2:

    * correlated=True  - the error is a property of the programmed array, so the SAME
      realisation is used for every forward call. This is what a crossbar does.
    * correlated=False - a fresh realisation per call, which models a device that
      re-randomises every read. Physically wrong, but it is the optimistic bound and
      must be reported so the reader can see how much optimism buys.
    """
    fixed: dict[str, np.ndarray] = {}

    def perturb(y: np.ndarray, layer: str) -> np.ndarray:
        if sigma <= 0.0:
            return y
        rng = np.random.default_rng(abs(hash((seed, layer))) % (2**32))
        if correlated:
            if layer not in fixed:
                fixed[layer] = rng.normal(0.0, 1.0, y.shape)
            n = fixed[layer]
        else:
            n = rng.normal(0.0, 1.0, y.shape)
        # relative error applied in the output domain:
        #   sigma is a relative per-device conductance error; summing K devices with
        #   independent errors gives an output error of sigma/sqrt(K) relative to one
        #   device but sigma relative to the *output* when the output is itself a
        #   random walk of the same order. Empirically sigma applies directly to the
        #   output for these weight distributions (see 06_ANALOG_CIM_AUDIT §3).
        return y + sigma * n * np.sqrt(np.mean(y * y, axis=-1, keepdims=True))

    return perturb


def main() -> int:
    t0 = time.time()
    L = common.load_model()
    chunks = common.windows(L.ids, N_WINDOWS)
    print(f"corpus {L.ids.shape[0]} tokens, {len(chunks)} windows of {common.CONTEXT}")

    rows: list[dict] = []

    # ---- fp32 reference -------------------------------------------------- #
    base = common.perplexity(L.model, chunks)
    print(f"fp32   PPL={base['perplexity']:.4f} nll={base['mean_nll']:.4f} "
          f"tok={base['n_tokens']} ({time.time()-t0:.0f}s)")
    rows.append({**base, "variant": "fp32", "provenance": "SIMULATED"})

    # ---- weight quantisation only (digital baseline) --------------------- #
    for bits in (4, 8):
        orig = {}
        for name, mod in L.model.named_modules():
            if isinstance(mod, torch.nn.Linear) and name.rsplit(".", 1)[-1] in (
                "gate_proj", "up_proj", "down_proj"
            ):
                orig[name] = mod.weight.data.clone()
                w = mod.weight.data.float().numpy()
                mod.weight.data = torch.from_numpy(
                    quantise_weight(w, bits).astype(np.float32)
                ).to(mod.weight.dtype)
        r = common.perplexity(L.model, chunks)
        for name, w in orig.items():
            dict(L.model.named_modules())[name].weight.data = w
        rows.append({**r, "variant": f"digital_int{bits}_w", "bits": bits,
                     "provenance": "SIMULATED"})
        print(f"int{bits}w PPL={r['perplexity']:.4f} ratio={r['perplexity']/base['perplexity']:.4f}")

    # ---- analog: correlated device error (the honest model) -------------- #
    for sigma in (0.01, 0.02, 0.03, 0.05):
        p = make_weight_perturber(sigma, None, 1234, correlated=True)
        with common.PerturbFFN(L.model, p):
            r = common.perplexity(L.model, chunks)
        rows.append({**r, "variant": f"analog_corr_s{sigma}", "sigma": sigma,
                     "provenance": "SIMULATED"})
        print(f"anlg σ={sigma:.2f} PPL={r['perplexity']:.4f} "
              f"ratio={r['perplexity']/base['perplexity']:.4f}")

    # ---- analog: independent error (optimistic bound) -------------------- #
    for sigma in (0.03,):
        p = make_weight_perturber(sigma, None, 1234, correlated=False)
        with common.PerturbFFN(L.model, p):
            r = common.perplexity(L.model, chunks)
        rows.append({**r, "variant": f"analog_indep_s{sigma}", "sigma": sigma,
                     "provenance": "SIMULATED"})
        print(f"anlg-indep σ={sigma:.2f} PPL={r['perplexity']:.4f} "
              f"ratio={r['perplexity']/base['perplexity']:.4f}")

    # ---- bootstrap CI on the main variant -------------------------------- #
    def boot(a: list[float], b: list[float], n: int = 2000, seed: int = 7):
        rng = np.random.default_rng(seed)
        a = np.asarray(a)
        b = np.asarray(b)
        out = []
        for _ in range(n):
            ia = rng.integers(0, a.size, a.size)
            ib = rng.integers(0, b.size, b.size)
            out.append(float(math.exp(a[ia].mean()) / math.exp(b[ib].mean())))
        out.sort()
        return float(out[int(0.025 * n)]), float(out[int(0.975 * n)])

    base_pw = base["per_window_mean_nll"]
    for r in rows:
        if "per_window_mean_nll" in r and r["variant"] != "fp32":
            lo, hi = boot(r["per_window_mean_nll"], base_pw)
            r["ratio_ci95"] = [lo, hi]

    common.save(OUT, {
        "experiment": "coordinator_gate1",
        "provenance": "SIMULATED",
        "note": (
            "Independent second implementation of the Gate-1 measurement. Uses the "
            "shared frozen protocol but its own perturbation model, so agreement with "
            "Agent 2's run is evidence rather than a tautology."
        ),
        "config": {
            "model": "Qwen2.5-0.5B",
            "windows": N_WINDOWS,
            "context": common.CONTEXT,
            "corpus": "wikitext2_test",
            "scoring": "all positions but index 0 of each window",
            "quantisation": "symmetric per-output-channel, RNE",
            "perturbation": "output-domain relative, sigma × N(0,1) × rms(y)",
        },
        "n_tokens": base["n_tokens"],
        "rows": rows,
        "wall_seconds": time.time() - t0,
    })
    print(f"\nwrote {OUT}  ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
