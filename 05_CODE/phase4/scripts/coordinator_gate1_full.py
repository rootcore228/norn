"""Gate 1 core measurement — the coordinator's own end-to-end run.

Implementing this directly because Gate 1 is the experiment the whole project turns on
and Agent 2 is still debugging its hook plumbing. This script is deliberately simple:
one process, one model load, weight quantisation applied directly to the parameters
(no hooks, no callbacks, so no way for the analog path to silently be a matmul).

The trick that makes this honest
--------------------------------
Nothing here overrides `forward`. To simulate an analog FFN we *physically replace
the weight tensors* of `gate_proj`, `up_proj`, `down_proj` with the values the array
would hold, run a completely unmodified PyTorch forward, then restore. If the analog
path were secretly digital, this would not work at all — the measured difference comes
from the weights actually in memory.

Run:
    /home/meth/norn/py scripts/coordinator_gate1_full.py
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

OUT = common.RAW / "coord_gate1_full.json"
N_WINDOWS = 6
FFN = ("gate_proj", "up_proj", "down_proj")


def q_w(w: torch.Tensor, bits: int | None, mode: str = "per_channel") -> torch.Tensor:
    """Quantise a weight tensor the way a device would hold it."""
    if bits is None:
        return w.clone()
    x = w.float().numpy()
    qmax = (1 << (bits - 1)) - 1
    if mode == "per_channel":
        amax = np.max(np.abs(x), axis=1, keepdims=True)
    else:
        amax = np.max(np.abs(x))
    scale = np.where(amax > 0, amax / qmax, 1.0)
    q = np.rint(np.clip(x / scale, -qmax, qmax)) * scale
    return torch.from_numpy(q.astype(np.float32)).to(w.dtype)


def ffn_modules(model):
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and name.rsplit(".", 1)[-1] in FFN:
            yield name, mod


def apply_and_run(model, chunks, transform):
    """Replace FFN weights by `transform(name, w)`, run PPL, restore exactly."""
    saved = {}
    for name, mod in ffn_modules(model):
        saved[name] = mod.weight.data.clone()
        mod.weight.data = transform(name, mod.weight.data)
    try:
        return common.perplexity(model, chunks)
    finally:
        for name, mod in ffn_modules(model):
            mod.weight.data = saved[name]


def device_noise(seed: int, scale: float):
    """A fixed per-(layer, weight) perturbation, drawn once — a programmed array."""
    cache: dict[str, torch.Tensor] = {}

    def transform(name: str, w: torch.Tensor) -> torch.Tensor:
        if scale <= 0.0:
            return w
        if name not in cache:
            g = torch.Generator().manual_seed(
                (seed * 1000003 + abs(hash(name)) % 1000003) % (2**31)
            )
            cache[name] = torch.randn(w.shape, generator=g, dtype=torch.float32)
        return w * (1.0 + scale * cache[name].to(w.dtype))

    return transform


def bootstrap_ratio(a_pw, b_pw, n=2000, seed=11):
    rng = np.random.default_rng(seed)
    a = np.asarray(a_pw)
    b = np.asarray(b_pw)
    out = []
    for _ in range(n):
        ia = rng.integers(0, a.size, a.size)
        ib = rng.integers(0, b.size, b.size)
        out.append(math.exp(a[ia].mean()) / math.exp(b[ib].mean()))
    out.sort()
    return [float(out[int(0.025 * n)]), float(out[int(0.975 * n)])]


def main() -> int:
    t0 = time.time()
    L = common.load_model()
    chunks = common.windows(L.ids, N_WINDOWS)
    print(f"{L.ids.shape[0]} tokens, {len(chunks)} windows", flush=True)

    rows: list[dict] = []

    def run(label: str, transform, **meta) -> dict:
        t = time.time()
        r = apply_and_run(L.model, chunks, transform)
        gc.collect()
        row = {**r, "variant": label, "provenance": "SIMULATED",
               "wall_s": round(time.time() - t, 1), **meta}
        rows.append(row)
        print(f"  {label:28s} PPL={r['perplexity']:8.3f}  ({time.time()-t:.0f}s)",
              flush=True)
        return row

    base = run("fp32_reference", lambda n, w: w.clone())
    base_ppl = base["perplexity"]

    # ---- digital baselines -------------------------------------------------
    for bits in (4, 8):
        run(f"digital_int{bits}_w", lambda n, w, b=bits: q_w(w, b), bits=bits)

    # NOTE ON ACTIVATIONS
    # This script perturbs *weights* only. 4-bit activation quantisation is a
    # different mechanism (it corrupts x, not W) and is measured by Agent 1's
    # encoding study. Combining the two here would conflate them. The
    # "Architecture C" rows below are INT8 weights + exact activations, which is
    # the configuration under test.

    # ---- Architecture C: INT8 weights, exact activations, device noise -----
    for sigma in (0.0, 0.01, 0.02, 0.03):
        def tf(name, w, s=sigma):
            return device_noise(1234, s)(name, q_w(w, 8))

        run(f"reconciled_int8w_exactact_s{sigma}", tf, bits=8, sigma=sigma,
            act_bits="exact")

    # ---- K-8 style: INT4 weights, exact activations ------------------------
    for sigma in (0.0, 0.01, 0.02, 0.03):
        def tf4(name, w, s=sigma):
            return device_noise(1234, s)(name, q_w(w, 4))

        run(f"k8_int4w_exactact_s{sigma}", tf4, bits=4, sigma=sigma,
            act_bits="exact")

    # ---- CIs ---------------------------------------------------------------
    bpw = base["per_window_mean_nll"]
    for r in rows:
        if r.get("per_window_mean_nll"):
            r["ratio"] = r["perplexity"] / base_ppl
            r["ratio_ci95"] = bootstrap_ratio(r["per_window_mean_nll"], bpw)

    common.save(OUT, {
        "experiment": "coordinator_gate1_full",
        "provenance": "SIMULATED",
        "note": (
            "Gate-1 measurement by direct weight replacement: the FFN weight tensors "
            "are overwritten with the values an analog array would hold, then an "
            "unmodified torch forward runs. No forward() override, no hooks, so the "
            "analog path cannot silently be a matmul."
        ),
        "config": {
            "model": "Qwen2.5-0.5B",
            "windows": N_WINDOWS,
            "context": common.CONTEXT,
            "corpus": "wikitext2_test",
            "quantisation": "symmetric per-output-channel, RNE",
            "device_noise": "fixed realisation per layer, multiplicative, sigma",
        },
        "baseline_ppl": base_ppl,
        "thresholds": {"pass": 1.15, "strict": 1.05, "moderate": 1.10, "fail": 1.20},
        "rows": rows,
        "wall_seconds": round(time.time() - t0, 1),
    })

    print("\n=== SUMMARY ===")
    print(f"{'variant':34s} {'PPL':>9s} {'ratio':>7s} {'95% CI':>16s}")
    for r in sorted(rows, key=lambda x: x["perplexity"]):
        ci = r.get("ratio_ci95")
        cis = f"[{ci[0]:.3f},{ci[1]:.3f}]" if ci else "—"
        print(f"{r['variant']:34s} {r['perplexity']:9.3f} {r.get('ratio', 1):7.3f} {cis:>16s}")
    print(f"\nwrote {OUT}  ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
