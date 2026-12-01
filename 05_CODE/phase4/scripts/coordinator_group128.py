"""The one experiment that decides the memory budget: group-wise INT4.

Why this is the highest-value thing left
----------------------------------------
Phase 4 measured INT4 with **per-output-channel** scaling at PPL ratio 1.226 — a fail
against the 1.20 threshold. Meanwhile the old K-8 project measured INT4 as +1% using
**group-128** scaling, and the industry standard (llama.cpp Q4_K_M) achieves +1.4% on
Llama-2-7B with the same 4 bits.

The difference between 1.226 and 1.014 is not the bit width. It is the *scale
granularity*: with one scale per 896-wide row, a single large weight compresses every
other weight in that row into 2-4 of the 15 available levels.

This script holds everything else fixed and changes only the grouping. If group-128
brings INT4 under 1.15, the 100B memory budget halves (57 GB instead of 113 GB, 5 dies
instead of 10). If it does not, Architecture C must be specified at INT8.

Method
------
Direct weight replacement (no hooks, no forward override) exactly as Phase 4's Gate 1:

    W_q = dequant(round(clip(W / scale, -qmax, qmax)), scale)
    y   = x @ W_q.T          # an unmodified torch forward

Scales are computed per group of `G` consecutive input features within each output row.
`G = K` reproduces per-channel; `G = 1` reproduces per-weight (lossless).

Run:
    /home/meth/norn/py -u scripts/coordinator_group128.py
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

OUT = common.RAW / "coord_group128.json"
FFN = ("gate_proj", "up_proj", "down_proj")

#: Phase 4's frozen protocol. Kept identical so the numbers are comparable to Gate 1.
N_WINDOWS = 6


def quantise_groupwise(w: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    """Symmetric group-wise affine quantisation with round-to-nearest-even.

    `group` is the number of consecutive input features sharing one scale.
    `group >= in_features` degenerates to per-output-channel, which is what Phase 4
    measured at ratio 1.226 — so this one function spans the whole comparison.

    Padding: when `in_features % group != 0` the tail is its own smaller group rather
    than being padded with zeros, because padding zeros would shrink that group's
    scale and silently improve the result.
    """
    x = w.detach().float().numpy()
    qmax = (1 << (bits - 1)) - 1
    out_rows, in_feat = x.shape
    g = min(group, in_feat)

    if in_feat % g == 0:
        blocks = x.reshape(out_rows, in_feat // g, g)
        amax = np.max(np.abs(blocks), axis=2, keepdims=True)
        scale = np.where(amax > 0, amax / qmax, 1.0)
        q = np.rint(np.clip(blocks / scale, -qmax, qmax)) * scale
        return torch.from_numpy(q.reshape(out_rows, in_feat).astype(np.float32)).to(w.dtype)

    # ragged tail handled per-group explicitly
    out = np.empty_like(x)
    for start in range(0, in_feat, g):
        stop = min(start + g, in_feat)
        blk = x[:, start:stop]
        amax = np.max(np.abs(blk), axis=1, keepdims=True)
        scale = np.where(amax > 0, amax / qmax, 1.0)
        out[:, start:stop] = np.rint(np.clip(blk / scale, -qmax, qmax)) * scale
    return torch.from_numpy(out.astype(np.float32)).to(w.dtype)


def ffn_modules(model):
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and name.rsplit(".", 1)[-1] in FFN:
            yield name, mod


def apply_and_run(model, chunks, fn):
    saved = {}
    for name, mod in ffn_modules(model):
        saved[name] = mod.weight.data.clone()
        mod.weight.data = fn(mod.weight.data)
    try:
        return common.perplexity(model, chunks)
    finally:
        for name, mod in ffn_modules(model):
            mod.weight.data = saved[name]
        gc.collect()


def bootstrap_ratio(a_pw, b_pw, n=2000, seed=11):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a_pw), np.asarray(b_pw)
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
    print(f"{L.ids.shape[0]} tokens, {len(chunks)} windows of {common.CONTEXT}", flush=True)

    # Verify the grouping logic before using it for anything.
    probe = L.model.model.layers[0].mlp.gate_proj.weight.data
    err_perchannel = float((quantise_groupwise(probe, 4, probe.shape[1]) - probe).abs().max())
    err_group128 = float((quantise_groupwise(probe, 4, 128) - probe).abs().max())
    err_g1 = float((quantise_groupwise(probe, 4, 1) - probe).abs().max())
    print(f"  quant error on layer0.gate: per-channel {err_perchannel:.5f} | "
          f"group128 {err_group128:.5f} | group1 {err_g1:.6f}", flush=True)
    assert err_g1 < 1e-6, "group=1 must be lossless"
    assert err_group128 < err_perchannel, "finer grouping must reduce error"

    rows: list[dict] = []

    def run(label: str, fn, **meta) -> dict:
        t = time.time()
        r = apply_and_run(L.model, chunks, fn)
        row = {**r, "variant": label, "provenance": "SIMULATED",
               "wall_s": round(time.time() - t, 1), **meta}
        rows.append(row)
        print(f"  {label:30s} PPL={r['perplexity']:8.3f}  ({time.time()-t:.0f}s)", flush=True)
        return row

    base = run("fp32", lambda w: w.clone())
    bpw = base["per_window_mean_nll"]
    bppl = base["perplexity"]

    # --- INT4 at every grouping from per-channel down to lossless ---------- #
    K = int(L.model.model.layers[0].mlp.gate_proj.weight.shape[1])  # 896
    for g in (K, 256, 128, 64, 32):
        run(f"int4_group{g}", lambda w, gg=g: quantise_groupwise(w, 4, gg),
            bits=4, group=g)
    run("int4_group1_lossless", lambda w: quantise_groupwise(w, 4, 1),
        bits=4, group=1, note="upper bound: per-weight scales, not implementable")

    # --- INT8 for reference, at the two relevant groupings ----------------- #
    run("int8_group128", lambda w: quantise_groupwise(w, 8, 128), bits=8, group=128)
    run("int8_perchannel", lambda w: quantise_groupwise(w, 8, K), bits=8, group=K)

    for r in rows:
        if r.get("per_window_mean_nll"):
            r["ratio"] = r["perplexity"] / bppl
            r["ratio_ci95"] = bootstrap_ratio(r["per_window_mean_nll"], bpw)

    common.save(OUT, {
        "experiment": "coordinator_group128",
        "provenance": "SIMULATED",
        "note": (
            "Direct weight replacement: FFN tensors overwritten with the values a "
            "device would hold, then an unmodified torch forward. No hooks. The only "
            "variable across INT4 rows is the scale granularity."
        ),
        "config": {
            "model": "Qwen2.5-0.5B",
            "windows": N_WINDOWS,
            "context": common.CONTEXT,
            "corpus": "wikitext2_test",
            "quantisation": "symmetric, RNE, group along input features",
        },
        "baseline_ppl": bppl,
        "thresholds": {"strict": 1.05, "pass": 1.15, "fail": 1.20},
        "quant_error_probe": {
            "layer": "model.layers.0.mlp.gate_proj",
            "per_channel": err_perchannel,
            "group128": err_group128,
            "group1": err_g1,
        },
        "rows": rows,
        "wall_seconds": round(time.time() - t0, 1),
    })

    print("\n=== GROUPING SWEEP ===")
    print(f"{'variant':26s} {'PPL':>9s} {'ratio':>7s} {'95% CI':>17s}")
    for r in rows:
        ci = r.get("ratio_ci95")
        cis = f"[{ci[0]:.3f},{ci[1]:.3f}]" if ci else "-"
        print(f"{r['variant']:26s} {r['perplexity']:9.3f} {r.get('ratio',1):7.3f} {cis:>17s}")
    print(f"\nwrote {OUT}  ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
