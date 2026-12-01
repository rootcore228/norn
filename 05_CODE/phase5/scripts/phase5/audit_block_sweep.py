"""Per-block INT4 error sweep over the real FFN weights.

Motivation: `agent_a_quant.derive_tau` emits BOTH

    tau = 0.0326352...            (a promotion threshold)
    promotable_block_fraction_at_4p5 = 0.0

and the shipped `F_mixed_block` promotes 100% of blocks.  That is only coherent
if tau sits below the error of essentially every block.  This script measures the
actual distribution of per-block INT4 NRMSE over all 9,805,824 FFN blocks so the
inconsistency is a number, not an assertion.

It reproduces the codec's block rule exactly (symmetric INT4, one fp16 scale per
32 weights, scale = amax/7, round-half-to-even) but implements it from the
docstring, not by importing `agent_a_quant`.

Reads the checkpoint read-only.  No model forward pass, no GPU, ~2 GiB peak.

Run:  /home/meth/norn/py scripts/phase5/audit_block_sweep.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PHASE5 = Path(__file__).resolve().parents[2]
OUT = PHASE5 / "raw_data" / "phase5" / "d_block_sweep.json"
CKPT = PHASE5.parent / "phase4" / "models" / "Qwen2.5-0.5B" / "model.safetensors"

BLOCK = 32
QMAX = 7
TENSOR_SUFFIXES = ("gate_proj.weight", "up_proj.weight", "down_proj.weight")


def read_tensors(path: Path):
    """Minimal safetensors reader (header is a JSON length prefix)."""
    with path.open("rb") as fh:
        (hlen,) = np.frombuffer(fh.read(8), dtype="<u8")
        header = json.loads(fh.read(int(hlen)))
        base = 8 + int(hlen)
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if not name.endswith(TENSOR_SUFFIXES):
                continue
            start, end = meta["data_offsets"]
            fh.seek(base + start)
            raw = fh.read(end - start)
            dtype = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}[meta["dtype"]]
            arr = np.frombuffer(raw, dtype=dtype)
            if meta["dtype"] == "BF16":
                arr = (arr.astype(np.uint32) << 16).view(np.float32)
            else:
                arr = arr.astype(np.float32)
            yield name, arr.reshape(meta["shape"])


def block_nrmse(w: np.ndarray):
    """Per-block relative error of symmetric INT4 with a per-block scale.

    w is (rows, cols); blocks run along the flattened row, BLOCK weights each.
    Returns (nrmse per block, err2 total, ref2 total).  The codec's reported
    SQNR is the ratio of the two totals, so both are returned for cross-check.
    """
    flat = w.reshape(-1, BLOCK).astype(np.float64)
    amax = np.abs(flat).max(axis=1)
    scale = np.where(amax > 0.0, amax / QMAX, 1.0)
    q = np.rint(flat / scale[:, None])              # round-half-to-even
    q = np.clip(q, -QMAX, QMAX)
    rec = q * scale[:, None]
    err2 = ((rec - flat) ** 2).sum(axis=1)
    ref2 = (flat**2).sum(axis=1)
    return np.sqrt(err2 / np.maximum(ref2, 1e-300)), float(err2.sum()), float(ref2.sum())


def main() -> int:
    allblocks = []
    per_tensor = []
    err2_total = 0.0
    ref2_total = 0.0
    for name, w in read_tensors(CKPT):
        b, e2, r2 = block_nrmse(w)
        err2_total += e2
        ref2_total += r2
        allblocks.append(b)
        per_tensor.append(dict(name=name, shape=list(w.shape), blocks=int(b.size),
                               mean_nrmse=float(b.mean()), max_nrmse=float(b.max())))
        print(f"  {name:44s} {w.shape}  blocks={b.size:8d}  mean={b.mean():.4f}")

    n = np.concatenate(allblocks)
    global_nrmse = (err2_total / ref2_total) ** 0.5
    tau = 0.03263520521559636          # shipped derive_tau output
    taus = [0.033, 0.05, 0.06527041043119272, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25]
    prom = [float((n > t).mean()) for t in taus]
    # bits per weight if each promoted block pays 4 extra bits plus 16 bits of
    # extra scale per 32 weights (INT8 keeps its own fp16 scale), i.e. 4.5 -> 8.5
    bpp = [4.5 + 4.0 * f for f in prom]

    out = {
        "experiment": "agent_d_block_level_int4_error_sweep",
        "provenance": "SIMULATED arithmetic over the frozen checkpoint; no measurement",
        "method": (
            "Per-block symmetric INT4 NRMSE recomputed from the docstring rule "
            "(scale=amax/7, round-half-to-even, 32-weight blocks), not by importing "
            "agent_a_quant. Checks whether derive_tau's tau is affordable."
        ),
        "checkpoint": str(CKPT),
        "n_blocks": int(n.size),
        "n_weights": int(n.size * BLOCK),
        "min_block_nrmse": float(n.min()),
        "max_block_nrmse": float(n.max()),
        "mean_block_nrmse": float(n.mean()),
        "rms_block_nrmse": float(np.sqrt((n**2).mean())),
        "global_nrmse_sqnr_db": float(-20*np.log10(global_nrmse)),
        "global_nrmse": float(global_nrmse),
        "tau_shipped": tau,
        "fraction_promoted_at_tau": float((n > tau).mean()),
        "tau_lies_below_every_block": bool(tau < float(n.min())),
        "promotion_sweep": [
            dict(tau=t, fraction_promoted=f, implied_bits_per_weight=b)
            for t, f, b in zip(taus, prom, bpp)
        ],
        "per_tensor": per_tensor[:4],
        "interpretation": (
            "tau=0.0326 is below the easiest block in the model (min NRMSE "
            f"{float(n.min()):.6f}), so the mixed format promotes 100% of blocks. "
            "The rate rule simultaneously reports that 0% of blocks are affordable. "
            "Both statements come from derive_tau; neither is checked against the other."
        ),
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nblocks={out['n_blocks']}  min={out['min_block_nrmse']:.6f}  "
          f"max={out['max_block_nrmse']:.6f}")
    print(f"tau={tau:.6f} -> promotes {out['fraction_promoted_at_tau']*100:.4f}% of blocks")
    for row in out["promotion_sweep"]:
        print(f"  tau={row['tau']:.4f} -> {row['fraction_promoted']*100:7.4f}% "
              f"= {row['implied_bits_per_weight']:.4f} b/w")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
