#!/usr/bin/env python3
"""Does a ternary format actually preserve model quality?

Why this cannot be answered from Norn's existing data
=====================================================
Norn measured 4-bit FAILURE (PPL-ratio 1.2255 at 4.13 b/w) by
POST-TRAINING QUANTIZING a model trained in fp16. BitNet b1.58 is
QUANTIZATION-AWARE TRAINED from scratch into {-1,0,+1}. Comparing them on
bits per weight is invalid: a PTQ-ternary model would be destroyed, while a
QAT-2-bit model can match its fp16 twin.

This script therefore measures the thing that actually decides the
architecture question:

    For a REAL pretrained ternary checkpoint, what does the hardware emit
    bit-exactly, and how much of the model's quality depends on data the
    CiROM cannot hold (per-tensor scales, norms, embeddings, lm_head)?

Outputs
-------
1. decode fidelity: emitted mask == checkpoint weights, bit for bit
2. the non-matmul fraction: what stays OUT of the ROM
3. per-tensor scale statistics: the dynamic range the requantiser must carry
4. zero fraction: directly drives ROM density (a 0 cell is mask-absent)

Run: <py> model/check_ternary_quality.py --out data/ternary_quality.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np


REPO = "SpectraSuite/TriLM_190M_Unpacked"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--out", default="data/ternary_quality.json")
    args = ap.parse_args()

    from ankhdjet.frontend.hf import load_weights
    from ankhdjet.backend.macro_grid import emit_layer_grid
    from ankhdjet.backend.verify import verify_layer

    ir, arch, scales = load_weights(args.repo, progress=False)

    print(f"checkpoint : {args.repo}")
    print(f"arch       : hidden={arch.hidden_size} ffn={arch.intermediate_size} "
          f"layers={arch.num_hidden_layers} heads={arch.num_attention_heads} "
          f"kv={arch.num_key_value_heads} ctx={arch.max_position_embeddings}")
    print()

    # ---- 1. inventory: what is a matmul (ROM-able) and what is not --------
    matmul = [(l.name, np.asarray(l.weights["weight"].data))
              for l in ir.layers
              if l.weights.get("weight") is not None
              and np.asarray(l.weights["weight"].data).ndim == 2
              and np.asarray(l.weights["weight"].data).shape[0] > 1]

    total_w = sum(w.size for _, w in matmul)
    total_zero = sum(int((w == 0).sum()) for _, w in matmul)
    vals = Counter()
    for _, w in matmul:
        vals.update(np.unique(w).tolist())

    print("== 1. what the mask holds ==")
    print(f"matmul tensors      : {len(matmul)}")
    print(f"total matmul weights: {total_w/1e6:.2f} M")
    print(f"distinct values     : {sorted(vals)}  "
          f"({'TERNARY OK' if set(vals) <= {-1,0,1} else 'NOT TERNARY'})")
    print(f"zero fraction       : {total_zero/total_w:.4f}  "
          f"(mask-absent cells; ROM density lever)")
    print()

    # ---- 2. what stays OUT of the ROM ------------------------------------
    # Everything the compiler does not turn into a mask is software or a
    # separate block: embeddings, lm_head, norms, and attention compute.
    emb = arch.vocab_size * arch.hidden_size
    lm_head = arch.vocab_size * arch.hidden_size
    norm_params = 2 * arch.num_hidden_layers * arch.hidden_size
    in_rom = total_w
    out_rom = emb + lm_head + norm_params
    print("== 2. what stays OUT of the ROM ==")
    print(f"token embedding   : {emb/1e6:8.2f} M  (fp16/bf16, not ternary)")
    print(f"lm_head           : {lm_head/1e6:8.2f} M  (often unquantised)")
    print(f"norm parameters   : {norm_params/1e6:8.4f} M")
    print(f"--> outside ROM   : {out_rom/1e6:8.2f} M")
    print(f"--> inside  ROM   : {in_rom/1e6:8.2f} M")
    print(f"ROM share of all params: {in_rom/(in_rom+out_rom):.1%}")
    print()

    # ---- 3. scale dynamic range -----------------------------------------
    sc = np.array([scales[n] for n, _ in matmul if n in scales], dtype=np.float64)
    sc = sc[np.isfinite(sc)]
    print("== 3. per-tensor scale statistics ==")
    print(f"n scales          : {sc.size}")
    print(f"min / median / max: {sc.min():.6g} / {np.median(sc):.6g} / {sc.max():.6g}")
    print(f"dynamic range     : {20*math.log10(sc.max()/sc.min()):.1f} dB")
    print("   This range is what the requantiser must carry per layer; a single")
    print("   global scale like Ankhdjet's would lose it.")
    print()

    # ---- 4. emit two layers and audit the artifact ----------------------
    print("== 4. bit-exact emission audit (independent reassembly) ==")
    out = Path("data/emit_audit")
    results = []
    for name in ("b0_q", "b0_o", "b0_down"):
        match = [w for n, w in matmul if n == name]
        if not match:
            continue
        W = match[0]
        man = emit_layer_grid(
            next(l for l in ir.layers if l.name == name),
            out, macro_rows=64, macro_cols=32,
        )
        ok, detail = verify_layer(out / name, W)[1:]
        results.append({"layer": name, "shape": list(W.shape),
                        "macros": man.n_macros, "bit_exact": bool(ok),
                        "detail": detail})
        print(f"  {name:10s} {str(W.shape):14s} {man.n_macros:5d} macros "
              f"bit-exact={ok}")
    print()

    # ---- 5. verdict inputs ----------------------------------------------
    all_ok = all(r["bit_exact"] for r in results)
    print("== 5. verdict ==")
    print(f"emission bit-exact on real checkpoint : {all_ok}")
    print(f"format is ternary end to end          : {set(vals) <= {-1,0,1}}")
    print()
    print("WHAT THIS DOES **NOT** ESTABLISH:")
    print("  - that ternary quality matches 5-bit for a model Norn can ship")
    print("  - any perplexity number (no eval harness run here; see MODEL_QUALITY.md)")
    print("  - that a 5-bit PTQ model can be turned into a ternary one")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "provenance": "REPRODUCED",
        "checkpoint": args.repo,
        "arch": {
            "hidden_size": arch.hidden_size,
            "intermediate_size": arch.intermediate_size,
            "num_hidden_layers": arch.num_hidden_layers,
            "num_attention_heads": arch.num_attention_heads,
            "num_key_value_heads": arch.num_key_value_heads,
            "max_position_embeddings": arch.max_position_embeddings,
            "vocab_size": arch.vocab_size,
        },
        "matmul_tensors": len(matmul),
        "matmul_weights": total_w,
        "distinct_values": sorted(vals),
        "zero_fraction": total_zero / total_w,
        "outside_rom_weights": out_rom,
        "rom_share": in_rom / (in_rom + out_rom),
        "scale_stats": {
            "n": int(sc.size), "min": float(sc.min()),
            "median": float(np.median(sc)), "max": float(sc.max()),
            "dynamic_range_db": 20 * math.log10(sc.max() / sc.min()),
        },
        "emission_audit": results,
        "all_bit_exact": all_ok,
    }, indent=2) + "\n")
    print(f"\nwrote {args.out}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
