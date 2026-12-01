"""DRAM energy constant: direction-of-correction check.

`phase4/scripts/agent4_energy.py:307` sets `dram_bit_j = 5.0e-12`, while
`norn/core/energy.py` defines `e_dram_bit = 640.0e-12/32 = 20e-12` (20 pJ/bit).
The Phase-4 value is 4x low.

The question that matters is not "which constant is right" but "which way does a
ratio move". Both arms stream the *same* KV cache from the *same* DRAM, so the
correction adds an identical number of joules to each arm, and a shared additive
term can only pull a ratio of two totals toward 1. This script computes that
exactly with the independent chain in `audit_energy_chain.py`.

No model, no GPU. Run:
    /home/meth/norn/py scripts/phase5/audit_dram.py
"""

from __future__ import annotations

import json
from pathlib import Path

import audit_energy_chain as chain

PHASE5 = Path(__file__).resolve().parents[2]
OUT = PHASE5 / "raw_data" / "phase5" / "d_dram.json"

T_SETTLE_S = 2.2 * (512 * chain.R_WIRE_COL_OHM) * (512 * chain.C_DEVICE_F)
EKW = 2.588495872000001e-15   # per-cell conduction energy, inverted from a4_energy.json


def run(dram_bit_j: float) -> dict:
    chain.E_DRAM_BIT = dram_bit_j
    base = chain.step(bits=4, ctx=2048, share=32, dev_per_weight=2,
                      table="digital", t_settle=T_SETTLE_S)
    hyb = chain.step(bits=4, ctx=2048, share=32, dev_per_weight=2,
                     table="multibit", ekw=EKW, t_settle=T_SETTLE_S)
    return dict(
        label=f"{dram_bit_j*1e12:g}pJ",
        dram_bit_j=dram_bit_j,
        baseline_total_j=base["total_j"],
        hybrid_total_j=hyb["total_j"],
        ratio=base["total_j"] / hyb["total_j"],
        baseline_kv_read_j=base["components"]["kv_read_j"],
        hybrid_kv_read_j=hyb["components"]["kv_read_j"],
    )


def main() -> int:
    rows = [run(5.0e-12), run(20.0e-12)]
    lo, hi = rows
    delta_base = hi["baseline_total_j"] - lo["baseline_total_j"]
    delta_hyb = hi["hybrid_total_j"] - lo["hybrid_total_j"]
    out = {
        "experiment": "agent_d_dram_constant_direction",
        "provenance": "SIMULATED arithmetic; no measurement",
        "method": (
            "Independent chain (audit_energy_chain, does not import agent4_energy) "
            "at llama-7b/batch1/ctx2048/INT4/R32, run twice with dram_bit_j swapped."
        ),
        "rows": rows,
        "delta_baseline_j": delta_base,
        "delta_hybrid_j": delta_hyb,
        "delta_shared_j": delta_base,
        "deltas_are_identical": abs(delta_base - delta_hyb) < 1e-12,
        "ratio_moves_down": hi["ratio"] < lo["ratio"],
        "ratio_change": hi["ratio"] - lo["ratio"],
        "ratio_change_frac": (hi["ratio"] - lo["ratio"]) / lo["ratio"],
        "conclusion": (
            "Correcting dram_bit_j from 5 pJ to 20 pJ adds an identical "
            f"{delta_base*1e3:.4f} mJ to both arms and moves the Gate-3 ratio from "
            f"{lo['ratio']:.6f} to {hi['ratio']:.6f} "
            f"({(hi['ratio']-lo['ratio'])/lo['ratio']*100:+.2f}%). A shared cost "
            "cannot favour either arm; the Phase-4 constant is therefore optimistic "
            "for the architecture, not pessimistic."
        ),
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["conclusion"], indent=2))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
