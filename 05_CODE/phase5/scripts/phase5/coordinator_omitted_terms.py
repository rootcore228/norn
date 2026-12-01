"""Price the two terms Phase 4 omits: clock tree and DRAM refresh.

Phase 4's `EnergyParams` has no clock-tree term and no DRAM-refresh term at all
(`grep -n "clock_tree\\|refresh" phase4/scripts/agent4_energy.py` returns
nothing).  Agent C's model charges both.  The gap between Phase 4's 1.383x and
Agent C's 1.1885x at ctx 2048/INT4 has to be explained by something, and these
two omissions are the candidates.

Method: run Phase 4's own `compare()` unchanged, then add each omitted term
explicitly to BOTH arms from first principles and measure how the ratio moves.
This keeps the provenance chain intact — the baseline is exactly Phase 4's
number, and every added joule is derived here with the arithmetic shown.

Clock tree:  a 1 GHz clock distributed over a die dissipates in the buffers and
wires.  The standard figure is 10-40% of a block's dynamic power.  The dynamic
power is DERIVED from Phase 4's own dynamic energy and duration, not assumed.

DRAM refresh: an array holding the KV cache is refreshed whether or not it is
read.  Refresh scales with the number of bits retained, so it is a SHARED cost:
both arms hold the same 268 MB cache.  Charged as a fraction of one full read of
that cache, since a retention interval rewrites every row.

Both terms are paid by both arms, so neither has an obvious sign of effect on the
RATIO.  That is the reason to measure rather than to argue.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PHASE5 = Path(__file__).resolve().parents[2]
PHASE4 = PHASE5.parent / "phase4"
RAW4 = PHASE4 / "raw_data"
OUT = PHASE5 / "raw_data" / "phase5"

sys.path.insert(0, str(PHASE4 / "scripts"))
# The package root is the directory that holds `norn/` — derived, not hard-coded,
# so this module and the readiness probe always import the same tree.
sys.path.insert(0, str(PHASE5.parent))

import agent4_energy as a4  # noqa: E402

#: Clock-tree power as a fraction of dynamic power.  Band from the literature on
#: high-performance digital blocks; 0.20 is the mid-range value.
CLOCK_TREE_FRACTIONS = (0.0, 0.10, 0.20, 0.30)

#: Refresh energy as a fraction of one full read of the retained array.  A
#: retention interval rewrites every row, but at lower amplitude than a sense
#: read; 0.10 is a deliberate upper-middle estimate.
REFRESH_FRACTIONS = (0.0, 0.05, 0.10, 0.20)

KV_BYTES_7B_CTX2048 = 268_435_456.0
DRAM_BIT_J = 5.0e-12  # Phase 4's own constant, kept so the baseline reproduces


def phase4_totals(weight_bits: int, share: int = 32, ctx: int = 2048) -> dict:
    """Phase-4 totals at the headline point, via Phase 4's own compare()."""
    params = a4.EnergyParams(weight_bits=weight_bits, adc_share=share)
    res = a4.compare(a4.PRESETS["llama-7b"], 1, params, ctx)
    out = {}
    for arch in ("nvm_digital", "analog_multibit"):
        s = res["steps"][arch]
        out[arch] = {
            "dynamic_j": s["dynamic_j_per_step"],
            "static_j": s["static_j_per_step"],
            "duration_s": s["duration_s"],
            "area_mm2": s["area_mm2"],
            "kv_placement": s["detail"]["kv_placement"],
        }
    return out


def add_terms(totals: dict, clock_frac: float, refresh_frac: float,
              kv_bytes: float = KV_BYTES_7B_CTX2048,
              dram_bit_j: float = DRAM_BIT_J) -> dict:
    """Add the two omitted terms to both arms and return the new ratio."""
    rows = {}
    for arch, s in totals.items():
        clock_power_w = clock_frac * (s["dynamic_j"] / s["duration_s"])
        clock_j = clock_power_w * s["duration_s"]
        # Refresh is a property of the retained array, not of the arm: both hold
        # the same KV cache, so this term is identical in both.
        refresh_j = refresh_frac * kv_bytes * 8.0 * dram_bit_j
        total_j = s["dynamic_j"] + s["static_j"] + clock_j + refresh_j
        rows[arch] = {
            "phase4_total_j": s["dynamic_j"] + s["static_j"],
            "clock_tree_j": clock_j,
            "dram_refresh_j": refresh_j,
            "total_j": total_j,
            "duration_s": s["duration_s"],
            "area_mm2": s["area_mm2"],
            "kv_placement": s["kv_placement"],
        }
    rows["ratio"] = rows["nvm_digital"]["total_j"] / rows["analog_multibit"]["total_j"]
    return rows


def main() -> dict:
    totals = {4: phase4_totals(4), 8: phase4_totals(8)}

    grid = []
    for wb, t in totals.items():
        for cf in CLOCK_TREE_FRACTIONS:
            for rf in REFRESH_FRACTIONS:
                r = add_terms(t, cf, rf)
                grid.append({
                    "weight_bits": wb,
                    "clock_tree_fraction": cf,
                    "dram_refresh_fraction": rf,
                    "control_j": r["nvm_digital"]["total_j"],
                    "hybrid_j": r["analog_multibit"]["total_j"],
                    "ratio": r["ratio"],
                    "control_clock_j": r["nvm_digital"]["clock_tree_j"],
                    "hybrid_clock_j": r["analog_multibit"]["clock_tree_j"],
                    "refresh_j": r["nvm_digital"]["dram_refresh_j"],
                })

    def pick(wb: int, cf: float, rf: float) -> dict:
        return next(g for g in grid
                    if g["weight_bits"] == wb and g["clock_tree_fraction"] == cf
                    and g["dram_refresh_fraction"] == rf)

    base4, clock4 = pick(4, 0.0, 0.0), pick(4, 0.20, 0.0)
    refresh4, both4 = pick(4, 0.0, 0.10), pick(4, 0.20, 0.10)
    base8, both8 = pick(8, 0.0, 0.0), pick(8, 0.20, 0.10)

    agent_c_int4_own = 1.1885488736748662

    payload = {
        "provenance": (
            "ESTIMATED. Baseline totals come from Phase 4's compare() unchanged; "
            "the two omitted terms are derived here and added to both arms. No "
            "power meter, no silicon."
        ),
        "question": (
            "Phase 4 charges zero for the clock tree and zero for DRAM refresh. "
            "Agent C charges both. Do the omissions explain the 1.383 vs 1.1885 gap?"
        ),
        "phase4_has_clock_tree_term": False,
        "phase4_has_refresh_term": False,
        "kv_bytes": KV_BYTES_7B_CTX2048,
        "dram_bit_j_used": DRAM_BIT_J,
        "baseline_int4": base4,
        "baseline_int8": base8,
        "grid": grid,
        "isolation_int4": {
            "both_omitted": base4,
            "clock_tree_20pct_only": clock4,
            "dram_refresh_10pct_only": refresh4,
            "both_priced": both4,
        },
        "targets": {
            "agent_c_int4_own_mode": agent_c_int4_own,
            "phase4_shipped_int4": base4["ratio"],
        },
        "notes": [],
    }

    for name, row in (("clock tree 20%", clock4), ("DRAM refresh 10%", refresh4)):
        d = row["ratio"] - base4["ratio"]
        payload["notes"].append(
            f"{name}: d(ratio) = {d:+.4f} "
            f"({'raises' if d > 0 else 'lowers'} the hybrid's advantage)")

    payload["clock_tree_moves_ratio_down"] = clock4["ratio"] < base4["ratio"]
    payload["dram_refresh_moves_ratio_down"] = refresh4["ratio"] < base4["ratio"]
    payload["both_move_toward_agent_c"] = (
        abs(both4["ratio"] - agent_c_int4_own)
        < abs(base4["ratio"] - agent_c_int4_own))
    payload["residual_vs_agent_c_after_both"] = both4["ratio"] - agent_c_int4_own
    payload["fraction_of_gap_explained"] = (
        (base4["ratio"] - both4["ratio"]) / (base4["ratio"] - agent_c_int4_own)
        if base4["ratio"] != agent_c_int4_own else 0.0)
    payload["int8_both_priced_ratio"] = both8["ratio"]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "coord_omitted_terms.json").write_text(json.dumps(payload, indent=1))

    print(f"INT4 baseline (both zero)   ratio {base4['ratio']:.4f}")
    print(f"  + clock tree 20%          ratio {clock4['ratio']:.4f} "
          f"({clock4['ratio'] - base4['ratio']:+.4f})")
    print(f"  + DRAM refresh 10%        ratio {refresh4['ratio']:.4f} "
          f"({refresh4['ratio'] - base4['ratio']:+.4f})")
    print(f"  + both                    ratio {both4['ratio']:.4f} "
          f"({both4['ratio'] - base4['ratio']:+.4f})")
    print(f"Agent C INT4 own-mode       ratio {agent_c_int4_own:.4f}")
    print(f"gap explained               {payload['fraction_of_gap_explained']:.0%}")
    print(f"residual                    {payload['residual_vs_agent_c_after_both']:+.4f}")
    print(f"INT8 + both                 ratio {both8['ratio']:.4f}")
    return payload


if __name__ == "__main__":
    main()
