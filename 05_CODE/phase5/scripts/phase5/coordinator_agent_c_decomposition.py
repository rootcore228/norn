"""Decompose Agent C's 1.3828 -> 1.1885 movement into its three inputs.

Agent C's `phase4_point` and `realistic` presets differ in EXACTLY three
parameters (verified by set-diffing the two dicts in `c_comparison.json`):

    clock_tree_fraction     0.00 -> 0.15
    dram_refresh_fraction   0.00 -> 0.05
    dram_bit                5 pJ -> 20 pJ

Agent C reports only the endpoints.  The endpoints cannot tell you which input
did the work, and the answer changes what the project should fix.  If it is the
DRAM constant, the fix is one line in Phase 4.  If it is the clock tree, the fix
is a modelling gap to be closed.  If it is two small terms pulling in opposite
directions, the honest answer is that neither is decisive.

Method: agent-C's own model, its own compare(), one parameter at a time, in both
orders so the interaction term is visible rather than hidden inside an ordering
choice.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

PHASE5 = Path(__file__).resolve().parents[2]
OUT = PHASE5 / "raw_data" / "phase5"
sys.path.insert(0, str(PHASE5 / "scripts" / "phase5"))
# The package root is the directory that holds `norn/` — derived, not hard-coded.
sys.path.insert(0, str(PHASE5.parent))

import agent_c_energy as c  # noqa: E402

CTX = 2048
SHAPE = "llama-7b"


def run(point) -> dict:
    res = c.compare(SHAPE, point, ctx=CTX)
    return {
        "ratio": res.ratio,
        "ratio_gated": res.ratio_equalised,
        "ratio_ungated": res.ratio_ungated,
        "control_j": res.control_j,
        "hybrid_j": res.hybrid_j,
    }


def with_(point, **kw):
    return dataclasses.replace(point, **kw)


def main() -> dict:
    base = c.phase4_point()
    target = c.REALISTIC

    b = run(base)
    t = run(target)

    # One at a time from the baseline.
    clock = run(with_(base, clock_tree_fraction=target.clock_tree_fraction))
    refresh = run(with_(base, dram_refresh_fraction=target.dram_refresh_fraction))
    dram = run(with_(base, dram_bit=target.dram_bit))

    # One at a time restored to the baseline, starting from the target: this is
    # the reverse order, and any difference from the forward order is the
    # interaction between the terms.
    no_clock = run(with_(target, clock_tree_fraction=base.clock_tree_fraction))
    no_refresh = run(with_(target, dram_refresh_fraction=base.dram_refresh_fraction))
    no_dram = run(with_(target, dram_bit=base.dram_bit))

    forward_sum = ((clock["ratio"] - b["ratio"])
                   + (refresh["ratio"] - b["ratio"])
                   + (dram["ratio"] - b["ratio"]))
    total = t["ratio"] - b["ratio"]

    payload = {
        "provenance": (
            "ESTIMATED. Drives agent_c_energy.compare() one parameter at a time. "
            "No power meter, no silicon."
        ),
        "question": (
            "Agent C's realistic point gives 1.1885 where Phase 4 gives 1.3828. "
            "Which of the three changed inputs carries the difference?"
        ),
        "endpoints": {"phase4_point": b, "realistic": t,
                      "total_change": total},
        "single_changes_from_baseline": {
            "clock_tree_0_to_0.15": clock,
            "dram_refresh_0_to_0.05": refresh,
            "dram_bit_5pJ_to_20pJ": dram,
        },
        "single_changes_from_target": {
            "clock_tree_0.15_to_0": no_clock,
            "dram_refresh_0.05_to_0": no_refresh,
            "dram_bit_20pJ_to_5pJ": no_dram,
        },
        "contributions": {
            "clock_tree": clock["ratio"] - b["ratio"],
            "dram_refresh": refresh["ratio"] - b["ratio"],
            "dram_bit": dram["ratio"] - b["ratio"],
            "sum_of_singles": forward_sum,
            "actual_total": total,
            "interaction_residual": total - forward_sum,
        },
        "notes": [],
    }

    # Attribute by magnitude, and say so plainly.
    contrib = payload["contributions"]
    items = {k: contrib[k] for k in ("clock_tree", "dram_refresh", "dram_bit")}
    dominant = max(items, key=lambda k: abs(items[k]))
    payload["dominant_term"] = dominant
    payload["dominant_share_of_total"] = abs(items[dominant]) / abs(total) if total else 0.0

    payload["notes"].append(
        f"total change {total:+.4f}; clock {items['clock_tree']:+.4f}, "
        f"refresh {items['dram_refresh']:+.4f}, dram {items['dram_bit']:+.4f}")
    payload["notes"].append(
        f"interaction residual {contrib['interaction_residual']:+.5f} "
        f"({abs(contrib['interaction_residual']) / abs(total):.1%} of the total)"
        if total else "zero total change")
    payload["notes"].append(
        f"dominant term: {dominant} "
        f"({payload['dominant_share_of_total']:.0%} of the movement)")

    # The gated numbers matter more than own-duration for the verdict.
    payload["gated_endpoints"] = {
        "phase4_point": b["ratio_gated"], "realistic": t["ratio_gated"]}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "coord_agent_c_decomposition.json").write_text(json.dumps(payload, indent=1))

    print(f"phase4_point {b['ratio']:.4f}  ->  realistic {t['ratio']:.4f}  "
          f"(total {total:+.4f})")
    print(f"  clock tree 0->0.15     {items['clock_tree']:+.4f}")
    print(f"  dram refresh 0->0.05   {items['dram_refresh']:+.4f}")
    print(f"  dram 5->20 pJ          {items['dram_bit']:+.4f}")
    print(f"  sum of singles         {forward_sum:+.4f}")
    print(f"  interaction residual   {contrib['interaction_residual']:+.5f}")
    print(f"  dominant               {dominant} "
          f"({payload['dominant_share_of_total']:.0%})")
    print(f"gated: {b['ratio_gated']:.4f} -> {t['ratio_gated']:.4f}")
    return payload


if __name__ == "__main__":
    main()
