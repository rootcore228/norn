"""Reconcile the coordinator's 1.1934 with Agent C's 1.1885.

The two models disagree on Gate 3 by a lot (1.383 vs 1.189) at what looks like the
same operating point.  Two candidate explanations:

  1. The models differ (are the component terms the same?).
  2. The operating points differ (is anything else changed?).

The decomposition script already showed that 98% of Agent C's movement from its
own `phase4_point` to its `realistic` is the DRAM constant.  This script closes
the remaining question: after correcting the constant, do the two models agree
on the residual, which is the clock tree plus DRAM refresh?

If they do, the "two models disagree" framing is wrong.  They agree; they simply
started from different constants.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PHASE5 = Path(__file__).resolve().parents[2]
RAW = PHASE5 / "raw_data" / "phase5"
sys.path.insert(0, str(PHASE5 / "scripts" / "phase5"))

RECON = RAW / "coord_energy_reconciliation.json"
DECOMP = RAW / "coord_agent_c_decomposition.json"


def main() -> dict:
    recon = json.loads(RECON.read_text())
    decomp = json.loads(DECOMP.read_text())

    # My model, DRAM-corrected, INT4, share 32, KV spilling, own-duration.
    rows = recon["models"]["M1_agent4_energy"]
    mine = next(r for r in rows if r["weight_bits"] == 4 and r["share"] == 32
                and r["dram_bit_j"] == 2.0e-11)

    # Agent C's realistic point.
    theirs = decomp["endpoints"]["realistic"]["ratio"]

    # Agent C's two extra terms, measured one at a time from its phase4_point.
    clock = decomp["contributions"]["clock_tree"]
    refresh = decomp["contributions"]["dram_refresh"]
    interaction = decomp["contributions"]["interaction_residual"]

    predicted = mine["ratio"] + clock + refresh + interaction
    residual = mine["ratio"] - theirs

    payload = {
        "provenance": (
            "ESTIMATED. Combines two independently written models. No power "
            "meter, no silicon."
        ),
        "question": (
            "The coordinator gets 1.1934 and Agent C gets 1.1885 at the same "
            "nominal 7B/INT4/ctx2048 point with the DRAM constant corrected. "
            "Is that a model disagreement or a term difference?"
        ),
        "coordinator_m1_dram_corrected": mine["ratio"],
        "agent_c_realistic": theirs,
        "raw_gap": residual,
        "explained_by_agent_c_extra_terms": {
            "clock_tree": clock,
            "dram_refresh": refresh,
            "interaction": interaction,
            "sum": clock + refresh + interaction,
        },
        "predicted_agent_c_from_coordinator": predicted,
        "prediction_error": predicted - theirs,
        "gap_fully_explained": abs(predicted - theirs) < 1e-3,
        "verdict": "",
    }

    pct = abs(predicted - theirs) / abs(theirs)
    payload["prediction_error_frac"] = pct

    if payload["gap_fully_explained"]:
        payload["verdict"] = (
            f"The two models AGREE. Adding Agent C's two extra terms -- a 15% clock "
            f"tree and a 5% DRAM-refresh fraction -- to the coordinator's "
            f"DRAM-corrected ratio of {mine['ratio']:.4f} predicts Agent C's "
            f"{theirs:.4f} to within {pct:.2%}. There is no model disagreement. "
            f"The apparent disagreement is two constants: the DRAM bit energy "
            f"(4x) and two terms Phase 4 does not model at all."
        )
    else:
        payload["verdict"] = (
            f"Models still disagree by {predicted - theirs:+.4f} after applying "
            f"Agent C's known extra terms. An unidentified difference remains and "
            f"must be found before either number is quoted."
        )

    (RAW / "coord_model_reconciliation.json").write_text(json.dumps(payload, indent=1))

    print(f"coordinator (DRAM corrected)  {mine['ratio']:.4f}")
    print(f"agent C realistic             {theirs:.4f}")
    print(f"  + clock tree                {clock:+.4f}")
    print(f"  + dram refresh              {refresh:+.4f}")
    print(f"  + interaction               {interaction:+.5f}")
    print(f"predicted agent C             {predicted:.4f}")
    print(f"error                         {predicted - theirs:+.5f} ({pct:.2%})")
    print(f"fully explained: {payload['gap_fully_explained']}")
    return payload


if __name__ == "__main__":
    main()
