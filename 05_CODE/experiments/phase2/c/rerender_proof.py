#!/usr/bin/env python
"""Re-render the verdict block of `backend_proof.json` without re-solving.

The expensive part of `run_backend_proof.py` is the analog model (24 576
programming solves + 12 288 inference solves).  If only the *reporting* changes
this script rewrites the JSON's derived fields from `runs` and does not touch
the simulator at all.

Run::

    cd /home/meth/norn && ./py experiments/phase2/c/rerender_proof.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = HERE / "raw_data" / "backend_proof.json"


def checks_from_runs(r: dict) -> list[dict]:
    v, d, a, h = (r["runs"][k] for k in ("reference", "digital", "analog", "hybrid"))
    neg = r["runs"]["negative_control"]

    def c(name, passed, detail):
        return {"name": name, "passed": bool(passed), "detail": detail}

    fwd = neg["cases"]["forward_on_prepared_model"]
    prep = neg["cases"]["prepare_with_dead_solver"]
    return [
        c(
            "reference_backend_makes_zero_solves",
            v["solves_during_forward"] == 0,
            f"reference forward: {v['solves_during_forward']} solves, "
            f"{v['counters']['matvecs']} matvecs",
        ),
        c(
            "digital_backend_makes_zero_solves",
            d["solves_during_forward"] == 0,
            f"digital forward: {d['solves_during_forward']} solves, "
            f"{d['counters']['digital_macs']} digital MACs",
        ),
        c(
            "analog_backend_makes_nonzero_solves",
            a["solves_one_token"] > 0,
            f"analog forward: {a['solves_one_token']} nodal solves for 1 token",
        ),
        c(
            "analog_solve_count_matches_prediction_one_token",
            a["match_one_token"],
            f"observed {a['solves_one_token']}, predicted {a['predicted_one_token']}",
        ),
        c(
            "analog_solve_count_matches_prediction_two_tokens",
            a["match_two_tokens"],
            f"observed {a['solves_two_tokens']}, predicted {a['predicted_two_tokens']}",
        ),
        c(
            "analog_solve_count_scales_with_tokens",
            a["scales_with_tokens"],
            f"1 token {a['solves_one_token']} -> 2 tokens {a['solves_two_tokens']}",
        ),
        c(
            "negative_control_forward_raises",
            fwd["raised"],
            f"forward raised {fwd.get('exception_type')}: "
            f"{fwd.get('exception_message')}",
        ),
        c(
            "negative_control_prepare_raises",
            prep["raised"],
            f"prepare raised {prep.get('exception_type')}: "
            f"{prep.get('exception_message')}",
        ),
        c(
            "negative_control_restores_solver",
            neg["cases"]["restored_solver_works_again"][
                "logits_match_pre_negative_control"
            ],
            "after the trap is removed the same forward returns bit-identical logits",
        ),
        c(
            "hybrid_invokes_analog_path",
            h["solves_during_forward"] > 0,
            f"hybrid forward: {h['solves_during_forward']} analog nodal solves",
        ),
        c(
            "hybrid_invokes_digital_path",
            h["digital_path_invocations"] > 0,
            f"hybrid forward: {h['digital_path_invocations']} digital layer "
            f"invocations, {h['digital_macs_observed']} digital MACs",
        ),
        c(
            "hybrid_analog_solves_match_prediction",
            h["match_prediction"],
            f"observed {h['solves_during_forward']}, predicted "
            f"{h['predicted_analog_solves_one_token']}",
        ),
    ]


def main() -> int:
    r = json.loads(P.read_text())
    checks = checks_from_runs(r)
    r["checks"] = checks
    r["checks_passed"] = all(c["passed"] for c in checks)
    r["verdict"] = "PASS" if r["checks_passed"] else "FAIL"
    P.write_text(json.dumps(r, indent=1))
    print(f"verdict: {r['verdict']}")
    for c in checks:
        print(f"  [{'ok' if c['passed'] else 'XX'}] {c['name']}")
    return 0 if r["checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
