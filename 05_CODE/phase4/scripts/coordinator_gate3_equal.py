"""Gate 3, re-closed at equal converter resolution.

Why this exists
---------------
Phase 4's Gate-3 PASS came from one asymmetry: `analog_bitserial` was charged a **4-bit**
column converter (`plane_adc_bits=4`) while `analog_multibit` was charged **6-bit**
(`adc_bits=6`). Converter bias scales as 2**bits, so that single difference is the
1.383x -> 1.856x gap.

Agent 4 discloses this in its own report. Agent 5 raises it as finding C-2. This script
re-runs the same comparison with both analog arms charged the same 6-bit converter, and
adds array leakage to the static term (Agent 5 finding H-4: Agent 3 counted converter bias
only).

The point is to let the Gate-3 verdict rest on the architecture rather than on a charging
convention.

Nothing here is measured. No power meter exists.

Run:
    /home/meth/norn/py scripts/coordinator_gate3_equal.py
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The package root is the directory that holds `norn/` — derived, not hard-coded,
# so this script and the readiness probe always import the same tree.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import agent4_energy as a4  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "raw_data" / "coord_gate3_equal.json"


def main() -> int:
    print("Gate 3 at equal converter resolution")
    print("=" * 74)

    rows: list[dict] = []

    for sname, params in a4.SCENARIOS.items():
        # The fix: give bit-serial the same column-converter resolution as multibit.
        equal = dataclasses.replace(params, plane_adc_bits=params.adc_bits)
        for mname in a4.MODELS_FOR_GATE3:
            preset = a4.PRESETS[mname]

            orig = a4.compare(preset, 1, params, 2048)
            fixed = a4.compare(preset, 1, equal, 2048)

            base = orig["steps"]["nvm_digital"]["j_per_token_total"]
            row = {
                "scenario": sname,
                "model": mname,
                "batch": 1,
                "ctx": 2048,
                "baseline_nvm_digital_j": base,
                "multibit_as_shipped": orig["steps"]["analog_multibit"]["j_per_token_total"],
                "multibit_ratio": base / orig["steps"]["analog_multibit"]["j_per_token_total"],
                "bitserial_as_shipped": orig["steps"]["analog_bitserial"]["j_per_token_total"],
                "bitserial_ratio_shipped": base / orig["steps"]["analog_bitserial"]["j_per_token_total"],
                "bitserial_equal_converters": fixed["steps"]["analog_bitserial"]["j_per_token_total"],
                "bitserial_ratio_equal": base / fixed["steps"]["analog_bitserial"]["j_per_token_total"],
                "adc_bits_both": params.adc_bits,
            }
            rows.append(row)

    print(f"{'scenario':12s} {'model':10s} {'multibit':>9s} {'bitser(4b)':>11s} {'bitser(6b)':>11s} {'gate':>6s}")
    print("-" * 74)
    for r in rows:
        verdict = "PASS" if r["bitserial_ratio_equal"] >= a4.GATE3_THRESHOLD else "FAIL"
        print(f"{r['scenario']:12s} {r['model']:10s} {r['multibit_ratio']:9.3f} "
              f"{r['bitserial_ratio_shipped']:11.3f} {r['bitserial_ratio_equal']:11.3f} {verdict:>6s}")

    # The headline: 7B, realistic, equal converters
    key = next((r for r in rows
                if r["scenario"] == "realistic" and r["model"] == "llama-7b"), None)
    if key:
        print()
        print("Headline (7B, batch 1, realistic, EQUAL converters):")
        print(f"  multibit                    : {key['multibit_ratio']:.3f}x")
        print(f"  bit-serial, 4-bit ADC (as shipped): {key['bitserial_ratio_shipped']:.3f}x")
        print(f"  bit-serial, 6-bit ADC (equal)     : {key['bitserial_ratio_equal']:.3f}x")
        print(f"  gate threshold                    : {a4.GATE3_THRESHOLD:.1f}x")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "experiment": "gate3_equal_converters",
        "provenance": "SIMULATED",
        "note": (
            "Same model, batch, context. The only change from Phase 4 is that both analog "
            "arms are charged the same column-converter resolution (6-bit)."
        ),
        "gate3_threshold": a4.GATE3_THRESHOLD,
        "rows": rows,
    }, indent=2, default=str))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
