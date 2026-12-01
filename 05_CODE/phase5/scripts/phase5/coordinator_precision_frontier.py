"""Agent C part 6 — Gate 3 at the precision Gate 1 actually permits.

WHY THIS SCRIPT EXISTS
----------------------
Phase 4 computed Gate 3 with `EnergyParams.weight_bits = 4` (the dataclass
default). Phase 4's Gate 1 then measured INT4 weight quantisation at PPL ratio
1.226-1.522 on Qwen2.5-0.5B and rejected it, and Phase 5's group-128 test
(1.243) rejected it again. INT8 passes everywhere: 1.002 per-channel, 1.001 at
group-128.

So the energy gate was evaluated on a precision the accuracy gate forbids. That
is not a small bookkeeping slip. For a hybrid whose entire claim is "read fewer
bits from NVM", the weight width is the single most load-bearing parameter in
the model: it sets both the NVM traffic the hybrid avoids and the area the array
occupies.

This script re-costs Gate 3 at INT8 and answers three questions:

  1. Does the hybrid still win at the precision Gate 1 requires?
  2. What does INT8 cost in array area (devices per weight, die fit)?
  3. Where does the answer stop holding — which model, which device budget?

DEVICES-PER-WEIGHT IS THE HONEST KNOB
-------------------------------------
An analog element holding 8 bits needs 256 distinguishable conductance states.
No ReRAM/PCM device reported at scale demonstrates that across process spread.
The conservative build is bit-sliced: a differential pair per bit gives 2 devices
per bit, i.e. 16 devices per INT8 weight, and you pay 8x the cells. The model's
default of 2 (one differential pair, 16 levels) is only defensible for 4-bit.

Rather than pick one, this script sweeps 2/4/8/16 and reports which combinations
both pass 1.5x and fit one 858 mm2 reticle. Anything reported at dev=2 for INT8
is an UPPER BOUND on the hybrid's advantage, not a design.

Provenance: SIMULATED from ESTIMATED/ASSUMED constants. No measured energy.

Run:  /home/meth/norn/py scripts/phase5/coordinator_precision_frontier.py
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

PHASE5 = Path(__file__).resolve().parents[2]
PHASE4 = PHASE5.parent / "phase4"
sys.path.insert(0, str(PHASE4 / "scripts"))

import agent4_energy as a4  # noqa: E402

OUT = PHASE5 / "raw_data" / "phase5" / "coord_precision_frontier.json"

DIE_MM2 = 858.0
GATE3 = 1.5
CTX = 2048
BATCH = 1
MODELS = ["qwen-0.5b", "llama-7b", "llama-13b", "l3-100b"]
WEIGHT_BITS = [4, 8]
DEVICES = [2, 4, 8, 16]
SHARES = [32, 64, 128, 256]

#: What each device count physically means, so the report cannot drift from
#: the model. 2 = one differential pair with L levels; 2*b = b bit-sliced pairs.
DEVICE_NOTE = {
    2: "one differential pair, ~16 levels (4-bit only; 8-bit needs 256 levels, undemonstrated)",
    4: "two differential pairs = 2 bits sliced, or 4-bit element doubled",
    8: "four differential pairs = 4 bits sliced",
    16: "eight differential pairs = full bit-sliced INT8 (a device engineer's build)",
}


def cost(preset, *, weight_bits: int, devices: int, share: int, hold_kv: bool) -> dict:
    kv_budget = preset.kv_bytes_per_token(4) * CTX * 1.01
    p = dataclasses.replace(
        a4.REALISTIC,
        weight_bits=weight_bits,
        analog_devices_per_weight=devices,
        adc_share=share,
        sram_budget_bytes=kv_budget if hold_kv else 200e6,
    )
    r = a4.compare(preset, BATCH, p, CTX)
    h = r["steps"]["analog_multibit"]
    b = r["steps"]["nvm_digital"]
    ratio = r["gate3"]["analog_multibit"]["total_ratio"]
    return {
        "model": preset.name,
        "weight_bits": weight_bits,
        "devices_per_weight": devices,
        "devices_meaning": DEVICE_NOTE[devices],
        "adc_share": share,
        "kv_on_chip": h["detail"]["kv_on_chip"],
        "ratio": ratio,
        "dynamic_ratio": r["gate3"]["analog_multibit"]["dynamic_ratio"],
        "hybrid_area_mm2": h["area_mm2"],
        "base_area_mm2": b["area_mm2"],
        "fits_one_die": h["area_mm2"] <= DIE_MM2,
        "base_fits_one_die": b["area_mm2"] <= DIE_MM2,
        "hybrid_tokens_per_s": h["tokens_per_s"],
        "passes": ratio >= GATE3 and h["area_mm2"] <= DIE_MM2,
    }


def main() -> int:
    out = {
        "experiment": "phase5_gate3_at_gate1_precision",
        "provenance": "SIMULATED from ESTIMATED/ASSUMED constants; no measured energy",
        "why": (
            "Phase 4 computed Gate 3 at weight_bits=4, the dataclass default, "
            "while Gate 1 rejected INT4 (PPL ratio 1.226-1.522) and passed INT8 "
            "(1.002). The energy gate was therefore evaluated on a precision "
            "the accuracy gate forbids."
        ),
        "ctx": CTX,
        "batch": BATCH,
        "gate3_threshold": GATE3,
        "die_mm2": DIE_MM2,
        "device_note": {str(k): v for k, v in DEVICE_NOTE.items()},
        "headline": {},
        "grid": [],
    }

    # --- Q1: the direct comparison Phase 4 never ran ---------------------- #
    out["headline"]["phase4_vs_int8"] = []
    for name in MODELS:
        preset = a4.PRESETS[name]
        w4 = cost(preset, weight_bits=4, devices=2, share=32, hold_kv=False)
        w8 = cost(preset, weight_bits=8, devices=2, share=32, hold_kv=False)
        out["headline"]["phase4_vs_int8"].append({
            "model": name,
            "phase4_w4_ratio": w4["ratio"],
            "int8_ratio": w8["ratio"],
            "change": w8["ratio"] - w4["ratio"],
            # Ratio and die-fit are separate verdicts: a design can clear 1.5x
            # and still be unbuildable, and conflating the two hides that.
            "phase4_clears_gate3": w4["ratio"] >= GATE3,
            "int8_clears_gate3": w8["ratio"] >= GATE3,
            "int8_fits_one_die": w8["fits_one_die"],
            "int8_area_mm2": w8["hybrid_area_mm2"],
        })

    # --- Q2/Q3: full grid, KV held on chip -------------------------------- #
    for name in MODELS:
        preset = a4.PRESETS[name]
        for wb in WEIGHT_BITS:
            for dv in DEVICES:
                for R in SHARES:
                    out["grid"].append(
                        cost(preset, weight_bits=wb, devices=dv, share=R, hold_kv=True))

    # Smallest device budget that passes at each (model, precision).
    out["min_devices_that_pass"] = {}
    for name in MODELS:
        for wb in WEIGHT_BITS:
            rows = [r for r in out["grid"]
                    if r["model"] == name and r["weight_bits"] == wb and r["passes"]]
            if rows:
                best = min(rows, key=lambda r: (r["devices_per_weight"], r["adc_share"]))
                out["min_devices_that_pass"][f"{name}_w{wb}"] = {
                    "devices_per_weight": best["devices_per_weight"],
                    "adc_share": best["adc_share"],
                    "ratio": round(best["ratio"], 3),
                    "area_mm2": round(best["hybrid_area_mm2"]),
                }
            else:
                out["min_devices_that_pass"][f"{name}_w{wb}"] = None

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))

    # ---- report ---------------------------------------------------------- #
    print("=" * 88)
    print("Q1  Phase 4's Gate 3 was computed at INT4 — the precision Gate 1 REJECTS")
    print("    (same KV assumption as Phase 4: 200 MB budget, so 7B spills at ctx 2048)")
    print("=" * 88)
    print(f"{'model':11s} {'w4 (Phase 4)':>13s} {'w8 (required)':>14s} {'change':>8s}  verdict")
    for h in out["headline"]["phase4_vs_int8"]:
        # Two independent questions. The second one is the one Phase 5 had to ask:
        # a ratio is worthless if the array that produces it cannot be built.
        if h["int8_clears_gate3"] and h["int8_fits_one_die"]:
            verdict = "INT8 clears 1.5x inside one die"
        elif h["int8_clears_gate3"]:
            verdict = (f"INT8 clears 1.5x but needs {h['int8_area_mm2']:.0f} mm2 > 858")
        else:
            verdict = "INT8 cannot clear 1.5x, even at dev/w=2"
        print(f"{h['model']:11s} {h['phase4_w4_ratio']:13.3f} {h['int8_ratio']:14.3f} "
              f"{h['change']:+8.3f}  {verdict}")

    print("\n" + "=" * 88)
    print("Q2  Where Gate 3 passes at INT8 with KV on chip and one-die fit")
    print("=" * 88)
    for key, v in out["min_devices_that_pass"].items():
        if v is None:
            print(f"  {key:16s} NO PASS — does not reach 1.5x inside one die")
        else:
            print(f"  {key:16s} dev/w={v['devices_per_weight']:2d} R={v['adc_share']:3d} "
                  f"ratio {v['ratio']:.3f}  die {v['area_mm2']} mm2")

    print("\n" + "=" * 88)
    print("Q3  llama-7b at INT8 — die area is the binding constraint, not energy")
    print("=" * 88)
    print(f"{'dev/w':>6s} {'R':>4s} {'ratio':>7s} {'die mm2':>8s} {'fits':>5s}  what the device count means")
    for r in out["grid"]:
        if r["model"] == "llama-7b" and r["weight_bits"] == 8:
            print(f"{r['devices_per_weight']:6d} {r['adc_share']:4d} {r['ratio']:7.3f} "
                  f"{r['hybrid_area_mm2']:8.0f} {str(r['fits_one_die']):>5s}  "
                  f"{r['devices_meaning'][:44]}")

    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
