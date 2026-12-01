"""Agent C part 2 — Gate 3 at EQUAL converter resolution, re-derived.

Phase 4 reported that the bit-serial "pass" at 1.856x collapses to 1.373x when
both analog arms get the same 6-bit column converter. That claim decided the
Phase-4 verdict, so it must not rest on the same code that produced it.

This script takes the raw steps out of `a4_energy.json` and rebuilds the
bit-serial step as if its converters were 6-bit:
    - one conversion per column per plane still happens (sharing does not
      remove conversions, only physical converters)
    - E_conv rises from FoM*2^4 to FoM*2^6
    - converter AREA rises 4x, converter STATIC bias rises 4x
    - the array itself is untouched: crossbar, tia, row drive unchanged
Then it recomputes the Gate-3 ratio from components and checks it against the
independently stored `coord_gate3_equal.json`.

The point of the exercise is not to make the hybrid fail. It is that a 4-bit
plane converter is NOT the same instrument as a 6-bit column converter, and a
comparison that gives one arm the cheap instrument and the other the expensive
one measures the instrument, not the architecture.

Run:  /home/meth/norn/py scripts/phase5/coordinator_gate3_equal.py
"""

from __future__ import annotations

import json
from pathlib import Path

PHASE5 = Path(__file__).resolve().parents[2]
PHASE4_RAW = PHASE5.parent / "phase4" / "raw_data"
OUT = PHASE5 / "raw_data" / "phase5" / "coord_gate3_equal.json"

ADC_FOM_J_PER_STEP = 5e-14          # Walden figure of merit, ASSUMED
CONVERTER_STATIC_W_PER_6B = 50e-6   # ASSUMED reference point at 6 bits
CONVERTER_AREA_UM2_PER_6B = 1000.0  # ASSUMED
LEAKAGE_W_PER_MM2 = 0.05            # ASSUMED


def adc_j_per_conv(bits: int) -> float:
    return ADC_FOM_J_PER_STEP * (2 ** bits)


def conv_static_w(n: float, bits: int) -> float:
    return n * CONVERTER_STATIC_W_PER_6B * 2.0 ** (bits - 6)


def conv_area_mm2(n: float, bits: int) -> float:
    return n * CONVERTER_AREA_UM2_PER_6B * 2.0 ** (bits - 6) * 1e-6


def total_j(step: dict, *, dynamic_j: float, static_j: float) -> float:
    return dynamic_j + static_j


def equalise_converters(step: dict, target_bits: int) -> dict:
    """Re-cost one analog step as if its converters were `target_bits` wide."""
    det = step["detail"]
    dyn = dict(step["dynamic_components_j_per_step"])
    n_conv = step["n_converters"]
    planes = det.get("adc_planes") or 1
    cur_bits = det["adc_bits_physical"]

    # Conversions are a COUNT, invariant to how wide the converter is. Recovery
    # of the count from the old energy keeps this independent of Phase-4
    # internals: count = E_adc_old / E_per_conv_old.
    e_old = det["e_adc_per_conv_j"]
    n_conversions = dyn["adc_j"] / e_old if e_old else 0.0
    dyn["adc_j"] = n_conversions * adc_j_per_conv(target_bits)

    # Converter area / static bias: the array and the logic do not change.
    new_conv_area = conv_area_mm2(n_conv, target_bits)
    old_conv_area = step["converter_area_mm2"]
    new_logic_area = step["area_mm2"] - old_conv_area
    new_area = new_logic_area + new_conv_area
    new_conv_static = conv_static_w(n_conv, target_bits)
    new_logic_leak = new_logic_area * LEAKAGE_W_PER_MM2
    new_total_w = new_logic_leak + new_conv_static

    duration = step["duration_s"]
    static_j = new_total_w * duration

    return {
        "dynamic_j": sum(dyn.values()),
        "static_j": static_j,
        "n_conversions": n_conversions,
        "adc_bits_physical": target_bits,
        "e_adc_per_conv_j": adc_j_per_conv(target_bits),
        "n_converters": n_conv,
        "converter_area_mm2": new_conv_area,
        "area_mm2": new_area,
        "converter_static_w": new_conv_static,
        "logic_leakage_w": new_logic_leak,
        "total_w": new_total_w,
        "duration_s": duration,
        "note": f"re-costed from {cur_bits}-bit to {target_bits}-bit converters; "
                f"array, TIA and row drive unchanged",
    }


def main() -> int:
    src = json.loads((PHASE4_RAW / "a4_energy.json").read_text())
    sweep = src["sweep"]

    out = {
        "experiment": "phase5_gate3_equal_converter_recheck",
        "provenance": "SIMULATED from ESTIMATED/ASSUMED constants; no measured energy",
        "method": "re-cost from components; conversion COUNT recovered as "
                  "adc_j / e_adc_per_conv_j so the count is invariant to width",
        "rows": [],
    }

    for row in sweep:
        if row["batch"] != 1:
            continue
        steps = row["steps"]
        base = steps["nvm_digital"]
        b_dyn = base["dynamic_j_per_step"]
        b_stat = base["static_j_per_step"]

        entry = {"model": row["model"], "ctx": row["ctx"], "arms": {}}
        for arch in ("analog_multibit", "analog_bitserial"):
            s = steps[arch]
            as_shipped = {
                arch: {
                    "total_ratio": (b_dyn + b_stat)
                                   / (s["dynamic_j_per_step"] + s["static_j_per_step"]),
                    "converter_bits": s["detail"]["adc_bits_physical"],
                }
            }[arch]
            eq = equalise_converters(s, 6)   # both arms get the same 6-bit part
            entry["arms"][arch] = {
                "as_shipped": as_shipped,
                "equal_6bit": {
                    "total_ratio": (b_dyn + b_stat) / (eq["dynamic_j"] + eq["static_j"]),
                    "dynamic_ratio": b_dyn / eq["dynamic_j"],
                    "converter_area_mm2": eq["converter_area_mm2"],
                    "converter_static_w": eq["converter_static_w"],
                    "e_adc_per_conv_j": eq["e_adc_per_conv_j"],
                    "area_mm2": eq["area_mm2"],
                    "total_w": eq["total_w"],
                },
                "base_total_j": b_dyn + b_stat,
                "hybrid_total_j_equal": eq["dynamic_j"] + eq["static_j"],
            }
        out["rows"].append(entry)

    # Cross-check against the artifact the Phase-4 re-close wrote.
    ref_path = PHASE4_RAW / "coord_gate3_equal.json"
    if ref_path.exists():
        ref = json.loads(ref_path.read_text())
        out["crosscheck_vs_phase4"] = {
            "path": str(ref_path),
            "note": "agreement to 5e-3 in total ratio is expected; a large gap "
                    "means one of the two re-derivations is wrong",
        }
        mine = {r["model"]: r["arms"]["analog_bitserial"]["equal_6bit"]["total_ratio"]
                for r in out["rows"]}
        theirs = {}
        for r in ref.get("rows", []):
            # The Phase-4 artifact is a flat row per scenario; only the
            # "realistic" rows correspond to the a4_energy.json sweep entries
            # this script consumes.
            if r.get("scenario") != "realistic":
                continue
            m = r.get("model")
            v = r.get("bitserial_ratio_equal")
            if m and v is not None:
                theirs[m] = v
        out["crosscheck_vs_phase4"]["mine"] = mine
        out["crosscheck_vs_phase4"]["theirs"] = theirs
        out["crosscheck_vs_phase4"]["agree"] = {
            k: (round(abs(mine[k] - theirs[k]), 6) if k in theirs else None)
            for k in mine
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))

    print("=" * 78)
    print("GATE 3 AT EQUAL (6-BIT) CONVERTERS — re-derived from components")
    print("=" * 78)
    print(f"{'model':12s} {'arm':18s} {'as-shipped':>11s} {'equal-6b':>9s} "
          f"{'conv area':>10s} {'conv W':>8s}")
    for r in out["rows"]:
        for arch, a in r["arms"].items():
            print(f"{r['model']:12s} {arch:18s} {a['as_shipped']['total_ratio']:11.3f} "
                  f"{a['equal_6bit']['total_ratio']:9.3f} "
                  f"{a['equal_6bit']['converter_area_mm2']:9.0f}mm2 "
                  f"{a['equal_6bit']['converter_static_w']:7.2f}W")

    if "crosscheck_vs_phase4" in out:
        cc = out["crosscheck_vs_phase4"]
        print("\ncross-check vs phase4 coordinator_gate3_equal.json:")
        for k, v in cc["agree"].items():
            print(f"   {k:12s} mine {cc['mine'][k]:.3f}  theirs "
                  f"{cc['theirs'].get(k, float('nan')):.3f}  "
                  f"{'MATCH' if v is not None and v < 5e-3 else 'MISMATCH'}")

    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
