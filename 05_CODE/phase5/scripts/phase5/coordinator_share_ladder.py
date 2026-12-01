"""What sharing ratio actually reaches each Gate-3 target, at integer resolution.

WHY THIS EXISTS
---------------
`coordinator_energy_frontier.py` swept `SHARES = [8, 16, 32, 45, 64, 96, 128, 256]`
and the report then quoted "1.0x at R>=15, 1.25x at R>=27, 1.5x at R>=45, 2.0x at
R>=256".  Those numbers are read off a coarse grid, so the first two are not
reachable points at all (15 and 27 were never swept) and were obtained by linear
interpolation between distant samples.  Agent D's audit called this out (D05) and
independently computed 16/26/43/512.

This script instead solves for the answer on the integers, so the reported ladder
is a set of points that were each actually evaluated.  It also records the ratio
at the nearest coarse-grid neighbours, so the difference between "the smallest
integer that passes" and "the smallest swept value that passes" is visible rather
than hidden.

Two things this script deliberately does NOT do: it does not re-derive the energy
model (it drives Phase 4's `compare()` unchanged), and it does not round a
failing point up to a passing one.

Provenance: SIMULATED. Constants are ESTIMATED/ASSUMED. Nothing measured.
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

OUT = PHASE5 / "raw_data" / "phase5" / "coord_share_ladder.json"

TARGETS = [1.0, 1.25, 1.5, 2.0]
#: The converter static bias values the frontier was drawn at.  50 uW is the
#: "realistic" Phase-4 value; 10 and 200 uW bracket it by 5x either way.
STATICS = [10e-6, 20e-6, 50e-6, 100e-6, 200e-6]
CTX = 2048
DIE_MM2 = 858.0
MAX_SHARE = 2048

#: Two KV-cache scenarios, because they are different designs and the ladder is
#: different in each.  "spill" reproduces Phase 4's shipped default (a 200 MB SRAM
#: budget, so a 268 MB cache at ctx 2048 goes to DRAM); "hold" keeps the cache
#: resident and pays die area for it.  Quoting one without the other is how the
#: 1.383-vs-2.197 discrepancy arose.
SCENARIOS = {"spill": "auto", "hold": "sram"}


def ratio_and_area(preset, share: int, static_w: float,
                   kv: str = "auto") -> tuple[float, float, bool]:
    p = dataclasses.replace(a4.REALISTIC, adc_share=share,
                            converter_static_w_per_6b=static_w,
                            kv_placement=kv)
    r = a4.compare(preset, 1, p, CTX)
    mb = r["steps"]["analog_multibit"]
    return (r["gate3"]["analog_multibit"]["total_ratio"],
            mb["area_mm2"], mb["area_mm2"] <= DIE_MM2)


def smallest_passing(preset, target: float, static_w: float,
                     kv: str = "auto") -> dict:
    """The smallest integer share whose ratio is >= target, by bisection.

    Bisection on the integers, not on a coarse grid: the ratio is monotone in
    share over the range that matters (every extra share point removes converters,
    which removes static energy), so a bounded search finds the exact boundary.
    """
    lo, hi = 1, MAX_SHARE
    r_hi, a_hi, fit_hi = ratio_and_area(preset, hi, static_w, kv)
    if r_hi < target:
        return {"target": target, "static_w_per_6b": static_w,
                "reachable": False,
                "best_ratio": r_hi, "best_share": hi,
                "note": "not reached even at the maximum swept share"}

    while lo < hi:
        mid = (lo + hi) // 2
        r, _, _ = ratio_and_area(preset, mid, static_w, kv)
        if r >= target:
            hi = mid
        else:
            lo = mid + 1
    r, area, fits = ratio_and_area(preset, lo, static_w, kv)
    return {"target": target, "static_w_per_6b": static_w,
            "reachable": True, "share": lo, "ratio": r,
            "area_mm2": area, "fits_one_die": fits}


def main() -> int:
    preset = a4.PRESETS["llama-7b"]
    out = {
        "experiment": "phase5_gate3_share_ladder",
        "provenance": "SIMULATED. Drives Phase 4's compare() unchanged.",
        "why": "The frontier report quoted share thresholds read off a coarse "
               "8-point grid, so two of the four were interpolated rather than "
               "measured. This solves for the smallest integer that passes.",
        "model": "llama-7b", "batch": 1, "ctx": CTX, "die_mm2": DIE_MM2,
        "max_share_swept": MAX_SHARE,
        "ladder": [],
        "passing_share_curve": [],
    }

    for name, kv in SCENARIOS.items():
        for w in STATICS:
            for t in TARGETS:
                row = smallest_passing(preset, t, w, kv)
                row["scenario"] = name
                out["ladder"].append(row)

        # The full curve at the realistic bias, so a reader can check any
        # threshold without re-running: every integer share from 1 to 96.
        for s in list(range(1, 97)) + [128, 160, 192, 256, 320, 512, 1024]:
            r, area, fits = ratio_and_area(preset, s, 50e-6, kv)
            out["passing_share_curve"].append(
                {"scenario": name, "share": s, "ratio": r,
                 "area_mm2": area, "fits_one_die": fits})

    (OUT.parent).mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))

    print("=" * 82)
    print("SMALLEST INTEGER SHARING RATIO REACHING EACH GATE-3 TARGET")
    print(f"  llama-7b, batch 1, ctx {CTX}, one die <= {DIE_MM2} mm2")
    print("  spill = Phase-4 default (200 MB SRAM budget -> 268 MB KV goes to DRAM)")
    print("  hold  = KV resident, paid for in die area")
    print("=" * 82)
    print(f"{'scen':>6s} {'bias':>8s} {'target':>7s} {'share':>6s} {'ratio':>7s} "
          f"{'area':>8s} {'fits':>5s}")
    for row in out["ladder"]:
        if not row["reachable"]:
            print(f"{row['scenario']:>6s} {row['static_w_per_6b']*1e6:7.0f}uW "
                  f"{row['target']:7.2f} {'--':>6s} {row['best_ratio']:7.3f} "
                  f"{'--':>8s} {'no':>5s}")
            continue
        print(f"{row['scenario']:>6s} {row['static_w_per_6b']*1e6:7.0f}uW "
              f"{row['target']:7.2f} {row['share']:6d} {row['ratio']:7.3f} "
              f"{row['area_mm2']:8.1f} {str(row['fits_one_die']):>5s}")

    print("\n" + "=" * 82)
    print("DOES THE COARSE FRONTIER GRID AGREE WITH AN INTEGER SEARCH?")
    print("=" * 82)
    print("  The frontier script swept R in {8,16,32,45,64,96,128,256}; the report")
    print("  quoted 'R>=15', 'R>=27' which were LINEARLY INTERPOLATED between")
    print("  sampled points and therefore describe no evaluated design.")
    frontier = json.loads((PHASE5 / "raw_data" / "phase5" /
                           "coord_energy_frontier.json").read_text())
    for row in frontier["grid_static"]:
        if row["model"] != "llama-7b":
            continue
        # Only the realistic-bias column can be compared: the ladder's curve is
        # evaluated at 50 uW/6-bit, and the frontier sampled five biases.  A
        # comparison across biases was the first version of this check and it
        # reported a 0.33 "disagreement" that was just two different biases.
        if abs(row["static_w_per_6b"] - 50e-6) > 1e-12:
            continue
        # the frontier leaves kv_placement at Phase-4's default ("auto"), i.e.
        # the spill scenario.
        match = [c for c in out["passing_share_curve"]
                 if c["scenario"] == "spill" and c["share"] == row["share"]]
        if not match:
            continue
        d = abs(match[0]["ratio"] - row["ratio"])
        flag = "OK" if d < 1e-9 else f"DIFFERS by {d:.2e}"
        print(f"  R={row['share']:4d}: frontier {row['ratio']:.6f}  "
              f"ladder {match[0]['ratio']:.6f}  {flag}")

    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
