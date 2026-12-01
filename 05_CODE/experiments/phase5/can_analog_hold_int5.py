"""Phase 5 — can the analog array hold INT5 weights (31 levels)?

WHY THIS EXISTS
---------------
`can_analog_hold_int8.py` asked whether 8-bit weights survive the analog path and
answered: no, not with realistic device spread. Gate 1 then moved to 5-bit
weights (`P_uniform_g32_i5`: 5.50 b/w, PPL ratio 1.0324, SQNR 26.41 dB), which
makes the analog question cheaper: a 5-bit code needs far fewer device levels
than a 255-level 8-bit one.

The number of levels is not free choice. A `b`-bit code is representable exactly
on a differential pair of `L` levels iff

    (L - 1) % (2**b - 2) == 0

For b=5 that is `(L-1) % 30 == 0`: L = 31, 61, 91, ... Both 31 and 61 are swept
here; L=30 and L=32 are swept as controls because they are NOT exact (29 and 31
are not divisible by 30) and a reader is entitled to see the cost of getting the
level count wrong.

WHAT IS MEASURED
----------------
Everything below goes through the project's real nodal solver
(`simulator.analog.solver.solve_nodal`) via `AnalogBackend.linear()`: DAC
nonlinearity, wire IR drop (r_row/r_col), programming spread, ADC INL and ADC
size all act on the same array. `run_one()` is reused from
`can_analog_hold_int8.py` unchanged so both experiments share one measurement
path and their numbers are directly comparable.

Three questions, in order:
  1. Does the exact level count matter, and what does 31 vs 61 buy?
  2. How much SQNR margin is there against the ~26.4 dB INT5 requirement, and at
     which wire resistance does the 5-bit array stop clearing it? What does an
     8-bit array (L=255) do at the same wire resistances, as the comparison the
     task asks for?
  3. Which term eats the margin: the format, the converter, or the device?

WHY 64x64 AND NOT 32x32
-----------------------
At K=N=32 the wire sweep is NON-MONOTONIC (SQNR rises from R=0 to R=5) because
the other error terms sit on the same noise floor and three seeds cannot resolve
a sub-dB trend. At K=N=64 the decay is clean and monotonic, so the primary wire
grid is 64x64. The 32x32 numbers were checked during development and are not
reported here precisely because they cannot support a claim about a wall.

Provenance: SIMULATED. Real nodal solves in the project's own solver; the device
nonidealities are model parameters, not measurements.

Run:  ./py experiments/phase5/can_analog_hold_int5.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "phase5"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from can_analog_hold_int8 import run_one  # noqa: E402

#: Written through the `05_CODE/phase5/raw_data/phase5 -> 04_EVIDENCE/phase5`
#: symlink, so the artefact lands in the evidence tree and nowhere else.
OUT = ROOT / "phase5" / "raw_data" / "phase5" / "coord_analog_int5.json"

#: The primary shape. Clean monotonic IR decay, ~2.6 s per solve on this box.
PRIMARY = (64, 64)

#: SQNR that Gate 1 requires of 5-bit weights. Two independent sources agree:
#: the measured `P_uniform_g32_i5` row in a_formats.json (26.414 dB at 5.5003
#: b/w, PPL ratio 1.0324) and the frozen 30.24 dB INT8 requirement minus the
#: 3.83 dB the format ladder actually spends going 8 -> 5 bits.
SQNR_TARGET_INT5 = 26.4
SQNR_TARGET_INT8 = 30.24
SQNR_TARGET_INT4 = 13.56

#: Codecs swept everywhere. Controls (L=30, L=32) are non-exact on purpose.
CODECS = [(5, 31), (5, 61), (8, 255)]
CONTROLS = [(5, 30), (5, 32)]
#: Wire resistances the task names, plus 20 ohm in the ideal sweep to bracket
#: where the 8-bit comparison finally dies.
WIRES = (0.0, 1.0, 2.0, 5.0, 10.0)
WIRES_WIDE = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0)

#: Seeds per cell. The 5-bit format sits close to its own ceiling, so its SQNR
#: varies by ~2 dB across weight realisations; the headline ladder therefore
#: uses five seeds while the sweeps that only need a trend use two.
LADDER_SEEDS = (1, 2, 3, 4, 5)
WIRE_SEEDS = (1, 2)


def med(rows: list[dict], **match) -> float:
    """Median SQNR over the rows matching `**match`; NaN when none are finite."""
    vals = [
        r["sqnr_db"]
        for r in rows
        if all(r[k] == v for k, v in match.items()) and np.isfinite(r["sqnr_db"])
    ]
    return float(np.median(vals)) if vals else float("nan")


def wire_wall(rows: list[dict], target: float, *, weight_bits: int,
              device_levels: int, adc_bits: int,
              wires: tuple[float, ...] = WIRES) -> dict:
    """Largest swept wire resistance whose median SQNR still clears `target`.

    Refuses to interpolate: a wall is only reported if a tested resistance
    passes and, when one exists, a larger tested resistance fails.
    """
    passes, fails = [], []
    for r in wires:
        m = med(rows, weight_bits=weight_bits, device_levels=device_levels,
                adc_bits=adc_bits, r_row=r)
        (passes if m >= target else fails).append((r, m))
    if not passes:
        return {"max_ohm": None, "at_ohm": None, "next_fail_ohm": min(fails)[0],
                "note": "no tested wire resistance clears the target"}
    max_ok = max(passes)
    larger = [f for f in fails if f[0] > max_ok[0]]
    return {
        "max_ohm": max_ok[0],
        "at_ohm": round(max_ok[1], 3),
        "next_fail_ohm": min(larger)[0] if larger else None,
        "note": ("wall bracketed between %.0f and %.0f ohm"
                 % (max_ok[0], min(larger)[0])) if larger
                else "clears every tested wire resistance",
    }


def main() -> int:
    # ---- 1. exact level count: is 31 the right number? -------------------- #
    ladder = []
    for wb, L in CODECS + CONTROLS:
        for seed in LADDER_SEEDS:
            ladder.append(run_one(*PRIMARY, weight_bits=wb, device_levels=L,
                                  act_bits=8, adc_bits=8, sigma_rel=0.03,
                                  calibrate=True, seed=seed))

    # ---- 2. the wire sweep the task asks for ----------------------------- #
    # 5-bit at both exact level counts, 8-bit as the comparison, two converters
    # and five wire resistances. Two seeds per cell: at 64x64 the trend is
    # monotonic and the seed spread is well under the effect being measured.
    wire = []
    for wb, L in CODECS:
        for adc_bits in (6, 8):
            for r in WIRES:
                for seed in WIRE_SEEDS:
                    wire.append(run_one(*PRIMARY, weight_bits=wb, device_levels=L,
                                        act_bits=8, adc_bits=adc_bits,
                                        sigma_rel=0.03, calibrate=True,
                                        seed=seed, r_row=r, r_col=r))

    # ---- 3. margin with everything except the wire ideal ----------------- #
    # 12-bit converters, no spread, no INL: the SQNR ceiling each format can
    # reach on this array, and how fast IR drop eats it.
    ideal = []
    for wb, L in CODECS:
        for r in WIRES_WIDE:
            for seed in (1, 2, 3):
                ideal.append(run_one(*PRIMARY, weight_bits=wb, device_levels=L,
                                     act_bits=12, adc_bits=12, sigma_rel=0.0,
                                     calibrate=True, seed=seed, r_row=r, r_col=r,
                                     inl=False))

    # ---- 4. what eats the margin ---------------------------------------- #
    sigma = []
    for wb, L in CODECS:
        for s in (0.0, 0.005, 0.010, 0.020, 0.030, 0.050):
            for seed in (1, 2):
                sigma.append(run_one(*PRIMARY, weight_bits=wb, device_levels=L,
                                     act_bits=12, adc_bits=12, sigma_rel=s,
                                     calibrate=True, seed=seed,
                                     r_row=0.0, r_col=0.0, inl=False))

    # ---- derived answers ------------------------------------------------- #
    walls = {}
    for adc_bits in (6, 8):
        walls[f"int5_L31_adc{adc_bits}"] = wire_wall(
            wire, SQNR_TARGET_INT5, weight_bits=5, device_levels=31,
            adc_bits=adc_bits)
        walls[f"int5_L61_adc{adc_bits}"] = wire_wall(
            wire, SQNR_TARGET_INT5, weight_bits=5, device_levels=61,
            adc_bits=adc_bits)
        walls[f"int8_L255_adc{adc_bits}"] = wire_wall(
            wire, SQNR_TARGET_INT8, weight_bits=8, device_levels=255,
            adc_bits=adc_bits)

    # The same wall with an ideal converter and no programming spread: this is
    # the wire budget the FORMAT leaves, separated from what the device path
    # already spends. Past 20 ohm both formats are on the same IR floor.
    ideal_walls = {}
    for wb, L in CODECS:
        target = SQNR_TARGET_INT5 if wb == 5 else SQNR_TARGET_INT8
        ideal_walls[f"wb{wb}_L{L}"] = wire_wall(
            ideal, target, weight_bits=wb, device_levels=L, adc_bits=12,
            wires=WIRES_WIDE)

    margins = {}
    for wb, L in CODECS:
        target = SQNR_TARGET_INT5 if wb == 5 else SQNR_TARGET_INT8
        for adc_bits in (6, 8):
            for r in WIRES:
                m = med(wire, weight_bits=wb, device_levels=L, adc_bits=adc_bits,
                        r_row=r)
                margins[f"wb{wb}_L{L}_adc{adc_bits}_R{r:g}"] = round(m - target, 3)

    ideal_ceiling = {}
    for wb, L in CODECS:
        ideal_ceiling[f"wb{wb}_L{L}_R0"] = round(
            med(ideal, weight_bits=wb, device_levels=L, r_row=0.0), 3)
        ideal_ceiling[f"wb{wb}_L{L}_R10"] = round(
            med(ideal, weight_bits=wb, device_levels=L, r_row=10.0), 3)

    out = {
        "experiment": "phase5_can_analog_hold_int5",
        "provenance": "SIMULATED — real nodal solves in the project solver; "
                      "device nonidealities are model parameters, not measurements",
        "why": "Gate 1 moved to 5-bit weights (PPL ratio 1.0324, SQNR 26.41 dB). "
               "This measures whether a 31-level differential pair can deliver "
               "that SQNR, and how much wire resistance it survives versus an "
               "8-bit array.",
        "exactness_law": {
            "condition": "(L - 1) % (2**b - 2) == 0",
            "b5_levels_exact": [31, 61, 91],
            "b5_levels_inexact_controls": [30, 32],
            "b8_levels_exact": [255, 509],
            "b4_levels_exact": [15, 29, 43],
        },
        "targets": {
            "sqnr_needed_for_int5_equivalence": SQNR_TARGET_INT5,
            "sqnr_needed_for_int8_equivalence": SQNR_TARGET_INT8,
            "sqnr_needed_for_int4_equivalence": SQNR_TARGET_INT4,
            "textbook_law_db": {b: 6.02 * b + 1.76 for b in (4, 5, 8)},
            "source": "Gate-1 rows in a_formats.json: INT5 g32 26.414 dB at "
                      "5.5003 b/w -> PPL 1.0324; INT8 g32 44.962 dB -> 1.0011; "
                      "INT4 13.56 dB -> 1.226. Targets restated by the Gate-1 "
                      "ladder, not by the textbook law.",
        },
        "config": {
            "shape": list(PRIMARY),
            "seeds": list(LADDER_SEEDS),
            "wire_seeds": list(WIRE_SEEDS),
            "act_bits": 8,
            "sigma_rel": 0.03,
            "calibrate": True,
            "adc_sizing": "distribution",
            "adc_inl_lsb": 0.5,
            "dac_inl_lsb": 0.3,
            "weight_distribution": "N(0, 0.021) — Phase-5 measured FFN row",
            "activation_distribution": "N(0, 1)",
        },
        "ladder": ladder,
        "wire_sweep": wire,
        "ideal_wire_sweep": ideal,
        "sigma_sweep": sigma,
        "wire_walls": walls,
        "ideal_wire_walls": ideal_walls,
        "margins_db": margins,
        "ideal_ceiling_db": ideal_ceiling,
    }

    # ---- report ---------------------------------------------------------- #
    print("=" * 88)
    print("CAN THE ANALOG ARRAY HOLD INT5 WEIGHTS?  (5-bit target %.1f dB)"
          % SQNR_TARGET_INT5)
    print("=" * 88)
    print(f"{'bits':>4s} {'levels':>6s} {'exact':>5s} {'SQNR dB':>8s} {'target':>7s}  verdict")
    for wb, L in CODECS + CONTROLS:
        rs = [r for r in ladder if r["weight_bits"] == wb
              and r["device_levels"] == L]
        m = med(rs, weight_bits=wb, device_levels=L)
        target = (SQNR_TARGET_INT5 if wb == 5
                  else SQNR_TARGET_INT8 if wb == 8 else SQNR_TARGET_INT4)
        verdict = ("PASS" if m >= target
                   else "FAIL (short %.1f dB)" % (target - m))
        print(f"{wb:4d} {L:6d} {str(rs[0]['levels_exact_for_bits']):>5s} "
              f"{m:8.2f} {target:7.1f}  {verdict}")

    print("\n" + "=" * 88)
    print("WIRE DROP AT 8-BIT ACTIVATIONS / SIGMA 0.03, K=N=64  (median of 2 seeds)")
    print("=" * 88)
    print(f"{'R ohm':>6s} {'INT5 L31 a6':>12s} {'INT5 L61 a6':>12s} "
          f"{'INT5 L31 a8':>12s} {'INT5 L61 a8':>12s} {'INT8 L255 a8':>13s}")
    for r in WIRES:
        cells = [
            med(wire, weight_bits=5, device_levels=31, adc_bits=6, r_row=r),
            med(wire, weight_bits=5, device_levels=61, adc_bits=6, r_row=r),
            med(wire, weight_bits=5, device_levels=31, adc_bits=8, r_row=r),
            med(wire, weight_bits=5, device_levels=61, adc_bits=8, r_row=r),
            med(wire, weight_bits=8, device_levels=255, adc_bits=8, r_row=r),
        ]
        print(f"{r:6.1f} " + " ".join(f"{c:11.2f}" for c in cells))

    print("\n" + "=" * 88)
    print("WHERE IS THE WALL?  largest tested wire R that still clears its target")
    print("=" * 88)
    for key, w in walls.items():
        wall = "—" if w["max_ohm"] is None else f"{w['max_ohm']:.0f} ohm"
        print(f"  {key:20s} -> {wall:8s}  ({w['note']})")

    print("\n" + "=" * 88)
    print("SAME WALL WITH AN IDEAL CONVERTER AND NO SPREAD  (12-bit act/ADC)")
    print("=" * 88)
    for key, w in ideal_walls.items():
        wall = "—" if w["max_ohm"] is None else f"{w['max_ohm']:.0f} ohm"
        print(f"  {key:20s} -> {wall:8s}  ({w['note']})")

    print("\n" + "=" * 88)
    print("MARGIN IN dB AGAINST THE FORMAT'S OWN TARGET (positive = clears it)")
    print("=" * 88)
    for wb, L in CODECS:
        target = SQNR_TARGET_INT5 if wb == 5 else SQNR_TARGET_INT8
        for adc_bits in (6, 8):
            vals = [margins[f"wb{wb}_L{L}_adc{adc_bits}_R{r:g}"]
                    for r in WIRES]
            print(f"  {wb}-bit L={L:3d} ADC {adc_bits}: " +
                  "  ".join(f"R{r:g}={v:+6.2f}" for r, v in zip(WIRES, vals)))

    print("\n" + "=" * 88)
    print("CEILING WITH AN IDEAL CONVERTER AND NO SPREAD  (12-bit act/ADC, R=0)")
    print("=" * 88)
    tb = out["targets"]["textbook_law_db"]
    for wb, L in CODECS:
        m = ideal_ceiling[f"wb{wb}_L{L}_R0"]
        print(f"  {wb}-bit L={L:3d}: {m:6.2f} dB   textbook {tb[wb]:6.2f}   "
              f"gap {m - tb[wb]:+6.2f}")

    print("\n" + "=" * 88)
    print("PROGRAMMING SPREAD IS THE SECOND LARGEST TERM AFTER THE FORMAT")
    print("=" * 88)
    for s in (0.0, 0.005, 0.010, 0.020, 0.030, 0.050):
        vals = [med(sigma, weight_bits=wb, device_levels=L, sigma_rel=s)
                for wb, L in CODECS]
        print(f"  sigma={s:5.3f}  " + "  ".join(
            f"{wb}b/L{L}={v:6.2f}" for (wb, L), v in zip(CODECS, vals)))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
