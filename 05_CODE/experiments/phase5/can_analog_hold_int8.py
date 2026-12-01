"""Phase 5 — can the analog array hold INT8 weights at all?

WHY THIS EXISTS
---------------
Phase 5's energy finding is that Gate 3 passes comfortably at INT8 and fails at
INT4 (`coordinator_precision_frontier.py`): 7B moves 1.383x -> 2.227x.

But Gate 1 and Gate 3 have now been pulled in opposite directions by the model:
  * Gate 1 says INT4 weights fail accuracy (PPL ratio 1.23-1.52) and INT8 passes.
  * Gate 3 says INT8 is *better for the hybrid* than INT4.
If both are right, the architecture is fine. But the whole argument assumes an
analog array can program and read 8-bit weights with adequate fidelity. That is
the assumption Phase 2 flagged as undemonstrated (a 4-bit element stable across
spread was already not shown; an 8-bit one is harder), and the energy model
simply takes `weight_bits` as a knob.

This script does not take it as a knob. It programs the REAL nodal solver with
8-bit weights, through the real DAC/ADC/IR-drop/variation/calibration path, and
measures the SQNR actually achieved. If 8-bit weights on today's device model
cannot reach the SQNR that Gate 1's INT8 result implies, then the 2.227x is a
number attached to hardware that does not exist — and that must be said.

The exactness condition matters here and is easy to get wrong
-------------------------------------------------------------
A `b`-bit weight code is representable exactly on a differential pair of `L`
levels iff `(L-1) % (2**b - 2) == 0`. For b=4: 15, 29, 43. For b=8: 255, 509.
L=256 and L=16 are NOT exact. This was wrong twice earlier in the project, so
the ladder used is swept explicitly rather than assumed.

Provenance: SIMULATED. Real nodal solves in the project's own solver; the device
nonidealities are model parameters, not measurements.

Run:  /home/meth/norn/py experiments/phase5/can_analog_hold_int8.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "phase5"))

import numpy as np  # noqa: E402

from norn.core.contracts import LayerShape, MatVecRequest  # noqa: E402
from simulator.analog.backend import AnalogBackend, AnalogConfig  # noqa: E402

OUT = ROOT.parent / "norn_chip" / "phase5" / "raw_data" / "phase5" / "coord_analog_int8.json"

#: The K x N shapes that matter for a 7B FFN, ffned down to what a 4-core laptop
#: can solve. K=128 is the largest square this machine solves quickly; the
#: accuracy trend vs K is the thing being measured, not the absolute number.
SHAPES = [(32, 32), (64, 64)]

#: What SQNR each precision needs, from the Gate-1 measurements. INT8 weights
#: measured 30.24 dB SQNR (per-channel) and PPL ratio 1.002; INT4 measured
#: 13.56 dB and 1.226. So an 8-bit array must deliver ~30 dB to be equivalent.
SQNR_TARGET_INT8 = 30.24
SQNR_TARGET_INT4 = 13.56


def sqnr(a: np.ndarray, b: np.ndarray) -> float:
    """10*log10(sum a^2 / sum (a-b)^2), the frozen Phase-4 contract metric."""
    err = np.sum((a - b) ** 2)
    sig = np.sum(a**2)
    if err == 0:
        return float("inf")
    if sig == 0:
        return float("-inf")
    return float(10.0 * np.log10(sig / err))


def run_one(K: int, N: int, *, weight_bits: int, device_levels: int,
            act_bits: int, adc_bits: int, sigma_rel: float,
            calibrate: bool, seed: int, r_row: float = 1.0,
            r_col: float = 1.0, inl: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    # Weights with the statistics Phase-5 measured on a real Qwen2.5-0.5B FFN
    # row: std 0.021, crest factor ~3.8 (no outliers). A Gaussian reproduces
    # both; a uniform would flatter the quantiser.
    W = rng.normal(0.0, 0.021, size=(N, K)).astype(np.float64)
    x = rng.normal(0.0, 1.0, size=K).astype(np.float64)

    cfg = AnalogConfig(
        tile_rows=K, tile_cols=N,
        weight_bits=weight_bits,
        device_levels=device_levels,
        act_bits=act_bits,
        adc_bits=adc_bits,
        sigma_rel=sigma_rel,
        calibrate=calibrate,
        r_row=r_row, r_col=r_col,
        seed=seed,
        adc_sizing="distribution",
        adc_inl_lsb=0.5 if inl else 0.0,
        dac_inl_lsb=0.3 if inl else 0.0,
    )
    be = AnalogBackend(cfg)
    shape = LayerShape(name="ffn_gate", out_features=N, in_features=K)
    be.prepare(shape, W)
    req = MatVecRequest(layer="ffn_gate", x=x[None, :].astype(np.float64))
    res = be.linear(req)
    y_hat = np.asarray(res, dtype=np.float64)[0]
    y_ref = W @ x
    return {
        "K": K, "N": N,
        "weight_bits": weight_bits,
        "device_levels": device_levels,
        "levels_exact_for_bits": (device_levels - 1) % (2**weight_bits - 2) == 0,
        "act_bits": act_bits,
        "adc_bits": adc_bits,
        "sigma_rel": sigma_rel,
        "calibrate": calibrate,
        "r_row": r_row,
        "r_col": r_col,
        "inl": inl,
        "sqnr_db": sqnr(y_ref, y_hat),
        "max_abs_err": float(np.max(np.abs(y_hat - y_ref))),
        "rel_l2": float(np.linalg.norm(y_hat - y_ref) / np.linalg.norm(y_ref)),
    }


def main() -> int:
    rows = []
    # --- the precision ladder, at the exact device level counts ----------- #
    # 4-bit needs L in {15,29,43,...}; 8-bit needs L in {255,509,...}.
    ladder = [
        (4, 15), (4, 29), (4, 32),      # 32 = the default, non-exact
        (6, 63), (6, 64),
        (8, 255), (8, 509),
    ]
    for K, N in SHAPES:
        for wb, L in ladder:
            for seed in (1, 2, 3):
                rows.append(run_one(K, N, weight_bits=wb, device_levels=L,
                                    act_bits=8, adc_bits=8, sigma_rel=0.03,
                                    calibrate=True, seed=seed))

    # --- can the converter keep up with 8-bit weights? -------------------- #
    conv = []
    K, N = 64, 64
    for adc_bits in (6, 8, 10, 12):
        for seed in (1, 2, 3):
            conv.append(run_one(K, N, weight_bits=8, device_levels=255,
                                act_bits=8, adc_bits=adc_bits, sigma_rel=0.03,
                                calibrate=True, seed=seed))

    # --- INT8 is hopeless without calibration? --------------------------- #
    calib = []
    for wb, L in ((4, 15), (8, 255)):
        for c in (True, False):
            for seed in (1, 2, 3):
                calib.append(run_one(K, N, weight_bits=wb, device_levels=L,
                                     act_bits=8, adc_bits=8, sigma_rel=0.03,
                                     calibrate=c, seed=seed))

    # --- IR drop: the wall INT4 did not have ----------------------------- #
    # At 4 bits the format error dominates and IR drop is worth ~0.3 dB; at 8
    # bits the format error is 20 dB lower and the wire becomes a first-class
    # limit. Both precisions are swept at the same wire resistances so the
    # comparison is like-for-like.
    ir = []
    for wb, L, ab in ((8, 255, 12), (4, 15, 12)):
        for r in (0.0, 0.5, 1.0, 2.0, 5.0, 20.0):
            for seed in (1, 2, 3):
                ir.append(run_one(64, 64, weight_bits=wb, device_levels=L,
                                  act_bits=12, adc_bits=ab, sigma_rel=0.03,
                                  calibrate=True, seed=seed,
                                  r_row=r, r_col=r))

    # --- what sets the ceiling: crest factor, not a bug ------------------ #
    # Everything ideal except the quantiser: no wire R, no programming spread,
    # no converter INL, 12-bit converters. The residual against the textbook
    # uniform-quantiser law 6.02b + 1.76 is then attributable to the scaler.
    ideal = []
    for wb, L in ((4, 15), (6, 63), (8, 255)):
        for seed in (1, 2, 3):
            ideal.append(run_one(64, 64, weight_bits=wb, device_levels=L,
                                 act_bits=12, adc_bits=12, sigma_rel=0.0,
                                 calibrate=True, seed=seed,
                                 r_row=0.0, r_col=0.0, inl=False))

    # --- does programming spread matter once the format is 8-bit? -------- #
    sig = []
    for wb, L in ((8, 255), (4, 15)):
        for s in (0.0, 0.005, 0.010, 0.020, 0.030, 0.050):
            for seed in (1, 2, 3):
                sig.append(run_one(64, 64, weight_bits=wb, device_levels=L,
                                   act_bits=12, adc_bits=12, sigma_rel=s,
                                   calibrate=True, seed=seed))

    out = {
        "experiment": "phase5_can_analog_hold_int8",
        "provenance": "SIMULATED — real nodal solves in the project solver; "
                      "device nonidealities are model parameters, not measurements",
        "why": "Gate 3's INT8 advantage assumes an analog array can hold 8-bit "
               "weights. This measures whether it can.",
        "targets": {
            "sqnr_needed_for_int8_equivalence": SQNR_TARGET_INT8,
            "sqnr_measured_for_int4_weights_in_gate1": SQNR_TARGET_INT4,
            "source": "phase4 Gate-1 measurements: INT8 30.24 dB -> PPL 1.002; "
                      "INT4 13.56 dB -> PPL 1.226",
        },
        "rows": rows,
        "converter_sweep": conv,
        "calibration_sweep": calib,
        "ir_drop_sweep": ir,
        "ideal_quantiser_sweep": ideal,
        "sigma_sweep": sig,
        "textbook_law_db": {b: 6.02 * b + 1.76 for b in (4, 6, 8)},
    }

    def med(rs):
        v = [r["sqnr_db"] for r in rs if np.isfinite(r["sqnr_db"])]
        return float(np.median(v)) if v else float("nan")

    # ---- report ---------------------------------------------------------- #
    print("=" * 86)
    print("CAN THE ANALOG ARRAY HOLD 8-BIT WEIGHTS?")
    print("  per-row target: 8-bit needs >= %.1f dB, 4-bit needs >= %.1f dB"
          % (SQNR_TARGET_INT8, SQNR_TARGET_INT4))
    print("=" * 86)
    print(f"{'K':>4s} {'bits':>4s} {'levels':>6s} {'exact':>5s} {'SQNR dB':>8s}  verdict")
    for K, N in SHAPES:
        for wb, L in ladder:
            rs = [r for r in rows if r["K"] == K and r["weight_bits"] == wb
                  and r["device_levels"] == L]
            m = med(rs)
            # Only the two precisions Gate 1 measured have a target. 6-bit has
            # none, so it is reported without a verdict rather than against a
            # borrowed bar.
            if wb == 8:
                target, ok = SQNR_TARGET_INT8, None
            elif wb == 4:
                target, ok = SQNR_TARGET_INT4, None
            else:
                target, ok = None, "-"
            if ok is None:
                ok = "PASS" if m >= target else f"FAIL (short {target-m:.1f} dB)"
            print(f"{K:4d} {wb:4d} {L:6d} {str(rs[0]['levels_exact_for_bits']):>5s} "
                  f"{m:8.2f}  {ok}")
        print()

    print("=" * 86)
    print("IS THE CONVERTER OR THE DEVICE THE LIMIT?  (INT8 weights, L=255, K=N=64)")
    print("=" * 86)
    for ab in (6, 8, 10, 12):
        rs = [r for r in conv if r["adc_bits"] == ab]
        print(f"  ADC {ab:2d} bit -> {med(rs):6.2f} dB")

    print("\n" + "=" * 86)
    print("DOES CALIBRATION CARRY INT8?  (K=N=64)")
    print("=" * 86)
    for wb, L in ((4, 15), (8, 255)):
        for c in (True, False):
            rs = [r for r in calib if r["weight_bits"] == wb and r["calibrate"] == c]
            print(f"  {wb}-bit L={L:3d} calibrate={str(c):5s} -> {med(rs):6.2f} dB")

    print("\n" + "=" * 86)
    print("IR DROP IS THE WALL AT INT8  (act=DAC=12 bit, sigma=0.03)")
    print("=" * 86)
    print(f"{'wire R':>8s} {'INT8 L=255':>12s} {'INT4 L=15':>12s}")
    for r in (0.0, 0.5, 1.0, 2.0, 5.0, 20.0):
        i8 = med([x for x in ir if x["weight_bits"] == 8 and x["r_row"] == r])
        i4 = med([x for x in ir if x["weight_bits"] == 4 and x["r_row"] == r])
        print(f"{r:8.1f} {i8:12.2f} {i4:12.2f}")

    print("\n" + "=" * 86)
    print("RESIDUAL GAP IS THE CREST FACTOR  (everything ideal, 12-bit converters)")
    print("=" * 86)
    tb = out["textbook_law_db"]
    for wb, L in ((4, 15), (6, 63), (8, 255)):
        m = med([x for x in ideal if x["weight_bits"] == wb])
        print(f"  {wb}-bit: measured {m:6.2f} dB   textbook {tb[wb]:6.2f}   "
              f"gap {m - tb[wb]:+6.2f}")

    print("\n" + "=" * 86)
    print("PROGRAMMING SPREAD MATTERS LESS AS THE FORMAT GETS WIDER")
    print("=" * 86)
    for s in (0.0, 0.005, 0.010, 0.020, 0.030, 0.050):
        i8 = med([x for x in sig if x["weight_bits"] == 8 and x["sigma_rel"] == s])
        i4 = med([x for x in sig if x["weight_bits"] == 4 and x["sigma_rel"] == s])
        print(f"  sigma={s:5.3f}  INT8 {i8:6.2f} dB   INT4 {i4:6.2f} dB")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
