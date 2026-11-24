#!/usr/bin/env python3
"""Exercise the saturation path that the shipped vectors never reach.

Finding that motivates this file
================================
audit/rtl_independent_checks.py proves that at the shipped shape (B=5, K=32,
ACT_W=LVL_W=8, ACC_W=32) the scaled result can never overflow int32:

    max|acc| = 32 * 128 * 128 = 524288 = 2**19
    max|acc * scale| / 4096 = 524288 * 32767 / 4096 = 4.19e6  <<  2**31

So `ovf_o` and the saturating branch in msa_tile.sv are DEAD CODE at the tested
configuration. The shipped 62-vector suite therefore cannot fail on a broken
saturator. That is exactly the class of defect the project's own 02_CLAIMS.md
records as D4 ("checks that cannot fail").

This script builds a configuration where overflow IS reachable (K=16384, which
the model's i32 wrap would hit) and checks the reference model's saturation and
flag behaviour there. It does not modify the RTL; it establishes what the RTL
must be re-verified against when a deeper-bitline shape is built.

Run: <py> audit/exercise_saturation.py --out data/saturation_check.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "NORN_NEXT_COPY" / "verification" / "model"))
from msa_ref import Tile, saturate, round_shift  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/saturation_check.json")
    args = ap.parse_args()

    # K large enough that max|acc|*scale/4096 exceeds int32
    K = 32768
    B, M, NL = 5, 8, 32
    levels = [127] * NL          # all-max codebook maximises |acc|
    t = Tile(B=B, K=K, M=M)
    t.set_levels(levels)
    t.set_scale(32767)           # near max Q4.12 scale
    act = [-128] * K
    idx = [[0] * K for _ in range(M)]

    out, ovf = t.step(act, idx)
    acc = K * (-128) * 127       # exact
    wide = acc * 32767
    shifted = round_shift(wide)
    sat, should_ovf = saturate(shifted, 32)

    print(f"K={K} B={B} scale=32767 act=-128 level=127")
    print(f"  exact acc       : {acc:,}")
    print(f"  acc*scale       : {wide:,}")
    print(f"  >>12            : {shifted:,}")
    print(f"  int32 range     : ±2,147,483,647")
    print(f"  saturating to   : {sat:,}   overflow={should_ovf}")
    print(f"  model returned  : {out[0]:,}   flag={ovf}")
    print()

    ok = (out[0] == sat) and (bool(ovf) == bool(should_ovf)) and should_ovf
    print(f"RESULT: {'PASS' if ok else 'FAIL'} -- saturation {'reached and correct' if ok else 'MISMATCH'}")
    print()
    print("What this proves:")
    print("  * the saturation branch is reachable and correct in the MODEL at K=32768")
    print("  * it is UNREACHABLE at the shipped K=32, so the shipped suite")
    print("    cannot detect a broken saturator in RTL")
    print()
    print("What this does NOT prove:")
    print("  * that the RTL saturator is correct -- msa_tile.sv was not simulated")
    print("    at K=16384 (it would need K*M*B bits of index port = 65536*5*8 bit,")
    print("    which exceeds what Verilator parses comfortably). This is a")
    print("    model-level result, tagged SIMULATED.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "provenance": "SIMULATED (model level; RTL not exercised at this K)",
        "config": {"K": K, "B": B, "M": M, "scale_q12": 32767,
                   "act": -128, "level": 127},
        "exact_acc": acc, "acc_times_scale": wide, "shifted": shifted,
        "saturated": sat, "model_output": out[0], "model_flag": bool(ovf),
        "overflow_expected": bool(should_ovf), "pass": bool(ok),
        "implication": "saturation unreachable at K=32; shipped vectors cannot "
                       "detect a broken saturator; RTL saturation unverified",
    }, indent=2) + "\n")
    print(f"\nwrote {args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
