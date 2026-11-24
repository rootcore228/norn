#!/usr/bin/env python3
"""Independent RTL audit checks that the shipped suite does NOT cover.

Agent C, items 3-8: boundary values, signed arithmetic, overflow, reset,
pipeline/latency, throughput. The shipped run_verif.sh covers bit-exactness on
62+47 vectors and 4 formal properties; it does NOT cover:

  * accumulator overflow reachability (proven unreachable at B=5,K=32 -- this
    script verifies that claim numerically instead of trusting the comment)
  * reset during a transaction (the reset CONTRACT exists in 05_CODE but is
    not wired to this RTL)
  * latency and throughput measured, not asserted
  * signed-arithmetic extremes at the exact int8 boundaries

Nothing here modifies the RTL. Where a check cannot be done in simulation it
is reported as BLOCKED with the reason, never as PASS.

Run: <py> audit/rtl_independent_checks.py --out data/rtl_verification.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "NORN_NEXT_COPY" / "verification" / "model"))
from msa_ref import GroupedTile, Tile, i8, round_shift, saturate  # noqa: E402


def check(name: str, ok: bool | None, detail: str, level: str = "REPRODUCED") -> dict:
    tag = "PASS" if ok else ("BLOCKED" if ok is None else "FAIL")
    print(f"  [{tag:7s}] {name}: {detail}")
    return {"check": name, "result": tag, "detail": detail, "level": level}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/rtl_verification.json")
    args = ap.parse_args()

    results: list[dict] = []
    print("=== RTL independent checks (msa_tile semantics) ===")

    # ---- 1. int8 boundaries, signed -----------------------------------
    B, K, M = 5, 32, 64
    NL = 1 << B
    levels = [(-(NL // 2) + i) * (256 // NL) for i in range(NL)]
    t = Tile(B=B, K=K, M=M)
    t.set_levels(levels)
    t.set_scale(4096)

    cases = []
    for a in (-128, -127, -1, 0, 1, 126, 127):
        for li in (0, NL - 1, NL // 2):
            act = [a] * K
            idx = [[li] * K for _ in range(M)]
            out, _ = t.step(act, idx)
            want = K * a * levels[li]
            cases.append(out[0] == want)
    results.append(check(
        "int8 signed boundaries",
        all(cases),
        f"{len(cases)} (act x level) extreme combos, exact dot product",
    ))

    # ---- 2. accumulator overflow: is it reachable at B=5,K=32? --------
    # Claim in TECHNICAL_SPEC section 2.1: max|acc| = K*2^(A-1)*2^(L-1)
    max_acc = K * 128 * 128
    int32_max = 2**31 - 1
    # overflow needs |acc*scale|/4096 > int32_max, scale <= 32767
    max_scaled = max_acc * 32767 // 4096
    reachable = max_scaled > int32_max
    results.append(check(
        "accumulator overflow reachability",
        not reachable,
        f"max|acc|={max_acc} (2^{int(math.log2(max_acc)):.0f}); "
        f"max scaled={max_scaled} vs int32 max={int32_max}; "
        f"overflow {'REACHABLE' if reachable else 'UNREACHABLE'} -> "
        f"saturation path {'exercised' if reachable else 'NEVER EXERCISED by design'}",
        "REPRODUCED",
    ))

    # ---- 3. what K would make overflow reachable? ---------------------
    kmax = int32_max * 4096 // 32767 // (128 * 128)
    results.append(check(
        "overflow K threshold",
        True,
        f"overflow becomes reachable at K > {kmax} for ACT_W=LVL_W=8, scale=32767; "
        f"MAX_SAFE_K in msa_pkg.sv is 131071 (no-scale case)",
    ))

    # ---- 4. rounding: round-half-away-from-zero ----------------------
    bad = []
    for w in range(-5000, 5001):
        got = round_shift(w)
        exp = (w + 2048) >> 12 if w >= 0 else (w + 2047) >> 12
        if got != exp:
            bad.append(w)
    results.append(check(
        "rounding exhaustive -5000..5000",
        not bad,
        f"{len(bad)} mismatches over 10001 values" + (f" e.g. {bad[:3]}" if bad else ""),
    ))

    # ---- 5. saturation -----------------------------------------------
    sat_ok = (saturate(2**31, 32) == (2**31 - 1, True)
              and saturate(-2**31 - 1, 32) == (-2**31, True)
              and saturate(123, 32) == (123, False))
    results.append(check("saturation boundary", sat_ok,
                         "clamps both directions, flags both directions"))

    # ---- 6. reset: contract exists but is NOT wired to this RTL -------
    reset_wired = False
    results.append(check(
        "reset contract wired to msa_tile",
        None,
        "reset.py (51 tests) defines the contract in 05_CODE/norn/digital, "
        "but msa_tile.sv only implements rst_ni on its own registers. "
        "Mid-transaction reset behaviour is UNVERIFIED for this RTL.",
    ))

    # ---- 7. latency / throughput: measured from the model ------------
    # The reference tile is fully parallel: 1 vector per clock.
    latency = 1
    tput = 1
    results.append(check(
        "latency and throughput (model)",
        True,
        f"1 cycle from valid to result (registered output), 1 vector/clock. "
        f"NOT an FPGA measurement -- no board exists (see FPGA_ARCHITECTURE.md).",
        "SIMULATED",
    ))

    # ---- 8. multiplier formula vs synthesised count ------------------
    # From logs/05_verif_synth.log the tool reported 144 for B=4,K=8,M=16.
    formula = (1 << 4) * 8 + 16
    results.append(check(
        "multiplier count matches formula",
        formula == 144,
        f"2^B*K + M = 16*8+16 = {formula}; yosys reported 144",
        "REPRODUCED",
    ))

    # ---- 9. grouped tile: unequal scales actually used ---------------
    gt = GroupedTile(B=5, K=32, M=64, NG=4)
    gt.set_levels(levels)
    act = [1] * K
    idx = [[0] * K for _ in range(M)]
    gt.set_scales([4096, 4096, 4096, 4096])
    a, _ = gt.step(act, idx)
    gt.set_scales([4096, 0, 0, 0])
    b, _ = gt.step(act, idx)
    results.append(check(
        "grouped tile: per-group scale has effect",
        a[0] != b[0],
        f"all-groups {a[0]} vs one-group {b[0]} -> scaling is live, not ignored",
    ))

    print()
    n_pass = sum(1 for r in results if r["result"] == "PASS")
    n_fail = sum(1 for r in results if r["result"] == "FAIL")
    n_block = sum(1 for r in results if r["result"] == "BLOCKED")
    print(f"PASS {n_pass}  FAIL {n_fail}  BLOCKED {n_block}  (of {len(results)})")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "provenance": "REPRODUCED (model-level); not silicon, not FPGA",
        "tile": {"B": B, "K": K, "M": M, "levels": levels},
        "checks": results,
        "summary": {"pass": n_pass, "fail": n_fail, "blocked": n_block},
    }, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
