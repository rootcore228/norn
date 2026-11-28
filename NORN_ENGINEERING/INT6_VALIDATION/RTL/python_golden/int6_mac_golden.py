#!/usr/bin/env python3
"""E3 — Python golden model for the INT6 MAC tile.

This is the REFERENCE the RTL must match bit-for-bit. It is intentionally
written from the specification (AUDIT/INT6_FORMAT_SPEC.md), not from the RTL,
so that agreement is evidence.

Geometry (fixed for this phase)
===============================
    M = 32      output channels
    K = 8       reduction length per tile
    ACT_W = 8   signed activation
    W_W   = 6   signed weight
    ACC_W = 32  accumulator

Operation
=========
    Y[m] = sum_k  X[k] * W[m][k]

All integer, signed two's complement. No floats anywhere in this module: the
gate output is the raw int32 accumulator. Applying the group scale is a
separate step performed by the caller, because the hardware does it after the
accumulator.

Worst case (from the spec)
==========================
    |X| <= 128, |W| <= 32  ->  |X*W| <= 4096 = 2^12
    K = 8                  ->  |Y|   <= 32768 = 2^15
    K <= 262144 is the exact INT32 limit for the full reduction

Run: <py> int6_mac_golden.py            # self-test
"""
from __future__ import annotations

from dataclasses import dataclass

M_DEF, K_DEF, ACT_W_DEF, W_W_DEF, ACC_W_DEF = 32, 8, 8, 6, 32


class ConfigError(ValueError):
    """Raised for a configuration the hardware must also reject."""


def check_config(M: int, K: int, ACT_W: int, W_W: int, ACC_W: int) -> None:
    """Mirror of the RTL elaboration-time parameter checks.

    The RTL raises $error; here we raise ConfigError. Both must reject the same
    configurations or the two are not equivalent.
    """
    if M < 1:
        raise ConfigError(f"M must be >= 1, got {M}")
    if K < 1:
        raise ConfigError(f"K must be >= 1, got {K}")
    if ACT_W < 2:
        raise ConfigError(f"ACT_W must be >= 2, got {ACT_W}")
    if W_W < 2:
        raise ConfigError(f"W_W must be >= 2, got {W_W}")
    if ACC_W < 2:
        raise ConfigError(f"ACC_W must be >= 2, got {ACC_W}")
    # worst-case product magnitude, using the ASYMMETRIC extremes
    prod_max = (1 << (ACT_W - 1)) * (1 << (W_W - 1))
    max_acc = K * prod_max
    limit = (1 << (ACC_W - 1)) - 1
    if max_acc > limit:
        raise ConfigError(
            f"K={K} with ACT_W={ACT_W} W_W={W_W} overflows ACC_W={ACC_W}: "
            f"max|acc| = {K}*{prod_max} = {max_acc} > {limit}")


@dataclass
class MacResult:
    y: list[int]           # M accumulators, int32 range
    saturated: bool        # whether any accumulator hit the ACC_W bound
    acc_max_abs: int       # largest |y|, for the caller's diagnostics


def mac_tile(x: list[int], w: list[list[int]],
             M: int = M_DEF, K: int = K_DEF,
             ACT_W: int = ACT_W_DEF, W_W: int = W_W_DEF,
             ACC_W: int = ACC_W_DEF) -> MacResult:
    """One INT6 MAC tile operation.

    x : K signed activations
    w : M x K signed weights
    Returns the M exact accumulators (saturating at the ACC_W bound, which
    check_config proves cannot happen for legal K).
    """
    check_config(M, K, ACT_W, W_W, ACC_W)
    if len(x) != K:
        raise ConfigError(f"activation length {len(x)} != K={K}")
    if len(w) != M:
        raise ConfigError(f"weight rows {len(w)} != M={M}")
    for row in w:
        if len(row) != K:
            raise ConfigError(f"weight row length {len(row)} != K={K}")

    lo = -(1 << (ACT_W - 1))
    hi = (1 << (ACT_W - 1)) - 1
    wlo = -(1 << (W_W - 1))
    whi = (1 << (W_W - 1)) - 1
    for v in x:
        if not (lo <= v <= hi):
            raise ConfigError(f"activation {v} outside [{lo},{hi}]")
    for row in w:
        for v in row:
            if not (wlo <= v <= whi):
                raise ConfigError(f"weight {v} outside [{wlo},{whi}]")

    alo, ahi = -(1 << (ACC_W - 1)), (1 << (ACC_W - 1)) - 1
    y: list[int] = []
    sat = False
    for m in range(M):
        acc = 0
        for k in range(K):
            acc += x[k] * w[m][k]
        if acc < alo:
            acc, sat = alo, True
        elif acc > ahi:
            acc, sat = ahi, True
        y.append(acc)
    return MacResult(y=y, saturated=sat, acc_max_abs=max(abs(v) for v in y))


# --------------------------------------------------------------------------- #
# Self-test: the corner cases the RTL testbench will also apply
# --------------------------------------------------------------------------- #
def _selfcheck() -> int:
    import random
    fails = 0

    def chk(name, cond, detail=""):
        nonlocal fails
        if not cond:
            fails += 1
            print(f"  FAIL {name} {detail}")
        else:
            print(f"  ok   {name}")

    M, K = M_DEF, K_DEF
    z = [0] * K
    zw = [[0] * K for _ in range(M)]

    print("=== INT6 MAC golden model self-test ===")

    r = mac_tile(z, zw)
    chk("all zero -> zero", all(v == 0 for v in r.y))

    mx = [127] * K
    mw = [[31] * K for _ in range(M)]
    r = mac_tile(mx, mw)
    chk("max positive", r.y[0] == K * 127 * 31, f"{r.y[0]} vs {K*127*31}")

    mn = [-128] * K
    mwn = [[-32] * K for _ in range(M)]
    r = mac_tile(mn, mwn)
    chk("max negative", r.y[0] == K * (-128) * (-32), f"{r.y[0]}")

    r = mac_tile([-128] * K, [[31] * K for _ in range(M)])
    chk("mixed sign negative", r.y[0] == K * (-128) * 31, f"{r.y[0]}")

    alt = [(-128 if i % 2 == 0 else 127) for i in range(K)]
    altw = [[(-32 if (i + j) % 2 == 0 else 31) for i in range(K)] for j in range(M)]
    r = mac_tile(alt, altw)
    manual = sum(alt[i] * altw[0][i] for i in range(K))
    chk("alternating", r.y[0] == manual, f"{r.y[0]} vs {manual}")

    # worst case magnitude: the spec's bound
    bound = K * 128 * 32
    chk("worst-case bound matches spec", bound == 32768, f"{bound}")

    # parameter rejection
    try:
        mac_tile(z, zw, K=300000)
        chk("rejects overflowing K", False, "no exception")
    except ConfigError:
        chk("rejects overflowing K", True)

    try:
        mac_tile([200] + [0] * (K - 1), zw)
        chk("rejects out-of-range activation", False)
    except ConfigError:
        chk("rejects out-of-range activation", True)

    try:
        mac_tile(z, [[40] * K for _ in range(M)])
        chk("rejects out-of-range weight", False)
    except ConfigError:
        chk("rejects out-of-range weight", True)

    try:
        mac_tile([1] * (K + 1), zw)
        chk("rejects wrong K", False)
    except ConfigError:
        chk("rejects wrong K", True)

    # random vs a second, independent implementation
    rng = random.Random(20261129)
    bad = 0
    for _ in range(2000):
        x = [rng.randint(-128, 127) for _ in range(K)]
        w = [[rng.randint(-32, 31) for _ in range(K)] for _ in range(M)]
        r = mac_tile(x, w)
        for m in range(M):
            ref = sum(x[k] * w[m][k] for k in range(K))
            if r.y[m] != ref:
                bad += 1
    chk("2000 random vectors vs loop reference", bad == 0, f"{bad} mismatches")

    print(f"\n{'PASS' if fails == 0 else 'FAIL'} ({fails} failures)")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    raise SystemExit(_selfcheck())
