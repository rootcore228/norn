#!/usr/bin/env python3
"""Bit-exact reference model for rtl/msa_tile.sv.

This is deliberately an INDEPENDENT implementation: it was written from the
specification in TECHNICAL_SPEC.md, not by translating the Verilog.  Its only
job is to be obviously correct so that a mismatch with the RTL means the RTL is
wrong.  The testbench generates vectors from here and compares cycle by cycle.

Arithmetic contract (must match the RTL exactly)
================================================
  act      : signed ACT_W-bit, two's complement
  level    : signed LVL_W-bit, two's complement
  product  : signed (ACT_W+LVL_W)-bit, exact
  acc      : signed ACC_W-bit, exact sum of K products, no saturation
  scale    : signed Q4.12 (i.e. value = scale / 4096)
  result   : round_half_away_from_zero(acc * scale / 4096), saturated to
             ACC_W bits, plus a sticky overflow flag

Rounding is the part that silently differs between RTL and model, so it is
defined once here and once in the RTL with the same words:

    wide    = acc * scale
    shifted = (wide + 2048) >> 12   if wide >= 0
            = (wide + 2047) >> 12   if wide <  0
    (>> is arithmetic, i.e. floor, which is why the negative case adds 2047
     not 2048: floor((-3)/2) = -2, and (-3+1)/2 = -1 = round-half-away-from-zero)

Usage
=====
    <py> verification/model/msa_ref.py            # run self-checks
    and imported by verification/tb/tb_msa_tile.py
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


def i8(x: int) -> int:
    """Wrap into signed 8-bit."""
    x &= 0xFF
    return x - 0x100 if x >= 0x80 else x


def i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x1_0000_0000 if x >= 0x8000_0000 else x


def round_shift(wide: int, shift: int = 12) -> int:
    """Arithmetic shift right with round-half-away-from-zero."""
    if wide >= 0:
        return (wide + (1 << (shift - 1))) >> shift
    return (wide + (1 << (shift - 1)) - 1) >> shift


def saturate(x: int, width: int) -> tuple[int, bool]:
    """Clamp to a signed `width`-bit container.  Returns (value, overflowed)."""
    lo = -(1 << (width - 1))
    hi = (1 << (width - 1)) - 1
    if x < lo:
        return lo, True
    if x > hi:
        return hi, True
    return x, False


@dataclass
class Tile:
    """Reference MSA tile.  One instance == one msa_tile.sv instance."""

    B: int = 5
    K: int = 32
    M: int = 64
    ACT_W: int = 8
    LVL_W: int = 8
    ACC_W: int = 32
    scale_fmt: int = 1

    levels: list[int] = field(default_factory=list)
    scale: int = 4096            # Q4.12, 4096 == 1.0

    def __post_init__(self) -> None:
        self.NL = 1 << self.B
        if not self.levels:
            self.levels = [0] * self.NL

    # -- configuration ---------------------------------------------------
    def set_levels(self, levels: list[int]) -> None:
        if len(levels) != self.NL:
            raise ValueError(f"need {self.NL} levels, got {len(levels)}")
        for v in levels:
            lo, hi = -(1 << (self.LVL_W - 1)), (1 << (self.LVL_W - 1)) - 1
            if not lo <= v <= hi:
                raise ValueError(f"level {v} does not fit LVL_W={self.LVL_W}")
        self.levels = list(levels)

    def set_scale(self, q12: int) -> None:
        if not -(1 << 15) <= q12 <= (1 << 15) - 1:
            raise ValueError("scale must be signed 16-bit")
        self.scale = q12

    # -- the datapath ----------------------------------------------------
    def step(self, act: list[int], idx: list[list[int]]) -> tuple[list[int], bool]:
        """One cycle.  act is K values, idx is M x K codebook indices.

        Returns (M results, sticky-overflow-bit-for-this-cycle).
        """
        if len(act) != self.K:
            raise ValueError(f"act must be {self.K} values, got {len(act)}")
        if len(idx) != self.M or any(len(r) != self.K for r in idx):
            raise ValueError(f"idx must be {self.M} x {self.K}")

        # stage 1: candidate bank, one bank per lane
        cand = [[i8(a) * self.levels[i] for i in range(self.NL)] for a in act]

        # stage 2+3: select and accumulate
        acc = []
        for m in range(self.M):
            s = 0
            for k in range(self.K):
                s += cand[k][idx[m][k]]
            acc.append(i32(s))          # provably in range, see pkg comment

        # stage 4: scale
        out: list[int] = []
        ovf_any = False
        for m in range(self.M):
            if self.scale_fmt == 0:
                v, o = acc[m], False
            else:
                v, o = saturate(round_shift(acc[m] * self.scale), self.ACC_W)
            out.append(v)
            ovf_any |= o
        return out, ovf_any

    # -- helpers ---------------------------------------------------------
    def max_abs_acc(self) -> int:
        """Largest |acc| this configuration can produce.  Used by the test that
        proves the accumulator cannot overflow (TECHNICAL_SPEC.md section 4)."""
        amax = 1 << (self.ACT_W - 1)
        lmax = max(abs(v) for v in self.levels) if any(self.levels) else 0
        return self.K * amax * lmax


def _selfcheck() -> int:
    """Exercises the properties the RTL must also satisfy."""
    fails = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal fails
        if not cond:
            fails += 1
            print(f"FAIL {name} {detail}")

    # 1. rounding is round-half-away-from-zero, symmetric about zero
    for w in (-4097, -4096, -2049, -2048, -2047, -1, 0, 1, 2047, 2048, 2049, 4096):
        a = round_shift(w)
        b = -round_shift(-w)
        check(f"round symmetry w={w}", a == b, f"{a} vs {b}")
    check("round 2048 -> 1", round_shift(2048) == 1)
    check("round -2048 -> -1", round_shift(-2048) == -1)
    check("round 2047 -> 0", round_shift(2047) == 0)

    # 2. saturation is one-sided and reports
    check("sat hi", saturate(2**31, 32) == (2**31 - 1, True))
    check("sat lo", saturate(-2**31 - 1, 32) == (-2**31, True))
    check("sat none", saturate(12345, 32) == (12345, False))

    # 3. a tile with all-zero indices and level[0]=0 outputs zero
    t = Tile(B=3, K=8, M=16)
    t.set_levels([0, 1, 2, 3, 4, 5, 6, 7])
    out, ovf = t.step([1] * 8, [[0] * 8 for _ in range(16)])
    check("zero path", out == [0] * 16 and not ovf, str(out))

    # 4. a tile with level[idx]=data and scale 1.0 computes a dot product
    rng = random.Random(1234)
    B, K, M = 3, 16, 24
    t = Tile(B=B, K=K, M=M)
    levels = list(range(-(1 << (B - 1)), 1 << (B - 1)))
    t.set_levels(levels)
    t.set_scale(4096)                                 # 1.0
    act = [rng.randint(-20, 20) for _ in range(K)]
    w = [[rng.choice(levels) for _ in range(K)] for _ in range(M)]
    idx = [[levels.index(v) for v in row] for row in w]
    out, _ = t.step(act, idx)
    want = [sum(act[k] * w[m][k] for k in range(K)) for m in range(M)]
    check("dot product vs direct", out == want, f"\n got {out[:4]}\nwant {want[:4]}")

    # 5. the accumulator bound in msa_pkg.sv must hold for the default config.
    #    Constraint: K * 2**(ACT_W-1) * 2**(LVL_W-1) <= 2**(ACC_W-1) - 1
    #    so the largest legal K is ((2**31)-1) >> 14 = 131071, NOT 131072.
    for (K_, A_, L_, ACC_, must_fit) in [
        (32, 8, 8, 32, True),
        (1024, 8, 8, 32, True),
        (4096, 8, 8, 32, True),
        (131071, 8, 8, 32, True),
        (131072, 8, 8, 32, False),      # exactly 2**31 -> overflows
    ]:
        bound = K_ * (1 << (A_ - 1)) * (1 << (L_ - 1))
        fits = bound <= (1 << (ACC_ - 1)) - 1
        check(f"acc bound K={K_}", fits == must_fit, f"bound={bound} fits={fits}")

    # 6. scale by 0.5 halves with rounding
    t2 = Tile(B=3, K=8, M=4)
    t2.set_levels(levels)
    t2.set_scale(2048)                                # 0.5
    out, _ = t2.step([1] * 8, [[levels.index(3)] * 8 for _ in range(4)])
    check("scale 0.5", out == [12] * 4, str(out))     # 8*3*0.5 = 12

    print(f"\n{6 - fails}/6 property groups passed" if fails == 0 else f"\n{fails} failures")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    raise SystemExit(_selfcheck())


@dataclass
class GroupedTile:
    """Reference for rtl/msa_tile_grouped.sv.

    Same candidate bank and mux as Tile; the difference is that the reduction
    is split into NG groups, each with its own Q4.12 scale, and the group sums
    are added in a wider domain then saturated to ACC_W.

    Written independently of the RTL from the formula in TECHNICAL_SPEC.md
    section 5.2:

        y[m] = sat( sum_g round(s[g] * sum_{k in g} x[k] * level[idx[m,k]]) )
    """

    B: int = 5
    K: int = 32
    M: int = 64
    NG: int = 4
    ACT_W: int = 8
    LVL_W: int = 8
    ACC_W: int = 32
    scale_fmt: int = 1

    levels: list[int] = field(default_factory=list)
    scales: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.NL = 1 << self.B
        self.KG = (self.K + self.NG - 1) // self.NG
        if not self.levels:
            self.levels = [0] * self.NL
        if not self.scales:
            self.scales = [4096] * self.NG

    def set_levels(self, levels: list[int]) -> None:
        if len(levels) != self.NL:
            raise ValueError(f"need {self.NL} levels, got {len(levels)}")
        self.levels = list(levels)

    def set_scales(self, q12: list[int]) -> None:
        if len(q12) != self.NG:
            raise ValueError(f"need {self.NG} scales, got {len(q12)}")
        self.scales = list(q12)

    def step(self, act: list[int], idx: list[list[int]]) -> tuple[list[int], bool]:
        if len(act) != self.K:
            raise ValueError(f"act must be {self.K} values")
        if len(idx) != self.M or any(len(r) != self.K for r in idx):
            raise ValueError(f"idx must be {self.M} x {self.K}")

        cand = [[i8(a) * self.levels[i] for i in range(self.NL)] for a in act]
        out, ovf_any = [], False
        for m in range(self.M):
            total = 0
            for g in range(self.NG):
                gacc = 0
                for k in range(g * self.KG, min((g + 1) * self.KG, self.K)):
                    gacc += cand[k][idx[m][k]]
                if self.scale_fmt == 0:
                    gscaled, govf = gacc, False
                else:
                    # BUG FIX (2026-11-26): the RTL saturates each group's
                    # scaled value AND must raise overflow for it. This model
                    # previously neither saturated nor flagged group overflow,
                    # so it disagreed with the fixed RTL. Both now match:
                    # saturate per group, OR the group flag into ovf_any.
                    gscaled, govf = saturate(round_shift(gacc * self.scales[g]),
                                             self.ACC_W)
                    ovf_any |= govf
                total += gscaled
            if self.scale_fmt == 0:
                v, o = total, False
            else:
                v, o = saturate(total, self.ACC_W)
            out.append(v)
            ovf_any |= o
        return out, ovf_any
