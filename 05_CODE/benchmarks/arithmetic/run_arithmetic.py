"""Arithmetic benchmarks: integer MAC throughput and accumulator width.

Both are measurable *today* because they rest only on `norn.core.fixedpoint`
and numpy.  They answer two questions the energy report depends on:

* How fast can the host actually evaluate the integer MAC kernel that the
  digital backend is specified to use?  (This is host wall-clock, not modelled
  hardware time; the harness fingerprint says so.)
* Is the claimed accumulator-width formula actually sufficient, and how much
  slack does it carry?  An over-provisioned accumulator costs area and energy in
  a real chip; an under-provisioned one corrupts results.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from norn.core.energy import dram_read_energy, mac_energy, sram_read_energy
from norn.core.fixedpoint import accumulate_int


def _time_reps(fn, reps: int, repeat: int = 3) -> float:
    """Best-of-`repeat` wall-clock seconds for performing `fn` `reps` times."""
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        for _i in range(reps):
            fn()
        best = min(best, time.perf_counter() - t0)
    return best


# --------------------------------------------------------------------------- #
# MAC throughput
# --------------------------------------------------------------------------- #
def mac_throughput(*, seed: int = 20261113, quick: bool = False, **_: Any) -> dict[str, Any]:
    """Measure host integer-MAC throughput, and price the same work with the
    Horowitz table so the energy model can be sanity-checked against time.

    The comparison that matters is *energy per MAC* (model) vs *time per MAC*
    (host).  We never convert host time to energy (no power meter); we report
    them side by side and let the reader see the separation.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0xA41]))
    ks = [64, 256, 1024] if quick else [64, 256, 1024, 4096]
    batches = [1, 8] if quick else [1, 8, 32]
    rows: list[dict[str, Any]] = []

    for bits in (4, 8):
        qmax = (1 << (bits - 1)) - 1
        for K in ks:
            for B in batches:
                x = rng.integers(-qmax, qmax + 1, size=(B, K), dtype=np.int32)
                w = rng.integers(-qmax, qmax + 1, size=(B, K), dtype=np.int32)
                # Choose a repetition count that keeps each measured cell ~1 ms so
                # the timer resolution (~ns) is irrelevant but the whole sweep stays quick.
                reps = max(1, int(1e5 // (B * K)))
                t = _time_reps(lambda: accumulate_int(x, w), reps, repeat=3)
                n_macs = B * K * reps
                rows.append(
                    {
                        "bits": bits,
                        "K": K,
                        "batch": B,
                        "reps": reps,
                        "macs": n_macs,
                        "seconds": t,
                        "host_macs_per_second": n_macs / t if t > 0 else float("inf"),
                        "host_ns_per_mac": (t / n_macs) * 1e9 if n_macs else float("inf"),
                        "model_pj_per_mac": mac_energy(bits) * 1e12,
                        "model_sram_pj_per_weight_read": sram_read_energy(bits) * 1e12,
                        "model_dram_pj_per_weight_read": dram_read_energy(bits) * 1e12,
                    }
                )

    # The headline inequality the project rests on, recomputed here so the
    # report's central claim is traceable to this run.
    ratio_4 = dram_read_energy(4) / mac_energy(4)
    ratio_8 = dram_read_energy(8) / mac_energy(8)
    return {
        "host_timing_note": "host wall-clock only; NOT modelled hardware time, NOT energy",
        "rows": rows,
        "dram_vs_mac_ratio_int4": ratio_4,
        "dram_vs_mac_ratio_int8": ratio_8,
        "sram_vs_mac_ratio_int4": sram_read_energy(4) / mac_energy(4),
        "best_host_macs_per_second": max(r["host_macs_per_second"] for r in rows),
    }


# --------------------------------------------------------------------------- #
# Accumulator width
# --------------------------------------------------------------------------- #
def _claimed_bits(w: int, a: int, K: int) -> int:
    return w + a - 2 + math.ceil(math.log2(K)) + 1


def _true_min_bits(magnitude: int) -> int:
    """Minimum two's-complement width for ``[-magnitude, +magnitude]``."""
    if magnitude <= 0:
        return 2
    return max(2, int(magnitude).bit_length() + 1)


def acc_width_sweep(*, seed: int = 20261113, quick: bool = False, **_: Any) -> dict[str, Any]:
    """Compare the claimed accumulator bit formula against the true minimum.

    For every (w_bits, a_bits, K) we compute
      worst  = K * (2^(a-1)-1) * (2^(w-1)-1)   -- achievable, see
                tests/regression/test_independent_arithmetic.py
      need   = bits required to represent [-worst, worst]
      claim  = w + a - 2 + ceil(log2 K) + 1
    and record the slack.  Positive slack is wasted silicon; negative slack is a
    correctness bug.
    """
    widths = [(4, 4), (8, 8), (4, 8)]
    ks = [16, 64, 256] if quick else [1, 2, 4, 16, 64, 256, 1024, 4096, 16384]
    rows = []
    for w, a in widths:
        qw = (1 << (w - 1)) - 1
        qa = (1 << (a - 1)) - 1
        for K in ks:
            worst = K * qw * qa
            need = _true_min_bits(worst)
            claim = _claimed_bits(w, a, K)
            rows.append(
                {
                    "w_bits": w,
                    "a_bits": a,
                    "K": K,
                    "worst_abs_acc": worst,
                    "claimed_bits": claim,
                    "true_min_bits": need,
                    "slack_bits": claim - need,
                    "sufficient": claim >= need,
                }
            )

    # Direct numerical confirmation on the two largest cases: all-max vector.
    checks = []
    for w, a in ((8, 8), (4, 8)):
        qw = (1 << (w - 1)) - 1
        qa = (1 << (a - 1)) - 1
        for K in ([256] if quick else [4096]):
            x = np.full((1, K), qa, dtype=np.int32)
            wm = np.full((1, K), qw, dtype=np.int32)
            acc = int(accumulate_int(x, wm)[0, 0])
            claim = _claimed_bits(w, a, K)
            checks.append(
                {
                    "w_bits": w,
                    "a_bits": a,
                    "K": K,
                    "measured_acc": acc,
                    "expected_acc": K * qw * qa,
                    "claimed_bits": claim,
                    "fits": -(2 ** (claim - 1)) <= acc <= 2 ** (claim - 1) - 1,
                }
            )

    slack_values = [r["slack_bits"] for r in rows]
    return {
        "formula": "acc_bits = w_bits + a_bits - 2 + ceil(log2 K) + 1",
        "rows": rows,
        "all_max_checks": checks,
        "min_slack_bits": min(slack_values),
        "max_slack_bits": max(slack_values),
        "all_sufficient": all(r["sufficient"] for r in rows),
        "note": "positive slack means the formula is safe but over-provisioned",
    }
