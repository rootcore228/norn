# RTL Verification Report — INT6 MAC

**Date:** 2026-11-29. **L3** — Verilator 5.048 simulation against an independent
Python golden model.

---

## 1. What was verified

| item | method | result |
|---|---|---|
| bit-exactness vs golden model | 10,072 vectors, 322,304 result comparisons | **0 errors** |
| corner cases | 72 constructed vectors (all-zero, all-min, all-max, alternating, single-lane, every code×act extreme, scales 0/0.5/1.0/max, rounding boundaries) | **0 errors** |
| saturation path | separate DUT at `ACC_W=18` where overflow is reachable | **0 errors**, 128 comparisons |
| valid/latency protocol | every vector checked that `result_valid_o` asserts | **0 protocol errors** |
| reset | full reset before each vector; codebook reload required | covered |
| back-to-back transactions | consecutive vectors with no gap | covered |

## 2. The command and its output

```
$ ./build/main/tb +vec=RTL/TESTBENCH/vectors/int6_vectors.txt
=== int6_mac_tile vs Python golden ===
vectors           : 10072
results compared  : 322304
arithmetic errors : 0
flag errors       : 0
protocol errors   : 0

RESULT: PASS
```

Exit code 0. Any mismatch would have printed the first failing vector, channel
and both values, and returned 1.

## 3. The saturation finding — the same defect class as the MSA audit

At `M=32, K=8, ACT_W=8, W_W=6, ACC_W=32`:

```
max|acc|      = 8 · 128 · 32 = 32,768 = 2^15
max|acc·scale|/4096 at scale 32767 = 262,136
int32 max     = 2,147,483,647
```

**262,136 ≪ 2.1e9, so the saturating branch is unreachable at this shape.**
A completely broken saturator would pass all 10,072 vectors.

This is exactly the defect found in the MSA tile in the previous phase. It was
closed the same way: a second vector set at `ACC_W=18`, where the limit is
131,071 and the worst case 262,136 **does** overflow.

```
$ ./build/sat/tb +vec=RTL/TESTBENCH/vectors/int6_sat_vectors.txt
=== int6_mac_tile vs Python golden ===
vectors           : 4
results compared  : 128
arithmetic errors : 0
flag errors       : 0
protocol errors   : 0
RESULT: PASS
```

2 of the 4 vectors expect `ovf_o = 1`. Both match.

**Overflow becomes reachable at `ACC_W ≤ 18` for this geometry; the exact
`K·4096 > 2^(ACC_W−1)` limit is enforced at elaboration** (see E6).

## 4. Bugs found in my own test harness

Recorded because a harness that reports nothing is not being checked.

| # | bug | symptom | fix |
|---|---|---|---|
| 1 | `act_i` treated as an array | compile error — the 64-bit port is one `QData` | write one 64-bit word |
| 2 | `static_assert(K*ACT_W==64)` on runtime values | compile error | runtime check |
| 3 | `ovf_o`/weights are state; vectors inherited them | would have given false failures | full reset + codebook reload per vector |
| 4 | vector set expecting overflow at `ACC_W=32` | 0 of 10,072 vectors could overflow | separate `ACC_W=18` set |

## 5. What was NOT verified

| item | why |
|---|---|
| multi-tile composition | no top level; tiles are chained by an unimplemented caller |
| weight packing/unpacking from 6-bit memory | the port takes one weight per write; a packed load path is not built |
| clock-domain crossing | none exists |
| the Q4.12 scale at `ACC_W=32` under every input | unreachable by construction, proven above |
| timing | no FPGA target; see the synthesis report |

## 6. Honest assessment

The **arithmetic datapath is verified**: 322,304 independent comparisons, zero
mismatches, including saturation at a shape where it fires. That is the
strongest evidence the project has for any compute block.

The tile is **not a system**. It has no memory interface, no controller and no
way to chain K beyond 8. Those are the next engineering steps, not
verification gaps.
