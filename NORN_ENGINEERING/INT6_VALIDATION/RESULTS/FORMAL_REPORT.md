# Formal Verification Report — INT6 MAC

**Date:** 2026-11-29. **L3** — SymbiYosys 0.61 + Yosys 0.62 + yices, bounded
model checking, depth 20.

---

## 1. Properties

| id | property | statement |
|---|---|---|
| **P1** | no spurious overflow | with `SCALE_FMT=0` the sticky `ovf_o` never asserts, for any input |
| **P2** | latency is one cycle | `result_valid_o` asserts exactly one cycle after `act_valid_i` |
| **P3** | zero in, zero out | all-zero activations produce exactly zero on every channel |
| **P4** | **lane-0 product is a multiplication** | `result[0] == act0·21 + act1·(−13)`, with the expectation computed by **shift-and-add, not by a multiplier** |

Instantiated at `M=4, K=2` so the SMT solver closes. Reset and weight loading
are generated internally from counters, because a free `rst_ni` makes BMC start
from an unconstrained state and every property fails with a meaningless trace.

## 2. Result

```
$ sby -f int6_mac.sby
SBY [int6_mac] engine_0: Status returned by engine: pass
SBY [int6_mac] DONE (PASS, rc=0)
```

## 3. Proving the proof is not vacuous — this took three attempts

A formal run that passes is worthless until it is shown it can fail. **Two
earlier versions of this harness were vacuous and were caught here.**

### Attempt 1 — harness could not fail at all

A deliberately false assertion (`assert(1'b0)` at a fixed cycle) **passed**.

Cause: `depth 12` with reset at cycle 3 and 8 weight loads meant `dp_en` first
asserts at cycle 11, and the registered result appears at cycle 12 — outside the
window. Nothing was ever evaluated.

Fix: `depth 20`.

### Attempt 2 — P4 could not catch a broken multiplier

Mutation `prod = as * wt` → `prod = as | wt` **passed**.

Cause: P4's expectation was itself built with `*`, so both sides changed
together. A property that recomputes the DUT's own expression proves nothing.

Fix: the expectation is now **shift-and-add**:

```verilog
expect0 = (a0<<<4) + (a0<<<2) + a0          // a0 * 21
        - ((a1<<<3) + (a1<<<2) + a1);        // a1 * 13
```

### Attempt 3 — now it fails when it should

| mutation | expected | observed |
|---|---|---|
| deliberately false assertion at cycle 16 | FAIL | **FAIL at step 17** |
| `prod = as * wt` → `as \| wt` | FAIL | **FAIL at step 13, P4** |
| `result_o = result_q` → `result_q ^ all-ones` | FAIL | **FAIL at step 13, P4** |
| unmutated RTL | PASS | **PASS** |

**The formal harness has teeth.** All RTL was restored and verified
byte-identical after each mutation.

## 4. What is proven and what is not

**Proven (bounded, depth 20, M=4/K=2):**
- the datapath multiplies rather than performing some other binary function
- zero propagates correctly
- no spurious overflow is flagged on the raw path
- the output register is exactly one cycle behind the input valid

**NOT proven:**
- arithmetic equivalence with the Python model across the full 32×8 tile and
  all 2^64 activation inputs. That is what the 10,072-vector testbench is for;
  a full formal proof of a 256-multiplier array is out of reach for the
  available solvers at any useful depth.
- the Q4.12 scale stage (only its saturation flag is covered, by the `ACC_W=18`
  testbench).
- anything unbounded. This is BMC, not an induction proof.

## 5. Files

`FORMAL/int6_mac_props.sv`, `FORMAL/work/int6_mac.sby`,
`FORMAL/int6_mac/engine_0/logfile.txt`.
