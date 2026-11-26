# Architecture Decision — after the critical validation

**Date:** 2026-11-26. This decision rests on `FIXED_POINT_REPORT.md`,
`MSA_VS_MAC_REPORT.md`, `QUANTIZATION_REEVALUATION.md`,
`PERFORMANCE_REPORT.md`, `FPGA_FEASIBILITY.md`.

---

## The decision

**Keep MSA, but for a different reason than the project has been arguing, and
change three things before building anything.**

The multiplier reduction that justified MSA does not help the actual product:
decode is bandwidth-bound by a factor of ~5,000× (compute ceiling 743,494 tok/s
against a 147 tok/s bandwidth limit). What MSA *does* buy is **half the weight
bytes** (5-bit index vs 8-bit value), and that is what limits decode.

## 1. The four options, scored

| option | verdict | reason |
|---|---|---|
| **A. MSA + LPDDR5X** | **RECOMMENDED, with changes** | only option whose accuracy was measured end-to-end |
| B. Conventional MAC + LPDDR5X | rejected | 2× the weight bytes for the same accuracy; decode halves |
| C. Hybrid MSA/MAC | premature | no measurement shows a workload that needs both; the differentiator is bandwidth, not compute |
| D. FPGA prototype architecture | **this is the one to build now** | measures the only unknown that can kill the design |
| E. Immutable ROM + adapter | rejected for v1 | requires a QAT ternary model; PTQ ternary measured 13,603× worse |

## 2. Why A and not B — quantified

| | MSA (5-bit index) | MAC (8-bit value) |
|---|---|---|
| weight bytes, 1.5B | **0.773 GB** | 1.15 GB |
| decode @4k | **147.7 tok/s** | 99 tok/s |
| multipliers for FFN | 156,544 | 4,359,680 |
| generic gates (measured) | 39–88× MAC | baseline |

MSA costs far more logic and returns 1.5× the decode throughput by moving half
the bytes. **At batch 1 that is the only place the win can come from.** The
multiplier saving is real but irrelevant to the product.

**Rejected because:** B's only advantage is simplicity, and the price is a
throughput halving on the one workload that matters.

## 3. The three changes required before building

### 3.1 Change the scale format (blocking)

The Q4.12 scale stage truncates every accumulator below `2048/s_q12` to zero.
With real weight scales of 0.0019–0.0054 that destroys most of the reduction
and cost **10.2× in PPL** when measured honestly.

**Required:** apply the scale once after an exact int32 accumulation (as this
experiment did to reach 1.0653), or widen to Q1.15. `TECHNICAL_SPEC.md` §2.2
must state which.

### 3.2 Specify per-token int8 activations (blocking)

Per-tensor int8 gives **4.1173** (destroyed). Per-token gives **1.0078**.
Per-channel is more accurate but **cannot be used** — it varies along the
reduction axis and cannot be factored out of an MSA tile's integer accumulation.

`TECHNICAL_SPEC.md` §2 currently says only "int8 activations".

### 3.3 State the accuracy gate honestly (decision, not fix)

INT5 g32 gives **1.0653** in the full integer path — it **misses the 1.05 gate**.
It is in the marginal band. Three options:

| option | bits/weight | ratio | memory cost |
|---|---|---|---|
| accept 1.0653 | 5.500 | 1.0653 | baseline |
| move to INT6 g64 | 6.250 | ~1.0125 (weight-only; full path unmeasured) | **+14%** |
| tighten to 1.02 | impossible at 5 bits | — | — |

**Recommendation: accept 1.0653 and re-examine the 1.05 threshold.** The 1.05
figure has never been justified by user studies; a 6.5% perplexity increase is
a product decision. If it must be 1.05, INT6 g64 is the answer and the card
needs 14% more memory.

## 4. What to build first

**One tile: `B=5, K=8, M=32` on an Artix-7 XC7A200T ($389).**

Not `K=16, M=64` as previously planned, because the select network needs **265%
of the device's LUTs** at that shape (EXP F). The smallest tile needs 87% and
still exercises the one measurement that matters: `M·K·B = 1,280 bits` of index
bandwidth per cycle, 32 GB/s at 200 MHz.

## 5. Order of work, and why

```
1. add the two new testbenches to the standing suite       (free, 1 hour)
2. fix the scale format in the spec + RTL                  (free, 2 days)
3. re-run the full fixed-point path with the fix           (free, 1 day)
4. buy the board; measure index bandwidth                  ($414, 3 weeks)
5. only then: controller, memory interface                 (after 4)
```

Steps 1–3 are free and each can still change the design. Step 4 is the first
money and the first hardware truth. Step 5 before step 4 would be building on
an unmeasured assumption — the mistake this project has made before.

## 6. What would flip this decision

| finding | would change |
|---|---|
| index bandwidth < 200 GB/s on real fabric | MSA tile shape wrong; possibly the whole datapath |
| INT6 needed for the gate | +14% memory, product price up ~10% |
| 0.12 nJ/byte wrong (measured 0.354) | power 55–67 W, needs aux power, mechanical redesign |
| a cheaper memory with >5 TB/s at <$400 | re-open the 100B question |

## 7. What is explicitly NOT decided

- ASIC node: depends on whether mask ROM is ever viable (it is not, without QAT).
- Whether MSA beats MAC on **area** — needs a PDK synthesis run, which has not
  been done. The generic-gate counts say MAC is 39–88× smaller; the multiplier
  counts say MSA is 1.8–3.4× smaller. Those are irreconcilable without a real
  technology mapping.
- Energy at all: no measurement exists for either design.
