# E3 — Quantization Format Search with Statistical Gating

**Date:** 2026-11-27. **L2** — software integer pipeline, Qwen2.5-0.5B,
WikiText-2, 20 windows × 2 independent segments, paired bootstrap (1000
resamples).

---

## 1. The result that changes the architecture

**INT5 does not pass the statistical gate. INT6 does.**

| format | bits/weight | PPL seg A | PPL seg B | ratio | 95% CI | gate |
|---|---|---|---|---|---|---|
| fp32 baseline | — | 19.287 | 17.798 | 1.0000 | — | — |
| INT4 g32 | 4.500 | 23.141 | 21.25 | 1.1998 | [1.1834, 1.2167] | **FAIL** |
| INT4 g64 | 4.250 | 24.180 | 22.39 | 1.2537 | [1.2354, 1.2713] | **FAIL** |
| INT4 g128 | 4.125 | 27.016 | 24.99 | 1.4007 | [1.3646, 1.4398] | **FAIL** |
| **INT5 g32** | **5.500** | 20.578 | 19.07 | **1.0669** | **[1.0575, 1.0764]** | **marginal, gate NOT met** |
| INT5 g64 | 5.250 | 21.003 | 19.51 | 1.0889 | [1.0783, 1.0989] | **FAIL** |
| **INT6 g64** | **6.250** | 20.004 | 18.56 | **1.0372** | **[1.0297, 1.0444]** | **PASS** |

Gate rule applied: **point ≤ 1.05 AND upper CI ≤ 1.05.**

- INT5 g32's upper bound is **1.0764** — the CI does not come close to 1.05.
  The gate is failed, not narrowly missed.
- INT6 g64's upper bound is **1.0444** — passes with margin on both segments.

**This is a stronger statement than the previous phase's "1.0653 marginal".**
With a real CI, 5-bit is not a borderline miss that judgement could accept; the
statistics exclude it.

## 2. What this does to the MSA argument

MSA's cost is `2^B` candidate products and an `2^B`:1 mux per selector. Both
scale with `B`:

| required bits | B | codebook levels | mux fan-in | MSA gather cost |
|---|---|---|---|---|
| 5 | 5 | 32 | 32:1 | 1,113 cells/selector |
| **6** | **6** | **64** | **64:1** | **~2,200 cells/selector** |

`[L1]` A 64:1 mux costs approximately twice a 32:1 mux (measured 32:1 = 1,113
cells; a 64:1 is a 32:1 followed by a 2:1, so ≈2,230).

**So the precision requirement that accuracy forces makes MSA's gather twice as
expensive.** This is the opposite of the direction MSA needs: it was already
185–202× a MAC tile at B=5 and becomes ~370–400× at B=6.

**The INT5 MAC, by contrast, does not change at all when moving from 5 to 6
bits** — one multiplier per weight, and a 6-bit weight costs the same
multiplier as a 5-bit one (both fit a single 8×8 DSP slice).

## 3. Codebook forms

| form | result | evidence |
|---|---|---|
| uniform per-group | the table above | this run |
| **global codebook** | **39.26 ratio — catastrophic** | CRITICAL_VALIDATION `grouping.json` |
| per-group Lloyd table | +16 bits/weight at g32 → unaffordable | arithmetic |

The global codebook result stands from the previous phase: one table for the
whole tensor collapses effective precision to ~1.5 bits. **Must be per-group.**

A per-group Lloyd *table* stored in registers costs `2^b × 16 / group` bits per
weight, i.e. **16 b/w at g32** — twenty times the index itself. Only a
**uniform** level set (no stored table) is viable, which is what all rows above
use.

## 4. Activation quantization (re-confirmed)

From `CRITICAL_VALIDATION/activation_quant.json`:

| scheme | mean rel-L2 | PPL ratio |
|---|---|---|
| per-tensor | 7.39% | **4.1173 FAIL** |
| per-token | 2.98% | **1.0078 PASS** |
| per-channel | 0.66% | 1.0047 PASS but **cannot factor out of the MSA sum** |

**Per-token is the only usable int8 activation format for a weight-stationary
tile.** Stated in the spec as of this report.

## 5. Pareto frontier

```
format          b/w    ratio    memory (1.5B)   verdict
INT4 g128      4.125  1.4007   1.05 GB         dead
INT5 g64       5.250  1.0889   1.31 GB         dead
INT5 g32       5.500  1.0669   1.37 GB         marginal, gate failed
INT6 g64       6.250  1.0372   1.54 GB         PASS  <- minimum passing
INT8 g32       8.250  1.0040*  2.02 GB         PASS, over-specified
```
*INT8 from the earlier 2-window run; not re-measured with CI here.

**Minimum passing format: INT6 g64 at 6.25 bits/weight.**

That is **+13.6% memory** versus the 5.5 bits the project assumed, and it is
the first number in this investigation that is gated by a confidence interval
rather than a point estimate.

## 6. Caveats

- **0.5B only.** Qwen2.5-1.5B was downloaded (2.9 GB) but the sweep was not run
  on it within the time budget. Whether 1.5B needs more or fewer bits is
  **unknown**, and previous evidence suggests larger models tolerate
  quantisation better — so INT5 might pass at 1.5B. That is a real open question.
- **Bootstrap is over windows within one segment**, resampling 20 values 1000
  times. It captures corpus-window variance, not model variance.
- **Segments are two disjoint slices of one corpus** (WikiText-2 test).
- **lm_head excluded** from quantisation (fp16), as in every previous run.

## 7. Files

`EXPERIMENTS/E3/format_sweep.py`,
`RESULTS/e3_int5g32.json`, `RESULTS/e3_int5g64_int6.json`,
`RESULTS/e3_formats_0.5b.json` (INT4 rows), `LOGS/e3*.out`.

## 8. What must be measured next

**Run the same sweep on Qwen2.5-1.5B.** It is the single experiment most likely
to change the bit requirement, and the model is already on disk. Cost: a few
hours of compute, no money.
