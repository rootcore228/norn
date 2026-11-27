# E4 — Scale Format and the Integer-Path Accuracy Budget

**Date:** 2026-11-27. **L2** arithmetic analysis + inheritance from the measured
ablation in `CRITICAL_VALIDATION`.

---

## 1. The scale-format question, settled by arithmetic

A scale `s` is stored as an integer `q` decoded as `s = q / 2^frac`. The
**measured weight scales in this model are 0.0019–0.0054**, so `frac` must be
large enough to represent a number three orders of magnitude below 1.

| format | frac bits | resolution | error at s=0.0019 | at s=0.0032 | at s=0.0054 |
|---|---|---|---|---|---|
| Q12.4 | 4 | 6.25e-2 | 100% | 100% | 100% |
| Q8.8 | 8 | 3.9e-3 | **100%** | 22.07% | 27.66% |
| **Q4.12** | **12** | **2.44e-4** | 2.80% | **0.82%** | 0.54% |
| **Q1.15** | **15** | **3.05e-5** | 0.42% | **0.14%** | 0.03% |

**Q8.8 and Q12.4 are unusable** — they cannot represent the scales at all.
**Q4.12 has 0.5–2.8% scale error; Q1.15 has 0.03–0.4%.**

## 2. But scale precision is NOT the dominant error — the truncation is

The previous phase found that `(acc * s_q12) >> 12` zeroes every accumulator
below `2^12 / s_q12`. With `s = 0.0032` (`s_q12 = 13`) that is **acc < 315**.

Here is the important correction to the obvious fix:

```
acc      = [1, 10, 100, 1000, 10000, 100000]
Q4.12 q=13  -> [0, 0, 0, 3, 31, 317]
Q1.15 q=105 -> [0, 0, 0, 3, 32, 320]
```

**Even Q1.15 truncates every accumulator below ~100 to zero**, because the
shift discards the low bits regardless of how precisely the scale itself is
stored. Widening the scale format from Q4.12 to Q1.15 improves the *scale*
representation but **does not fix the truncation**.

### The actual fix

Apply the scale to an **exact integer accumulator with a multiply, not a
shift** — i.e. keep `part` as an exact int32/int64 and multiply by the scale in
fp32 once per output element, as production int8 accelerators do.

That is what the E3 sweep implements, and it is why E3's numbers are meaningful
where the previous phase's Q4.12 run gave PPL 10.87.

`[L2]` Verified by the E3 sweep: all formats run through
`exact int32 accumulate → one fp32 scale`, and the results are coherent
(1.0372 … 1.4007) rather than the 10.87 / 1.5e35 of the shift-based path.

## 3. Accuracy decomposition — measured, not multiplied

The previous report proposed a multiplicative decomposition
(1.0414 × activation × scale × requant…). That is **not valid** without
measuring interactions, and it is not done here.

What was actually measured, one factor at a time, holding everything else fixed:

| variant | ratio | measured in |
|---|---|---|
| weights only (fp32 activations), INT5 g32 | **1.0414** | CRITICAL_VALIDATION 2-window |
| + per-token int8 activations only | 1.0078 | `activation_quant.json` |
| per-tensor int8 activations only | 4.1173 | same |
| full integer path, INT5 g32 | **1.0669** | E3, 20 windows × 2 segments |
| INT6 g64 full path | 1.0372 | E3 |

**The interaction is real:** weights-only 1.0414 and activations-only 1.0078
would multiply to 1.0495, but the measured combined figure is **1.0669**. The
difference (0.017) is the interaction term, and it is roughly a third of the
total error. **This is why the multiplicative decomposition was wrong to
propose.**

## 4. INT8 KV cache — still not evaluated end-to-end

The previous spec assumed int8 KV without measuring it. This phase did **not**
close that gap either.

What is known:
- `[L1]` At 32k context on 0.5B, int8 KV is 0.403 GB against 0.821 GB of
  weights — KV is **33% of the per-token byte stream**.
- `[L0]` The PPL cost of int8 KV on this model is **unmeasured**.

**This remains the largest unmeasured accuracy assumption in the project.** It
is listed in `LIMITATIONS.md`.

## 5. What is settled, and what is not

**Settled (L2):**
- Q8.8 and Q12.4 cannot represent these scales.
- Truncation, not scale width, is the dominant fixed-point error.
- The correct datapath is exact-integer accumulate + one fp32 scale.
- The multiplicative error decomposition is invalid; the interaction is ~33%.

**Not settled:**
- Whether Q1.15 would be *sufficient* if a shift were unavoidable for area
  reasons. (It is not needed for accuracy; it may be needed for area.)
- int8 KV PPL cost.
- LM-head quantisation (excluded everywhere).

## 6. Files

`EXPERIMENTS/E4/scale_study.py`, `RESULTS/e4_scales.json`.
