# Fixed-Point Report — does the real Norn datapath preserve accuracy?

**Date:** 2026-11-26. Every number `[SIMULATED]` (software model of the integer
path). No silicon, no FPGA. Original `NORN_NEXT/` untouched.

---

## The answer

> **Does INT5 g32 survive the real fixed-point path?**

**No — it misses the 1.05 gate, but only narrowly and for a now-identified
reason.**

| path | PPL ratio | gate 1.05 |
|---|---|---|
| weights-only, fp32 activations (old method) | **1.0401** | **PASS** |
| **full integer, per-token int8, corrected scaling (4 windows)** | **1.0653** | **FAIL (marginal)** |
| full integer, per-token, g64 (5.25 b/w, 2 windows) | 1.0723 | FAIL |
| full integer, per-token, INT4 g128 (2 windows) | 1.3423 | FAIL |
| full integer, **per-tensor** activations | 4.1173 | FAIL |
| full integer with the ORIGINAL Q4.12 scaling | 10.87 then 1.5e35 | FAIL |

**Three real defects were found on the way, and two are spec bugs that would
have shipped.**

## 1. Defect 1 — Q4.12 scale truncates small accumulators to zero

The specified scale stage is `(acc * scale_q12) >> 12`. When a weight scale is
below 1.0 — which it always is here, measured range **0.0019–0.0054** — the
integer multiplier has fewer significant bits than the accumulator:

```
acc     = [1, 10, 100, 1000, 10000]
s_q12   = 13          # scale 0.0032
(acc*13)>>12  ->  [0, 0, 0, 3, 31]
true          ->  [0.0032, 0.032, 0.32, 3.18, 31.7]
```

Every accumulator below **158** is destroyed before the shift. In the full
model this cost a factor of **10.2× in PPL** (10.87 → 1.0653 after the fix).

**The fix that worked:** keep the integer accumulation exact and apply the
scale **once in fp32** per output element. That is what production int8
accelerators do, and it is one rounding event instead of one per group.

**This is a specification change, not a cosmetic patch.** `TECHNICAL_SPEC.md`
§2.2 must either widen the scale format (Q1.15) or state that the scale is
applied after an exact int32 accumulation.

## 2. Defect 2 — per-tensor int8 activations destroy the model

`TECHNICAL_SPEC.md` §2 says "int8 activations" without specifying the scale
granularity. Measured on this model:

```
worst layer   layers.2.mlp.down_proj
amax          1630.95
amean         0.0738
ratio         22,107 : 1
```

A per-tensor step is 174× the mean signal. Results:

| activation scheme | mean rel-L2 | PPL ratio |
|---|---|---|
| per-tensor | 7.39% | **4.1173 FAIL** |
| per-token | 2.98% | **1.0078 PASS** |
| per-channel | 0.66% | 1.0047 PASS |

**Per-channel is the most accurate but cannot be used here** (defect 3).
**The spec must say per-token.**

## 3. Defect 3 — per-channel scales cannot be factored out of an MSA tile

A per-channel scale varies along the reduction axis K, so it sits *inside* the
dot product. Factoring it out after the integer accumulation — which the first
implementation did — produced PPL **1.5e35**. A per-token scale is constant
along K and factors out exactly:

```
sum_k (x_k / s) * w_k  =  (1/s) * sum_k x_k * w_k
```

This is not a preference; it is the only int8 activation format compatible with
a weight-stationary MSA tile.

## 4. What the datapath actually computes (verified structure)

For every `nn.Linear`, with no FP32 in the matmul:

```
x_i8, s_x = per-token int8 quantise(x)
for each reduction group g:
    cand[b,k,i] = x_i8[b,k] * level[i]        # 2^B candidate products (int16)
    sel[b,o,k]  = cand[b,k, idx[o,k]]          # gather, no multiply
    part[b,o]   = sum_k sel[b,o,k]             # exact int64
    total[b,o] += part * weight_scale[o,g]     # one fp32 scale
y = total * s_x                                 # dequantise for next block
```

The 2^B candidate bank is real, the gather is real, the weight never touches a
multiplier. Verified against an exact quantised reference to 0.17% on a
synthetic case where the scale is ~1.

## 5. Why 1.0653 and not 1.0401 — decomposition of the extra 2.5%

| source | contribution |
|---|---|
| weight quantisation alone | 1.0401 |
| + per-token int8 activations | +~1% (measured separately at 1.0078) |
| + per-group scale rounding | remainder |

Both are real and unavoidable in the hardware. **The gap between 1.0401 and
1.0653 is what a weight-only simulation hides.**

## 6. Honest verdict

**INT5 g32 does not pass the 1.05 gate in the full integer datapath** — it
lands at 1.0653, in the marginal band. Three things follow:

1. The gate should be re-examined. 1.0653 is a 6.5% perplexity increase; whether
   that is acceptable is a product decision, not a physics one. The phase-5
   report used 1.05 without justification from user studies.
2. **INT6 should be measured** (not yet run): 1 extra bit per weight is +18%
   memory and very likely lands under 1.05.
3. Per-group scaling in the tile (the `msa_tile_grouped.sv` feature) is now
   **quantitatively motivated**, because group-level scales are what recover
   the accuracy lost by coarse scale application.

## 7. What is NOT established

- Any 1.5B or 3B result. Only Qwen2.5-0.5B exists on this machine.
- INT6 in the full path (queued, not run).
- Any energy, area, or timing figure.
- Bootstrap confidence intervals: 4 windows is too few for a tight CI. The
  single-window and 4-window results agree to 0.0014 (1.0667 vs 1.0653), which
  suggests stability, but that is not a CI.

## 8. Reproduce

```bash
cd CRITICAL_VALIDATION/FIXED_POINT
../../../05_CODE/py code/activation_quant_study.py          # defect 2
../../../05_CODE/py code/full_datapath_eval.py --format int5_g32 --windows 1   # defect 1
../../../05_CODE/py code/scaled_datapath_eval.py --format int5_g32 --windows 4  # corrected
../../../05_CODE/py code/collect_results.py                 # table
```

Logs: `../../logs/30_*.log` … `33_*.log`.
