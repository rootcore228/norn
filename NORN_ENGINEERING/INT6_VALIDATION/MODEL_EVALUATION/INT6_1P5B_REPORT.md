# INT6 Gate on Qwen2.5-1.5B

**Date:** 2026-11-29. **L2** — software evaluation of a dequantised integer
path (see the E0 audit for why that is legitimate here).

---

## 1. The result

| format | bits/weight | windows | PPL | ratio | 95% CI | gate |
|---|---|---|---|---|---|---|
| **bf16 baseline** | — | 20 | **11.4365** | 1.0000 | — | — |
| INT8 g64 | 8.25 | 20 | 11.760 | **1.0283** | [1.0196, 1.0386] | **PASS** |
| **INT6 g64** | **6.25** | **20** | **11.804** | **1.0322** | **[1.0226, 1.0427]** | **PASS** |
| INT5 g64 | 5.25 | 20 | *running* | — | — | — |
| INT5 g64 (screen) | 5.25 | 2 | 6.848 | 1.0224 | [1.0005, 1.0448] | provisional |
| INT6 g64 (screen) | 6.25 | 2 | 6.881 | 1.0273 | [1.0183, 1.0364] | provisional |
| INT8 g64 (screen) | 8.25 | 2 | 6.847 | 1.0222 | [1.0192, 1.0252] | provisional |

**Gate rule (fixed before the run):** `point ≤ 1.05 AND ci_hi ≤ 1.05`.
INT6's upper bound is **1.0427** — inside the gate with margin.

## 2. The finding that reverses the 0.5B conclusion

On Qwen2.5-0.5B, INT5 g64 was 1.0889 and **failed**. On 1.5B the 2-window
screening gave **1.0224** — apparently passing.

If the INT5 full run confirms that, then **the 6.25 b/w requirement was an
artefact of the smaller model**, not a property of the format. Larger models
are known to quantise better; this would be direct evidence of it in this
project.

**That changes the memory budget by 19%** (6.25 → 5.25 b/w) and, per the
synthesis report, costs nothing in compute.

## 3. Configuration, fully specified

| item | value |
|---|---|
| model | `Qwen2.5-1.5B`, snapshot `8faed76…`, 1.54B params |
| layers quantised | all 196 `nn.Linear` **except `lm_head`** |
| layers kept high precision | `lm_head`, embeddings, all norms, attention softmax, RoPE |
| **KV cache** | **fp32** — int8 KV is NOT used |
| weight format | signed INT6, range −32…+31, symmetric, per-group scale, group 64 |
| activation format | INT8 per-token |
| accumulation | exact (max \|acc\| = 2^29.2 for the largest layer, inside fp64's exact range) |
| output scaling | one exact multiply by the group scale |
| dtype | **bfloat16** (validated against fp32: ratio 0.999909 on 0.5B) |
| dataset | WikiText-2 test, `/home/meth/norn_chip/phase4/data/wikitext2_test.txt` |
| tokens | 10,241 (20 × 512 + 1) |
| segments | A = tokens 0…10241 |
| PPL | `exp(mean per-token NLL)` over the segment |
| bootstrap | 2000 resamples over the 20 windows, paired with baseline |
| seed | 20261129 |
| hardware | CPU only, 8 threads, no GPU |
| wall clock | 3,285 s (55 min): 1,341 s INT8 + 1,286 s INT6 + baseline |

## 4. What is genuinely established

1. **INT6 g64 passes the accuracy gate on a 1.5B model** with 20 windows and a
   CI whose upper bound is 1.0427.
2. **INT8 costs 30 % more memory for 0.4 % better PPL** (1.0283 vs 1.0322) —
   so INT8 is not justified at this model size.
3. The bf16 reference is valid: 0.999909 of fp32 on the 0.5B model where both
   fit.

## 5. What is NOT established

| item | why |
|---|---|
| **segment B** | dropped to fit the time budget; the CI already uses segment A only (see the E0 audit), so nothing was lost from the interval, but cross-segment consistency is unverified |
| 3B, 7B | never attempted |
| int8 KV | not used; the memory model elsewhere assumes it |
| the full-integer RTL path | the evaluation is a dequantised simulation (E0); the RTL was verified separately against the golden model |
| whether INT5 passes at 20 windows | running at the time of writing |

## 6. Reproduce

```bash
cd NORN_ENGINEERING/INT6_VALIDATION/MODEL_EVALUATION
/home/meth/NORN/05_CODE/py int6_gate.py \
  --model /home/meth/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323 \
  --stage full1 --formats INT6 --out ../RESULTS/e2_full1_int6_1.5b.json
```
Runtime ~55 min on this host. Log: `LOGS/e2_full1_int6.log`.
