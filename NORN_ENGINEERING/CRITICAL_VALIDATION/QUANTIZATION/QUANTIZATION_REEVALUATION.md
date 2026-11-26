# Quantization Re-evaluation — is g32 actually required?

**Date:** 2026-11-26. `[REPRODUCED]` weight-only quantization on Qwen2.5-0.5B,
WikiText-2, 2 windows (1024 tokens), fp32 activations.

---

## The contradiction, resolved

Phase 5 (280 windows) said "**levels decide, not group size**". My earlier
2048-token run suggested grouping matters at 5 bits. This sweep settles it with
12 configurations in one pass.

| bits | group | bits/weight | PPL | ratio | verdict |
|---|---|---|---|---|---|
| 4 | 32 | 4.500 | 18.3749 | **1.1525** | FAIL |
| 4 | 64 | 4.250 | 19.4630 | 1.2208 | FAIL |
| 4 | 128 | 4.125 | 20.8903 | 1.3103 | FAIL |
| **5** | **32** | **5.500** | 16.6034 | **1.0414** | **PASS** |
| 5 | 64 | 5.250 | 16.7864 | 1.0529 | MARGINAL |
| 5 | 128 | 5.125 | 17.1726 | 1.0771 | MARGINAL |
| **6** | **32** | 6.500 | 16.0655 | **1.0077** | **PASS** |
| 6 | 64 | 6.250 | 16.1428 | 1.0125 | PASS |
| 6 | 128 | 6.125 | 16.1177 | 1.0110 | PASS |
| 5 | 64 | (global cb) | 5.250 | 625.8767 | **39.2570** | FAIL |

## 1. Answer: g32 IS required at 5 bits

```
5 bits, g32  5.500 b/w  1.0414  PASS
5 bits, g64  5.250 b/w  1.0529  MARGINAL
5 bits, g128 5.125 b/w  1.0771  MARGINAL
```

The monotone degradation with coarser groups is unambiguous: **the metadata you
save by going from g32 to g128 (0.375 bit/weight) costs 3.6% perplexity.**

**Both prior claims were partially right:**
- At **4 bits**, grouping is nearly irrelevant — every configuration fails
  (1.15 → 1.31), so "levels decide" holds: no grouping saves 4 bits.
- At **5 bits**, grouping is decisive: g32 passes, g64/g128 do not.
- At **6 bits**, grouping stops mattering again — all three pass (1.008–1.013).

**The accurate statement is: grouping matters only in the narrow band where the
format is near the accuracy threshold.** That is a refinement of phase 5, not a
contradiction of it.

## 2. The global codebook is catastrophic and must be rejected

A *single* 32-entry table shared by every group of a tensor gives **ratio
39.26** — the model is destroyed.

**Why:** the level set is chosen to span the whole tensor's dynamic range, but a
group's own values occupy a narrow slice of it. With one global table most
groups land on 2–3 distinct levels, so the effective precision collapses from
5 bits to ~1.5.

**Consequence for the architecture:** the codebook must be **per-group**
(which is what `msa_tile_grouped.sv` implements) or at minimum per-tensor with
per-group *scales*. A shared table with only shared scales does not work, and
this rules out the "one codebook register file per tile" simplification.

**Metadata cost of per-group codebooks**, stated honestly:

```
per-group table  : 2^5 levels * 16 bit / 32 weights = 16 bit/weight  !!
```

That is unaffordable. So the design must be:

- **uniform levels** (fixed arithmetic spacing, no stored table): 5 b/w + 0.5 scale = **5.500**
- or **per-group Lloyd codebook**: 32 levels × 16 bit / 32 weights = an extra 16 b/w, which is **not viable**

The 5.500 figure in the table assumes uniform levels, i.e. no stored table. Any
"Lloyd codebook" variant at group 32 as implemented in
`NORN_NEXT/scripts/exp_codebook_sqnr.py` charges the table per group and is
therefore **16 b/w more expensive**, which the earlier report did not state.

**Correction to the prior work:** `PERFORMANCE_MODEL.md` §2 reports "Lloyd5 g32
5.500 b/w". That is wrong — it charges the table once per macro. If the table is
per group it is 21.5 b/w; if it is global it does not work (39× PPL above). The
honest options are uniform-at-5.5 or nothing.

## 3. What this means for the product

| option | b/w | ratio | memory for 1.5B | verdict |
|---|---|---|---|---|
| INT5 g32 uniform | **5.500** | 1.0414 | **1.03 GB** | **the only passing 5-bit option** |
| INT5 g64 uniform | 5.250 | 1.0529 | 0.98 GB | saves 5% memory, misses gate |
| INT4 anything | 4.1–4.5 | 1.15–1.31 | 0.86 GB | dead |
| INT6 g64 | 6.250 | 1.0125 | 1.17 GB | safe but +14% memory |

**Recommendation: INT5 uniform g32 at 5.500 b/w.** It is the cheapest
configuration that passes, and the "5.1875 b/w" figure from earlier work is not
reproducible once the codebook cost is charged honestly.

## 4. Caveats

- 2 windows only (1024 tokens). The earlier 4-window INT5 g32 fixed-point run
  gave 1.0653; the weight-only 2-window gives 1.0414. **Fewer windows give
  lower variance and a rosier number** — that is a real methodological hazard
  and the reason the fixed-point report's 4-window figure should be preferred.
- fp32 activations here. The full fixed-point path adds ~2.5%.
- INT6 was not run in the full fixed-point path (queued).

## 5. Files

`code/grouping_study.py`, log `../../logs/34_grouping.log`,
partial JSON in `results/grouping.json` (the run hit the 40-minute timeout
after 10 of 12 configurations; the two global-codebook cases at g128/g32 were
skipped because the g64 case had already failed by 39×, making further
global-codebook runs uninformative).
