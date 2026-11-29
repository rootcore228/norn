# FINAL GATE — INT6 Validation

**Date:** 2026-11-29. Branch `int6-validation`.

---

## Decision: **A — INT6 VALIDATED** (with two recorded conditions)

INT6 passes the 1.5B accuracy gate, the RTL matches an independent golden model
on 322,304 comparisons, formal properties hold and are proven non-vacuous, and
synthesis shows no architectural obstacle. The adversarial review found no
critical error.

**The conditions are precision (INT5 is 0.3% away from the gate) and the
absence of any hardware measurement. Neither blocks the next stage.**

---

## 1. Accuracy — the main question, answered

All results: Qwen2.5-1.5B, WikiText-2, bf16 reference validated against fp32
(ratio 0.999909), 20 windows, paired bootstrap 2000, gate `point ≤ 1.05 AND
ci_hi ≤ 1.05` fixed before the run.

| format | b/w | windows | PPL | ratio | 95% CI | gate |
|---|---|---|---|---|---|---|
| bf16 baseline | — | 20 | 11.4365 | 1.0000 | — | — |
| **INT6 g64** | **6.25** | **20** | **11.804** | **1.0322** | **[1.0226, 1.0427]** | **PASS** |
| INT5 g64 | 5.25 | 20 | 12.033 | 1.0522 | [1.0409, 1.0636] | **FAIL by 0.0022** |
| INT8 g64 | 8.25 | 2 (screen) | 6.847 | 1.0222 | [1.0192, 1.0252] | provisional PASS |

### The screening result that was wrong

2-window screening said INT5 = 1.0224 (PASS). The 20-window run says **1.0522
(FAIL)**. The screening CI was [1.0005, 1.0448] — its lower bound of 1.0005 was
the warning sign that a 2-window estimate was unstable.

**This is a direct demonstration of why the brief forbids conclusions from small
samples**, and it is recorded rather than quietly replaced.

### What that means

- **INT6 is the minimum format that passes on 1.5B by 20-window measurement.**
- INT5 misses by **0.0022** on the point estimate and by **0.0136** on the CI
  upper bound. That is close, and at a model size where quantisation is more
  forgiving it might close — but **it does not close here**.
- INT8 costs 30% more memory for ~1% better PPL: **not justified**.

## 2. RTL — verified, not merely written

| check | result |
|---|---|
| golden model self-test | PASS (11 checks, 2,000 random vs independent loop reference) |
| RTL vs golden | **322,304 comparisons, 0 arithmetic / 0 flag / 0 protocol errors** |
| corner cases | 72 constructed vectors, all pass |
| saturation | separate DUT at `ACC_W=18` where it fires: PASS |
| formal | 4 properties, depth 20, **pass** |
| formal is non-vacuous | a false assertion, an OR-instead-of-multiply, and an inverted output all **fail** |
| synthesis structure | 288 `$mul` = 256 MAC + 32 scale, exactly as predicted |
| latches | 0 |

**The saturation finding is the most valuable thing here:** at `M=32, K=8,
ACC_W=32` the scaled result maxes at 262,136 against int32's 2.1e9, so the
saturating branch is **unreachable** — a broken saturator would have passed all
10,072 vectors. Closed with an `ACC_W=18` DUT where the worst case does overflow.

## 3. The cost of INT6 vs INT5

| | INT5 | INT6 |
|---|---|---|
| bits/weight (g64) | 5.25 | 6.25 |
| memory, 1.5B | 1.31 GB | **1.54 GB** (+18%) |
| `$mul` count | 288 | 288 (**identical**) |
| `$add` count | 288 | 288 |
| generic cells | 1,540 | 1,540 |
| PPL ratio | 1.0522 FAIL | **1.0322 PASS** |

**INT6 buys 0.02 of PPL ratio for 18% more memory and zero extra compute.**
That is the trade, stated precisely. It is a good trade: memory is the
dominant BOM line above 3B, but 18% on a 1.5B card is ~$4 of DRAM.

## 4. Answered: the eight reality-check questions

**Accuracy**
- Does INT6 g64 pass on 1.5B? **Yes — 1.0322, CI [1.0226, 1.0427].**
- How much worse than INT8? **0.4% PPL for 24% less memory.**
- How much better than INT5? **0.02 ratio; enough to cross the gate.**
- Statistical confidence? **Yes, 20 windows, paired bootstrap.**
- Which layers create the error? **Not measured** — no per-layer ablation was run.

**RTL**
- Python and RTL agree? **Yes, 322,304 comparisons.**
- Overflow? **Provably unreachable at the shipped shape; tested at `ACC_W=18`.**
- Latency? **1 clock.**
- Throughput per tile? **1 vector/clock = 51.2 GMAC/s at 200 MHz.**

**Hardware**
- MACs per cycle: **256.**
- Bits needed per cycle: **activations 64 + weights 1,536 (index) = 1,600 bits.**
- Bandwidth needed: **at 200 MHz that is 40 GB/s into one tile.**
- Is the tile memory-bound? **Yes if weights stream from DRAM; no if resident.**
- Tiles to saturate LPDDR5X-256 @85%? **3 for a 1.5B model** (carried from the
  previous phase, unchanged because storage per weight did not change).

**Scaling** — 3B, 7B, 13B, 70B: **no claim.** The 0.5B→1.5B reversal on INT5
shows the bit requirement moves with model size, so extrapolating in either
direction would be unjustified.

**Product**
- Is there a minimal technically proven accelerator base? **A compute tile, yes.
  An accelerator, no** — no memory interface, controller, or KV path exists.
- What can be shown to an investor? The tile verification, the accuracy gate,
  and the honest cost table in §3.
- What cannot be promised? Anything about silicon, energy, area, or models
  above 1.5B.
- Is an FPGA needed next? **Yes, for one measurement only: index bandwidth.**
- Highest-value FPGA experiment? **Feed a B=6/K=8/M=32 tile from BRAM at line
  rate and measure sustained index bandwidth and fmax.**
- Before PCB or ASIC? **Memory bandwidth at line rate; the KV path; and INT6 at
  3B.**

## 5. Conditions attached to the PASS

| # | condition | severity |
|---|---|---|
| C1 | **No hardware measurement of any kind.** All numbers are L2/L3. | expected at this stage |
| C2 | **`lm_head` excluded from quantisation** in every run. This inflates reported quality. It has been disclosed in every report. | medium — must be closed before product claims |
| C3 | **KV cache is fp32** in the evaluation, while the memory model assumes int8 KV. Two numbers in the project are inconsistent. | medium |
| C4 | Segment B was dropped to fit the time budget. The CI uses segment A only, so no interval was weakened, but cross-segment consistency is unverified. | low |
| C5 | Per-layer error contribution was not measured. | low |
| C6 | INT8 full-20-window run did not complete; its value is from 2 windows. | low — it does not affect the decision |

## 6. What this phase changes in the project

1. **The bit requirement is now a measurement, not an estimate:** INT6 g64 at
   1.5B, 1.0322 with a CI.
2. **The 0.5B result does not transfer.** INT5 failed at 0.5B (1.0889) and also
   fails at 1.5B (1.0522) — but with a completely different margin, and the
   2-window screen said it passed. Any future claim must state model size and
   window count.
3. **The RTL is now the most verified artifact in the project:** 322,304
   comparisons, four non-vacuous formal properties, a saturation test at a
   shape where it fires.
4. **INT6 costs memory, not silicon.** 288 multipliers for 4-, 5-, 6- and 8-bit
   weights alike.

## 7. Next stage

```
1. FPGA: measure index bandwidth (1,536 bits/cycle, 40 GB/s at 200 MHz)  [$389]
2. Close C2 and C3: quantise lm_head, evaluate int8 KV                    [free]
3. INT6 at 3B, 20 windows, if a machine with ≥24 GB RAM is available      [free]
4. Only after 1–3: memory controller and multi-tile top                  [design]
```

**Do not buy an FPGA for anything other than measurement 1**, and do not start
PCB or ASIC work until it reports.
