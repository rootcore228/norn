# PHASE 5 — FINAL DECISION

**Date:** 2026-11-15
**Gate thresholds frozen in the Phase-5 brief before any experiment ran. Not changed afterwards.**
**Provenance:** every number below is SIMULATED or ESTIMATED. Nothing in this project has been
measured on silicon. There is no power meter and no fabricated array.

---

## The decision

# CONTINUE WITH CHANGES

Not CONTINUE, because three of the frozen gates resolve differently from what Phase 4 assumed,
and the specification that Phase 4 handed forward is wrong in one dimension that matters.
Not PAUSE, because nothing here is blocked on a missing experiment — the blocking findings are
arithmetic and could have been found at any time.
Not STOP, because the parts that decide whether a digital chip is buildable all came back clean,
and the analog question is now narrowly posed rather than open-ended.

The four changes, in the order they bind:

1. **The weight format is 8-bit, or 5-bit under duress — never 4-bit.** Measured. No 4-bit-family
   format reaches the 1.05 gate at the 4.5 b/w budget; the cheapest passing format costs 5.5 b/w.
2. **Gate 2 is retired as a decision gate.** It passes at every configuration for every model by
   factors of 100×. A gate that cannot fail is not a gate.
3. **Gate 3 is restated as a range, not a number**, because its verdict depends on an accounting
   convention the frozen contract never specified. The `1.5×` threshold is crossed only inside a
   narrow corner of the parameter space, and that corner requires a device that has never been
   demonstrated.
4. **The next build step is the wire-level contract and one digital tile — not the analog array.**
   The digital side is 0.14/1.00 ready in the sense that matters (no handshake, no reset, no error
   contract, no RTL), and it is the only side whose correctness an FPGA can actually falsify.

---

## Gate 1 — accuracy. PASS at 5-bit, FAIL at 4-bit.

Frozen bands: ≤1.05 PASS · 1.05–1.10 acceptable · 1.10–1.15 conditional · >1.20 FAIL.
The brief left 1.15–1.20 unnamed; those rows are recorded as `UNSPECIFIED` and treated as
not passing.

Baseline: fp32 Qwen2.5-0.5B on WikiText-2, region 1 PPL **19.3188** (20 windows, 10,220 tokens),
region 2 PPL **16.7803** (20 windows from a different corpus region). Both reproduce Phase 4's
19.3199 to max |ΔNLL| 5.68e-05, so the corpus, tokenizer and scoring path are confirmed correct.

| format | real b/w | SQNR | region1 | region2 | verdict |
|---|---|---|---|---|---|
| `A_uniform_g128` | 4.1253 | 17.82 | 1.2255 | 1.2247 | **FAIL** |
| `B_uniform_g64` | 4.2502 | 18.75 | 1.1505 | 1.1535 | UNSPECIFIED |
| `E_superblock` (Q4_K_M-class) | 4.4497 | 21.78 | 1.0835 | 1.0911 | acceptable |
| `C_uniform_g32` | 4.5003 | 19.80 | 1.1251 | 1.1309 | conditional |
| `P_lloyd_g32` | 4.5003 | 21.42 | 1.0843 | 1.0813 | acceptable |
| `D_asym_g32` | 4.6253 | 21.58 | 1.0697 | 1.0719 | acceptable |
| `E2_superblock_fp16scale` | 4.6938 | 21.79 | 1.0746 | 1.0857 | acceptable |
| `P_uniform_g16` | 5.0003 | 21.07 | 1.0751 | 1.0836 | acceptable |
| **`P_uniform_g32_i5`** | **5.5003** | 26.41 | **1.0324** [1.0260, 1.0389] | **1.0269** [1.0212, 1.0320] | **PASS** |
| `P_uniform_g8` | 6.0002 | 22.67 | 1.0575 | 1.0572 | acceptable |
| `P_uniform_g32_i6` | 6.5003 | 32.72 | 1.0068 | 1.0108 | PASS |
| `P_int8_g32` | 8.5002 | 44.96 | 1.0011 [1.0004, 1.0018] | 1.0000 | PASS |

Seventeen formats, 34 format-region pairs, 680 scored windows; all rows in
`raw_data/phase5/coord_a_aggregate.json`. The outlier variants (`G_outlier_k1/k2/k4/k8`,
1.1049–1.1204) and the degenerate `F_mixed_block` (8.5316 b/w, all blocks promoted) are in the
artefact and the quantisation report, and are omitted here only because they add no decision
content.

**The decisive comparison is `P_uniform_g8` versus `P_uniform_g32_i5`.** The former spends
6.0002 b/w on 4-bit codes with a group of 8 weights and reaches 1.0575 — it does not pass. The
latter spends half a bit LESS on 5-bit codes with a group 4× coarser and passes at 1.0324. Bytes
spent on group granularity buy almost nothing; bytes spent on a level are decisive.

**No format reaches 1.05 at ≤4.5 effective bits.** The cheapest passing format is 5.5003 b/w at
1.0324; the next is 6.5 b/w at 1.0068; INT8 is 1.0011. The two corpus regions agree on every row
to within 0.008, so no conclusion here is a corpus artefact, and every format except INT6 and INT8
worsened **all 20 windows** — the 4-bit degradation is uniform, not carried by a few windows.

### The mechanism, which is the transferable result

The controlling variable is **level count, not group size**. `P_uniform_g16` spends 5.0003 b/w on
4-bit codes with a very fine group and reaches only 1.0751; `P_uniform_g32_i5` spends 5.5003 on 32
levels with a *coarser* group and reaches 1.0324. Refining the group 32→16 buys nothing.

Ordering of the three re-encoding strategies, measured: **asymmetric range > non-uniform level
shape > finer grouping.** And Lloyd–Max 16-level non-uniform coding alone (`P_lloyd_g32`, 4.5003
b/w, 1.0843) recovers essentially the entire superblock gain (1.0835 at 4.4497 b/w) at lower
overhead. **The Q4_K_M mechanism that works is the level shape; the superblock plumbing is
optional.** That is the answer to the brief's §2 question, and it is the opposite of what the
llama.cpp format would suggest if one attributed its result to block structure.

### The honest caveat on Gate 1

One model. 494 M parameters. 20 windows × 2 regions. Gate 1 is a statement about
Qwen2.5-0.5B on WikiText-2 and nothing else. The brief asked for multi-model validation and it is
**BLOCKED**, not done (see §6 of the report and `MULTI_MODEL_REPORT.md`).

---

## Gate 2 — throughput. PASS, and therefore retired.

Frozen: ≥10 tiles in flight at batch 1.

Passes at **every** sharing ratio from 1 to 1024, for every model from 0.5 B to 100 B, at both INT4
and INT8. At the worst configuration (R=1024) a token takes 25.8 µs against a 3,125 µs budget —
**121× inside**. The real finding behind the gate is geometric and was never stated:

> one 6F² cell is 0.0047 µm²; one 8-bit SAR converter is ~1,500 µm². **320,000 : 1.** A 512-cell
> column is 2.41 µm², so at 1:1 readout the converter is **623× the cell area of the column it
> reads** — the die would be 98% ADC and 2% memory.

Converter sharing R is a first-class design parameter that Phase 4 never named. At R=64 the design
reaches one die, 10.5 W of converter bias, 1.80 µs/tile. Gate 2 is the wrong place to spend that
fact; it belongs in the area and energy budget, which is where it now is.

Honest note: the Phase-4 "813 tok/s" figure remains the number to quote externally. This phase's
model gives ~17,000 tok/s at R=64 for the same model; the difference is a tiles-in-flight cap, both
are legitimate models of different controllers, and neither is a measurement.

---

## Gate 3 — energy. CONDITIONAL, and the condition is a device that does not exist.

Frozen: ≥1.5× energy advantage over NVM-resident digital at equal model quality, batch 1.

**The gate does not resolve to one number, and that is a finding, not a dodge.** Gate 3's text
names *equal quality*; it never says *equal throughput*, and never says how static power is charged.
Three defensible conventions span the answer:

| convention | best 7B configuration | ratio | area | fits? |
|---|---|---|---|---|
| own-duration (credit the faster arm's idle time) | INT8, dev=2, R=128, KV on chip | **3.619×** | 601 mm² | yes |
| matched-throughput (charge both for the same wall clock) | same | **1.508×** | 601 mm² | yes |
| matched, no converter-bias gating | same | 1.404× | 601 mm² | yes |

At the same configuration with a **coherent device count** (dev=16, i.e. eight differential pairs
= full bit-sliced INT8), the ratio falls to 1.975× own / **0.755× matched**, and the area rises to
1,196 mm², which **does not fit one die**. INT4 at dev=16 degrades to 0.786×.

So: **both encodings fail Gate 3 at a device count consistent with the precision they claim.**
The headline `+0.844× for INT8` runs at `analog_devices_per_weight=2`, which the project's own
note calls "one differential pair, ~16 levels — 4-bit only".

Independent confirmation: Agent C, building its own model from scratch, reports **1.19× own /
1.04× gated** at the Phase-4 point and concludes "at ctx 2048, 1.5× is unreachable; the ceiling is
1.220× gated", reached only at ctx ≤618 with a 1:147 share and a ≤50 µW converter bias.

And the structural finding that outranks the ratio:

> **The hybrid's architecture-owned cost is 9× the digital baseline's** (`ratio_owned = 0.111`).
> 99.07% of a token is memory movement and static power; **the entire analog datapath is 0.070%.**
> Whatever advantage exists comes from doing *less shared work*, never from cheaper MACs.

### Root causes found in Phase 4's own numbers

Three defects, each of which reversed a published conclusion:

1. `sram_budget_bytes = 200e6` was arbitrary. The 7B KV cache is 131,072 B/token → **268.4 MB at
   ctx 2048**, so it spilled to DRAM and every downstream number followed from 68 MB of shortfall.
2. `EnergyParams.weight_bits` defaulted to **4** and was never overridden, so Gate 3 was costed at
   the precision Gate 1 had just rejected.
3. `dram_bit_j = 5 pJ` was hard-coded against the project table's **20 pJ** (4× low). Correcting
   both arms moves the spilling-INT4 result 1.383 → 1.193.

All three are fixed and pinned by tests. The models now reconcile: my corrected 1.1934 plus Agent
C's clock-tree (+0.0023) and refresh (−0.0061) and interaction (−0.0010) = 1.1886 against C's
1.1885 — **agreement to 0.00004.**

---

## What 5-bit costs and what 8-bit requires

Because Gate 1 forces the width up, the array's physical requirements move with it. Measured by
real nodal solve, Gaussian weights with the actual Qwen2.5-0.5B FFN statistics:

| requirement | INT4 (Phase-4 assumption) | INT8 (Gate 1's requirement) |
|---|---|---|
| device levels | 15–32 | **255** |
| column converter | 6-bit | **8-bit** |
| converter sharing | any | **≥128:1** |
| wire resistance | ~5 Ω tolerable | **≤1–2 Ω** |
| die at 7B | 716 mm² | 804 mm² |
| Gate 3 ratio | 2.197× | 2.815× |

**The array can hold INT8 weights** — 34.5 dB at K=64 against a 30.24 dB requirement, and
calibration is worth 11.4 dB at that precision (1.0 dB at INT4). But the energy case improves
while the physical case tightens on four axes at once, and the binding one is IR drop: INT8 loses
~6 dB per 2–4× of wire resistance and crosses its threshold somewhere between 1 and 2 Ω, where
INT4 was flat out to 20 Ω.

---

## Die area — the D01 contradiction, resolved

Two of our own scripts disagreed by 1.76× on whether 7B INT8 fits one 858 mm² reticle. The cause
was vocabulary: "periphery multiple" meant `×2.0`, `×6.0`, and `×2.8–3.6` in three places, because
one of them added a fraction where the others multiplied. Standardised on a direct multiple with
converters excluded, **7B INT8 fits on every technology class except 10F² ReRAM (1.06 dies)**.

The corrected memory law now agrees with the energy model's law to **2%** — not by luck: 12F²@20nm
is 4.800e-3 µm² and 6F²@28nm is 4.704e-3 µm².

**A conclusion is withdrawn:** "writable memory costs the single-die property" was an artefact of
the double-counted convention. Mask ROM must now be justified on read energy and the absence of a
write path, not on area. INT4 is no longer needed for area either.

---

## FPGA readiness — 0.1385 / 1.00

| status | blocks |
|---|---|
| READY | 0 |
| NEEDS-REWRITE | 9 (controller, scheduler, tile interface, accumulator, bit-serial logic, memory interface, ADC interface, quantizer, attention datapath) |
| SPEC-ONLY | 1 (buffering) |
| ABSENT | 3 (valid/ready handshake, reset, error handling) |

The main repository contains **zero** `.sv`/`.v` files. The one thing that is genuinely ready is the
tiling arithmetic. The three ABSENT blocks are one missing page, and Agent E's verdict on it is the
sentence that should govern the next sprint:

> "Until \[a wire-level contract\] exists, 'the tile computes the same thing as the model' has no
> meaning at a port — which makes the FPGA result unfalsifiable."

---

## Why CONTINUE WITH CHANGES and not GO to FPGA

The Phase-5 brief did not ask for an FPGA verdict; Phase 4's did, and it gave digital **GO**. This
phase does not revoke that, but it sharpens what GO means: an FPGA can falsify the tile datapath,
the accumulator width, the requantisation rule and the cycle model. It cannot falsify the analog
array, the device levels, the converter bias, or any energy number in this report. GO was always
conditional on a wire-level contract that does not exist yet, and that is the first deliverable of
the next 30 days — before any RTL.

The physical Analog CIM remains **NO-GO for a prototype chip**, now for a sharper reason than in
Phase 4: not because the energy case failed, but because the energy case *passes only in the corner
where the area case fails*, and because a 255-level device is the load-bearing assumption of the
entire hybrid argument.

---

## What would change this decision

- **A 5-bit format at lower cost.** If a non-uniform 32-level codebook with per-block scaling hits
  5.0 b/w at ≤1.05, the memory penalty for correctness halves. Untested; the Lloyd result suggests
  most of it is already achievable.
- **A 7B measurement on the user's RTX 4060 / 32 GB machine.** If 5-bit costs 1.03 on 7B as it does
  on 0.5B, the INT8/INT5 split becomes a real engineering choice rather than one data point.
- **A converter-static-power measurement.** Converter bias is 16.8% of the hybrid's token and the
  single most elastic parameter in the ladder. 20 µW/6-bit is plausible; 5 µW at 1.5 GS/s is not,
  and the difference decides whether 1.5× is reachable at ctx 2048.
- **A demonstrated ≥16-level ReRAM element stable across process spread.** This is the assumption
  the whole hybrid energy argument rests on and it has never been shown to us.
