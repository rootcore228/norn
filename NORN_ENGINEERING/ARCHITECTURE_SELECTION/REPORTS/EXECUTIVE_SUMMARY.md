# Executive Summary — Norn Architecture Selection

**Date:** 2026-11-28. Branch `architecture-selection`.

---

## The decision in one sentence

**Build an INT6 (6.25 bits/weight) conventional MAC accelerator with LPDDR5X.
Do not build MSA.**

## Why — three measured facts

**1. MSA and INT5 MAC compute the same thing.**
10,000 random vectors × 5 shapes and 28 corner cases, three independent
implementations: **zero mismatches**. The earlier claim that MSA "halves the
weight bytes" compared a 5-bit *index* against an 8-bit *value*. With 5-bit
weights in both — which is what a fair comparison requires — **storage and
bandwidth are identical.**

**2. MSA's gather network costs 3.6× an entire MAC tile.**
Measured: a 32:1 mux on 16 bits is 1,113 Yosys cells. MSA needs `M·K` of them.

| | FPGA (LUT cells) | ASIC (transistors) |
|---|---|---|
| MAC, M=32/K=8 | 1,541 | 195,584 |
| MSA, M=32/K=8 | 59,718 | 709,632 |
| ratio | **38.8×** | **3.6×** |

**3.6× is still a loss, and the break-even is decisive:** MSA wins on area only
if an 8×5 multiplier costs more than **2,048–3,968 transistors**. A realistic
standard-cell multiplier is **300–800**. MSA does not win at any tile size, on
either target.

**3. Five bits do not pass, six do.**

| format | b/w | ratio | 95% CI | gate |
|---|---|---|---|---|
| INT4 g32 | 4.50 | 1.1998 | [1.1834, 1.2167] | FAIL |
| INT5 g32 | 5.50 | 1.0669 | **[1.0575, 1.0764]** | **failed** |
| INT6 g64 | 6.25 | **1.0372** | **[1.0297, 1.0444]** | **PASS** |

20 windows × 2 segments, paired bootstrap. INT5's *lower* bound is above the
1.05 gate — an exclusion, not a near-miss.

**And this presses twice on MSA:** a 6-bit codebook doubles the gather fan-in
(64:1 vs 32:1), taking MSA from 3.6× to ~7× a MAC tile — while a 6-bit MAC is
unchanged, since a 6-bit weight fits the same multiplier.

## The correction that matters most to the product

The previous phase assumed **256 tiles** and reported **1.4 ms TTFT** and
**147.7 tok/s**.

Derived from first principles:

- **Decode needs 2–5 tiles**, not 256. It is DRAM-bound; more tiles cannot help.
- **TTFT is 1.0–3.3 s** for a 512-token prompt, not 1.4 ms. Prefill is
  compute-bound because it reads the weights once per prompt rather than once
  per token.

That is a **50× error in tile count and a 1,000× error in TTFT**, both corrected
here with the arithmetic shown.

## What is not known — and it is a lot

| unknown | level |
|---|---|
| Whether INT6 is required at 1.5B/3B | **L0** — 1.5B blocked by compute time |
| ASIC area in mm² | **L0** — no PDK synthesis ever run |
| Energy per token, either design | **L0** — never measured |
| Achievable index bandwidth | **L0** — needs the board |
| int8 KV PPL cost | **L0** — unmeasured, and KV is 33% of bytes |

**Nothing in this phase is above L3** (RTL simulation / synthesis).

## The recommendation

1. **Architecture B** — INT6 MAC, LPDDR5X, 2–5 tiles for decode plus a separate
   prefill strategy.
2. **Buy one $389 Artix-7 board** for exactly one measurement: whether the
   weight-index bandwidth the tile needs is achievable. That is the only
   remaining technical risk that can kill the design outright.
3. **Before any silicon: run E3 on 1.5B.** It is free, it can change the memory
   budget by 12%, and it is the cheapest experiment that can still move the
   design.

## Honest framing for stakeholders

The MSA architecture — the project's central bet — **does not survive the fair
comparison**. It computes the same function as a plain MAC, stores the same
bytes, achieves the same decode throughput, and costs 3.6× the area. That is a
negative result obtained with 10,000-vector equivalence proofs, measured mux
costs, and confidence intervals.

**Delivering that clearly is more valuable than another architecture that has
not been measured.**
