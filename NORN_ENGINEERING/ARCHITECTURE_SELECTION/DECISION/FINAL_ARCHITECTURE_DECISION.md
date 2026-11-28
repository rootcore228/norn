# FINAL ARCHITECTURE DECISION

**Date:** 2026-11-28.
**Branch:** `architecture-selection`.
**Question:** which architecture should Norn build?

---

## 1. The recommendation

**Architecture B: conventional INT5/INT6 MAC with LPDDR5X.**
**Not MSA.**

But with a condition that changes what "INT5" means — see §3.

## 2. Why — the evidence, in order of decisiveness

### 2.1 MSA and INT5 MAC are the same function (L2, proven)

10,000 random vectors × 5 shapes + 28 corner combinations, three independent
implementations: **zero mismatches**. MSA and INT5 MAC compute identically.

**Therefore accuracy and storage cannot justify either.** The previous claim
that "MSA halves the weight bytes" was a comparison error: the MAC was given
8-bit weight *values* while MSA got 5-bit *indices*. With 5-bit weights in both,
storage is identical.

### 2.2 MSA's gather network costs 3.6× an entire MAC tile, even on ASIC (L1/L3)

```
                    FPGA (LUT cells)   ASIC (transistors)
M=32 K=8   MAC            1,541             195,584
           MSA           59,718             709,632
           ratio          38.8×               3.63×
```

The FPGA figure (39–88×) is real but misleading: it measures LUT fabric, where
a 32:1 mux is expensive. On an ASIC a 2:1 transmission gate is 4 transistors,
so the gather costs 3.6× the whole MAC tile rather than 39×.

**3.6× is still a loss.** And the break-even arithmetic is decisive:

```
MSA wins on area only if an 8×5 multiplier costs more than
    M·(31·16·4) / (M − 32)  transistors
  = 3,968 tr at M=64, 2,267 tr at M=256, 2,048 tr at M=1024

A realistic 8×5 signed multiplier in a standard-cell library: 300–800 tr.
```

**MSA does not win on area at any realistic tile size, on either target.**

### 2.3 Precision: INT5 fails the gate, INT6 passes (L2, one model)

20 windows × 2 segments, paired bootstrap, gate = point ≤ 1.05 **and** upper CI
≤ 1.05:

| format | b/w | ratio | 95% CI | gate |
|---|---|---|---|---|
| INT4 g32 | 4.500 | 1.1998 | [1.1834, 1.2167] | FAIL |
| **INT5 g32** | **5.500** | **1.0669** | **[1.0575, 1.0764]** | **gate failed** |
| INT5 g64 | 5.250 | 1.0889 | [1.0783, 1.0989] | FAIL |
| **INT6 g64** | **6.250** | **1.0372** | **[1.0297, 1.0444]** | **PASS** |

INT5's **lower** CI bound is 1.0575 — above 1.05. This is an exclusion, not a
near-miss.

**And this hurts MSA twice:** a 6-bit codebook doubles the gather fan-in
(64:1 vs 32:1 mux, ~2,230 vs 1,113 cells per selector), taking MSA from 3.6×
to roughly 7× a MAC tile. **The MAC's cost does not change at all** — a 6-bit
weight fits the same multiplier as a 5-bit one.

### 2.4 Tile count: 2–5, not 256 (L1)

```
bytes/token: 0.5B 1.223 GB | 1.5B 2.304 GB | 3B 3.756 GB
decode ceiling @ 85% LPDDR5X-256: 213 / 113 / 70 tok/s
tiles to match DRAM: 2 / 3 / 4
```

The previous 256 is 50–128× more than can help decode. **But prefill is
compute-bound**, and there the tile count matters — that is the one real tension
(§4).

## 3. The condition: which precision

**INT6 g64 (6.25 b/w) is the minimum passing format on the evidence available
— and that evidence is one model.**

`[L2, n=1]` Qwen2.5-1.5B evaluation was **blocked**: fp32 OOM'd, bf16 did not
reach the first format in 57 minutes on a GPU-less host. So:

- INT6 g64 PASS is a **0.5B-only** result.
- It is plausible that 1.5B tolerates INT5 (larger models usually quantise
  better). **If it does, the memory cost drops 12% and INT5 remains viable.**
- **This must be measured before any silicon decision.** It is the single
  cheapest experiment that can change the memory budget.

**Recommendation: design for 6.25 b/w, but do not tape out until 1.5B is
measured.**

## 4. The real architectural tension nobody had found

```
decode  wants  2–5 tiles   (DRAM-bound)
prefill wants  64–256 tiles (compute-bound: TTFT 1.0–3.3 s at 4 tiles)
```

TTFT at 4 tiles for a 512-token prompt: **1.0 s (0.5B), 3.3 s (1.5B)**. The
previous 1.4 ms figure assumed 256 tiles and is **withdrawn**.

**This is the one place MSA's multiplier count would help** — prefill is the
only compute-bound workload. But MSA pays 3.6× area for that, and a MAC can
reach the same prefill throughput by instantiating more MAC tiles for less
area. **MAC still wins.**

## 5. Alternatives that lost

| option | why it lost |
|---|---|
| **A. MSA** | same function, same storage, 3.6× the area (ASIC) / 39× (FPGA), no accuracy benefit |
| **C. Hybrid** | MSA has no measured win to hybridise for; a hybrid adds the gather cost for zero benefit |
| **D. INT8 MAC** | passes accuracy (1.0040) but 30% more memory than INT6 for no measurable quality gain on this model |
| **E. Ternary/ROM** | requires QAT; PTQ ternary measured 13,603× worse |

## 6. What remains L0/L1 vs L2/L3

| claim | level |
|---|---|
| MSA ≡ INT5 MAC mathematically | **L2** (10,000 vectors) |
| multiplier counts `2^B·K+M` and `M·K+M` | **L3** (Yosys, 6 shapes) |
| mux cost 1,113 cells per 32:1×16b | **L3** (Yosys) |
| MSA = 3.6× MAC in transistors | **L1** (transistor model, assumptions tagged) |
| INT5 gate failure, INT6 pass | **L2**, n=1 model |
| tile count 2–5 | **L1** |
| TTFT 1–7 s | **L1** |
| **INT6 needed for 1.5B/3B** | **L0 — untested** |
| **ASIC area in mm²** | **L0 — no PDK synthesis** |
| **energy for either design** | **L0 — never measured** |
| **index bandwidth achievable** | **L0 — never measured** |

## 7. Not proven

1. **INT6 requirement at 1.5B+.** Highest-value open question, cheapest test.
2. **ASIC area in mm².** Every number here is transistors, not layout.
3. **Energy.** Neither design has ever been measured. The whole
   performance/watt story is unmeasured.
4. **Index bandwidth** `M·K·b` per cycle — the constraint that could still kill
   a MAC design too.
5. **int8 KV PPL cost.** Unmeasured; KV is 33% of the byte stream at 32k on
   0.5B.

## 8. Should we buy an FPGA?

**Yes — one, and only to measure index bandwidth.**

- Board: **ALINX AX7A200B (XC7A200T), $389.**
- Tile: **B=6, K=8, M=32** (6-bit, since INT6 is the passing format).
- Purpose: measure whether BRAM can feed `M·K·b = 1,536 bits` per cycle
  (38 GB/s at 200 MHz), and get a real fmax.
- **Do not** build a 64-channel or 256-tile prototype: at 3.6× MSA cost and
  unmeasured bandwidth, that would be building on an assumption.

## 9. What tile to implement

```
MAC tile: M=32, K=8, ACT_W=8, W_W=6, ACC_W=32, Q4.12 -> replaced by
          exact-int32 + one fp32 scale (the E4 finding)
          ~1,700 transistors-equivalent per token-visit
```

## 10. Next stage

```
1. RTL-simulate int5_mac_tile/int6_mac_tile against the Python model
   (E1 proved it in software only — the RTL was never simulated)   [free, 1 day]
2. Run E3 on Qwen2.5-1.5B with 2 windows x 1 segment as SCREENING,
   then 20x2 for the winner                                       [free, GPU-less: slow]
3. Instantiate msa_param_check in the tile; add grouped formal    [free, 2 days]
4. Buy the AX7A200B and measure index bandwidth                   [$389, 3 weeks]
5. Measure int8 KV PPL cost                                       [free, 2 days]
```

## 11. What can honestly be shown to investors/engineers

- MSA ≡ INT5 MAC, proven on 10,000 vectors — a **negative** result for MSA,
  delivered with evidence.
- INT4 fails, INT5 marginal-fails, INT6 passes, with confidence intervals.
- A working, formally-checked MSA tile with a mutation-tested regression suite.
- Tile count and TTFT derived from first principles, correcting a 50× error.

## 12. Claims that must NOT be used in a presentation

| claim | status |
|---|---|
| "MSA halves weight memory" | **WITHDRAWN** — same 5 bits either way |
| "1.4 ms TTFT" | **WITHDRAWN** — 1.0–3.3 s at realistic tile count |
| "256 tiles" | **WITHDRAWN** — 2–5 for decode |
| "6.6 W" | **WITHDRAWN** — 23 W at 0.12 nJ/B, 55 W at measured 0.354 |
| "MSA is 39–88× worse" | **OVERSTATED for ASIC** — 3.6×; the 39× is FPGA-only |
| "INT5 passes accuracy" | **FALSE** — 1.0669 with CI excluding 1.05 |
| "60 mm² die" | **UNVERIFIED** — no PDK synthesis |
| "5.1875 b/w" | **WITHDRAWN** — that figure charged the codebook once per macro |
| "energy advantage" | **UNMEASURED** |

---

# One paragraph

Norn should build an **INT6 (6.25 b/w) conventional MAC accelerator with
LPDDR5X**, not MSA. MSA is functionally identical to a MAC storing the same
5-bit weights, and its select network costs 3.6× an entire MAC tile even in
transistor count — with a break-even multiplier price (2,000+ transistors) that
no standard cell approaches. The one open question that can still change the
memory budget is whether 1.5B models tolerate INT5; that costs nothing to test
and should be run before any tape-out. The $389 FPGA is justified for one
measurement only: whether the weight-index bandwidth the tile needs is
achievable at all.
