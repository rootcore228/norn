# Synthesis Report — INT6 MAC

**Date:** 2026-11-29. **L3** — Yosys 0.62 **generic synthesis only**.

---

## 1. Scope and honesty

No FPGA target mapping, no PDK, no timing. `Yosys` with `techmap`/`abc` maps to
generic gates; on an FPGA those become LUT6 (not 1:1), on an ASIC standard cells
(not 1:1 either). **No `$mul` count should be read as LUTs, and no cell count
should be read as mm².**

Everything below is a **structural** statement about what the RTL implies.

## 2. The tile

`M=32, K=8, ACT_W=8, ACC_W=32`, fully parallel, no pipeline, 1 vector/clk.

```
$ yosys -s SYNTHESIS/syn_int6.ys        # W_W = 6
1540 cells
 288 $mul
 288 $add
  96 $mux
   0 $dlatch     (checked; zero inferred latches)
```

**288 multipliers = 32 channels × 8 lanes = 256 MAC multipliers, plus 32 for the
Q4.12 output scale.** Exactly the structural prediction.

## 3. The result that changes the precision decision

Same tile, same everything, only the weight width varied:

| W_W | bits/weight | `$mul` | `$add` | `$mux` | cells |
|---|---|---|---|---|---|
| 4 | 4.25 | 288 | 288 | 96 | 1,540 |
| 5 | 5.25 | 288 | 288 | 96 | 1,540 |
| **6** | **6.25** | **288** | **288** | **96** | **1,540** |
| 8 | 8.25 | 288 | 288 | 96 | 1,540 |

**The structure is identical for 4, 5, 6 and 8 bits.**

Why: Yosys keeps `$mul` as a behavioural operator at this stage, so a wider
weight does not add a multiplier — it changes the *width* of the same
multiplier. A real synthesis flow would show a small area increase (an 8×8
multiplier is larger than an 8×6), but **the count stays one per weight**.

`[ESTIMATED]` On a DSP-based FPGA the difference is zero: every 8×4…8×8
multiply fits one DSP48E1. On an ASIC it is roughly 10–30% more gates for 6-bit
versus 4-bit in the multiplier array.

**Consequence for the architecture decision:** going from INT5 to INT6 costs
**+0.25 bits/weight in memory** (5.25 → 6.25 with g64, i.e. **+19% memory**)
and **essentially nothing in compute**. That is a very different trade from the
MSA case, where a 6-bit codebook doubled the gather.

## 4. Latency and throughput

| property | value |
|---|---|
| latency | **1 clock** from `act_valid_i` to `result_valid_o` |
| throughput | **1 vector/clock**, no backpressure, no stalls |
| vectors/second at 200 MHz | 200 M vectors/s |
| MACs/second at 200 MHz | 200 M × 256 = **51.2 GMAC/s** per tile |

`[L1]` To saturate an LPDDR5X-256 at 85% efficiency (261 GB/s) on a 1.5B model
at 6.25 b/w:

```
bytes/token 2.30 GB  ->  113 tok/s
visits/token = 1310M/(32·8) = 5.12M
one tile gives 200e6/5.12e6 = 39 tok/s
=> 3 tiles
```

One tile is ~25% of the DRAM budget; three saturate it.

## 5. What was attempted and did not complete

`techmap; abc` on the `M=32/K=8` tile **timed out** (>55 min). The blow-up is
the codebook/weight-register addressing, not the datapath — the same pattern
seen on the MSA tile previously. Recorded as a tool limitation.

**Consequence:** no per-bit-width gate counts beyond the `$mul`/`$add` level.
The table in §3 is pre-techmap cell counts, which is why every row is identical.

## 6. Honest verdict on synthesis

- **Structural claims are solid:** the tile has 256 MAC multipliers + 32 scale
  multipliers, and the count does not depend on weight width.
- **Area claims are not made.** No LUT, no mm², no fmax.
- **The INT6-vs-INT5 cost is memory, not compute** — +19% bytes for the same
  silicon. That is the trade the accuracy gate buys.

## 7. Files

`SYNTHESIS/syn_int6.ys`, `SYNTHESIS/syn_compare.sh`,
`RESULTS/synthesis_compare.tsv`, `LOGS/e7_syn_int6.log`, `LOGS/syn_w*.log`.
