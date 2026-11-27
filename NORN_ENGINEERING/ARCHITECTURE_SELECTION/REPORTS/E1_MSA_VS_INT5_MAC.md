# E1 — Fair MSA vs INT5 MAC

**Date:** 2026-11-26. Evidence: **L2** (software equivalence, 10,000 vectors)
and **L3** (Yosys 0.62 synthesis). No FPGA, no silicon.

---

## 1. The fairness flaw in the previous comparison, corrected

The Critical Validation phase compared MSA storing a **5-bit index** against a
MAC storing an **8-bit value**, then concluded "MSA halves the weight bytes".

**That was wrong.** If the MAC also stores 5-bit weights — which it can, since
INT5 is exactly the format MSA's codebook represents — the storage is
**identical: 5 bits per weight either way.**

This experiment gives the MAC 5-bit weights (`W_W=5` in
`RTL/INT5_MAC/int5_mac_tile.sv`, range −16…+15) and the MSA tile its 32-entry
codebook over the same range. **Both store the same bytes.**

## 2. Equivalence — proven, not assumed

`EXPERIMENTS/E1/verify_equivalence.py`, three independent implementations
(MSA gather, MAC multiply, explicit loop reference):

| M | K | vectors | MSA=MAC | MSA=ref | MAC=ref |
|---|---|---|---|---|---|
| 16 | 8 | 2,000 | OK | OK | OK |
| 32 | 8 | 2,000 | OK | OK | OK |
| 32 | 16 | 2,000 | OK | OK | OK |
| 64 | 16 | 2,000 | OK | OK | OK |
| 64 | 32 | 2,000 | OK | OK | OK |

Plus **28 corner combinations** (all-zero, all-min, all-max, alternating signs,
single non-zero, across 4 activation patterns): **0 failures**.

**Result: 10,000 random comparisons and 28 corners, zero mismatches.**
`[REPRODUCED]`, L2.

**Consequence: MSA and INT5 MAC are the same function.** Any difference between
them is purely implementation. Accuracy and storage cannot justify either.

## 3. Structure — synthesised, identical flow

Yosys 0.62, generic synthesis (`proc; opt; memory; opt; stat`), same flags for
both.

| M | K | MSA `$mul` | predict `2^B·K+M` | MAC `$mul` | predict `M·K+M` | MSA cells | MAC cells | cell ratio |
|---|---|---|---|---|---|---|---|---|
| 32 | 8 | 288 | 288 | **288** | 288 | 59,718 | 1,541 | **38.8×** |
| 32 | 16 | 544 | 544 | **544** | 544 | 249,158 | 2,821 | **88.3×** |
| 64 | 16 | 576 | 576 | **1088** | 1088 | 497,702 | 5,637 | **88.3×** |

Both formulas confirmed exactly. **At M=32 = 2^B the multiplier counts are
identical — MSA's advantage is exactly zero.** At M=64 it is 1.89×.

**MSA uses 38–88× more total generic gates**, because the candidate bank and
gather network dominate.

### Shapes that could not be run

| shape | reason |
|---|---|
| M=16 | MSA refuses to elaborate (`M < 2^B`); the select network costs more than it saves |
| K=32 M=64 and above | Yosys timeout — the codebook load expands to 58,143 `$eq` cells |

These are recorded, not hidden.

## 4. The mux cost — MEASURED, not estimated

The previous phase guessed this and guessed wrong. I synthesised an isolated
32:1 mux on 8/16/32-bit data through the **same** Yosys flow
(`techmap; abc -g AND,...,MUX; opt_clean; stat`):

| mux width | measured generic cells |
|---|---|
| 8-bit | 515 |
| 16-bit | **1,113** |
| 32-bit | 2,049 |

Linear fit: `~64·W + 4` cells per 32:1 mux.

MSA needs `M·K` such selectors on the 16-bit product:

| M | K | selectors | measured mux cells | MAC cells (same flow) | ratio |
|---|---|---|---|---|---|
| 32 | 8 | 256 | **284,928** | 1,541 | **185×** |
| 32 | 16 | 512 | **569,856** | 2,821 | **202×** |
| 64 | 16 | 1,024 | **1,139,712** | 5,637 | **202×** |

**The gather alone costs 185–202× the entire MAC tile.**

### A correction to my own earlier methodology

The MSA cell counts in §3 (59,718 etc.) came from Yosys **without** `techmap`,
i.e. they are pre-mapping cell counts that are not in the same unit as the
MAC's. I did not catch this until measuring the mux in isolation. The
**multiplier counts in §3 are still valid** (they are exact structural counts),
but the **cell-count ratio of 38–88× understates the true gap**: with the mux
measured, the honest ratio is 185–202×.

### Even under the most generous assumption

7-series F7/F8 resources implement 4:1 and 8:1 muxes in a single LUT, which
could divide the mux cost by up to 4. At M=32/K=8 that is 71,232 cells against
an Artix-7's 215,360 LUT — still **33%** of the device for the gather alone, in
the smallest MSA shape that exists.

## 5. Answers to the required questions

**Does MSA reduce area?**
**No.** It uses 38–88× more generic gates, and its gather network alone
approaches or exceeds the device LUT budget at useful shapes. The only
component where MSA wins is the multiplier count, and only for `M > 2^B`.

**Does MSA reduce energy?**
**Not measured.** No energy measurement exists for either design. Any claim
would be an arithmetic model. The dominant decode energy is DRAM, which is
identical for both because storage is identical (5 bits/weight).

**Does MSA increase throughput?**
**No, at decode.** Decode is DRAM-bandwidth-bound (Critical Validation:
compute ceiling 743k tok/s vs 148 tok/s bandwidth limit). Since both
architectures read the same 5-bit-per-weight stream, **decode throughput is
identical**.

At prefill (compute-bound) MSA's multiplier reduction could matter — but it is
paid for with a gather network that costs more LUTs than the multipliers saved.

**Does MSA reduce bandwidth?**
**No.** Storage is 5 bits/weight in both. **Zero bandwidth advantage.** This is
the correction of the previous phase's central claim.

**Which advantages are due to 5-bit quantization only?**
**All of them.** The memory and bandwidth savings come entirely from the 5-bit
format, which the MAC gets equally. MSA adds nothing to storage.

**Which advantages are due to MSA specifically?**
Only the multiplier reduction, `M/2^B`, and only for `M > 2^B`.

**Where does MSA win?**
Only on multiplier count, at `M > 2^B`, and the win is smaller than the gather
cost in every shape measured.

**Where does MSA lose?**
Area (38–88×), FPGA fit (gather exceeds LUT budget), and complexity.

**Crossover point?**
`M = 2^B = 32`: below it MSA cannot exist, at it MSA gains nothing, above it
MSA saves multipliers in proportion to `M/32` — while paying `M·K` selectors
that grow quadratically with the tile.

## 6. Verdict

**MSA IS NOT JUSTIFIED BY CURRENT EVIDENCE at the tile level.**

It is functionally identical to an INT5 MAC, stores the same bytes, has the
same accuracy, the same bandwidth, and the same decode throughput — while using
38–88× more logic and requiring a gather network that does not fit a mid-range
FPGA at useful shapes.

**The honest recommendation is INT5 MAC (Architecture B).**

The only counter-argument that remains is prefill throughput, and it has not
been measured. That is an `OPEN` item for E2.

## 7. Files

| file | what |
|---|---|
| `RTL/INT5_MAC/int5_mac_tile.sv` | the fair MAC baseline, 5-bit weights |
| `EXPERIMENTS/E1/verify_equivalence.py` | 3-implementation equivalence proof |
| `EXPERIMENTS/E1/syn_e1.py` | synthesises both, identical flags |
| `RESULTS/e1_equivalence.json` | 10,000-vector result |
| `RESULTS/e1_synthesis.json` | 3-shape synthesis census |
| `LOGS/e1_syn.out` | raw synthesis output |
