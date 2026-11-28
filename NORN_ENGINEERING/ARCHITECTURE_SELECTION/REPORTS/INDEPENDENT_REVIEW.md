# Independent Review

**Date:** 2026-11-28. Adversarial pass over this phase's conclusion.
`VERIFICATION/falsify.py`, 10 checks, **1 broken**.

---

## The conclusion under attack

> "INT5 MAC is better than MSA; MSA is not justified by current evidence."

Below, each step is attacked. A broken check is a finding against our own
result.

---

## Checks that held

| # | attack | result |
|---|---|---|
| 1 | was the MAC given a harder job than MSA? | **held** — `int5_mac_tile.sv` declares `W_W=5`; both store 5 bits/weight |
| 2 | were the scale stages different? | **held** — both use Q4.12 with `RND_POS=2048`, byte-identical logic |
| 3 | is the measured mux cost a synthesis artefact? | **held** — 1,113 cells / 496 bit-muxes = 2.24 gates per 2:1 bit-mux, which is physically correct |
| 5 | is the gather comparison one-sided? | **held** — M=32/K=8 gather 284,928 vs whole MAC tile 1,541 = **185×** |
| 7 | is INT5's failure a near-miss that judgement could wave through? | **held** — CI lower bound **1.0575 > 1.05**, an exclusion not a miss |
| 8 | hidden FP32 in the "integer" path? | **held with a caveat** — the matmul operands are integer-valued but stored as float64; sums are exact (max |acc| = 2^23 ≪ 2^53) |
| 9 | are the segments independent? | **held with a caveat** — disjoint slices, but of **one corpus** |
| 10 | does the tile count rest on an unverified clock? | **held as a limitation** — 200 MHz is not measured |

## The check that broke

### "INT6 generalises across model sizes" — **BROKEN**

`e3_1.5b.json` does not exist. Both 1.5B attempts failed:

1. fp32: OOM/swap exhaustion.
2. bf16: memory fine, but did not reach the first format in 57 minutes at 455%
   CPU on a GPU-less host.

**Therefore every statement about which bit width Norn needs is a 0.5B-only
result.** In particular:

- "INT6 g64 is the minimum passing format" is **L2 with n=1 model**.
- It is entirely possible that 1.5B and 3B tolerate 5 bits (larger models
  usually quantise better). That would restore the 5-bit case and halve the
  memory cost.

**This limitation propagates into the architecture decision and is stated
there.**

## The counter-argument we could not break

The reviewer tried to show the area comparison is unfair, and **failed to break
it** — but found a genuine counter-argument that must be recorded:

```
multiplier ratio MAC/MSA:
  M=32  K=8  : 1.00x
  M=32  K=16 : 1.00x
  M=64  K=16 : 1.89x
  M=128 K=32 : 3.67x
  M=256 K=64 : 7.22x
```

**At large tiles MSA's multiplier advantage is real and grows to 7.2×.** If a
future process makes muxes cheap relative to multipliers, MSA becomes viable.
The conclusion below is therefore **"not justified now"**, not **"impossible
ever"**.

## Additional issues the reviewer raises

| # | issue | severity |
|---|---|---|
| A | `int5_mac_tile.sv` RTL was **never simulated** against the model — only synthesised. E1's equivalence proof is software-level. | **high** — a real gap |
| B | `msa_param_check.sv` is not instantiated inside `msa_tile`, so the check does not run unless someone wires it | medium |
| C | no grouped-tile formal properties | medium |
| D | the integer path stores exact integers in float64, which a purist would call an FP32 leak | low (mathematically exact) |
| E | one corpus, two slices — no corpus-level variance | medium |
| F | 200 MHz never measured | medium |

## Verdict of the review

**The core conclusion survives**, on one condition: it must be stated as
"INT5 MAC is preferable **at B=5, on a tile where the gather must be built from
LUTs, with the evidence available today**", not as an absolute.

The three things that could overturn it, in order of likelihood:

1. **1.5B/3B tolerating 5 bits** — would restore the low-memory case, though it
   does not change the MSA/MAC comparison (both would be 5-bit).
2. **A process where a 32:1 mux is much cheaper than measured** — e.g. an ASIC
   with dense transmission-gate muxes rather than LUT fabric. The 185× figure
   is an **FPGA LUT** figure; on an ASIC the ratio is likely far smaller and
   has **not** been measured.
3. **A workload that is compute-bound** (prefill) where the multiplier count
   dominates area instead of the gather.

**Point 2 is the most important caveat in this whole phase:** every MSA cost
number here is measured in **LUT-equivalents for FPGA fabric**. An ASIC
standard-cell mux is a transmission gate, roughly 4 transistors, not 2.24
generic gates. **The ASIC case for or against MSA has not been made.**
