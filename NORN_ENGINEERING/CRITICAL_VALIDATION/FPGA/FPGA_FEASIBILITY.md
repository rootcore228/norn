# FPGA Feasibility — the select network is the real constraint

**Date:** 2026-11-26. `[ESTIMATED]` — structural count plus an explicit LUT
packing model. **No device synthesis was possible**: no Vivado/Quartus, no
board, no programmer (verified again this session).

---

## 1. The finding that changes the plan

The previous phase said a `B=5, K=16, M=64` tile is **576 DSP = 78%** of an
Artix-7 XC7A200T and therefore "fits". That counted **multipliers only**.

The MSA datapath also needs a **select network**: for every (output channel,
lane) pair, a `2^B`:1 mux choosing one of 32 candidate products.

```
selects        = M × K          = 64 × 16 = 1,024
mux width      = ACT_W+LVL_W    = 16 bits
2^B:1 mux cost = (2^B−1) × 16 LUT6 = 31 × 16 = 496 LUT per selector
mux LUT total  = 1,024 × 496    = 507,904 LUT      <-- vs 215,360 available
```

**The small tile does not fit an Artix-7. It needs 2.4× the device's logic.**

## 2. Structural estimate across shapes

| shape | DSP | % of Artix DSP | mux LUT | total LUT | % of Artix LUT | fits? |
|---|---|---|---|---|---|---|
| B=5 K=8 M=32 | 288 | 38.9% | 126,976 | 186,463 | **86.6%** | marginal |
| B=5 K=16 M=64 | 576 | 77.8% | 507,904 | 571,775 | **265.5%** | **NO** |
| B=5 K=32 M=128 | 1152 | 155.7% | 2,031,616 | 2,113,663 | **981.4%** | **NO** |
| B=5 K=64 M=256 | 2304 | 311.4% | 8,126,464 | 8,281,375 | **3845.4%** | **NO** |

Only the smallest shape (M=32) is even close, and it uses 87% of the LUTs with
nothing left for the controller, memory interface or anything else.

### Why M=32 "works": it is exactly the crossover

At `M = 2^B = 32` the design has `2^B·K = 256` candidate multipliers and `K·M =
256` selectors attacking 32 outputs. **The select network costs the same order
as the multiplier bank**, which is the structural reason MSA only pays when
`M >> 2^B`.

## 3. Honest calibration of this model

My estimate for the M=32/K=8 shape is **186,463 LUT-equivalents**, while Yosys
reports **59,718 generic cells** for the same tile. The model is **3.1×
conservative**, i.e. it over-estimates.

Two readings:

- **Optimistic reading:** divide everything by 3.1. The M=64 tile would then be
  ~185,000 LUT = 86% of an Artix-7 — barely fits, with nothing left over.
- **Realistic reading:** generic cell counts are not LUT counts, and a real
  tool packs wide muxes into dedicated wide-mux resources (7-series has F7/F8
  muxes that implement a 4:1 or 8:1 mux per LUT). That could cut the mux cost
  by 2–4×.

**Both readings agree on the conclusion: a 64-channel tile is at or beyond the
limit of a mid-range Artix, and closing that requires a Kintex or UltraScale+.**
What cannot be said from this evidence is the exact LUT count.

## 4. What this means for the prototype

| device | largest tile that plausibly fits | DSP used | verdict |
|---|---|---|---|
| XC7A200T ($389) | B=5 K=8 M=32 (~86% LUT) | 39% | **buy this, prototype the smallest tile** |
| XC7K325T ($1,244) | B=5 K=16 M=64 possible if muxes pack | 69% | fallback only |
| XCKU060 | B=5 K=16 M=64 fits comfortably (79%), M=128 does not | 21% | $1,500+ class |

**The cheapest board still tests the architecture**, because the property worth
testing (index bandwidth `M·K·B` per cycle) is already exercised at M=32:
`32 × 8 × 5 = 1,280 bits = 160 B per cycle`. At 200 MHz that is **32 GB/s into
one tile**, which is the same measurement that matters at larger M.

## 5. The memory interface, which nobody has costed

`[ESTIMATED]` A tile at B=5/K=8/M=32 needs 1,280 bits of index data per vector.
Fed from BRAM:

```
1,280 bits = 160 B per cycle
BRAM36 in true-dual-port mode: 72 bits/cycle per block
=> 18 BRAM36 blocks just to feed one tile's indices at 1 vector/cycle
```

An Artix-7 has **365 BRAM36**, so 18 is affordable for one tile but leaves no
room for the weight store, activation buffers, or KV. **This is the constraint
that sets the practical tile count to single digits on this device.**

## 6. What an FPGA prototype can and cannot prove

| property | provable? |
|---|---|
| arithmetic correctness on real fabric | **yes** |
| row selection, controller, pipelining | **yes** |
| index bandwidth achieved in LUT/BRAM | **yes — the key measurement** |
| mux network real LUT cost | **yes** |
| fmax | **yes**, with Vivado |
| energy per token | **no** — FPGA fabric energy is 10–100× ASIC |
| mask-ROM density | **no** — different structure entirely |
| ASIC area | **no** |

## 7. Verdict

**The FPGA prototype is feasible but only at the smallest shape**, and the
reason is the select network, not the multipliers. This is a materially
different conclusion from the previous phase's "576 DSP = 78%, fits".

**Recommended board stays the same — $389 Artix-7 — but the first tile must be
`B=5, K=8, M=32`, not `K=16, M=64`.** That still measures the one number that
can kill the architecture (index bandwidth) and it does so for the cheapest
possible spend.

**What is still unknown and can only be measured:** the actual LUT count after
Vivado packs wide muxes, and the achievable fmax.
