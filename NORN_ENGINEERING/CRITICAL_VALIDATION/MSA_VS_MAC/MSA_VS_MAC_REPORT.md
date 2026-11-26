# MSA vs Conventional MAC

**Date:** 2026-11-26. `[SYNTHESISED]` — Yosys 0.62 generic synthesis. **No FPGA
device mapping, no timing, no measurement.** Both designs are in
`rtl/mac_tile.sv` and `../NORN_NEXT_COPY/rtl/msa_tile.sv`.

---

## 1. Fairness contract

Both blocks have identical:

- ports (`act_i`, weight load, `scale_i`, `result_o`, `valid`, `ovf`)
- `ACT_W=8`, `ACC_W=32`, Q4.12 scale stage with round-half-away-from-zero
- balanced adder tree of the same depth over K
- registered output, sticky overflow

**The MAC is given the easier job:** it stores 8-bit weight *values* where MSA
stores 5-bit *indices*. Any advantage MSA shows is therefore a lower bound.

The one difference is how the product is produced: MSA builds `2^B` candidate
products and gathers by index; MAC places one multiplier per weight.

## 2. Measured multiplier counts

| shape | MSA `$mul` | predicted `2^B·K+M` | MAC `$mul` | predicted `M·K+M` | MSA/MAC |
|---|---|---|---|---|---|
| B=5 K=8 M=32 | 288 | 288 | 288 | 288 | **1.00×** |
| B=5 K=8 M=64 | 320 | 320 | 576 | 576 | **1.80×** |
| B=5 K=8 M=128 | 384 | 384 | 1152 | 1152 | **3.00×** |
| B=5 K=16 M=64 | 576 | 576 | 1088 | 1088 | **1.89×** |
| B=5 K=16 M=128 | 640 | 640 | 2176 | 2176 | **3.40×** |
| B=4 K=16 M=64 | 320 | 320 | 1088 | 1088 | **3.40×** |

**Observed equals predicted in 6/6 shapes, for both architectures.** The
formulas are correct.

At `M = 8` and `M = 16` MSA **refused to elaborate** (`M < 2^B = 32`), which is
the elaboration check doing its job: below `M = 2^B` the select network costs
more than the multipliers it replaces.

## 3. The crossover — the central result

```
MSA wins iff  M > 2^B,  and the win approaches M/2^B
```

At `M = 2^B` (M=32, B=5) the two designs cost **exactly the same 288
multipliers**. MSA's advantage is zero at that point and grows only as the
output width exceeds the codebook size.

For a real transformer FFN (K=4864, M=896) that is:

```
MSA : 2^5·4864 + 896 = 156,544
MAC : 896·4864 + 896 = 4,359,680
ratio = 27.9×
```

So the architecture claim is **conditionally true**: MSA pays in transformer
projections (M in the thousands), and does not pay in small matrices.

## 4. Generic cell counts — the uncomfortable number

| shape | MSA cells | MAC cells | MSA/MAC |
|---|---|---|---|
| B=5 K=8 M=32 | 59,718 | 1,541 | **38.8×** |
| B=5 K=8 M=64 | 119,078 | 3,077 | **38.7×** |
| B=5 K=16 M=64 | 497,702 | 5,637 | **88.3×** |
| B=5 K=16 M=128 | 994,790 | 11,269 | **88.3×** |

**MSA uses 39–88× more total gates despite using 1.8–3.4× fewer multipliers.**

The reason: the `2^B·K` candidate bank is instantiated *per lane* and each
candidate feeds a wide gather network, and the codebook load logic expands to
58,143 `$eq` cells (32 registers × 8-bit address compare). Yosys reports those
as generic gates.

**Caveat, stated clearly:** on a real FPGA the `$mul` maps to a DSP48 slice
(one slice each) while the gather and codebook logic map to LUTs. 740 DSP per
Artix-7 XC7A200T means the MAC's multiplier count is the binding constraint
there, and generic gate counts are **not** a reliable proxy. This number is
`[SYNTHESISED]` generic cells, not area, and must not be quoted as area.

## 5. Answers to the seven questions

**1. Does MSA give an area advantage?**
**Unknown at this evidence level.** It needs 1.8–3.4× fewer multipliers but
39–88× more generic gates. Which dominates depends on the target — on FPGA the
DSP count dominates (MSA wins), on ASIC the mux network may dominate (MSA
loses). **No mm² can be produced without a PDK synthesis run**, which has not
been done.

**2. Does MSA give an energy advantage?**
**Not measured.** No energy measurement exists for either design. Any claim
would be a formula. The previous project's own lesson (`02_CLAIMS.md` D5) is
that per-MAC energy arithmetic was wrong by 92× when it ignored that the DAC is
per-row and the ADC per-column.

**3. Which is faster?**
**Not measured.** Both are fully parallel and one output vector per clock in
simulation. Real fmax needs a timing run against a device, which is absent.

**4. Which is more efficient at decode (batch=1)?**
Neither — **decode is memory-bound, not compute-bound.** At batch 1 the token
rate is `bandwidth / weight_bytes`, and the compute block is idle most of the
time (`PERFORMANCE_MODEL.md` §1). MSA's multiplier saving does nothing for
decode, because decode is limited by DRAM.

**5. Which is more efficient at prefill?**
Prefill is compute-bound, so prefill is where MSA's multiplier reduction
actually matters. `[ESTIMATED]` at batch 512 × 512 tokens the arithmetic
intensity rises by ~256×, and the tile becomes utilisation-limited rather than
bandwidth-limited — which is exactly the regime where 27.9× fewer multipliers
helps. **This is the strongest technical argument for MSA and it applies to
prefill only.**

`[ESTIMATED]` Crossover: utilisation reaches 50% at roughly
`batch × seq ≈ 2 × (DRAM bandwidth / weight bytes)` — for an 8B model on
245 GB/s that is batch×seq ≈ 300 tokens. Below that, MSA's compute advantage is
invisible.

**6. Under what conditions is MSA justified?**
Three conditions, all necessary:
- `M > 2^B` by a wide margin (transformer projections: yes; LM head: borderline)
- the workload is compute-bound (prefill or large batch), not decode
- the mux/gather network does not dominate area on the target process

**7. Is it worth keeping MSA at all?**
**Yes, but for the opposite reason to the one usually given.** Not because it
saves multipliers at decode (it does not help there), but because it is the only
way to make a *weight-stationary* datapath where the weight is an index rather
than a value — which halves weight storage (5 bits vs 8) and therefore halves
the DRAM traffic that actually limits decode.

**That is the real argument: MSA buys bandwidth, not compute.** The multiplier
reduction is a secondary effect.

## 6. What would settle this

| question | experiment | cost |
|---|---|---|
| area on ASIC | sky130 synthesis of both tiles | $0, ~1 day |
| fmax on FPGA | Vivado on one tile | $414 board |
| energy | FPGA with a shunt | $469 |
| whether prefill is really compute-bound | cycle model | $0, 2 days |

**No decision between MSA and MAC should be made on the evidence available
today.** The multiplier count is established; area, energy and speed are not.
