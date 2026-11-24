# Norn — Final Report

**Date:** 2026-11-22.
**Basis:** four independent research agents (3,500 lines in `../NORN_RESEARCH/`),
the existing Norn project (2,000+ tests, phase 5 measurements), and a working
digital datapath implemented during this investigation.

**Method note.** Where the agents' claims were load-bearing I re-verified them
myself rather than trusting the reports. The most important re-verification: I
scraped `api.taalas.com/metrics` three times and computed decode =
**16,041 tok/s**, prefill = **25,728 tok/s**, ratio **1.60×** — reproducing Agent
1's central finding from raw data. I also reran the quantisation measurement on
real weights rather than citing phase 5.

---

## 1. What is Taalas?

A Toronto company (founded Aug 2023) that etches a model's weights into a chip's
metal layers. One product shipped, **HC1**: an 815 mm² TSMC N6 die with 53e9
transistors holding **Llama-3.1-8B only** at a 3-bit/6-bit mix, on a ~200–250 W
PCIe card, ten cards per 2.5 kW server. Raised $219 M, spent $30 M to first
silicon with 24 people. **AMD announced its acquisition on 2026-08-06**, ~$2.9 B
per AMD's own 10-Q, closing Q4 2026. `[FACT]`

## 2. How does its technology work?

Two memory regions and one trick. **Mask-ROM "recall fabric"** holds weights,
programmed at tape-out by changing **two metal layers**. **SRAM "recall fabric"**
holds the KV cache and LoRA adapters. The trick, per the patents
(`US20250123802A1`, `US20250225198A1`): build `2^B` multipliers that compute
`x · v_i` for every representable weight value, then **select** the right product
per weight instead of multiplying by the weight. The cell stores an index or a
metal connection, not a value. `[FACT]`

## 3. What did we learn from the patents?

Nine families, all naming Ljubisa Bajic. Five core mechanisms `[FACT]`:

1. **Configurable connectivity mesh** — the weight *is* the wiring; the cell is one
   access transistor; `2^B` metal rails per cell carry pre-multiplied products.
2. **Parameter encoding** — the same collapse with a ROM-stored address driving a
   `2^B`:1 mux; works with ordinary memory, and the only one buildable on an FPGA.
3. **Multibit analog ROM** (`US12712039B2`, the only *granted* patent) — a cell
   drain wired to one of N LDO rails; read by a comparator ladder biased by *the
   same* regulators, so drift cancels.
4. **Model core + fine-tuning portion** — mask-ROM base plus writable adapter;
   this is the commercial architecture, and its claim 1 is very broad.
5. **Codebook pointers in registers** — rewriting 32 registers re-quantises the
   whole model without touching the array.

The **area arithmetic that explains the 3-bit choice** `[ESTIMATED]`: a flat mesh
costs `2^b` rails per cell, so at 8.03e9 weights and 40 nm metal, `b=3` is 139 mm²
and `b=4` is 277 mm². That is why HC1 shipped 3-bit and why "3+6-bit" is most
likely two 3-bit planes summed ×8. **Not proven** — no die photo exists.

## 4. What did the open implementations confirm?

Almost nothing, and that is the finding.

- **`msa-simulator`** is **real** — 22/22 tests pass, and Agent 3 reimplemented it
  from scratch in numpy with **0/8192 code mismatches**. Then measured what the
  README does not: MSA vs true fp32 is **+16.9 dB SQNR, 14.3% relative L2 error**,
  because "zero accuracy loss" compares against *already-quantised* weights.
- **`OpenTaalas`** has **no softmax** (`grep -c exp` = 0), a RoPE stub, placeholder
  GDS (234-byte outline rectangles), no CI, and its own `docs/` contradict its
  README.
- **`taalas-hc1-hc2-asic`** has real RTL but **fabricated numbers**: the 16,850
  tok/s comes from a retro-fitted constant `1298.245614` (the literal `1300.0` two
  lines above yields 16,827); "200/200 mutants killed" is a 121-line script with
  **zero subprocess calls**; the "Llama-3.1-8B ROM" is `torch.randn`.
- **`liuyaohao1030/taalas`** is the most honest: measured on real Vivado PnR,
  shared-LUT saves **−29.4% LUT and −13.9% power**, not 14×.

## 5. Which claims remain unproven?

| claim | status |
|---|---|
| Taalas' 17k tok/s | **corroborated** at 16,041 by their own telemetry, not independently benchmarked |
| "sub-millisecond inference" | **false** for anything a user sees: TTFT 18.9 ms, hardware time 46.4 ms |
| "10× faster / 20× cheaper / 10× less power" | **no methodology published**; the same launch was quoted as 10×, 48× and 73× depending on baseline |
| "one transistor per 4-bit multiply" | **not supported** by die arithmetic: 53e9/8.03e9 = **6.6 transistors per parameter** |
| 2-month model turnaround | **never demonstrated twice**; the promised second model is ~9 months late |
| context length | **never published**; no request in 365k exceeded 8k prefill tokens |
| HC2 at 20B/die | **announced, not shipped** |

## 6. Which ideas are useful for Norn?

Four, of decreasing value:

1. **Select instead of multiply.** The one durable idea, and it is arithmetic, not
   a patent: `M·K → 2^B·K + M` multiplies.
2. **Per-group scales on top of it.** Not in any patent and my addition: a scale
   indexed by the *reduction* group is free in the sharing sense and buys ~2 dB.
   `[MEASURED]`, `[HYPOTHESIS]` as an architecture choice.
3. **Their latency decomposition** — `pre_enqueue → queue → dispatch → hardware →
   emit → egress → finalize` — is a better budget template than anything in the old
   Norn, written by people who debugged a real PCIe device.
4. **Codebook-in-registers** — re-quantise without a respin, useful for calibration.

Rejected: mask ROM (needs a respin per model), the analog multibit ROM (adds noise
to a project already limited by noise), and "train the model against the chip"
(`WO2026044403A1` is a method claim and the highest legal exposure — `RISKS.md` R11).

## 7. What was wrong with the old Norn?

Not its methods — its *architecture*. The old project was evidentially strong and
architecturally wrong. Specifically:

- **Analog CIM's advantage was overstated.** After correcting the accounting, the
  array contributes **1.117–3.013×** over a digital NVM machine, not 18×. That is
  the project's own measurement (`02_CLAIMS.md` E5), not an outside opinion.
- It needed **255 conductance levels, ≤1–2 Ω wire and ≤50 µW ADC offset**, none of
  which exist in production, and at INT5 the array measured **24.09 dB against a
  26.4 dB requirement** — a 2.3 dB miss at *any* wire resistance.
- Its RTL was absent (0 `.sv` files) and readiness was 0.5192.
- Yet its real achievements were substantial and are kept: 720 measured
  quantisation windows, a nodal solver validated on 6,750 circuits, a measured
  GPU energy figure (0.7015 J/token), and a discipline about evidence.

## 8. Which architecture did we choose?

**A PCIe card with LPDDR5X weight storage and a digital MSA datapath**, targeting
a 1.5–3B model at 32k context, ≥60 tok/s, ≤12 W, ≤$350 retail.

## 9. Why this one?

Because it is the only configuration where every hard constraint is met at once:

| constraint | how it is met |
|---|---|
| accuracy | 5-bit codebook, measured 26.4 dB SQNR; 4-bit including MXFP4 fails |
| model agility | rewritable DRAM, no respin |
| cost | at 1.5B, DRAM is $23 of a $137 BOM |
| power | 6.6 W — no aux connector, no fan, no VRM engineering |
| testability | bit-exact against a Python model; formal; mutation-tested |
| no exotic process | 28 nm logic + commodity LPDDR5X |

The alternative — the analog ReRAM crossbar — fails on measured device
requirements and buys at most 3× energy for the loss of rewritability.

## 10. How does it store weights?

5-bit codebook indices, packed, in LPDDR5X on the card. One 32-entry codebook of
int8 levels plus a Q4.12 scale per 32 weights. **0.98 GB for a 1.5B, 5.23 GB for
an 8B.** `[ESTIMATED]` `PERFORMANCE_MODEL.md` §4.

## 11. How does it compute?

`B=5` targets `K=64, M=256` per tile, 100 MHz:

```
cand[k][i] = x[k]·level[i]           32×64 = 2048 multiplies
sel[m][k]  = cand[k][idx[m][k]]      256×64 = 16,384 selects (no arithmetic)
acc[m]     = Σ_k sel[m][k]           256 adders of depth 6
out[m]     = round(acc[m]·s/4096)    256 multiplies
```

**2,304 multipliers against 16,384 for a classical array — 7.1×**, confirmed by
synthesis (`$mul` count equals `2^B·K + M` in all 9 measurable shapes).

## 12. How does it do attention?

Conventional digital: int8 QKV projections through MSA tiles, RoPE on Q and K,
`Q·Kᵀ` into int32, **fp32 softmax with max-subtraction**, then `p·V`. Softmax
stays fp32 because a 49% logit clip cost **+32% PPL** in phase 2.

## 13. How does it store the KV cache?

int8 in the same LPDDR5X, GQA geometry, **32k maximum**:

| model | 4k | 32k int8 | 32k fp16 |
|---|---|---|---|
| 1.5B | 0.06 GB | 0.47 GB | 0.94 GB |
| 8B | 0.27 GB | 2.15 GB | 4.29 GB |
| 14B | 0.34 GB | 2.68 GB | 5.36 GB |

At 8B/32k the KV is 41% of the weight traffic and costs 30% of throughput (47 → 33
tok/s). **GQA is a hard requirement**: with MHA these numbers would be 4× larger.

## 14. How does model updating work?

Three levels, and no promise beyond them:

1. **Full model swap** — supported. Write new weights, new codebook, new scales,
   new schedule. Minutes, not months. This is the main advantage over Taalas.
2. **Adapter / LoRA** — supported in principle: a small writable delta applied in
   the vector unit. **Not implemented.**
3. **Partial weight update** — supported (any subset of weights can be rewritten).

What is **not** promised: mid-generation model switching, or that every model will
run efficiently. A model whose projection widths are small relative to `2^B=32`
will not benefit from the datapath at all.

## 15. How does it scale?

- **Within a card:** more tiles; the tile is a parameterised module, and the
  multiplier count is linear in `K·2^B` and `M`.
- **Across cards:** pipeline parallelism, one card per layer range. This is the
  only option without a high-speed interconnect, and it makes latency grow
  linearly with card count.
- **Not tensor parallelism**, because PCIe cannot carry the all-reduce traffic at
  useful rates (12 GB/s vs the ~0.6 GB/token a 100B model would need).

## 16. What model size does the first prototype support?

- **On the FPGA (Artix-7, 1.64 MB BRAM):** no complete model. Stage 8 streams
  weights from DDR3 at 3.2 GB/s → **~3 tok/s on a 1.5B**, or run a 100–200M model
  partially cached. Enough to prove the pipeline, not a product.
- **On the first ASIC (1.45 GB of LPDDR5X):** **1.5–3B at 32k** comfortably;
  8B needs 7.5 GB and a 256-bit bus.
- **Target for the first product:** **1.5–3B**.

## 17. How would 100B be reached in future?

Not on one card. The arithmetic that decides it `[ESTIMATED]`:

```
100B at 5 bits          = 65 GB of weights (73.8 GB with metadata+ECC)
20 tok/s needs          = 1.48 TB/s  -> GDDR7-512 or 2x HBM3E
28 nm mask ROM for 65 GB = 2.2-2.6 reticles -> >=3 dies
power                   = 400 W, 3 slots
retail                  = $5,000-9,500, dominated by a $9,499 Mac Studio
```

**A realistic 100B shape is 4 cards × 32 GB over Gen5 x8, ~$6,500–9,000, 300 W** —
a system, not a card, and still beaten on power by unified-memory machines. Norn
should not chase it until the 1.5B product exists.

## 18. How much memory is needed?

| model | weights | KV 32k int8 | total |
|---|---|---|---|
| 1.5B | 0.98 GB | 0.47 GB | **1.45 GB** |
| 3B | 1.95 | 2.42 | **4.37 GB** |
| 8B | 5.23 | 2.15 | **7.38 GB** |
| 14B | 9.11 | 2.68 | **11.8 GB** |
| 30B | 19.53 | 4.29 | **23.8 GB** |

## 19. What performance is expected?

**These are model outputs with stated formulas, not measurements of Norn.**

| product | BW | tok/s | note |
|---|---|---|---|
| 1.5B, LPDDR5X-128 | 122.9 GB/s eff. | **126** | compute-bound, not bandwidth-bound |
| 3B, LPDDR5X-128 | 122.9 | **63** | |
| 3B, LPDDR5X-256 | 245.8 | **126** | |
| 8B, LPDDR5X-256 | 245.8 | **47** | 33 at 32k context |
| 14B, LPDDR5X-256 | 245.8 | **27** | |

The bandwidth model is calibrated: it predicts 4.8 tok/s for a dense 70B on a
273 GB/s DGX Spark, and the measured value is **4.78**.

## 20. What power is expected?

| product | power | mechanical |
|---|---|---|
| 1.5B | **6.6 W** | 1-slot, passive, no aux power |
| 3B | 9.9 W | 1-slot, passive |
| 8B | 21 W | 2-slot, low-speed fan |
| 14B | 34 W | 2-slot |
| 30B | 67 W | at the 75 W slot limit |

Energy per token at 1.5B: **0.120 J**, against the **measured 0.7015 J/token** for
a 0.5B fp32 model on an RTX 5060 — a 5.8× win, from not moving weights rather than
from clever arithmetic.

## 21. What is the preliminary BOM?

| product | BOM | retail (2.5–3.5×) |
|---|---|---|
| **1.5B, 128-bit** | **$137** | **$342–479** |
| 3B, 128-bit | $163 | $408–571 |
| 8B, 256-bit | $272 | $680–952 |
| 14B, 256-bit | $381 | $953–1,334 |
| 100B (multi-die) | $2,035 | $5,088–7,123 |

Dominant cost: **the ASIC below 3B, DRAM above 3B.** The mask set ($1.2 M) is
$12/die at 100k units and $120/die at 10k — so volume, not process choice, decides
the BOM.

## 22. Which FPGA prototype should be built first?

**ALINX AX7A200B, XC7A200T, $361–389.** 740 DSP, 1.64 MB BRAM, PCIe Gen2 x4, 1 GB
DDR3. Stage 5: one `msa_tile` at `B=5, K=8, M=32`, running the same 62 vectors as
the Verilator bench, reporting LUT/DSP/BRAM and **achieved index bandwidth**.

The Artix is chosen *because* its DDR3 is slow: it forces the design to confront
the bandwidth wall instead of hiding behind HBM. **Do not buy an Alveo** — as of
Vivado 2026.1 Alveo left the free tier, so it is $4,747 plus a licence, and it
still streams weights over PCIe.

## 23. Which components must be bought?

| item | cost |
|---|---|
| ALINX AX7A200B | $389 |
| USB-JTAG cable | $25 |
| 12 V PSU + ATX breakout | $40 |
| shunt + INA219 (energy measurement) | $15 |
| Genesys 2, only if the Artix saturates | $1,244 |
| **minimum** | **$469** |

Vivado free Basic tier covers all 7-series.

## 24. What must be built ourselves?

| component | effort | state |
|---|---|---|
| MSA tile RTL | done | verified |
| vector unit (RMSNorm, RoPE, SiLU, softmax, residual) | 6–8 wk | not started |
| attention engine + KV controller | 4–6 wk | not started |
| requantiser | 1–2 wk | port from `05_CODE/norn/digital/requant.py` |
| scheduler | 3–4 wk | not started |
| PCIe endpoint + DMA + Linux driver | 4–6 wk | not started |
| `libnorn` + local OpenAI-compatible server | 3–4 wk | not started |
| **model→schedule compiler** | **largest, uncosted** | not started |
| model→5-bit quantiser with codebook+scales | 1–2 wk | port from `05_CODE/norn/digital/quant.py` |

## 25. Which experiments are needed before an ASIC?

In order, each falsifiable:

1. **Q2** — is 5 bits still the floor on a 3B? *Software, 1 week. Can change `B`.*
2. **Q5** — is 1 TB/s index bandwidth achievable? *FPGA stage 5, $450.*
3. **Q1** — will anyone pay for the speedup? *2 weeks, $500. Can kill the product.*
4. **Q7** — does per-group scaling improve PPL, not just SQNR? *1 week.*
5. **Q4** — does hardware softmax preserve PPL? *1 week, then stage 7.*
6. **Stage 8** — 512 greedy tokens identical to a GPU.
7. **Stage 9** — measured J/token within 2× of the model.
8. **Counsel** — is F2's method claim (`US20250225198A1`) a bar to shipping?

**Only after all eight: tape-out.**

## 26. What are the main remaining risks?

| risk | severity | cheap test? |
|---|---|---|
| **index bandwidth** (1 TB/s may be unachievable) | **existential** | yes, $450 |
| **nobody pays for 60 tok/s over a Pi** | **existential** | yes, $500 |
| F2 method-claim exposure | high | no, counsel |
| 8× multiplier win ≠ 8× speedup | high | stage 5/9 |
| accuracy floor higher than 5 bits at 3B | medium | 1 week |
| prefill stuck at 1.6× decode | medium | software model |
| softmax numerics | medium-high | 1 week |
| DRAM price volatility | medium-high | external |
| FPGA→ASIC transfer | medium | sky130 run |

**The two existential risks cost under $1,000 together to retire.**

---

# The first ten actions

Ordered so that each one can invalidate something before money is spent.

### 1. Rerun the quantisation sweep on a 3B model (1 week, $0)
`scripts/exp_codebook_sqnr.py` on Qwen3-4B or Llama-3.2-3B, then a PPL sweep on
20 windows. **Gate:** if the cheapest passing format is ≤5.0 b/w, `B` can drop to
4 and the datapath gets 2× cheaper. If it needs >5.5, every BOM number moves.
*Answers `OPEN_QUESTIONS.md` Q2. Highest value per hour in the whole project.*

### 2. Run the per-group-scale PPL comparison (1 week, $0)
Same models, with and without `s[g]`, at matched bit rate. **Gate:** if per-group
scaling does not improve PPL, delete `rtl/msa_tile_grouped.sv` from the product
plan and simplify. *Q7. Shares work with action 1.*

### 3. Interview 20 potential buyers (2 weeks, ~$500)
Ask specifically: (a) would you pay $350 for 5–10× the tokens of a $150 SBC;
(b) would you accept a card that cannot change models. **Gate:** fewer than 10 of
20 ranking speed above price kills the consumer product and redirects to IP.
*Q1 and Q12. The only action that can end the project.*

### 4. Buy the board and complete FPGA bring-up ($469, 1–2 weeks)
ALINX AX7A200B, PCIe enumeration, one BAR register read from userspace, one LED.
*`FPGA_ROADMAP.md` stage 4. De-risks the boring part early.*

### 5. Put one MSA tile on the board and measure index bandwidth ($0, 3 weeks)
Run the 62 existing vectors on hardware; report LUT/DSP/BRAM, fmax, and **achieved
weight-index bandwidth**. **Gate:** below ~400 GB/s the `K=64, M=256` shape is
wrong and must shrink. *Q5, `RISKS.md` R1 — the top technical risk.*

### 6. Write the cycle model for prefill and memory (2 weeks, $0)
Model batched prompt processing and LPDDR bursts. **Gate:** if prefill cannot beat
2× decode, the product is agents-and-short-prompts only and the documentation must
say so before any customer sees a spec sheet. *Q3.*

### 7. Implement softmax and measure PPL (1 week model, then stage 7)
fp32 softmax with max-subtraction in the reference model, then in RTL. **Gate:**
PPL-ratio < 1.05 on a 100M model. *Q4, `RISKS.md` R3.*

### 8. Close the saturation and reset coverage gaps (2 days, $0)
Instantiate the tile at `ACC_W=24` so overflow is reachable; wire the reset
contract from `05_CODE/norn/digital/reset.py`. **Gate:** every path in
`msa_tile.sv` is exercised by at least one vector. *Q8, `VERIFICATION_PLAN.md` §6.*

### 9. Get patent counsel on one question ($5–15k, 3 weeks)
Does `US20250225198A1` claim 1 ("multiply all values, store addresses, select")
read on Norn's tile? If yes, evaluate computing products lazily per group rather
than precomputing all `2^B`. *`RISKS.md` R13. Do this before any public disclosure
of the datapath or any fundraising material.*

### 10. Do not start the ASIC until actions 1, 3, 5 and 6 have all passed
The old project's most expensive lesson is that a plausible model is not evidence.
Every number in `PERFORMANCE_MODEL.md` beyond §2 is a formula; the point of
actions 1–9 is to replace the important ones with measurements before spending
seven figures on masks.

---

## What this investigation actually produced

**Research:** 3,500 lines across four independent reports, with every failed fetch
logged, every claim tagged, and the two most load-bearing Taalas numbers
independently re-derived from the raw telemetry endpoint.

**Engineering:** a working, formally-verified digital datapath with a
mutation-tested verification suite, an independently-reproduced quantisation
result, a measured multiplier cost that confirms the architecture's central
formula, and 13 of its own bugs documented.

**Judgement:** a decision to abandon the project's founding analog architecture
on the strength of its own measurements, and a decision to reject the 100B target
with the arithmetic shown rather than deferred.

The one sentence that matters: **Norn's advantage is not exotic physics, it is
that the weights stay on the card and the multiplier leaves the weight path — and
whether that is worth $350 is a question that costs $500 to answer.**
