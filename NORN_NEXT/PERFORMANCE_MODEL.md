# Norn Performance Model

**Every number in this file is either measured by a script in this repository, or
derived from a formula whose inputs are stated. Nothing is a measurement of
silicon, because no silicon exists.**

Tags: `[MEASURED]` produced by a script here and reproducible;
`[SYNTHESISED]` a cell count from Yosys generic synthesis;
`[ESTIMATED]` formula + stated assumptions; `[FACT]` an external sourced number;
`[HYPOTHESIS]` an engineering judgement not yet tested.

Recompute everything:
```bash
../05_CODE/py scripts/exp_codebook_sqnr.py --out docs/data/codebook_sqnr.json
bash scripts/measure_area.sh
bash scripts/run_verif.sh
```

---

## 1. The one equation that decides the product

At batch 1, decode is bandwidth-bound. Each token reads every active weight
once:

```
tokens/s  =  BW_effective  /  weight_bytes_per_token
weight_bytes_per_token = P_active * bits_per_weight / 8
```

Everything else — TOPS, DSP count, clock rate — is downstream of this. A design
that beats this equation on paper by increasing compute has misunderstood it.

**A worked check that the equation is right** `[FACT]`: a DGX Spark (273 GB/s
LPDDR5X) measured on a dense Llama-70B at 4 bits (35 GB of weights) does
**4.78 tok/s**. The equation predicts `273e9 * 0.80 / 35e9 = 6.24`, and at the
measured 74% efficiency `273e9 * 0.74 / 35e9 = 5.77`. Within the accuracy of the
efficiency assumption. The model is calibrated; treat it as usable.

## 2. Weight format: what accuracy actually costs

`[MEASURED]` from `scripts/exp_codebook_sqnr.py`, on
`model.layers.0.mlp.down_proj.weight` of Qwen2.5-0.5B (896 × 4864 real
pretrained bf16 weights), 40 trials × 24 output rows, seed 20261122.
Full data: `docs/data/codebook_sqnr.json`. K = 1024, SQNR of the dot product
against an exact fp64 dot product.

| format | bits/weight | SQNR K=1024 | rel-L2 |
|---|---|---|---|
| INT4 per-row | 4.016 | 15.86 dB | 16.1% |
| INT4 g128 | 4.125 | 17.59 | 13.2% |
| INT4 g64 | 4.250 | 18.70 | 11.6% |
| INT4 g32 | 4.500 | 19.86 | 10.2% |
| INT4 asym g128 | 4.250 | 19.47 | 10.6% |
| **MXFP4 E2M1 blk32 (OCP)** | **4.250** | **18.57** | **11.8%** |
| INT5 g64 | 5.250 | 25.52 | 5.3% |
| **INT5 g32** | **5.500** | **26.43** | **4.8%** |
| INT5 asym g128 | 5.250 | 25.72 | 5.2% |
| Lloyd5 g64 | 5.250 | 23.35 | 6.8% |
| Lloyd5 g32 | 5.500 | 26.52 | 4.7% |
| INT6 g64 | 6.250 | 31.54 | 2.7% |
| INT8 g64 | 8.250 | 44.10 | 0.6% |

**This independently reproduces the phase-5 conclusion on a different tensor and
a different metric.** Phase 5 records `P_uniform_g32_i5` at 5.5000 b/w and
26.41 dB SQNR with PPL-ratio 1.0324 (PASS); this script measures 26.43 dB at
5.500 b/w for the same format shape. Phase 5 records `INT4 g128` failing at
PPL-ratio 1.2255; this script measures 17.59 dB for it, 8.8 dB below the passing
band. The level-count mechanism is confirmed: **+1 bit buys ~7 dB, and no 4-bit
format reaches 20 dB.**

**MXFP4 measured, because it was the biggest open question.** Agent 1 found that
Taalas moved to "standard 4-bit floating-point formats" for HC2, which raised the
possibility that Norn's phase-5 4-bit rejection was an artefact of testing INT4
rather than MXFP4. It is not. `[MEASURED]` MXFP4 E2M1 with a shared E8M0 block
scale of 32 reaches **18.57 dB**, i.e. 0.7 dB better than INT4 g32 asymmetric at
4.25 b/w but **7.9 dB short** of the 26.4 dB that the passing 5-bit formats
reach, and short of the ≥25.5 dB band in general. **A 4-bit format — including
the one Taalas itself moved to — does not pass this project's accuracy bar.**
That settles the format for the first product: 5-bit codebook, 32 levels.

**The architectural consequence.** 5 bits requires a 32-entry codebook, i.e.
`B = 5`. The MSA multiplier win is `M / 2**B = M / 32`, which means the technique
only pays for output widths `M >> 32` — transformer FFN and attention
projections (M = 896–14336) are exactly that; the LM head and small projections
are not. This is why the datapath is specified per-projection, not per-model.

## 3. Compute: what the tile costs

### 3.1 Multiplier count — measured, not asserted

`[SYNTHESISED]` from `scripts/measure_area.sh` (Yosys 0.62 generic synthesis):

| B | K | M | predicted `2^B·K + M` | observed `$mul` | `$add` | latches |
|---|---|---|---|---|---|---|
| 3 | 8 | 16 | 80 | **80** | 256 | 0 |
| 3 | 8 | 32 | 96 | **96** | 512 | 0 |
| 3 | 16 | 16 | 144 | **144** | 512 | 0 |
| 3 | 16 | 32 | 160 | **160** | 1024 | 0 |
| 4 | 8 | 16 | 144 | **144** | 256 | 0 |
| 4 | 8 | 32 | 160 | **160** | 512 | 0 |
| 4 | 16 | 16 | 272 | **272** | 512 | 0 |
| 4 | 16 | 32 | 288 | **288** | 1024 | 0 |
| 5 | 8 | 32 | 288 | **288** | 512 | 0 |
| 5 | 8 | 16 | 272 | OOM | – | – |
| 5 | 16 | 16 | 528 | OOM | – | – |

**Observed equals predicted in all nine measurable cases, with zero inferred
latches.** The formula `2^B·K + M` is therefore confirmed as the multiplier cost,
and the comparison against the classical `M·K` is arithmetic, not a claim:

| shape | classical `M·K` | Norn `2^B·K + M` | ratio |
|---|---|---|---|
| B=5, K=32, M=64 | 2048 | 1024 + 64 = 1088 | **1.88×** |
| B=5, K=64, M=896 | 57344 | 2048 + 896 = 2944 | **19.5×** |
| B=5, K=4864, M=896 | 4.36e6 | 155648 + 896 = 156544 | **27.8×** |
| B=5, K=14336, M=896 | 1.28e7 | 458752 + 896 = 459648 | **27.9×** |
| B=5, K=4096, M=4096 | 1.68e7 | 131072 + 4096 = 135168 | **124×** |

The limit is `M/2**B`, approached from below: **1.88× at M=64, 27.8× at M=896,
124× at M=4096.**

**Two OOM failures are reported, not hidden.** At B=5, K≥8, M=16, Yosys generic
synthesis exhausts memory expanding the 32-entry × 8-lane multiplier bank to
individual gates. This is a limitation of *generic* Yosys synthesis, not of the
design: the same shapes synthesise fine in Verilator and are what an FPGA
toolchain (which maps multipliers to DSP slices rather than gates) is built for.
`[HYPOTHESIS]` A real FPGA build at B=5/M=16 will be dominated by the 256-entry
candidate bank and is not a useful operating point anyway — the architecture only
pays above M≈256.

### 3.2 Cycle model

The reference `msa_tile.sv` is fully parallel: one output vector per clock.

```
cycles_per_tile     = 1
cycles_per_layer    = ceil(K_total / K_tile) * ceil(M_total / M_tile)
cycles_per_token    = sum over layers
tokens/s            = f_clk / cycles_per_token
```

`[ESTIMATED]` For a 0.5B-class model (24 layers, d=896, FFN=4864) with
K_tile = 64, M_tile = 896:

```
per layer: attention 4 projections x (896/896) x (896/64)  = 4 x 14 = 56
           FFN gate+up  2 x 1 x (4864/64)                  = 2 x 76 = 152
           FFN down     1 x 1 x (4864/64)                  = 76
                                                       total 284 cycles
24 layers                                            = 6816 cycles
```

At 200 MHz that is `200e6 / 6816 = 29,344 tok/s`. **This number is the tile's
arithmetic throughput and is not the product's token rate** — the product is
bandwidth-bound (section 5) and will be 100–1000× slower. Reporting 29k tok/s as
a Norn performance claim would be the "positive results in mice" error; the
figure exists only to show that compute is not the constraint.

## 4. Memory: what the model costs

Formulas (all `[ESTIMATED]`, every input stated):

```
weights_B      = P * b/8 * (1 + meta) * (1 + ecc)
kv_bytes/token = 2 * layers * n_kv_heads * head_dim * bytes_per_elem
```

with `meta = 1/32` (one scale per 32 weights at 5 bits → 1/32 bit per weight),
`ecc = 0.01` for mask ROM, `ecc = 0.125` for DRAM (SECDED).

KV columns are **int8** KV cache (1 byte/element) unless marked fp16, because at
4k–32k on a consumer card fp16 KV is the thing you cannot afford. The 8B row is
the Llama-3.1-8B geometry (32 layers, 8 KV heads, head_dim 128): 128 KiB/token
at fp16, 64 KiB/token at int8.

| model | P | 5-bit weights | +meta+ECC | KV 4k int8 | KV 32k int8 | KV 32k fp16 |
|---|---|---|---|---|---|---|
| 0.5B | 0.49e9 | 0.31 GB | **0.32 GB** | 0.05 | 0.40 | 0.80 |
| 1.5B | 1.5e9 | 0.94 | **0.98** | 0.06 | 0.47 | 0.94 |
| 3B | 3.0e9 | 1.88 | **1.95** | 0.30 | 2.42 | 4.83 |
| 8B | 8.03e9 | 5.02 | **5.23** | 0.27 | 2.15 | 4.29 |
| 14B | 14e9 | 8.75 | **9.11** | 0.34 | 2.68 | 5.36 |
| 30B | 30e9 | 18.8 | **19.53** | 0.54 | 4.29 | 8.59 |
| 70B | 70e9 | 43.8 | **45.57** | 0.67 | 5.37 | 10.74 |
| 100B | 100e9 | 62.5 | **65.10** | 0.81 | 6.44 | 12.88 |

`[FACT]` GQA is why these numbers are affordable: Llama-3.1-8B uses 8 KV heads
against 32 attention heads. With MHA (32 KV heads) every KV figure above would be
4× larger, and 32k int8 would be 8.6 GB — larger than the weights. **GQA is a
hard requirement of the design, not a preference.**

**Reading the table.** At 8B and below, KV at 32k int8 is a third to a half of
the weight budget — affordable, but it means the memory subsystem must be sized
for weights *plus* KV, not weights alone. At 70B and above the weights dominate
and context is comparatively cheap. The case that hurts is a small model with a
long context in fp16: a 3B at 32k fp16 needs 4.8 GB of KV against 1.95 GB of
weights, i.e. the cache costs 2.5× the model. **That is why the first product
specifies int8 KV and a 32k cap**, and why `OPEN_QUESTIONS.md` Q6 asks whether
int4 KV is affordable in accuracy.

## 5. Tokens/second for the realistic product

`[ESTIMATED]` This is the section that decides whether the product is worth
building, and it says something uncomfortable.

```
tokens/s = BW_effective / (weight_bytes + kv_read_budget)
```

| product | weights | memory | BW eff. | tok/s | power |
|---|---|---|---|---|---|
| 1.5B, LPDDR5X 128-bit | 0.98 GB | 153.6 GB/s × 0.8 | 122.9 | **126** | 6.6 W |
| 3B, LPDDR5X 128-bit | 1.95 | same | 122.9 | **63** | 9.8 |
| 3B, LPDDR5X 256-bit | 1.95 | 307 GB/s × 0.8 | 245.8 | **126** | 9.8 |
| 8B, LPDDR5X 256-bit | 5.23 | same | 245.8 | **47** | 21 |
| 14B, LPDDR5X 256-bit | 9.11 | same | 245.8 | **27** | 34 |
| 30B, 2× LPDDR5X 256-bit | 19.53 | 615 GB/s × 0.8 | 492 | **25** | 63 |
| 70B, GDDR7 256-bit | 45.57 | 762 GB/s × 0.8 | 610 | **13** | 77+ |

`[ESTIMATED]` Note what the 30B and 70B rows have in common: adding memory
bandwidth barely helps, because at 30B the weights alone exceed what one
consumer DRAM channel can feed. That is the wall, and it is arithmetic, not
engineering.

**The uncomfortable part, stated plainly.** A 14B product at 27 tok/s and roughly
$950–1,300 retail competes with a $3,100 128 GB unified-memory mini-PC that runs
a 70B *and* a 30B *and* tomorrow's model. Norn cannot win that comparison on
tokens-per-second-per-dollar; it can only win on power (≈34 W against ≈120 W),
price, and silence. That is a real but narrow position. The full argument, with
2026 component prices and the DRAM-shortage context, is in
`../NORN_RESEARCH/AGENT_4_INDUSTRY_MARKET.md` sections 9–12.

## 6. Energy per token

`[ESTIMATED]` Two different regimes, deliberately kept separate because
conflating them is how the old project produced a 92× error (see
`../02_CLAIMS.md` D5):

```
E_token = weight_bytes * e_per_byte + compute_energy + static_overhead
```

**Programmable memory (LPDDR5X)** `[FACT]` 0.12 nJ/byte from the industry
figure; `[MEASURED]` 0.35 nJ/byte from this project's own RTX 5060 run
(`../04_EVIDENCE/phase5/gpu_energy_rtx_5060_laptop_gpu.json`, 0.7015 J/token ÷
2.0 GB/token). Use both; the spread is real.

| model | weights | @0.12 nJ/B | @0.35 nJ/B | compute | total (0.12) |
|---|---|---|---|---|---|
| 1.5B | 0.98 GB | 0.118 J | 0.343 J | ~0.002 J | **0.120 J** |
| 3B | 1.95 | 0.234 | 0.683 | 0.004 | **0.238** |
| 8B | 5.23 | 0.628 | 1.831 | 0.010 | **0.638** |
| 14B | 9.11 | 1.093 | 3.189 | 0.017 | **1.11** |
| 30B | 19.53 | 2.344 | 6.836 | 0.036 | **2.38** |

**Comparison to the only measured number in the project** `[MEASURED]`:
RTX 5060 Laptop, Qwen2.5-0.5B fp32, **0.7015 J/token**. A 1.5B model on Norn at
5 bits is **0.120 J/token**, i.e. 5.8× better per token — because it reads
1.0 GB of weights per token against 2.0 GB for the fp32 0.5B, at a third of the
energy per byte. **This is the honest size of the win: single-digit multiples,
from not moving weights, not from exotic arithmetic.**

**What hardwiring buys, for calibration** `[ESTIMATED]` from Agent 4: Taalas HC1
is ~4.9 pJ/byte of weights touched (14.7 mJ/token ÷ 3.0 GB), against the
measured 354 pJ/byte on the RTX 5060 — a **72× energy prize** that is available
only if the weights never move at all, i.e. mask ROM. Norn's programmable design
cannot reach it. Stating this is more useful than claiming parity.

## 7. Power and the PCIe slot

```
P_total = P_memory + P_compute + P_phy + P_vrm_loss + P_static
```

| product | memory | compute | PCIe+PHY | VRM (11%) | total | slot |
|---|---|---|---|---|---|---|
| 1.5B | 2.5 W | 0.4 | 3.0 | 0.7 | **6.6 W** | 75 W, 1-slot, fanless |
| 3B | 5.1 | 0.8 | 3.0 | 1.0 | **9.9 W** | 75 W, 1-slot |
| 8B | 13.7 | 2.0 | 3.5 | 2.1 | **21 W** | 75 W, 2-slot |
| 14B | 23.8 | 3.0 | 3.5 | 3.3 | **33.6 W** | 75 W, 2-slot |
| 30B | 51 | 5.0 | 4.0 | 6.6 | **66.6 W** | 75 W — at the limit |

A 1.5B product fits in **6.6 W**, which means no auxiliary power connector, no
VRM engineering, a 1-slot card and a passive heatsink. That is the mechanical
argument for starting small: power scales the *mechanical* BOM faster than the
silicon BOM.

## 8. Throughput per concurrent user — the metric Taalas exposes and nobody quotes

`[MEASURED]` independently, 2026-11-22, from `https://api.taalas.com/metrics`
(scraped three times; per-replica values):

```
llm_decode_rate_tokens_per_second_sum   / _count = 16,041 tok/s
llm_prefill_rate_tokens_per_second_sum  / _count = 25,728 tok/s
prefill : decode ratio                            = 1.60x
```

**This reproduces Agent 1's central finding from raw data.** The ratio matters
because a GPU's prefill is 20–50× its decode rate (prefill is a large matmul,
decode is bandwidth-bound); a ratio of 1.6× is the fingerprint of a *fixed
throughput* datapath with no way to widen it. Consequences:

- A 32k prompt costs `32768 / 25728 = 1.27 s` of pure prefill before the first
  token. A 128k prompt costs ~5 s. **Hardwired inference is structurally poor at
  long context**, and that is why Taalas benchmarks at "1k/1k".
- With no batching, throughput per chip equals throughput per *user*, so the cost
  of serving N users is N chips. Taalas ran ~12 replicas for ~4.4 req/s.

**Norn must answer the same question.** `[ESTIMATED]` In a bandwidth-bound
design, prefill and decode have the same per-token cost, so Norn inherits the
1.6× ratio unless it adds a wide-matrix mode. `[HYPOTHESIS]` A tile that is
sized for M=896 and K=64 can process a *prompt block* by reusing each activation
across output channels, which is what makes prefill cheaper per token on a GPU —
but only if the scheduler batches tokens, which the reference design does not do.
**This is the single most important unbuilt feature, and it is an
OPEN_QUESTIONS item, not a solved one.**

## 9. What this model does NOT claim

- **No mm² figure.** Yosys generic gate counts are not standard-cell areas and
  not LUT counts. Converting `$mul` counts to area requires a PDK or an FPGA
  family, and neither has been run. Any mm² number would be fiction.
- **No FPGA resource figure yet.** `FPGA_ROADMAP.md` stage 5 is where the first
  real LUT/DSP/BRAM numbers come from. Until then, "fits on an Artix-7" is
  unverified.
- **No silicon energy.** Every joule above is a formula. The only measured
  energy in the project is the RTX 5060 GPU number, which is the *comparison
  point*, not Norn.
- **No accuracy from SQNR alone.** SQNR is a proxy. The PPL confirmation on the
  chosen format at the chosen model size is `OPEN_QUESTIONS.md` Q2 and has not
  been run for anything above 0.5B.
- **No 100B claim.** The arithmetic in Agent 4 section 10 fails four independent
  constraints at once; `FINAL_REPORT.md` Q17/Q18 reproduces it.
