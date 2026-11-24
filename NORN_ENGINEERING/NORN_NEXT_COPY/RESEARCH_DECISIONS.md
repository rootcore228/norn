# Norn — Research Decisions

Every decision below is a *choice among alternatives*, with the evidence that
drove it and the experiment that would overturn it. Decisions that were made on
`[HYPOTHESIS]` are marked as such and are not presented as settled.

Legend: **Accepted** = implemented; **Rejected** = considered and dropped;
**Deferred** = not now, with a trigger.

---

## D1 — Weight precision: 5-bit codebook, 32 levels

| | |
|---|---|
| **Decision** | 5 bits per weight with a 32-entry codebook (`B=5`) |
| **Alternatives** | 4-bit INT4 (per-channel, g128, g64, g32, asymmetric); 4-bit MXFP4 E2M1+E8M0 blk32; 5-bit Lloyd/uniform/asymmetric; 6-bit; 8-bit |
| **Reason** | Measured on real Qwen2.5-0.5B weights: best 4-bit is 19.86 dB SQNR (INT4 g32, 4.50 b/w); **MXFP4 specifically measured at 18.57 dB** (4.25 b/w); worst passing 5-bit is 25.52 dB. The ~7 dB gap is the difference between PPL-ratio 1.2255 (fail) and 1.0324 (pass) in phase 5 |
| **Evidence** | `scripts/exp_codebook_sqnr.py` → `docs/data/codebook_sqnr.json`; `PERFORMANCE_MODEL.md` §2; `../02_CLAIMS.md` P2, P7 |
| **Unknown** | Whether the floor is 5.0 or 5.25 on a **3B** model (all phase-5 data is 0.5B) |
| **Next experiment** | `OPEN_QUESTIONS.md` Q2 — rerun the SQNR+PPL sweep on Qwen3-4B or Llama-3.2-3B |
| **Status** | Accepted |

**Why MXFP4 was tested specifically:** Agent 1 found Taalas moved from a 3/6-bit
mix to "standard 4-bit floating-point formats" for HC2, which raised the
possibility that Norn's 4-bit rejection was an artefact of testing INT4 rather
than a modern block-float format. Measuring it was the honest response. It does
not close the gap.

## D2 — Compute datapath: digital MSA, not analog crossbar

| | |
|---|---|
| **Decision** | `2^B` precomputed products per activation lane + B-bit select network, all digital |
| **Alternatives** | analog ReRAM crossbar (old Norn); digital MAC array; ROM table lookup; SRAM-based systolic |
| **Reason** | The analog array's advantage over a *digital NVM* machine, after correcting the accounting, is **1.117–3.013×** (`../02_CLAIMS.md` E5) — not the 18× originally claimed — and it requires 255 conductance levels, ≤1–2 Ω wire and ≤50 µW ADC offset, none of which exist in production. MSA gives `M/2^B` fewer multipliers with no analog dependency |
| **Evidence** | `../03_REPORTS/60_ARCHITECTURE.md`; `../02_CLAIMS.md` P18–P22e, E5; synthesis confirms multiplier count = `2^B·K+M` (`scripts/measure_area.sh`) |
| **Unknown** | Whether analog CIM would win at a *future* node with better devices. Not testable now |
| **Next experiment** | none — this is a product decision, and the analog programme is deferred to a separate MPW experiment (`../06_NEXT/ROADMAP.md` step 6) |
| **Status** | Accepted |

**Counter-argument recorded:** Norn's whole founding thesis was analog CIM. This
decision abandons it. The justification is not that analog is impossible but that
a 1.1–3.0× energy win does not pay for losing rewritability, testability and
two years of schedule. If a reader disagrees, the number to argue with is 1.117,
not the 18× from the original documents.

## D3 — Weight storage: LPDDR5X, not mask ROM

| | |
|---|---|
| **Decision** | LPDDR5X on the card, weights rewritable |
| **Alternatives** | mask ROM (Taalas); ReRAM (old Norn); MRAM; NAND |
| **Reason** | A consumer card must be able to change models. Mask ROM costs a 2-mask respin (~2 months, est. $0.3–2 M) per model and cannot be patched |
| **Evidence** | `../NORN_RESEARCH/AGENT_2_TAALAS_PATENTS.md` (F1 ¶0051, F4); `../NORN_RESEARCH/AGENT_4_INDUSTRY_MARKET.md` §4.2 (three independent HN critiques + Taalas' CEO conceding the "commit for a year" assumption) |
| **Cost of the decision** | `[ESTIMATED]` 24–71× worse energy per byte (4.9 pJ/B vs 120–350 pJ/B) and much lower density |
| **Unknown** | Whether Norn's actual buyers would accept a frozen model. **This is the single assumption the whole business rests on** |
| **Next experiment** | `OPEN_QUESTIONS.md` Q1 — 20 customer interviews / 50 pre-orders before any tape-out |
| **Status** | Accepted, with a named falsifier |

## D4 — Per-group scales in the MSA tile

| | |
|---|---|
| **Decision** | Implement scale-per-reduction-group (`rtl/msa_tile_grouped.sv`) alongside the single-scale tile |
| **Alternatives** | one scale per matrix (Taalas); one scale per output channel (rejected: breaks candidate sharing) |
| **Reason** | A scale indexed by K-group is free in the sharing sense: candidates stay shared across all M channels, cost is `M·NG` extra multiplies. Measured benefit: INT5 g64 is 24.3 dB at one scale vs 25.5 dB with per-group scales — the difference between failing and passing |
| **Evidence** | `rtl/msa_tile_grouped.sv` verified bit-exactly (3,008 comparisons); mutation reading only `scale[0]` is caught with 2,748 mismatches; `docs/data/codebook_sqnr.json` |
| **Unknown** | Whether the SQNR gain survives to PPL on a 3B (**not run**) |
| **Next experiment** | `OPEN_QUESTIONS.md` Q2 |
| **Status** | **Accepted as implemented and verified; `[HYPOTHESIS]` as an architecture choice** |

This is the one genuinely novel contribution relative to the public Taalas
material, and it is stated as a hypothesis for exactly that reason.

## D5 — Tile shape for the first prototype: B=5, K=64, M=256

| | |
|---|---|
| **Decision** | `B=5, K=64, M=256`, 100 MHz target |
| **Alternatives** | B=4 (smaller bank, fails accuracy); K=32 (less index traffic, more tiles); M=64 (2× win only); M=1024 (needs 4 TB/s index bandwidth) |
| **Reason** | `M/2^B = 8×` multiplier win; 10 KB of indices per vector; K=64 matches an LPDDR burst |
| **Evidence** | `[ESTIMATED]` arithmetic in `TECHNICAL_SPEC.md` §3.2; synthesis confirms the multiplier formula |
| **Unknown** | **Whether 1 TB/s of index bandwidth is achievable** — this is the top technical risk |
| **Next experiment** | `FPGA_ROADMAP.md` stage 5 |
| **Status** | Deferred to stage 5 measurement |

## D6 — First product: 1.5–3B, 32k context, ≤12 W, ≤$350

| | |
|---|---|
| **Decision** | A small-model card, not a 7–8B card, not a 100B product |
| **Alternatives** | 7–8B card ($680–950 retail, 47 tok/s); 14B card ($950–1,330, 27 tok/s); 100B (impossible, see D7) |
| **Reason** | At 1.5–3B, DRAM is $11–35 of BOM and power is ~7–10 W, so the card needs no auxiliary power, no VRM engineering and no fan. At 8B it is $69 of DRAM and 21 W with a 2-slot cooler. The 7–8B bracket is already occupied by $3,100 mini-PCs and $5,600 GPUs running 8B faster than any 128/256-bit LPDDR card can |
| **Evidence** | `../NORN_RESEARCH/AGENT_4_INDUSTRY_MARKET.md` §9–§12 (component prices with dates); `BOM.md`; `PERFORMANCE_MODEL.md` §5 |
| **Unknown** | Whether 60 tok/s is worth ~$200 over a $99–150 SBC doing 12.5 tok/s on the same model. **This is the highest-value unrun experiment in the project** |
| **Next experiment** | `OPEN_QUESTIONS.md` Q1 |
| **Status** | Accepted as the working hypothesis for the roadmap |

## D7 — 100B: not a product, and the arithmetic is shown

| | |
|---|---|
| **Decision** | Do not design for 100B on one card; treat it as a future multi-die problem |
| **Reason** | 100B at 5 bits = 65 GB of weights. At 28 nm mask ROM that is 2.2–2.6 reticles (≥3 dies). On DRAM at $11.5/GB the memory alone is $750+. At 20 tok/s it needs 1.48 TB/s (GDDR7-512 or 2× HBM3E), ~400 W, 3 slots, $5,000–9,500 retail — strictly dominated by a $9,499 Mac Studio with 192 GB at half the power |
| **Evidence** | `../NORN_RESEARCH/AGENT_4_INDUSTRY_MARKET.md` §10, all four constraints with formulas |
| **Falsifier** | A memory technology with >5 TB/s at <$400 and <50 W, or a 4-bit format that passes accuracy (D1 says it does not) |
| **Status** | Rejected for now; revisit when D1's falsifier changes |

## D8 — Attention stays digital; softmax in fp32

| | |
|---|---|
| **Decision** | Conventional digital attention; fp32 softmax with max-subtraction |
| **Alternatives** | analog attention; quantised softmax |
| **Reason** | Phase 2 measured that a 49% logit-range clip from a requantiser default caused **+32% PPL**. Softmax is exponentially sensitive to the logit tail, unlike a matvec |
| **Evidence** | `../03_REPORTS/60_ARCHITECTURE.md` §10; phase-2 finding D-1 |
| **Status** | Accepted |

## D9 — int8 KV cache, 32k context cap

| | |
|---|---|
| **Decision** | int8 KV, 32k maximum |
| **Reason** | For 8B at 32k, int8 KV is 2.15 GB (41% of weight traffic → 30% throughput loss vs 4k). At 128k it would be 8.6 GB and cost 60% of throughput. At 3B, fp16 KV at 32k is 4.8 GB against 1.95 GB of weights |
| **Evidence** | `PERFORMANCE_MODEL.md` §4 (formulas + GQA geometry from Llama-3.1-8B config) |
| **Unknown** | int4 KV accuracy cost — unmeasured |
| **Next experiment** | `OPEN_QUESTIONS.md` Q6 |
| **Status** | Accepted |

## D10 — Verification: reference model + mutation testing as a gate

| | |
|---|---|
| **Decision** | No RTL counts as done until an independent model matches bit-exactly **and** deliberate mutations are rejected |
| **Alternatives** | self-checking testbench alone; coverage-driven UVM (not affordable at this stage) |
| **Reason** | The old project shipped RTL whose ADC input was a constant (`0xABABAB…`) and four of seven "checks" could not fail (`../02_CLAIMS.md` D4). A suite that cannot fail is worse than no suite |
| **Evidence** | `scripts/run_verif.sh` step 8: three mutations, all caught; formal properties falsified by a one-LSB rounding change after the harness was fixed to load odd codebook levels |
| **Status** | Accepted |

## D11 — No microarchitecture from the Taalas patents

| | |
|---|---|
| **Decision** | Take the *principle* (select instead of multiply) and build our own datapath; do not implement the connectivity mesh or the bias-programmed multibit ROM |
| **Reason** | Patent risk (see `RISKS.md` §3) plus these specific mechanisms are mask-time and not reproducible on an FPGA or in a rewritable design |
| **Evidence** | `../NORN_RESEARCH/AGENT_2_TAALAS_PATENTS.md` §7–§8 |
| **Status** | Accepted; legal review is `RISKS.md` open item R1 |

---

## Decisions deliberately NOT made yet

| question | why not | what resolves it |
|---|---|---|
| clock frequency | needs a real timing report | FPGA stage 5 |
| FPGA family for the product | needs stage-5 resource data | FPGA stage 5–6 |
| whether to build the grouped tile into the product | SQNR gain proven, PPL gain not | `OPEN_QUESTIONS.md` Q2 |
| ASIC node | depends on whether mask ROM is ever chosen (D3) | business decision Q1 |
| multi-card support | premature; no single-card product yet | after stage 9 |
| prefill acceleration mode | not designed; see `PERFORMANCE_MODEL.md` §8 | `OPEN_QUESTIONS.md` Q3 |
