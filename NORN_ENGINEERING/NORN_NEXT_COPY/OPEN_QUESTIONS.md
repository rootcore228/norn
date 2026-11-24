# Norn — Open Questions

Each question has: why it matters, what it would change, how to answer it, what
it costs, and whether it can be answered without hardware. Questions are ordered
by **value per unit of effort**, not by importance.

---

## Q1 — Will anyone pay ~$200 more for 5–10× the tokens?

**The single most important question in the project.**

| | |
|---|---|
| **Why** | The product thesis is: 60–126 tok/s instead of 12.5, silent, 7 W, $350. A Raspberry Pi 5 runs the same 1.5B model at **12.5 tok/s** for $99–150 |
| **What it changes** | If no: the architecture has no consumer market and the correct move is to sell silicon as IP, not a card. If yes: everything below proceeds |
| **How** | 20 structured customer interviews, or 50 refundable pre-orders at the target price, or both |
| **Cost** | ~$500 and 2 weeks (and a crude Artix demo makes the interviews far more informative) |
| **Needs hardware?** | No, but a demo helps enormously |
| **Falsifier** | Fewer than 10 of 20 interviewees rank speed above price at that gap |

## Q2 — Is 5 bits still the accuracy floor on a 3B model?

| | |
|---|---|
| **Why** | **Every** memory, BOM and tile number assumes 5 bits. All measurement is on 0.5B (phase 5) or on one tensor of 0.5B (this project) |
| **What it changes** | If a 3B needs 5.25–5.5 b/w, memory grows 5–10% and the tile win drops slightly — not fatal. If MXFP4 passes on a 3B, the whole format decision flips and `B` drops to 4, making the datapath 2× cheaper |
| **How** | Rerun the SQNR sweep (`scripts/exp_codebook_sqnr.py`) and then a PPL sweep on Qwen3-4B or Llama-3.2-3B, 20 windows × 2 corpus halves |
| **Cost** | ~1 week of compute on a 24 GB GPU; no new hardware if a 4060/5060 is available |
| **Needs hardware?** | **No.** Pure software |
| **Why it is urgent** | It can invalidate the format decision for the price of a week, and it is the only question that can change `B` |

## Q3 — Can prefill be made much faster than decode?

| | |
|---|---|
| **Why** | `[MEASURED]` Taalas' prefill:decode ratio is **1.60×**; a GPU's is 20–50×. A fixed-throughput datapath cannot widen for prefill, so a 32k prompt costs ~1.3 s before the first token. That makes long-context and RAG workloads unusable |
| **What it changes** | If prefill cannot be widened, the product is for agents and short prompts only, and the marketing must say so. If a wide-matrix mode works, long context becomes viable |
| **How** | Model a scheduler that batches prompt tokens and reuses each activation across output channels; compute the achievable ratio; then prototype it in the reference model |
| **Cost** | 2 weeks of software modelling |
| **Needs hardware?** | No |
| **Note** | This is under-acknowledged across the whole hardwired-inference field, not just Norn |

## Q4 — Does hardware softmax preserve PPL?

| | |
|---|---|
| **Why** | Phase 2 measured **+32% PPL** from a 49% logit-range clip. Softmax is exponentially sensitive to the logit tail |
| **What it changes** | If hardware softmax costs more than 5% PPL, the vector unit needs fp32 throughout and the power budget grows |
| **How** | Implement softmax in the reference model with the intended fixed-point precision, measure PPL on a 100M model |
| **Cost** | 1 week software, then FPGA stage 7 |
| **Needs hardware?** | No for the model; yes for the timing |

## Q5 — Is 1 TB/s of index bandwidth achievable?

| | |
|---|---|
| **Why** | `TECHNICAL_SPEC.md` §4.1: the `B=5,K=64,M=256` tile needs 10 KB of indices per cycle. If the memory cannot supply it, the `8×` multiplier win is consumed by the memory system |
| **What it changes** | The tile shape, the FPGA family, and possibly whether the architecture works at all (`RISKS.md` R1) |
| **How** | FPGA stage 5: instantiate one tile, measure achieved index bandwidth from BRAM |
| **Cost** | $450 board + 3 weeks |
| **Needs hardware?** | **Yes.** This is the main reason to buy the board |

## Q6 — Is int4 KV cache affordable in accuracy?

| | |
|---|---|
| **Why** | int8 KV at 32k for 8B is 2.15 GB = 41% of weight traffic = 30% throughput loss. int4 would halve it |
| **What it changes** | Long-context viability and the memory BOM |
| **How** | Quantise KV to int4 in the reference model, measure PPL on 20 windows |
| **Cost** | 3 days software |
| **Needs hardware?** | No |

## Q7 — Does the grouped-scale tile improve PPL, not just SQNR?

| | |
|---|---|
| **Why** | `[MEASURED]` per-group scales give +1.2 to +2.1 dB SQNR (INT5 g64: 24.3 → 25.5 dB). Whether that becomes a PPL improvement is unmeasured |
| **What it changes** | Whether `rtl/msa_tile_grouped.sv` — the only novel element in Norn — goes into the product |
| **How** | Same sweep as Q2, with and without per-group scales, at matched bit rate |
| **Cost** | 1 week, shares work with Q2 |
| **Needs hardware?** | No |

## Q8 — Can the saturation path be exercised?

| | |
|---|---|
| **Why** | At `B=5, K=32` accumulator overflow is **provably unreachable**, so the saturation logic in `msa_tile.sv` is never exercised by any test (`VERIFICATION_PLAN.md` §3) |
| **What it changes** | Nothing functional — but an untested path is an unknown, and the old project's D4 failure was exactly untested logic shipped as verified |
| **How** | Instantiate the tile with `ACC_W=24` and a large scale so overflow is reachable; add vectors |
| **Cost** | 2 days |
| **Needs hardware?** | No |

## Q9 — What does the tile actually cost in LUTs and DSPs?

| | |
|---|---|
| **Why** | Yosys generic gates are not LUTs. `[ESTIMATED]` `B=5,K=64,M=256` is 2,304 multipliers; whether they map to DSP slices or explode into LUTs decides the FPGA family and possibly the ASIC area |
| **What it changes** | Board choice, product BOM, and `RISKS.md` R6 |
| **How** | FPGA stage 5, Vivado utilisation report |
| **Cost** | $450 + 3 weeks |
| **Needs hardware?** | **Yes** |

## Q10 — Is the F2 method claim a real bar to shipping?

| | |
|---|---|
| **Why** | `US20250225198A1` claim 1 is a *method*: multiply all codebook values, store addresses, read them, select by address. Norn's tile does exactly this. It is the most likely patent exposure (`RISKS.md` R13) |
| **What it changes** | Whether the architecture needs a design-around (e.g. computing products lazily per group rather than precomputing all `2^B`) |
| **How** | Patent counsel, with the claim chart |
| **Cost** | $5–15k |
| **Needs hardware?** | No |
| **Note** | Not legal advice; this is a question, not a conclusion |

## Q11 — Do 8B and 14B have any market left?

| | |
|---|---|
| **Why** | `[FACT]` $3,100 Strix Halo, $5,099 Mac Studio, $5,600 RTX 5090 all run 8B faster than a 128/256-bit LPDDR card can |
| **What it changes** | Whether the roadmap ever extends past 3B |
| **How** | Price/performance tracking through 2027; the answer may change with DRAM pricing |
| **Cost** | Ongoing |
| **Needs hardware?** | No |

## Q12 — Would buyers accept a frozen model after all?

| | |
|---|---|
| **Why** | If yes, mask ROM is **24–71× better** on energy and the entire architecture should flip (`RESEARCH_DECISIONS.md` D3) |
| **What it changes** | **Everything.** D3 is the load-bearing product assumption |
| **How** | Same interviews as Q1, with a specific question: would you buy a card that runs one model very efficiently and cannot be updated? |
| **Cost** | Marginal on top of Q1 |
| **Needs hardware?** | No |
| **Note** | Taalas bet yes for the server market and was acquired. That is evidence about servers, not about consumers |

---

## Questions that are not worth asking yet

| question | why not |
|---|---|
| optimal ASIC node | depends on Q12 (mask ROM or not) |
| multi-card interconnect | no single-card product yet |
| 100B feasibility | arithmetic already fails four constraints (`RESEARCH_DECISIONS.md` D7) |
| FPGA vs ASIC for production | no volume estimate, no stage-5 data |
| which LLM to ship | depends on Q2 and licensing |

## The three that should run first

**Q2 (one week, no hardware), Q1 (two weeks, $500), Q5 (three weeks, $450).**

Between them they can invalidate the format, the market and the datapath — the
three things everything else is built on — for under $1,000.
