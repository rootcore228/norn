# Norn — Risks

Ordered by (probability × cost). Each risk has a named owner-question and a
falsifier. Risks that cannot be retired cheaply are marked.

---

## 1. Technical risks

### R1 — Index bandwidth (`HIGH / existential`)

The MSA tile needs `M·K·B/8` bytes of weight indices per cycle. At the proposed
`B=5, K=64, M=256` that is **10 KB/cycle = 1.02 TB/s at 100 MHz**
(`TECHNICAL_SPEC.md` §4.1). If the memory system cannot supply it, the tile runs
slower than its multiplier count suggests and the `M/2^B` win evaporates in the
memory system instead of the arithmetic.

- **Why it is plausible** this is exactly the failure mode `../NORN_RESEARCH/AGENT_3_GITHUB_RTL.md`
  §8.4 identifies: the measured shared-LUT gain was **−29% LUT / −13.9% power**,
  not 14×, because "the select network is the cost and nobody models it".
- **Mitigation** smaller `M`; wider BRAM ports; multiple index banks; bit-serial
  index delivery (Taalas patent F1 claim 5 does this).
- **Falsifier** FPGA stage 5 measures achievable index bandwidth. **Cheapest
  possible test of the most important number.**
- **Status** open, high priority

### R2 — The 8× multiplier win does not become an 8× speedup (`HIGH`)

Multiplier count is not throughput. `msa_tile.sv` is fully parallel and will not
close timing at 100 MHz for large shapes; a pipelined variant is required and is
not written. Even pipelined, the mux network and adder tree may dominate.

- **Evidence** `[SYNTHESISED]` at `B=4,K=8,M=16`: 144 multipliers but **256 adders**
  and a large mux tree; the adders do not shrink with `B`.
- **Mitigation** pipeline the adder tree; time-multiplex `M`.
- **Falsifier** FPGA stage 5 fmax + stage 9 measured tok/s.
- **Status** open

### R3 — Softmax/attention numerics destroy accuracy (`MEDIUM-HIGH`)

Phase 2 measured a **+32% PPL** regression from a 49% logit-range clip. Hardware
softmax is where accuracy dies silently.

- **Mitigation** fp32 softmax with max-subtraction; never quantise logits before
  the max; acceptance test is PPL-ratio, not SQNR.
- **Falsifier** FPGA stage 7 PPL on a 100M model; `OPEN_QUESTIONS.md` Q4.
- **Status** open

### R4 — Accuracy floor is higher than 5 bits on larger models (`MEDIUM`)

All phase-5 and all Norn SQNR data are on **0.5B**. If a 3B needs 5.25 or 5.5
bits, memory grows 5–10% and the tile win shrinks slightly. Not fatal, but it
invalidates every BOM number.

- **Falsifier** `OPEN_QUESTIONS.md` Q2 — pure software, one week.
- **Status** open, **should be closed before any hardware spend**

### R5 — Prefill inherits the 1.6× ratio (`MEDIUM`)

`[MEASURED]` Taalas' prefill:decode ratio is **1.60×** (25,728 / 16,041 tok/s,
scraped 2026-11-22). A fixed-throughput datapath cannot widen for prefill. Norn's
design has the same property and no wide-matrix mode.

- **Consequence** a 32k prompt costs ~1.27 s before the first token at Taalas'
  rate; a RAG workload is unusable.
- **Mitigation** batch tokens during prefill (reuse each activation across output
  channels) — not designed.
- **Falsifier** `OPEN_QUESTIONS.md` Q3.
- **Status** open, under-acknowledged in the wider field

### R6 — FPGA results do not transfer to ASIC (`MEDIUM`)

FPGA LUTs and DSPs are not standard cells. A design that fits an Artix at 100 MHz
may be area-infeasible as an ASIC, or vice versa.

- **Mitigation** keep RTL plain SystemVerilog with no vendor primitives; the
  reference tile has no FPGA-specific constructs.
- **Falsifier** an OpenROAD/sky130 run at small shape (not yet done — Yosys
  generic synthesis is *not* a PDK run).
- **Status** open

## 2. Product and market risks

### R7 — Nobody pays for 60 tok/s over a Raspberry Pi (`HIGH / existential`)

`[FACT]` A Pi 5 does 12.5 tok/s on a 1.5B model. Norn's 1.5B target is ~60–126
tok/s. **The entire product thesis is that a 5–10× speedup plus silence plus 7 W
is worth ~$200.**

- **Falsifier** `OPEN_QUESTIONS.md` Q1: build it on an Artix board and benchmark
  against a Pi on the same prompt set. **Two weeks, ~$500.** This should run
  before anything else.
- **Status** open, highest business priority

### R8 — DRAM price volatility destroys the BOM (`MEDIUM-HIGH`)

`[FACT]` 2026 DRAM contract prices rose 93–98% QoQ in 1Q26, compounding to
~3.8–4.4× across the year; 12 GB LPDDR5X went from $27 to $145.9. A 1.5B card
uses ~2 GB so the exposure is $12–35 — tolerable. A 14B card's $126 of DRAM at
spot pricing ($20/GB) becomes $180+, i.e. +43% of BOM.

- **Mitigation** stay small (which is D6's whole argument); negotiate LTAs;
  design a DRAM-lite variant.
- **Status** open, external

### R9 — The 7–8B bracket is closed (`HIGH` for that segment)

`[FACT]` $3,100 Strix Halo (128 GB, 256 GB/s), $5,099 Mac Studio M5 Max,
$5,600+ RTX 5090 all run 8B faster than any 128/256-bit LPDDR card can, with
mature software. Entering there means competing with a subsidised general-purpose
part using a fixed-function one.

- **Mitigation** do not enter it; D6 already excludes it.
- **Status** accepted, documented

### R10 — Model churn makes any fixed-model product obsolete (`MEDIUM`)

The sharpest critique of the hardwired approach (HN `alcasa`, `pjc50`, quoted in
`../NORN_RESEARCH/AGENT_4_INDUSTRY_MARKET.md` §4.2) applies with reduced force to
Norn because weights are rewritable — but a 5-bit format and a fixed tile shape
still constrain which models run *well*.

- **Mitigation** rewritable weights; a documented supported-model list; a
  conversion tool.
- **Status** partially mitigated by D3

## 3. Patent and legal risks

**Nothing here is legal advice.** These are engineering observations about which
claim elements to avoid; a patent attorney must review before commercial sale.
Source: `../NORN_RESEARCH/AGENT_2_TAALAS_PATENTS.md` §8.

### R11 — `WO2026044403A1` / `US20260057301A1`: fine-tuning against memory noise (`HIGH`)

The independent claim covers "training the model on the architecture after being
added … fine-tuning to counteract performance degradation attributable to the
first memory set". Any documented flow that retrains **model weights** in
response to **measured memory error on the deployed part** could read on it.

- **Mitigation considered** calibrate a *readout transform* rather than model
  weights (narrower, `US20250028935A1` claim 12 shape), or compensate in the host
  driver outside the "computing architecture".
- **Note** Norn does not currently do per-part weight fine-tuning, so exposure is
  low **today**; it rises if calibration is added.
- **Status** open, needs counsel

### R12 — `US20250238726A1`: hardwired core + programmed fine-tuning portion (`HIGH`)

Claim 1 is essentially "a hard-wired model core and a programmed fine-tuning
portion". Norn's design is **a single rewritable memory for both** base weights
and any adapter, which is deliberately outside the claimed combination.

- **Mitigation** do not market a mask-ROM base plus a separately-programmed
  adapter as the product architecture.
- **Status** low exposure for the current design; becomes relevant if D3 flips to
  mask ROM

### R13 — `US20250123802A1`: multipliers + connectivity mesh (`MEDIUM`)

Claim 1 requires (a) a set of multipliers, (b) a connectivity mesh, (c) cells each
coupled **via the mesh** to the multiplier for its value. Norn computes the
product in a digital multiplier bank and selects with a **mux**, not a metal mesh
to one-transistor cells. The mux form corresponds to **F2** (`US20250225198A1`),
whose claim 1 is a *method*: multiply all values, store addresses, read, select.

- **Exposure** the F2 method claim is broad. Norn's tile does exactly
  "precompute all codebook products, store indices, select by index". **This is
  the most likely real exposure in the portfolio.**
- **Mitigation** none technical — selection-from-precomputed-products is the
  architecture. Requires counsel; possible design-around is to compute products
  lazily per group rather than precompute all `2^B`.
- **Status** **open, highest patent priority**

### R14 — `US20260023566A1`: codebook pointers in registers (`MEDIUM`)

Claim 1 is registers holding distinct values + address cells + a selection
circuit. Norn stores **values** (indices) and a per-tile codebook in registers.
Claim 15 covers "modify the set of values in the registers to alter a
quantization" — which is close to what `NORN_CMD_LOAD_CODEBOOK` does for
calibration.

- **Mitigation** distinguish re-quantisation-for-accuracy from
  calibration-for-drift in documentation; the latter is closer to the claim.
- **Status** open, needs counsel

### R15 — `US12712039B2` (granted): bias-programmed multibit ROM (`LOW`)

Requires wiring a cell terminal to one of several regulated rails to encode a
value. Norn has no such structure.

- **Status** low

## 4. Execution risks

### R16 — Single-engineer bus factor (`HIGH`)

The entire roadmap assumes one engineer for 6–8 months. Every document here is
written to be picked up by someone else, but the RTL, the model, the benches and
the roadmap are all new.

- **Mitigation** the verification suite is executable by anyone (`scripts/run_verif.sh`);
  the reference model is independent and documented; `IMPLEMENTATION_STATUS.md`
  states plainly what exists.
- **Status** structural

### R17 — Scope creep toward 100B (`MEDIUM`)

The brief's long-term vision is 100B. The arithmetic says that is a multi-die,
multi-hundred-watt, $5,000+ product that loses to a Mac Studio. Building toward
it prematurely would consume the whole budget before a single card ships.

- **Mitigation** `RESEARCH_DECISIONS.md` D7 rejects it explicitly with numbers;
  `FINAL_REPORT.md` Q17/Q18 restate the arithmetic.
- **Status** managed by documentation

---

## Risk register summary

| id | risk | severity | cheap test exists? |
|---|---|---|---|
| R1 | index bandwidth | **existential** | yes — FPGA stage 5 |
| R2 | multiplier win ≠ speedup | high | yes — stage 5/9 |
| R7 | nobody pays for the speedup | **existential** | yes — 2 weeks, $500 |
| R13 | F2 method-claim exposure | high | no — needs counsel |
| R4 | accuracy floor on 3B | medium | yes — 1 week software |
| R5 | prefill ratio | medium | yes — software model |
| R3 | softmax numerics | medium-high | yes — stage 7 |
| R8 | DRAM pricing | medium-high | external |
| R11/R12/R14 | other patent exposure | medium | no — counsel |
| R6/R16/R17 | execution | medium | partial |

**The two existential risks (R1, R7) can both be retired for under $1,000 and
three weeks of work.** That is the strongest argument in this document for the
order of operations in `FINAL_REPORT.md`.
