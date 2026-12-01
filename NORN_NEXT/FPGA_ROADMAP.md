# Norn FPGA Roadmap

**Purpose:** reach a working prototype on real hardware, cheaply, with each stage
producing a result that can *falsify* something.

This document replaces the old project's position that "FPGA cannot prove the
architecture". That was true of the analog design — an FPGA has no ReRAM, no
device variation, no IR drop. It is **not** true of the digital MSA architecture,
which is what Norn 0.1 actually is. An FPGA can prove:

1. that the select-based datapath produces bit-exact results at speed;
2. the real multiplier/LUT/BRAM cost, which no model can predict;
3. whether index bandwidth (1 TB/s, `TECHNICAL_SPEC.md` §4.1) is achievable;
4. the actual tokens/second and joules/token of a complete small model.

Those four are the entire product risk, and all four are FPGA-testable.

---

## 0. What to buy, and why not the obvious choice

| board | FPGA | DSP | BRAM | DRAM BW | PCIe | price | verdict |
|---|---|---|---|---|---|---|---|
| **ALINX AX7A200B** | XC7A200T | 740 | 1.64 MB | 3.2 GB/s (DDR3-32) | Gen2 x4 | **$361–389** | **buy this first** |
| Digilent Genesys 2 | XC7K325T | 840 | 2.0 MB | DDR3 | Gen2 x8 | $1,244 | buy if stage 5 saturates the Artix |
| Alveo U55C | VU35P | – | – | 460 GB/s HBM | Gen4 | $4,747+ | **do not buy** — see below |
| Sipeed Tang 25K | GW5A-25 | 28 | 1 MB | none | none | ~$60 | too small to be informative |

`[FACT]` **Vivado licensing changed in 2026.1** and this invalidates most advice
found online: the free "Basic" tier covers all 7-series but **removes Versal
entirely and moves Alveo to a paid tier**, and "designs with more than 5 ILA
debug probes need a CORE licence or above" (AMD licensing FAQ; Trenz comparison
table, 2026-09-18). An Alveo prototype therefore costs $4,747 **plus a licence**
and still cannot run the model at useful speed, because its 16 GB HBM streams
weights over PCIe — the exact anti-pattern `ARCHITECTURE.md` §8 rules out.

**Why the $389 Artix board is the right first purchase:** it is cheap enough to
buy two, it has PCIe Gen2 x4 (enough for tokens), it has 740 DSP slices (enough
for a `B=5, K=8, M=32` tile at ~⅛ scale), and its DDR3 at 3.2 GB/s is a *feature*
for the first experiment: it forces the design to confront the bandwidth wall
instead of hiding behind HBM.

**What the Artix cannot do, stated up front** `[ESTIMATED]`: 1.64 MB of BRAM
holds 0.26% of a 1.5B model at 5 bits. **No complete LLM runs on this board from
its own memory.** Stage 8 must therefore either (a) stream weights from DDR3 at
3.2 GB/s, giving `3.2/0.98 = 3.3 tok/s` on 1.5B — slow but real — or (b) run a
much smaller model (a 100–200M model at 5 bits is 0.06–0.125 GB, which fits
partially). Both are acceptable for proving the datapath; neither is a product.

---

## Stage 1 — Reference model and vectors (DONE)

| | |
|---|---|
| **Build** | `verification/model/msa_ref.py` — independent implementation of the spec |
| **Test** | `../05_CODE/py verification/model/msa_ref.py` → 6/6 property groups |
| **Success** | all property groups pass |
| **Status** | **complete** |

## Stage 2 — RTL tile and bit-exact simulation (DONE)

| | |
|---|---|
| **Build** | `rtl/msa_tile.sv`, `rtl/msa_tile_grouped.sv`, `rtl/msa_pkg.sv` |
| **Test** | `bash scripts/run_verif.sh sim` |
| **Success** | 0 arithmetic mismatches, 0 protocol errors, both tiles |
| **Achieved** | 3,968 + 3,008 channel comparisons, 0 mismatches |
| **Status** | **complete** |

## Stage 3 — Synthesis and formal (DONE, limited)

| | |
|---|---|
| **Build** | `scripts/measure_area.sh`, `verification/formal/msa_props.sby` |
| **Test** | `bash scripts/run_verif.sh synth formal` |
| **Success** | `$mul` count == `2^B·K + M`; zero latches; P1–P4 pass; mutations rejected |
| **Achieved** | 9 shapes match exactly; 4 properties pass; 3/3 mutations caught |
| **Limitation** | generic Yosys synthesis only — **no FPGA resource numbers yet** (that is stage 5) |
| **Status** | **complete for what it claims** |

## Stage 4 — Host toolchain and first board bring-up

| | |
|---|---|
| **Build** | `firmware/` PCIe stub, `software/` driver skeleton, `scripts/` build wrapper |
| **Buy** | ALINX AX7A200B ($389), USB-JTAG cable, 12 V PSU |
| **Test** | enumerate the card, read a BAR register from userspace, blink an LED from software |
| **Success** | `lspci` shows the card; a userspace program reads a known register value |
| **Tools** | Vivado (free Basic tier covers XC7A200T), `openocd` or Digilent JTAG |
| **Risks** | board availability; XC7A200T PCIe Gen2 x4 IP licensing (included in free tier for 7-series) |
| **Cost** | ~$450 |
| **Time** | 1–2 weeks |

**This stage exists to de-risk the boring part.** Most FPGA projects die on
bring-up, not on arithmetic.

## Stage 5 — One MSA tile on the board, and the resource truth

| | |
|---|---|
| **Build** | instantiate `msa_tile` with `B=5, K=8, M=32`; feed vectors from BRAM; capture results |
| **Test** | run the same 62 vectors that the Verilator bench uses, on hardware |
| **Success** | **bit-identical to the Verilator result**, and a timing report with a real fmax |
| **Measure** | LUT / DSP / BRAM per tile; **achieved index bandwidth**; fmax |
| **Why it matters** | this is where the `[ESTIMATED]` 1 TB/s index bandwidth either holds or kills the tile shape |
| **Risks** | DSP inference may not happen (multipliers may map to LUTs and explode area); BRAM port width may cap index bandwidth |
| **Cost** | $0 (same board) |
| **Time** | 2–4 weeks |

**Acceptance:** if index bandwidth cannot exceed ~100 GB/s on this fabric, the
`M=256, K=64` shape is wrong and must shrink. That is a real possible outcome and
the stage is designed to reveal it cheaply.

## Stage 6 — Multi-tile and the memory interface

| | |
|---|---|
| **Build** | 4 tiles + a DDR3 controller + a weight prefetch engine |
| **Test** | run one real transformer layer's FFN (gate/up/down) for a small model |
| **Success** | output matches PyTorch for that layer within the quantisation error budget; measured sustained DDR3 bandwidth |
| **Measure** | bytes/second actually achieved from DDR3; stall cycles |
| **Risks** | DDR3 at 3.2 GB/s will be the bottleneck, as predicted; the interesting result is *how close to 3.2* |
| **Time** | 4–6 weeks |

## Stage 7 — Vector unit and attention

| | |
|---|---|
| **Build** | RMSNorm, RoPE, softmax, residual, requantiser; attention over an int8 KV cache |
| **Test** | unit tests against `msa_ref.py`-style references; then PPL on a tiny model |
| **Success** | softmax error < 0.1%; PPL-ratio < 1.05 on a 100M model |
| **Why this is the risky stage** | `../03_REPORTS/60_ARCHITECTURE.md` records a 49% logit clip causing +32% PPL. Softmax in hardware is where accuracy quietly dies |
| **Time** | 6–8 weeks |

## Stage 8 — First end-to-end tokens

| | |
|---|---|
| **Build** | scheduler + host driver + `libnorn` + a local OpenAI-compatible server |
| **Test** | generate 512 tokens greedily, compare against a GPU reference token-for-token |
| **Success** | **identical tokens**, and a measured tok/s and J/token |
| **Realistic expectation** `[ESTIMATED]` | 2–5 tok/s on a 1.5B streamed from DDR3; **this is not a product number**, it is a proof that the pipeline works |
| **Time** | 8–12 weeks |

**The milestone that matters is "identical tokens", not tokens/second.** Speed on
this board is bounded by DDR3 and says nothing about the ASIC.

## Stage 9 — Performance characterisation

| | |
|---|---|
| **Build** | nothing new; instrument |
| **Measure** | tok/s vs context; energy/token via shunt; power; thermal |
| **Success** | a table that can be compared against `PERFORMANCE_MODEL.md`, with the deltas explained |
| **Deliverable** | the first `[MEASURED]` Norn numbers in the project's history |

## Stage 10 — Decide on silicon

Only after stage 9. The decision gate is:

| question | answered by |
|---|---|
| Does the MSA datapath hit the modelled multiplier/LUT ratio? | stage 5 |
| Is 32k context affordable at int8 KV? | stage 6/7 |
| Is softmax-in-hardware PPL-neutral? | stage 7 |
| Does the whole pipeline emit identical tokens? | stage 8 |
| What is the real J/token? | stage 9 |
| Is 5 bits still the floor on a 3B model? | `OPEN_QUESTIONS.md` Q2 (software only) |

If any of the first five fails, **do not tape out**. The old project's most
expensive lesson (`../02_CLAIMS.md`) is that plausible models are not evidence.

---

## Total cost and time

| stage | cost | time |
|---|---|---|
| 1–3 (done) | $0 | done |
| 4 bring-up | ~$450 | 1–2 wk |
| 5 one tile | $0 | 2–4 wk |
| 6 multi-tile + DDR | ~$0–1,250 (Genesys 2 if needed) | 4–6 wk |
| 7 vector + attention | $0 | 6–8 wk |
| 8 end-to-end | $0 | 8–12 wk |
| 9 characterisation | ~$150 (shunt, meter) | 2 wk |
| **total** | **~$600–1,850** | **~6–8 months, one engineer** |

That is the correct first spend. It is three orders of magnitude below an MPW
shuttle and it answers every question that would otherwise be answered by an
expensive mistake.

## What this roadmap deliberately does not do

- **It does not build the analog array.** An FPGA cannot, and the analog path is
  out of the product (`ARCHITECTURE.md` §7).
- **It does not chase 100B.** That is a multi-die problem whose arithmetic fails
  at four independent constraints (`PERFORMANCE_MODEL.md` §9,
  `../NORN_RESEARCH/AGENT_4_INDUSTRY_MARKET.md` §10).
- **It does not use a $5,000 board** to get numbers that a $389 board gives more
  honestly, because the cheap board's slow memory makes the bandwidth wall
  visible instead of hiding it.
