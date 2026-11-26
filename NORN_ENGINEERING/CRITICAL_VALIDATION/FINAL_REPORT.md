# CRITICAL VALIDATION — Final Report

**Date:** 2026-11-26.
**Question this answers:** does Norn actually work, how efficient is it, and is
it worth continuing?

**Evidence levels used throughout:** L0 absent · L1 calculation · L2 software
experiment · L3 RTL sim/formal/synthesis · L4 FPGA · L5 silicon.
**No claim in this report is above L3.** No FPGA or silicon exists on this
machine (re-verified: no Vivado, no Quartus, no programmer).

---

## A. What was actually executed

| # | experiment | command | level |
|---|---|---|---|
| 1 | data integrity | `sha256sum -c data/MANIFEST.sha256` | L3 |
| 2 | shipped RTL suite, 4 stages | `bash scripts/run_verif.sh {sim,formal,synth,mutation}` | L3 |
| 3 | grouped overflow bug proof | `tb_grouped_overflow` | L3 |
| 4 | sticky/reset contract | `tb_msa_overflow_sticky` | L3 |
| 5 | parameter-check elaboration | `verilator` at K=40000/ACC_W=20 | L3 |
| 6 | activation quantiser study | `code/activation_quant_study.py` | L2 |
| 7 | full integer datapath | `code/full_datapath_eval.py` | L2 |
| 8 | corrected integer datapath | `code/scaled_datapath_eval.py` ×3 formats | L2 |
| 9 | MSA vs MAC synthesis | `scripts/syn_compare.sh`, 8 shapes | L3 |
| 10 | quantisation grouping | `code/grouping_study.py`, 12 configs | L2 |
| 11 | unified performance model | `model.py` | L1 |
| 12 | FPGA structural feasibility | `fpga_feasibility.py` | L1 |
| 13 | self-falsification review | `self_review.py`, 10 checks | L2 |

Tools: **Verilator 5.048**, **Yosys 0.62**, **SymbiYosys + yices**, **Python
3.13.15 + numpy 2.5.4 + torch 2.15.0**. All logs in `NORN_ENGINEERING/logs/`.

## B. What is proven

**L3 — RTL is correct in the parts that exist:**
- 6,976 bit-exact comparisons against an independent model, 0 mismatches.
- 4 formal properties pass, and are **not vacuous** (a one-LSB rounding
  mutation is caught at step 10).
- 3/3 injected mutations caught.
- `$mul` count equals `2^B·K + M` at three shapes (144, 288, 576) and
  `M·K + M` for the MAC at six shapes.
- Zero inferred latches everywhere.
- Saturation and sticky-overflow contracts now **exercised and passing** at a
  shape where overflow is reachable (they were untestable before).

**L2 — the quantisation and fixed-point picture:**
- INT5 g32 weight-only: **1.0414** (2 windows) / 1.0401 (earlier).
- INT5 g32 **full integer path: 1.0653** (4 windows).
- INT4 g128 full integer: **1.3423** FAIL.
- Per-tensor int8 activations: **4.1173** FAIL; per-token: **1.0078** PASS.
- Global codebook: **39.26** FAIL — must be per-group.
- Ternary PTQ: **13,603×** — catastrophic, confirming it needs QAT.

**L1 — product numbers, with every input tagged:**
- 1.5B at 5.5 b/w: 0.773 GB of 5-bit weights, 1.24 GB total at 32k int8 KV.
- Decode: 147.7 tok/s @4k (bandwidth-bound), compute ceiling 743,494 tok/s.
- TTFT: **1.4 ms** at 1k prompt (prefill is parallel, not sequential).
- Power: 23.0 W at 0.12 nJ/byte; **54.9 W** at the project's own measured
  0.354 nJ/byte.
- BOM $137, retail $341–478.

## C. What is refuted

| # | previous claim | refutation |
|---|---|---|
| 1 | saturation was verified | it was **unreachable** at K=32; all 62 vectors pass with a broken saturator |
| 2 | reset is a solved contract | reset **clears the codebook**; undocumented driver obligation |
| 3 | `MAX_SAFE_K` guards overflow | it used package constants, so `K=40000` was accepted at `ACC_W=20` (limit 31) |
| 4 | grouped tile overflow is handled | group saturation **lost its flag** and returned a wrong value |
| 5 | 6.6 W for the 1.5B product | **23.0 W** at the throughput the same document reports |
| 6 | Norn inherits Taalas' 1.6× prefill:decode ratio | **withdrawn** — with 256 tiles prefill is ~300× faster per token |
| 7 | 0.98/1.03 GB weight store | only ~75% of params are 5-bit Linear weights; the rest is fp16 embedding |
| 8 | "576 DSP = 78%, fits an Artix" | the **select network** needs 265% of the LUTs at that shape |
| 9 | "Lloyd5 g32 = 5.500 b/w" | the table was charged once per macro; per-group it is +16 b/w, i.e. unaffordable |
| 10 | grouping does not matter | true at 4 and 6 bits, **false at 5 bits** (g32 passes, g64/g128 do not) |

## D. All bugs found, with file and line

| # | file:line | cause | fix | test that catches it |
|---|---|---|---|---|
| 1 | `msa_tile_grouped.sv:172` | group `ovf` saturated the value but never reached `ovf_sum` | OR group flags into the sticky path | `tb_grouped_overflow` v1 |
| 2 | `msa_ref.py` GroupedTile | model had no group saturation or flag, so it agreed with the *buggy* RTL | saturate + flag per group | 3,008-comparison bench |
| 3 | `msa_tile.sv:95`, `msa_tile_grouped.sv:83` | `MAX_SAFE_K = msa_pkg::MAX_SAFE_K` (package `ACC_W=32`) | compute from instance params | `msa_param_check` at K=40000/ACC_W=20 |
| 4 | `msa_pkg.sv:54` | stale constant nothing read | removed | lint (unused) |
| 5 | `msa_tile.sv` (design gap) | saturation unreachable at shipped K | new `ACC_W=20/K=31` harness | `tb_msa_saturation` |
| 6 | `scaled_datapath_eval.py` (my code) | `(acc*s_q12)>>12` zeroes small accumulators | exact int32 + one fp32 scale | PPL 10.87 → 1.0653 |
| 7 | `full_datapath_eval.py` (my code) | per-channel act scales factored out of the sum | per-token (constant along K) | PPL 1.5e35 → 1.0653 |
| 8 | `full_datapath_eval.py` (my code) | `bias=None` crash | guard | run |
| 9 | `model.py` (my code) | no `tiles_parallel`, silently assumed 1 tile | added; 104 → 743,494 tok/s ceiling | recompute |
| 10 | `model.py` (my code) | bytes not converted to GB | `/1e9` | sanity check |
| 11 | `model.py` (my code) | TTFT treated prefill as sequential decode | parallel formula | 9.8 s → 1.4 ms |
| 12 | `quant_reproduce.py` (my code) | padded-group reshape bug | no padding, tail group | IndexError → run |
| 13 | `tb_msa_saturation.cpp` (my code) | sign-extended from bit 31, not `ACC_W−1` | extend from bit 19 | 32 phantom mismatches |
| 14 | `tb_grouped_overflow.cpp` (my code) | expected per-vector `ovf` on a sticky flag | cumulative expectation | 1 phantom mismatch |

**Six of fourteen bugs are in my own test code.** They are listed because a
review that finds nothing in itself is not a review.

## E. Fixed-point results

| path | format | windows | PPL fp32 | PPL integer | ratio | verdict |
|---|---|---|---|---|---|---|
| weights only | INT5 g32 | 2 | 15.9431 | 16.6034 | **1.0414** | PASS |
| **full integer** | **INT5 g32** | **4** | **17.3816** | **18.5164** | **1.0653** | **MARGINAL** |
| full integer | INT5 g64 | 2 | 15.9431 | 17.0954 | 1.0723 | MARGINAL |
| full integer | INT4 g128 | 2 | 15.9431 | 21.4007 | 1.3423 | FAIL |
| full integer, per-tensor act | INT5 g32 | 1 | 12.3111 | — | 4.1173 | FAIL |

**Decomposition of the 2.5% gap between 1.0414 and 1.0653:** activation
quantisation (+1.0%, measured separately) and per-group scale application
(remainder). Both are unavoidable in hardware; the weight-only number hides
them.

## F. MSA vs MAC

| shape | MSA `$mul` | MAC `$mul` | MSA win | MSA cells | MAC cells |
|---|---|---|---|---|---|
| B=5 K=8 M=32 | 288 | 288 | **1.00×** | 59,718 | 1,541 |
| B=5 K=8 M=64 | 320 | 576 | 1.80× | 119,078 | 3,077 |
| B=5 K=16 M=64 | 576 | 1088 | 1.89× | 497,702 | 5,637 |
| B=5 K=16 M=128 | 640 | 2176 | 3.40× | 994,790 | 11,269 |

**MSA wins on multipliers only when `M > 2^B`, and at `M = 2^B` the win is
exactly zero.** It loses badly on generic gates (39–88×) because the candidate
bank and gather network are large.

**Verdict: MSA's real advantage is not compute, it is bandwidth** — a 5-bit
index halves the weight bytes versus an 8-bit value, and decode is
bandwidth-bound by ~5,000×. Area and energy are **not established** for either
design.

## G. Updated performance model

```
bits/weight     5.500        weights 0.773 GB      KV@32k int8 0.470 GB
total @32k      1.243 GB     fits a 2 GB package
decode @4k      147.7 tok/s  @32k 98.8 tok/s       (bandwidth-bound)
compute ceiling 743,494 tok/s                      (not the limit)
TTFT @1k        1.4 ms       @4k 5.5 ms            (parallel prefill)
power           23.0 W @0.12 nJ/B   -> 54.9 W @0.354 nJ/B (measured GPU class)
energy/token    0.149 J
BOM             $137         retail $341–478
```

**The single most dangerous number is 0.12 nJ/byte.** At the project's own
measured figure the card is 55 W and needs auxiliary power, which invalidates
the "cheap small card" mechanical argument.

## H. FPGA feasibility

| shape | DSP | % Artix DSP | total LUT | % Artix LUT | fits |
|---|---|---|---|---|---|
| B=5 K=8 M=32 | 288 | 39% | 186,463 | **87%** | marginal |
| B=5 K=16 M=64 | 576 | 78% | 571,775 | **265%** | **NO** |
| B=5 K=64 M=256 | 2304 | 311% | 8,281,375 | 3845% | **NO** |

**Build `B=5 K=8 M=32`, not `K=16 M=64`.** The select network, not the DSP
count, is the constraint. My LUT model is 3.1× conservative versus Yosys, so
the true figure may be 2–4× lower, but both readings agree that a 64-channel
tile is at or beyond a mid-range Artix.

**Unknown:** actual LUTs after Vivado packs wide muxes; achievable fmax.

## I. Final architecture

**Option A: MSA + LPDDR5X, with three blocking spec changes:**

1. **Scale applied after an exact int32 accumulation**, not `(acc·s_q12)>>12`.
   This alone was worth 10.2× in PPL.
2. **Per-token int8 activations**, stated explicitly. Per-tensor destroys the
   model; per-channel is incompatible with the datapath.
3. **INT5 uniform g32 at 5.5 b/w**, with the 1.05 gate re-examined. If the gate
   is non-negotiable, INT6 g64 at 6.25 b/w (+14% memory).

**Rejected:** MAC (halves decode throughput), hybrid (no measured workload
needs both), immutable ROM (needs QAT; PTQ ternary is 13,603× worse).

## J. Next five steps, ordered by ability to refute the project

| # | action | cost | time | what it can kill |
|---|---|---|---|---|
| 1 | add the saturation + sticky tests to the standing suite | $0 | 1 h | silent regression |
| 2 | fix the scale format in spec + RTL, re-run the full path | $0 | 3 d | the 1.0653 number |
| 3 | measure the 5-bit floor on a 3B model | $0 | 1 wk | the whole memory budget |
| 4 | **buy the board, measure index bandwidth** | **$414** | 3 wk | **the architecture** |
| 5 | measure real DRAM energy per byte | $469 | 2 wk | the power and mechanical story |

Steps 1–3 are free and each can still change the design. **Step 4 is the first
money and the first hardware truth.**

## K. Evidence classification of the main claims

| claim | level | note |
|---|---|---|
| RTL matches model bit-exactly (6,976 comparisons) | **L3** | sim + formal + mutation |
| multiplier formulas `2^B·K+M` and `M·K+M` | **L3** | Yosys, 9 shapes |
| saturation and sticky contracts correct | **L3** | new harnesses at reachable shape |
| INT5 g32 passes weight-only (1.0414) | **L2** | software, 0.5B only |
| INT5 g32 full integer = 1.0653 | **L2** | software, 0.5B, 4 windows |
| per-tensor int8 activations fail (4.1173) | **L2** | software |
| INT4 fails (1.3423) | **L2** | software |
| ternary PTQ catastrophic (13,603×) | **L2** | software |
| 147.7 tok/s decode @4k | **L1** | calculation from `[A]` bandwidth |
| 23 W (or 55 W) power | **L1** | calculation from an **unmeasured** nJ/byte |
| MSA uses 39–88× more generic gates | **L3** | Yosys, but not area |
| MSA needs 265% of Artix LUTs at K=16/M=64 | **L1** | structural model, no device synthesis |
| $137 BOM / $341–478 retail | **L1** | from `[A]` 2026 component prices |
| index bandwidth is achievable | **L0** | **never measured** |
| energy per token of real hardware | **L0** | **never measured** |
| anything about 1.5B or 3B accuracy | **L0** | those models were never loaded |

---

# The answer to the question that was asked

**Does Norn work?**

- The **arithmetic works** and is verified more thoroughly than most research
  prototypes: bit-exact, formally checked, mutation-tested, and now saturation-
  tested at a shape where saturation actually happens.
- The **accuracy is marginal, not comfortable**: 1.0653 in the real datapath,
  missing the project's own 1.05 gate, and only after fixing a scale bug worth
  10×.
- The **system does not exist**: 8 of 9 blocks are unwritten, and the number
  that decides whether it can work at all — index bandwidth — has never been
  measured.

**Is it worth continuing?**

**Yes, to one $414 measurement.** The datapath is real, the accuracy is close,
and the remaining risk is concentrated in exactly one unknown that a single
board can resolve. Building anything else before that measurement would repeat
this project's historic mistake: designing confidently and measuring late.
