# Norn — README

**A cheap PCIe card that runs a local LLM from weights held on the card, using a
digital select-based multiply datapath instead of a multiplier per weight.**

Status: **the digital datapath works and is verified; nothing else exists yet.**
One MSA tile is implemented in SystemVerilog, matches an independent Python model
bit-for-bit on 6,976 comparisons, synthesises with the predicted multiplier count,
passes four formal properties, and the verification suite is proven to reject
injected bugs. There is **no FPGA build, no driver, no attention engine, no
end-to-end model, and no silicon.**

---

## The idea in five lines

At batch 1, decoding is bound by reading weights, not by arithmetic. So the
multiplier is in the wrong place: it makes you move every weight to a multiplier.
Instead, pre-multiply the *activation* by all `2^B` representable weight values
once, and select the right product per weight with a B-bit index:

```
classical : y[m] = Σ_k x[k]·W[m][k]        M·K multiplies
Norn      : cand[k][i] = x[k]·level[i]     2^B·K multiplies
            y[m] = Σ_k cand[k][ idx[m][k] ]   M·K selects, no multiply
```

The multiplier count falls from `M·K` to `2^B·K + M` — a factor `M/2^B`, measured
at **7.1×** for the prototype shape and **124×** at `M=4096`. The weight is stored
as 5 bits, which is exactly the precision the accuracy gate requires.

## What is decided, and on what evidence

| decision | value | evidence |
|---|---|---|
| weight format | **5-bit codebook, 32 levels** | measured on real weights: best 4-bit 19.9 dB SQNR, 5-bit 26.4 dB; MXFP4 measured at 18.6 dB and fails |
| weight storage | **LPDDR5X** (rewritable) | a consumer card must change models; mask ROM costs a 2-mask respin each time |
| compute | **digital MSA**, not analog | the analog array's advantage over a digital NVM machine is 1.1–3.0×, not the 18× originally claimed |
| attention | digital, fp32 softmax | a 49% logit clip cost +32% PPL in phase 2 |
| first product | **1.5–3B, 32k, ≤12 W, ≤$350** | at 1.5B DRAM is $23 of BOM and power is 6.6 W — no aux power, no fan |
| 100B on one card | **rejected** | fails four independent constraints; a $5–9.5k, 400 W, 3-slot product loses to a $9,499 Mac Studio |

## Quick start

```bash
cd NORN_NEXT

# the verification ladder (all levels that run today)
bash scripts/run_verif.sh sim        # model + 98 vectors, bit-exact (~3 min)
bash scripts/run_verif.sh synth      # multiplier census, no latches
bash scripts/run_verif.sh formal     # 4 properties, bounded depth 14 (~15 s)
bash scripts/run_verif.sh mutation   # prove the suite can fail (~4 min)

# the measurement behind the format decision (needs the Qwen2.5-0.5B checkpoint)
../05_CODE/py scripts/exp_codebook_sqnr.py --out docs/data/codebook_sqnr.json

# multiplier cost across tile shapes
bash scripts/measure_area.sh
```

Tools are fetched by `nix-shell` when absent (Verilator 5.048, Yosys 0.62,
SymbiYosys + yices). A missing tool prints `SKIPPED` and fails the run — never
`PASS`.

## Read in this order

| file | why |
|---|---|
| `IMPLEMENTATION_STATUS.md` | **what actually works**, and the 13 bugs found building it |
| `ARCHITECTURE.md` | the block diagram, the dataflow, why analog is out |
| `PERFORMANCE_MODEL.md` | every number with its formula; the measured SQNR table |
| `RESEARCH_DECISIONS.md` | each decision against its alternatives |
| `RISKS.md` | two existential risks, both retirable for under $1,000 |
| `OPEN_QUESTIONS.md` | the three questions to answer before spending |
| `FPGA_ROADMAP.md` | the $389 board, and 10 stages to real tokens |
| `TECHNICAL_SPEC.md`, `BOM.md`, `VERIFICATION_PLAN.md` | specification, cost, proof |
| `COMPARISON_TAALAS.md` | where Taalas is 127–341× faster and why that is not the point |
| `FINAL_REPORT.md` | the whole investigation, answered in 26 questions |
| `../NORN_RESEARCH/` | the four source investigations (3,500 lines) |

## What this is not

- Not a claim that the product works. No FPGA build has run.
- Not a claim about ASIC area or power. No PDK synthesis has run; Yosys generic
  gate counts are not square millimetres.
- Not a claim about accuracy above 0.5B. Every quantisation measurement is on a
  0.5B model.
- Not a claim that 100B is reachable on one card. The arithmetic says no.

## The three things to do next

1. **`OPEN_QUESTIONS.md` Q2** — is 5 bits still the floor on a 3B? One week,
   software only, and it can invalidate the format decision.
2. **Q5** — buy a $389 Artix-7 board, measure whether 1 TB/s of weight-index
   bandwidth is achievable. That is the risk most likely to kill the architecture.
3. **Q1** — would a buyer pay ~$200 for 5–10× the tokens? Two weeks, $500.

Between them they can invalidate the format, the datapath and the market for
under $1,000 — before any silicon money is spent.

## Relation to the existing project

`../` contains the previous Norn: an analog Compute-in-Memory research programme
with 2,000+ tests, a validated nodal solver, and a measured conclusion that the
analog path does not beat a digital one by enough to justify itself. **That work is
not discarded** — this project inherits its quantisation measurements, its error
and protocol contracts, its GPU energy measurement, and most importantly its
discipline about evidence. What changed is the architecture, and
`RESEARCH_DECISIONS.md` D2 explains why with the numbers.
