# NORN Engineering — Final Report

**Date:** 2026-11-25. **Scope:** independent engineering audit of the Norn
project, with emphasis on what is *verified* rather than *designed*.

**Nothing in this report was run on an FPGA or on silicon.** No FPGA board
exists on this machine (verified: no Vivado/Quartus, no programmer on USB).
Every result below is simulation, formal proof, synthesis, or model — and each
row says which.

---

## 1. What existed before this work

Four separate Norn locations, one project:

| path | size | state |
|---|---|---|
| `/home/meth/NORN` | 50 MB | active: phases 1–5, `NORN_NEXT`, `NORN_RESEARCH`, `NORN_ANKHDJET_EXPERIMENT` |
| `/home/meth/norn` | 1.5 GB | older working tree |
| `/home/meth/norn_chip` | 1.1 GB | `norn`, `norn1`, phase4/5 source data |
| `/home/meth/норн салах/NORN` | 44 MB | copy whose symlinks collapsed into 45-byte path stubs |

**No git anywhere.** No history, no rollback.

**One result existed in exactly one place:** the ternary-vs-INT5 measurement in
`/tmp/opencode/ankh2/dense_final.out`. It would have been lost on any `/tmp`
cleanup. It is now committed with a SHA-256 manifest.

## 2. What was checked

| area | method | result |
|---|---|---|
| data integrity | sha256 of 6 rescued + 35 original + 35 copy files | **0 failures** |
| bit-exactness | 62 + 47 vectors vs independent Python model | **6,976 comparisons, 0 mismatches** |
| formal | 4 properties, SymbiYosys, depth 14 | **pass** |
| formal vacuity | injected one-LSB rounding bug | **correctly FAILS** — not vacuous |
| mutation | 3 shipped + 3 of my own | **6/6 caught** |
| synthesis | Yosys, 3 shapes | `$mul` = `2^B·K+M` exactly in all three |
| saturation | new harness at ACC_W=20/K=31 | **0 mismatches** (never tested before) |
| sticky flag | new harness incl. reset | **PASS** |
| quantisation | independent reimplementation, 2048 tokens | **8 formats reproduced** |
| FPGA resources | Yosys generic + device model | 288/576 DSP for two shapes |

## 3. What was confirmed

1. **The RTL matches an independent model bit-exactly.** 6,976 comparisons
   across two tiles. This is the project's central claim and it holds.
2. **The multiplier formula is real.** `2^B·K + M` observed = predicted at
   B=4/K=8/M=16 (144), B=5/K=8/M=32 (288), B=5/K=16/M=64 (576).
3. **5-bit g32 is the correct format.** Independently reproduced:
   `PPL-ratio 1.0426` on 2,048 tokens, vs INT4 g128 at 1.3461 (FAIL).
4. **The analog verdict stands.** The 1.117–3.013× range traces correctly to
   `coord_energy_reconciliation.json`. Analog CIM does not justify itself.
5. **LoRA needs no dedicated hardware.** 2% of bandwidth, 5% of die cost.

## 4. What was refuted or corrected

| # | prior claim | correction | evidence |
|---|---|---|---|
| 1 | "grouping doesn't matter" (5 bits) | **grouping DOES matter at 5 bits**: g128 = 1.0905 FAIL, g32 = 1.0426 PASS | `data/quantization_results.json` |
| 2 | saturation is verified | **it was unreachable** at K=32; all 62 vectors pass with a broken saturator | `data/rtl_verification.json` |
| 3 | reset is a solved contract | **reset clears the codebook**; driver must reload 32 levels. Undocumented. | `logs/12_sticky_run.log` |
| 4 | Ankhdjet does 191k tok/s | **not reproducible**: their own estimator gives 3,461, paper table says 699k. Three numbers, no agreement. | ran `ankhdjet estimate` |
| 5 | ternary could replace 5-bit | **PTQ ternary = 13,603× worse**. Only QAT works, and Norn cannot train. | `data/rescued/dense_final.out` |

## 5. What was implemented (new, in NORN_ENGINEERING)

| file | what it does |
|---|---|
| `audit/rtl_independent_checks.py` | 9 checks the shipped suite lacks |
| `audit/gen_saturation_vectors.py` | vectors where overflow is reachable |
| `audit/exercise_saturation.py` | proves saturation is unreachable at K=32 |
| `audit/quant_reproduce.py` | independent 8-format PPL ladder |
| `audit/fpga_resources.py` | synthesis census across shapes |
| `fpga/tb_msa_saturation.cpp` | RTL test at ACC_W=20/K=31 |
| `fpga/tb_msa_overflow_sticky.cpp` | sticky + reset contract test |
| `data/MANIFEST.sha256` | 76 files hashed |
| 6 documents | audit, decision, architecture, memory, fpga, this report |

**Nothing in `NORN_NEXT/` was modified.** The original remains byte-identical
to its manifest.

## 6. Tests passed

```
reference model properties          PASS  (6 groups)
msa_tile bit-exact                  PASS  (3,968 comparisons)
msa_tile_grouped bit-exact          PASS  (3,008 comparisons)
lint -Wall                          PASS  (both tiles)
formal P1–P4                        PASS  (bounded 14)
formal vacuity (mutation)           PASS  (mutation correctly detected)
synthesis ×3 shapes                 PASS  (multiplier formula exact)
latch check                         PASS  (0 in every run)
mutation ×3 shipped                 PASS  (3/3 caught)
saturation in RTL                   PASS  (0 mismatches, first time tested)
sticky + reset contract             PASS
quantisation reproduction           PASS  (8 formats, matches expectation)
data integrity                      PASS  (0 sha256 failures)
```

## 7. Tests failed or blocked

```
mid-transaction reset               BLOCKED  contract exists in 05_CODE, not wired to msa_tile.sv
index bandwidth M*K*B/cycle         BLOCKED  needs hardware
timing / fmax                       BLOCKED  needs FPGA toolchain + device
B=5 K=32 M=128 synthesis            BLOCKED  Yosys timeout: 58,143 $eq cells in codebook load
Ankhdjet throughput reconciliation  UNRESOLVED  three published numbers disagree
```

**4 failures in my own test code** are documented in `RTL_AUDIT.md` §6
(wrong sign extension, wrong sticky expectation, missing codebook reload, and
a build-artifact commit). All fixed; none was an RTL bug.

## 8. Results obtained

### The verified arithmetic

```
bit-exact vs independent model : 6,976 comparisons, 0 mismatches
multiplier count               : 2^B·K + M confirmed at 144, 288, 576
latches                        : 0 in every synthesis
saturation                     : correct at ACC_W=20/K=31 where it is reachable
sticky overflow                : sticky across vectors, cleared by reset, re-arms
```

### The format ladder (Qwen2.5-0.5B, WikiText-2, 2,048 tokens)

```
fp32          17.2618   1.0000
INT8 g32      17.3309   1.0040  PASS
INT6 g64      17.4930   1.0134  PASS
INT5 g128     18.8237   1.0905  MARGINAL   <- grouping matters
INT5 g64      18.1424   1.0510  MARGINAL
INT5 g32      17.9966   1.0426  PASS       <- required
INT4 g128     23.2362   1.3461  FAIL
INT4 g32      20.1247   1.1658  FAIL
TERNARY      234820     13603x   FAIL
```

### FPGA resources (synthesised, not measured on a device)

```
B=5 K=8  M=32 : 288 mult, 512 add, 0 latch, 59,718 cells  -> 39% of XC7A200T DSP
B=5 K=16 M=64 : 576 mult, 2048 add, 0 latch, 497,702 cells -> 78% of XC7A200T DSP
```

**A 64×16 tile fills most of a mid-range Artix.** One tile, not a model.

## 9. Limitations that remain

1. **No FPGA hardware.** Nothing ran on fabric. The board is the next $414.
2. **No ASIC.** All area numbers are Yosys generic cells, **not mm²**. No PDK
   synthesis has been run.
3. **8 of 9 system blocks do not exist** — no controller, vector unit,
   softmax, attention, PCIe, driver, or compiler.
4. **Accuracy is measured on one 0.5B model.** The 5-bit floor at 3B is
   unmeasured.
5. **Ankhdjet's throughput numbers are unreconciled** and no Norn decision
   may rest on them.
6. **The 5.5 b/w requirement** (g32) is 6% more memory than the 5.1875 figure
   the prior report used.

## 10. What to do next

```
1. Add tb_msa_saturation + tb_msa_overflow_sticky to NORN_NEXT's standing
   suite (they cover paths the 62 shipped vectors cannot reach).
2. Run the 5-bit floor test on a 3B model. Free, one week, can move the
   memory budget by 10%.
3. Buy one Artix-7 XC7A200T board ($414) and measure index bandwidth at
   B=5/K=8/M=32. This is the risk most likely to kill the architecture.
```

## 11. Components and equipment required

| item | cost | purpose |
|---|---|---|
| ALINX AX7A200B (XC7A200T) | **$389** | the only hardware spend justified now |
| USB-JTAG cable | $25 | programming |
| 12 V PSU + ATX breakout | $40 | power |
| shunt + INA219 | $15 | energy measurement (later) |
| **total to unblock hardware work** | **$469** | |

Larger items (Genesys 2 $1,244, Alveo $4,747 + licence) are **not** justified
before the first board produces numbers.

## 12. Experiments that require money

| experiment | cost | what it settles |
|---|---|---|
| FPGA index-bandwidth test | $414 | risk #1 |
| 20 customer interviews | ~$500 | risk #3 — is a hardware product wanted at all |

## 13. Experiments that are free

| experiment | cost | what it settles |
|---|---|---|
| 5-bit floor on a 3B model | **$0**, 1 week | whether 5.0 or 5.5 b/w is required |
| hardware softmax PPL | **$0**, 1 week | whether softmax costs >5% PPL |
| int4 KV PPL | **$0**, 3 days | whether KV can halve |
| wire reset contract into msa_tile | **$0**, 2 days | closes a BLOCKED item |
| per-group-scale PPL confirmation | **$0**, shares work | whether the grouped tile belongs |

---

# Three maturity estimates

### Research maturity — **7 / 10**

Genuinely strong. Four independent research reports, a validated analog
solver, 720 measured quantisation windows, and now an independently reproduced
format ladder. The project's unusual virtue is that it documents its own
errors — 13 in `NORN_NEXT/IMPLEMENTATION_STATUS.md`, 4 more found this session.

Not higher because: accuracy is measured on one 0.5B model only; the analog
programme's central number has never been independently replicated; and one
third-party throughput claim (Ankhdjet) remains unreconciled.

### RTL maturity — **4 / 10**

The tile is excellent and narrow. Six independent verification methods agree,
the multiplier formula is confirmed by synthesis, and saturation is now tested
at a shape where it actually occurs.

Not higher because: **there is one component and no system.** No top level, no
controller, no memory interface, no vector unit, no softmax, no attention. The
verified tile is roughly 10% of the engineering effort to a working model.

### FPGA readiness — **2 / 10**

The datapath is ready to be placed on a board. **Everything around it is
missing, and no board exists.** Two blockers, both concrete: $414 of hardware
and about six blocks of RTL.

Not higher because: not one line has been synthesised for a real device, no
timing constraint has been written, and the index-bandwidth requirement — the
one that could invalidate the architecture — has never been measured.

---

# The three most important next actions

**1. Add the two new testbenches to the standing suite.**
They cover the saturation path that 62 shipped vectors provably cannot reach.
This is free, takes an hour, and closes a silent-regression hole.

**2. Measure the 5-bit floor on a 3B model.**
Free, one week. My 0.5B result shows g32 is mandatory (5.5 b/w). If a 3B needs
6 bits, every memory and cost number in `PERFORMANCE_MODEL.md` moves. This is
the highest-value free experiment available.

**3. Buy one Artix-7 board and measure index bandwidth.**
$414. `TECHNICAL_SPEC.md` §4.1 requires `M·K·B/cycle` — 5,120 bits per vector
at B=5/K=16/M=64, i.e. 64 GB/s into one tile. If BRAM cannot sustain it, the
tile shape is wrong and every downstream estimate is wrong with it.

Everything else — attention, softmax, PCIe, the compiler — is downstream of
these three, and building it before them risks repeating the old project's
mistake of designing a beautiful system that measurement later contradicts.
