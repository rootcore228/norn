# Norn — Implementation Status

**This file is the honest inventory.** If a component is not listed as working
here, it does not work. Last verified: 2026-11-22, by running the commands named.

---

## 1. Summary

| layer | state |
|---|---|
| Weight format decision | **settled and measured** on 0.5B |
| Reference model | **working**, self-tested |
| RTL MSA tile (single scale) | **working**, bit-exact vs model, formal-verified |
| RTL MSA tile (per-group scale) | **working**, bit-exact vs model |
| Synthesis (generic) | **working**, multiplier formula confirmed |
| FPGA bitstream | **does not exist** |
| Vector unit / attention / softmax | **does not exist** |
| Scheduler / driver / runtime | **does not exist** |
| End-to-end model inference | **does not exist** |
| Silicon | **does not exist** |
| Measured Norn energy | **does not exist** |

## 2. What exists, file by file

### 2.1 RTL (`rtl/`)

| file | lines | state | verification |
|---|---|---|---|
| `msa_pkg.sv` | 62 | working | consumed by both tiles; bound mirrored in the model |
| `msa_tile.sv` | ~250 | **working** | 3,968 bit-exact comparisons; 4 formal properties; 3 mutations rejected |
| `msa_tile_grouped.sv` | ~230 | **working** | 3,008 bit-exact comparisons; 1 mutation rejected |

Both tiles: Verilator `-Wall` clean, Yosys synthesises with zero inferred
latches, `$mul` count exactly `2^B·K + M`.

**Not implemented in RTL:** vector unit, attention, softmax, RoPE, RMSNorm,
requantiser, KV cache controller, DMA, PCIe endpoint, scheduler.

### 2.2 Verification (`verification/`)

| file | state | what it does |
|---|---|---|
| `model/msa_ref.py` | working | independent reference; 6 property groups pass |
| `tb/gen_vectors.py` | working | 62 adversarial vectors from the model |
| `tb/gen_vectors_grouped.py` | working | 47 vectors with unequal per-group scales |
| `tb/tb_msa_tile.cpp` | working | Verilator bench, bit-exact comparison |
| `tb/tb_msa_tile_grouped.cpp` | working | same for the grouped tile |
| `formal/msa_props.sv` | working | P1–P4 |
| `formal/msa_props.sby` | working | bounded depth 14 |

### 2.3 Scripts (`scripts/`)

| file | state | output |
|---|---|---|
| `run_verif.sh` | working | 8-step ladder, steps 1–8 execute today |
| `measure_area.sh` | working | `build/area_study.tsv`, 9 shapes measured |
| `exp_codebook_sqnr.py` | working | `docs/data/codebook_sqnr.json`, 13 formats on real weights |

### 2.4 Directories that are empty on purpose

`firmware/`, `software/`, `sim/` contain only a README explaining what belongs
there. They are not stubs pretending to be code — an empty directory with a
stated purpose is honest; a 200-line placeholder module would not be.

## 3. Exact commands and their real output

```bash
$ bash scripts/run_verif.sh sim
PASS      reference model properties
PASS      vectors generated
PASS      lint clean (both tiles)
=== msa_tile vs reference model ===
vectors          : 62
channels checked : 3968
arith mismatches : 0
RESULT: PASS
=== msa_tile_grouped vs reference model ===
vectors          : 47
channels checked : 3008
arith mismatches : 0
RESULT: PASS

$ bash scripts/run_verif.sh synth
PASS      synthesizes
PASS      multiplier count 144 == 2**B*K + M (architecture confirmed)
PASS      no latches inferred ($dlatch count 0)

$ bash scripts/run_verif.sh formal
PASS      P1-P4 proven (bounded)

$ bash scripts/run_verif.sh mutation
caught      rounding constant
caught      sign extension removed
caught      adder leaf dropped
PASS      all mutations caught
```

## 4. Bugs found in Norn's own work during this build

Recorded because a project that reports no bugs in its first hardware week is not
looking hard enough.

| # | bug | how found | consequence |
|---|---|---|---|
| 1 | accumulator bound had the wrong side of the inequality at K=131072 | reference-model self-check | would have allowed a silently overflowing K |
| 2 | `rnd` constant was 16-bit in a 48-bit add | Verilator `-Wall` | would truncate high bits of the rounding sum |
| 3 | `scaled` signal undeclared in one generate branch | Verilator lint | build failure |
| 4 | formal P3 compared current activation to registered result | SymbiYosys counterexample at step 1 | property was wrong, not the DUT |
| 5 | formal harness loaded an all-zero codebook → **vacuous proof** | mutation testing (rounding mutation passed) | all four properties were proved on zero data |
| 6 | formal codebook levels were multiples of 8 → rounding unobservable | mutation testing again | P4 could not fail even with rounding removed |
| 7 | grouped-tile overflow block was a placeholder that computed nothing | code review before running | dead checker |
| 8 | `gsum` running-sum read as combinational cycle | Verilator UNOPTFLAT | would have been silenced by a lint waiver, hiding a real class of bug |
| 9 | latch check grepped "latch inferred", matching "**No** latch inferred" | the check failed on a clean design | a false alarm; the opposite polarity would have been a false pass |
| 10 | KV/weight traffic ratio wrong by 10× in TECHNICAL_SPEC §6.2 | recomputation | overstated the KV problem |
| 11 | weight/KV table in PERFORMANCE_MODEL §4 used int8 values in an fp16 column | recomputation | understated KV by 2× |
| 12 | codebook `bits_per_weight` charged the full 32-entry table per group | produced absurd 21–38 b/w | would have rejected every codebook format |
| 13 | negative array indices in the quantiser | IndexError | silent wraparound risk |

Items 5 and 6 are the important ones: **the formal proof was vacuous and only
mutation testing revealed it.** That is the strongest argument in this repository
for the mutation gate.

## 5. What a reader should distrust

- **Every number in `PERFORMANCE_MODEL.md` beyond §2** is a formula, not a
  measurement. §2's SQNR table is measured on real weights.
- **The 126 tok/s in `BOM.md`** is the bandwidth ceiling, not an achieved rate.
- **The ~60 mm² die estimate** is a guess; no PDK synthesis has run.
- **The `$mul` counts** are Yosys generic gates, not LUTs and not standard cells.
- **"Fits the Artix-7"** has never been tested.
- **The `1 TB/s` index bandwidth requirement** has never been measured, and it is
  the most likely thing to kill the architecture.

## 6. Next three actions

1. **Run `OPEN_QUESTIONS.md` Q2** (5-bit floor on a 3B model) — software, ~1 week,
   no hardware. It can invalidate the format decision.
2. **Buy the board and run FPGA stage 4–5** ($450) — measures index bandwidth,
   which is `RISKS.md` R1.
3. **Run `OPEN_QUESTIONS.md` Q1** (would a buyer pay for 60 tok/s) — ~$500 and two
   weeks, and it decides whether any of the rest matters.
