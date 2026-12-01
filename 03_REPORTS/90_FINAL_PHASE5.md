# NORN — PHASE 5 FINAL REPORT
## Quantisation, multi-model validation, energy architecture, FPGA readiness, final decision

**Date:** 2026-11-15
**Repository under test:** `/home/meth/norn`, git HEAD `934b1ff4e335` (clean at start)
**Phase-5 artefacts:** `/home/meth/norn_chip/phase5/` (`reports/phase5/`, `raw_data/phase5/`, `scripts/phase5/`, `tests/phase5/`)
**Phase-4 artefacts:** read-only, hashes recorded in `raw_data/phase5/PHASE4_BASELINE.sha256` (18 files, all verified)
**Starting-state manifest:** `raw_data/phase5/START_STATE.json`

**Provenance of every number in this report: SIMULATED / ESTIMATED / ANALYTIC.**
There is no silicon, no power meter, and no physical analog array in this project. Where a figure
derives from a real pretrained model executed on real text, that is stated. Nothing here is a
hardware measurement, and nothing should be quoted as one.

---

## 1. Executive summary

Phase 4 concluded that the Norn architecture should be narrowed to "Architecture C": INT8 weights
stored in a mask ROM, exact digital activations, analog matvec only for FFN, and an energy claim of
1.38–1.86× over NVM-resident digital. Phase 5 was commissioned to attack that conclusion with five
agents, frozen thresholds, and an explicit instruction to try to refute it.

**Three of the four things we were told to check came back negative, and the fourth came back
unexpectedly positive.**

**Gate 1 (accuracy).** Seventeen quantisation formats were implemented and measured end-to-end on real
Qwen2.5-0.5B over 20 WikiText-2 windows in two independent corpus regions. **No 4-bit format reaches
the 1.05 gate at the 4.5 bits/weight budget.** The best 4-bit result is 1.0697 at 4.6253 b/w; the
cheapest *passing* format is 5-bit uniform group-32 at **5.5003 b/w → 1.0324** (CI [1.0260, 1.0389]),
and INT8 is 1.0011. The controlling variable is **level count, not group size** — a result that
reverses the Phase-4 "group-128 is the last hope" framing.

**The Q4_K_M question has a clean answer.** The mechanism that produces llama.cpp's result is the
**non-uniform level shape**, not the superblock plumbing: a 16-level Lloyd–Max codebook alone
recovers 1.0843 vs the full superblock format's 1.0835, at lower overhead. But even that does not
reach 1.05 at 4.5 b/w. "4 bits" was never one thing, and now we know which part of it mattered.

**Gate 2 (throughput).** Passes at every configuration for every model by 100×. It has no
discriminating power and is retired. The real finding is geometric: an 8-bit SAR converter is
**320,000× the area of a 6F² cell**, so converter sharing is a first-class design parameter that
Phase 4 never named.

**Gate 3 (energy).** Does not resolve to one number. Across the accounting conventions the frozen
contract failed to specify, the 7B answer spans **1.19× to 3.62×**. At the device count consistent
with the precision Gate 1 demands, both INT4 and INT8 **fail** (0.79× and 0.76× matched-throughput)
and INT8 does not fit one die. Three defects in Phase 4's own model were found and fixed; two of them
had reversed published conclusions.

**FPGA readiness: 0.1385 / 1.00.** Zero RTL files exist. Nine blocks need rewrite, one is spec-only,
and three — handshake, reset, error contract — are absent entirely.

**Decision: CONTINUE WITH CHANGES.** Not STOP, because the digital side's open questions are
answerable and the analog question is now narrow rather than open. Not CONTINUE unchanged, because
the specification Phase 4 handed forward is wrong in one dimension that matters: **the weight format.**

---

## 2. What was checked

| # | Question | Method | Verdict |
|---|---|---|---|
| 1 | Can any ≤4.5 b/w format hold PPL within 1.05? | 18 formats × 2 corpus regions × 20 windows, real model | **No.** Best 4-bit = 1.0697 at 4.6253 b/w |
| 2 | Is the Q4_K_M superblock the reason llama.cpp succeeds? | Separate the level shape from the block structure | **No — the level shape is.** Lloyd alone ≈ superblock |
| 3 | Where exactly is the 1.05 crossing in bits? | 4.1253 / 4.2502 / 4.4497 / 4.5003 / 4.6253 / 4.6938 / 5.0003 / 5.5003 / 6.5003 / 8.5002 b/w | **Between 5.0 and 5.5 b/w** |
| 4 | Does a "mixed INT4/INT8" format buy anything? | F_mixed_block, F_mixed_int46 | **No — both degenerate to all-INT8/all-INT6** |
| 5 | Does the array physically hold INT8? | Real nodal solves, 4 seeds, converter/calibration/IR sweeps | **Yes: 34.5 dB vs 30.24 dB needed** |
| 6 | Does Gate 3 survive at a coherent device count? | `analog_devices_per_weight` 2 → 16 | **No: 1.98× own / 0.76× matched, and 1,196 mm²** |
| 7 | Is Gate 3's failure architectural or parametric? | Two independent models + sensitivity + share bisection | **Parametric**: KV placement, converter bias, sharing ratio |
| 8 | Does 7B INT8 fit one reticle? | Four competing area laws → one standardised law | **Yes, except 10F² ReRAM (1.06 dies)** |
| 9 | Is the digital design FPGA-ready? | 13-block audit + machine-checkable score | **No: 0.1385, zero RTL** |
| 10 | Can the multi-model requirement be met here? | Resource audit against measured free RAM | **No — BLOCKED, needs 32 GB / GPU** |

---

## 3. What reproduced

Everything below was independently re-derived by a second method and agreed.

**Baselines.** fp32 Qwen2.5-0.5B PPL **19.318841** (region 1, 10,220 tokens) and **16.780255**
(region 2). Phase 4 reported 19.319853; max |ΔNLL| = **5.68e-05**. Agent A, Agent D and the
coordinator all reproduce this independently.

**INT8 group-32 → 1.0011** against Phase 4's 1.002 for the same configuration, on a different window
set, with a different aggregation script.

**The energy chain.** Agent D built an independent model that does **not** import
`agent4_energy.py`, and reproduced **all three architectures at llama-7b/batch 1/ctx 2048 to
0.000e+00 component-wise**, plus five headline ratios to four decimal places:

| quantity | coordinator | Agent D (independent) |
|---|---|---|
| INT4 spilling, R=32 | 1.3829 | 1.3829 |
| bit-serial INT4 spilling | 1.8565 | 1.8565 |
| INT4, KV on chip | 2.1973 | 2.1973 |
| INT8 spilling | 2.2268 | 2.2268 |
| INT8, KV on chip | 2.8196 | 2.8196 |

**The two energy models reconcile.** Agent C's model disagrees with Phase 4's, but the gap is
exactly two missing parameters and one wrong constant. Decomposed:

```
coordinator corrected (dram 20 pJ)          1.19343
  + Agent C's clock_tree_fraction  0.15    +0.00230
  + Agent C's dram_refresh_fraction 0.05   -0.00615
  + interaction                            -0.00099
  = predicted                              1.18859
Agent C's own answer                       1.18855     error +0.00004
```

**The 200 MB KV budget.** 7B KV cache = 131,072 B/token; at ctx 2048 that is **268.435 MB**,
reproduced to six decimal places by Agent D, and the largest context that fits 200 MB is
**1,525.88**, i.e. the cliff is exactly where 268 MB crosses 200 MB.

**The device-level exactness law.** `(L−1) % (2^b − 2) == 0`. Confirmed again in Phase 5: 4-bit
15 levels beats 32 levels; 6-bit 63 beats 64; 8-bit 509 beats 255.

**Agent E's readiness counts** were re-derived by Agent D from the repository: 0 READY / 9 / 1 / 3,
and 41 tests, not the 31 first reported.

---

## 4. What did not reproduce, and why

**Phase 4's Gate-3 verdict 1.383× as an architectural result — REFUTED.** It is the product of three
defects, each independently confirmed:

| defect | effect | corrected |
|---|---|---|
| `sram_budget_bytes = 200e6` arbitrary | KV spills at ctx 2048 | keep KV on chip → 2.197× |
| `weight_bits` default 4, never overridden | Gate 3 costed at the precision Gate 1 rejected | INT8 → 2.227× |
| `dram_bit_j = 5 pJ` vs table's 20 pJ | 4× low on a term both arms pay | 1.383 → 1.193× |

**Phase 4's "6.6 µs/tile at R=256" latency claim — REFUTED.** Unreproducible: `t_matvec` is
0.170 µs at R=256 and throughput is flat at 1,193.2 tok/s from R=8 to R=4096.

**Phase 4's "42 dies" and "16 dies" for 7B — both REFUTED as architecture.** The Phase-4 die was
sized by a tile-count choice that left it **0.06% utilised** (0.49 mm² of 800 mm²); the area-limited
capacity of an 858 mm² reticle is 9.6e10 cells, 915× more.

**The claim that writable memory costs the single-die property — WITHDRAWN.** It was an artefact of a
double-counted periphery convention (see §10). At 6F² ReRAM, 7B INT8 is 0.64 dies and fits.

**Agent D's claim that fixing `dram_bit_j` moves the ratio 1.383 → 2.362 — REFUTED by the
coordinator.** 7.7731e-2 / 2.3622 = 3.291e-2 J, which is the hybrid's *unchanged* 5 pJ total; the
4× had been applied to the control arm only. `kv_read_j` is provably identical in all three arms
(10.7374 mJ at 5 pJ, 42.9497 mJ at 20 pJ, `kv_read_identical_across_arms: true`), so a correct
constant change adds the same 32.2 mJ to both. **A correction to a term both arms pay cannot swing
the ratio in the direction of its own magnitude; if it does, one arm was not corrected.**

**Multi-model validation — NOT REPRODUCED, because it was not attempted.** See §6.

---

## 5. Q4_K_M-class quantisation: the answer to the brief's central question

### 5.1 Real bits per weight, measured from packed bytes

Every figure below is `len(packed_bytes) * 8 / n_weights` where `n_weights = 313,786,368` (the FFN
tensors of Qwen2.5-0.5B). Not estimated, not nominal.

| format | label | real b/w | overhead | honest? |
|---|---|---|---|---|
| `A_uniform_g128` | "INT4" | **4.1253** | +3.1% | borderline |
| `B_uniform_g64` | "INT4" | **4.2502** | +6.3% | borderline |
| `E_superblock` | "4-bit" | **4.4497** | +11.2% | **no** |
| `C_uniform_g32` | "INT4" | **4.5003** | +12.5% | **no** |
| `P_lloyd_g32` | "4-bit non-uniform" | **4.5003** | +12.5% | **no** |
| `D_asym_g32` | "INT4" | **4.6253** | +15.6% | **no** |
| `E2_superblock_fp16scale` | "4-bit" | **4.6938** | +17.3% | **no** |
| `P_uniform_g16` | "INT4, g16" | **5.0003** | +25.0% | **no** |
| `P_uniform_g32_i5` | "INT5" | **5.5003** | +10.0% | borderline |
| `P_uniform_g32_i6` | "INT6" | **6.5003** | +8.3% | borderline |
| `P_int8_g32` | "INT8" | **8.5002** | +6.3% | borderline |

**A "4-bit" claim carries 11–17% more storage than 4 bits.** The 0.0003 excess over the nominal
4.5 is per-tensor frame headers; the rest is group scales. Any memory budget built from a nominal
4.0 must be multiplied by ~1.12 for a group-32 format.

### 5.2 Accuracy, both regions

| format | b/w | SQNR dB | NRMSE | r1 ratio | r2 ratio | verdict |
|---|---|---|---|---|---|---|
| `A_uniform_g128` | 4.1253 | 17.82 | 0.1285 | 1.2255 | 1.2247 | **FAIL** |
| `B_uniform_g64` | 4.2502 | 18.75 | 0.1155 | 1.1505 | 1.1535 | UNSPECIFIED |
| `E_superblock` | 4.4497 | 21.78 | 0.0814 | 1.0835 | 1.0911 | acceptable |
| `C_uniform_g32` | 4.5003 | 19.80 | 0.1023 | 1.1251 | 1.1309 | conditional |
| `P_lloyd_g32` | 4.5003 | 21.42 | 0.0850 | 1.0843 | 1.0813 | acceptable |
| `G_outlier_k4` | 4.5726 | 20.37 | 0.0959 | 1.1174 | 1.1215 | conditional |
| `D_asym_g32` | 4.6253 | 21.58 | 0.0833 | 1.0697 | 1.0719 | acceptable |
| `E2_superblock_fp16scale` | 4.6938 | 21.79 | 0.0813 | 1.0746 | 1.0857 | acceptable |
| `P_uniform_g16` | 5.0003 | 21.07 | 0.0884 | 1.0751 | 1.0836 | acceptable |
| **`P_uniform_g32_i5`** | **5.5003** | **26.41** | **0.0478** | **1.0324** | **1.0269** | **PASS** |
| `P_uniform_g8` | 6.0002 | 22.67 | 0.0735 | 1.0575 | 1.0572 | acceptable |
| `P_uniform_g32_i6` | 6.5003 | 32.72 | 0.0231 | 1.0068 | 1.0108 | PASS |
| `P_int8_g32` | 8.5002 | 44.96 | 0.0056 | 1.0011 | 1.0000 | PASS |

Paired bootstrap over 20 windows, 4,000 resamples, seed 20261113. Region agreement ≤0.008 on every
row. `windows_improved` is **0 of 20** for every 4-bit format — the degradation is uniform.

**`P_uniform_g8` is the cleanest single demonstration of the mechanism.** It spends **6.0002 b/w**
— half a bit MORE than `P_uniform_g32_i5` — on 4-bit codes with a group of only 8 weights, and
reaches just **1.0575**, i.e. it does not pass. The 5-bit format with a group 4× coarser passes
comfortably. Spending bytes on group granularity is nearly worthless; spending them on a level is
decisive.

### 5.3 The three mechanisms, separated

| strategy | format | b/w | r1 ratio | comment |
|---|---|---|---|---|
| finer grouping only | g128→g64→g32 | 4.1253→4.2502→4.5003 | 1.2255→1.1505→1.1251 | 28× finer group buys 0.10 beyond g128 |
| **non-uniform levels** | `P_lloyd_g32` | 4.5003 | **1.0843** | **the single biggest gain at equal rate** |
| superblock plumbing | `E_superblock` | 4.4497 | 1.0835 | no better than Lloyd, more bytes |
| **asymmetric range** | `D_asym_g32` | 4.6253 | **1.0697** | best 4-bit-family result |
| **level count** | `P_uniform_g32_i5` | 5.5003 | **1.0324** | **the only thing that passes** |

**Interpretation.** The Q4_K_M format's advantage is not its 256-weight superblocks. It is that its
32-weight sub-blocks carry 6-bit scales *and a 4-bit minimum*, which makes the effective codebook
non-uniform and asymmetric — i.e. it does two of the three things above at once. We reproduced that
mechanism at lower cost with Lloyd–Max levels, and we showed it still falls short of 1.05.

### 5.4 The "mixed precision" formats failed to be mixed

`F_mixed_block` (8.5316 b/w) and `F_mixed_int46` (6.5316 b/w) both report `int8_block_frac = 1.0`:
**every block was promoted.** The cause is arithmetic, not a bug — the all-INT4 group-32 base already
costs 4.5003 b/w and promotion to INT8 costs +4 b/w per block, so a 4.5 b/w budget affords **0.0%**
promotion. Agent D verified this independently: 0 of 72 tensors differ between the "mixed" output and
plain INT8. Both formats are **excluded from all conclusions** and are reported here only so the
negative result is on the record.

### 5.5 Clipping and saturation

| format | at top code | saturated |
|---|---|---|
| `A_uniform_g128` | 0.611% | 0.000% |
| `C_uniform_g32` | 2.123% | 0.000% |
| `D_asym_g32` | 4.027% | 0.000% |
| `P_lloyd_g32` | 2.599% | **5.189%** |
| `E_superblock` | 0.001% | 0.031% |
| `P_uniform_g32_i5` | 1.805% (top) / 1.799% (bottom) | 0.000% |

`P_lloyd_g32` is the one format whose clipping is materially lossy (5.19% of weights sit at a rail
because the Lloyd–Max codebook is unbounded). Its ratio is still acceptable, but a production encoder
must clamp the codebook range.

---

## 6. Multi-model accuracy results — BLOCKED, and why that is the honest answer

**Status: BLOCKED, not failed.** The brief's §3 requires validation beyond Qwen2.5-0.5B. This
machine cannot do it.

Measured at audit time: **13,852 MiB total RAM, ~5.4 GiB available, no GPU** (`nvidia-smi` absent),
402 GiB disk, torch 2.15.0+cpu, Python 3.13.15. Two runs were OOM-killed at exit 137 during Phase 5.

| model | fp32 | fp16 | fits ~5.4 GiB? |
|---|---|---|---|
| Qwen2.5-0.5B | 2.0 GB | 1.0 GB | **yes (fp32)** |
| Qwen2.5-1.5B | 6.2 GB | 3.1 GB | no / marginal |
| Llama-3.2-3B | 12.4 GB | 6.2 GB | no |
| Llama-2-7B | 27 GB | 13.5 GB | no |
| Llama-3.1-8B | 32 GB | 16.1 GB | no |

**The substitution trap was refused twice, deliberately.** A GPTQ/AWQ checkpoint has already absorbed
its own quantisation error, so comparing INT4-of-a-prequantised-model against INT8-of-another
measures the pre-quantisation, not ours. And a GGUF file **contains no fp16 model at all** —
dequantising it yields "fp32 of an INT4-dequantised model", so the baseline would silently be ~4-bit
and every ratio would be meaningless. Convenience was not allowed to buy a fake result.

**Handoff.** `reports/phase5/GPU_HANDOFF.md` contains the full procedure for the user's RTX 4060 /
32 GB machine: setup, the five suite invocations, per-model time estimates (0.5B ~10 min … 8B
~100 min), and a **mandatory control**: the GPU path must reproduce INT8 1.002 / INT4 1.522 /
g128 1.243 on 0.5B or it is invalid. Note that 3B/7B/8B exceed the 4060's 8 GB VRAM and will run
with CPU offload — valid — but **loading 4-bit weights for the baseline is not**.

**What this costs the report.** Gate 1 rests on **one 494 M-parameter model**. Every conclusion in
§5 is a statement about Qwen2.5-0.5B on WikiText-2. The mechanism (level count dominates) is
model-independent in principle; the number 5.5 b/w is not.

---

## 7. Energy breakdown

### 7.1 Component decomposition, llama-7B / batch 1 / ctx 2048 / INT4

Per-token energy, µJ. Phase-4 parameters, DRAM-corrected, with the converter bias split out of the
leakage total (Phase 4 folded them together, which is itself a reporting hazard).

| component | NVM digital | hybrid multibit | hybrid bit-serial |
|---|---|---|---|
| NVM weight read | 8,258.8 | 2,848.2 | 2,848.2 |
| **KV cache DRAM read** | **10,737.4** | **10,737.4** | **10,737.4** |
| KV write | 5.2 | 5.2 | 5.2 |
| accumulator | 714.4 | 282.4 | 286.7 |
| digital MAC | 428.6 | 168.9 | 168.9 |
| SRAM | 2.6 | 2.6 | 2.6 |
| controller | 35.7 | 35.7 | 35.7 |
| interconnect | 15.8 | 15.8 | 15.8 |
| TIA | — | 5.5 | 33.3 |
| ADC | — | 27.7 | 41.5 |
| crossbar conduction | — | 11.5 | 68.8 |
| DAC | — | 3.2 | — |
| **dynamic total** | **20,198.6** | **14,144.2** | **14,246.8** |
| logic leakage | 25,303.0 | 7,431.1 | 10,263.1 |
| converter bias | 0 | 11,328.1 | 2,832.0 |
| **grand total** | **45,501.6** | **32,903.3** | **24,509.9** |
| area mm² | 263.5 | 447.7 | 244.9 |
| tok/s | 520.8 | 1,193.2 | 1,193.2 |

**Three facts dominate every other number in this table.**

1. **The KV-cache DRAM read is identical in all three architectures** and is 53% of the digital
   dynamic energy and **75.9% of the hybrid's**. The crossbar cannot touch it.
2. **Converter static bias (16.8% of the hybrid's token) exceeds the NVM-read saving it buys by
   2.09×** — Agent C's `bias_over_nvm_saving`. Sharing converters is not an optimisation, it is a
   precondition.
3. **The entire analog datapath — DAC + ADC + conduction + wordline + bitline — is 0.070% of a
   token.** Any claim that a better cell or a better converter produces a large system win is
   arithmetically impossible at this operating point.

### 7.2 The structural result

Agent C's decomposition separates architecture-owned from shared cost:

```
control_shared  0.07874 J   (98.35% of control)
hybrid_shared   0.05545 J   (82.33% of hybrid)
control_owned   0.00132 J
hybrid_owned    0.01190 J
ratio_owned     0.1109    ← hybrid's OWN cost is 9× the control's
```

**The hybrid wins nothing by computing more cheaply. It wins only by doing less of the work both
architectures must do.** That is a fragile basis for an architecture: it means the advantage is a
function of how expensive memory movement is, not of the compute element.

### 7.3 Sensitivity — what actually moves the answer

| parameter | range | 7B ratio range | verdict |
|---|---|---|---|
| context length | 128 → 32,768 | 1.964 → 0.914 | **decisive** |
| converter static bias | 5 → 200 µW/6b | 2.004 → 0.680 | **decisive** |
| converter sharing R | 1 → 1024 | 0.118 → 2.042 | **decisive** |
| leakage density | 0.005 → 0.2 W/mm² | 0.87 → 2.20 | strong |
| ADC resolution | 4 → 8 bit | 1.866 → below 1.0 | strong |
| NVM read multiple | 1× → 16× | 1.31 → 1.96 | helps the hybrid |
| **ADC FoM (at fixed bias)** | 5 → 500 fJ/step | 1.38 → 1.37 | **inert** |

That last row is worth stating carefully, because an earlier draft of this analysis got it wrong.
ADC FoM enters **four** places in the model — ADC energy directly, `t_conv` (hence TIA energy),
hence analog latency, hence static energy. At a *fixed* converter bias it is inert (0.7% over a 100×
range). If converter power scales with FoM — the physically sensible coupling — it becomes one of the
most important parameters, spanning a **57.7%** change. The correct statement is conditional, and the
earlier unconditional one was wrong.

### 7.4 What it takes to reach each ratio — integer share ladder

Replaces an interpolated table from an earlier draft (audit D05). Every point is an evaluated design.

**Spilling KV (Phase-4 default), 50 µW/6-bit converter bias, one 858 mm² die:**

| target | smallest integer share | achieved ratio | area | fits |
|---|---|---|---|---|
| 1.0× | R=16 | 1.0287 | 718.0 mm² | yes |
| 1.25× | R=26 | 1.2733 | 515.3 mm² | yes |
| **1.5×** | **R=43** | **1.5131** | **380.1 mm²** | **yes** |
| 2.0× | R=512 | 2.0420 | 194.2 mm² | yes |

**Holding KV resident:**

| target | smallest integer share | achieved ratio | area | fits |
|---|---|---|---|---|
| 1.0× | R=7 | 1.0169 | 1,696.1 mm² | **no** |
| 1.5× | R=14 | 1.5471 | 1,070.9 mm² | **no** |
| 2.0× | R=26 | 2.0344 | 783.7 mm² | yes |

**The inversion is the entire design tension: spilling KV is what makes the design FIT; holding it
is what makes the ratio PASS. At 7B/ctx 2048 those two requirements cross.**

Converter bias sensitivity at 1.5×, spilling: 10 µW → R=9; 20 → 18; 50 → 43; 100 → 86; 200 → 171.
At 100 µW and above, **2.0× is unreachable at any share** (best 1.979 / 1.864).

---

## 8. Gate 1 / Gate 2 / Gate 3

### Gate 1 — accuracy: **PASS at 5-bit, FAIL at 4-bit**

Frozen bands: ≤1.05 PASS · 1.05–1.10 acceptable · 1.10–1.15 conditional · >1.20 FAIL.

- **4-bit: FAIL.** No format at ≤4.5 b/w reaches 1.05. Best is 1.0697 at 4.6253.
- **5-bit: PASS.** `P_uniform_g32_i5` at 5.5003 b/w → **1.0324** [1.0260, 1.0389], region 2 1.0269
  [1.0212, 1.0320]. Both regions pass with CIs that exclude 1.05.
- **8-bit: PASS at the strict bar.** 1.0011 [1.0004, 1.0018].
- **1.15–1.20 is UNSPECIFIED in the frozen brief.** `B_uniform_g64` (1.1505) lands there. It is
  recorded as `UNSPECIFIED` and treated as **not passing**, the conservative reading, rather than
  folded into the nearest band after seeing the number.

### Gate 2 — throughput: **PASS, then RETIRED**

Frozen: ≥10 tiles in flight at batch 1. Passes at **every** R (1…1024) for **every** model
(0.5B, 7B, 13B, 100B) at INT4 and INT8. Worst case R=1024 is 25.8 µs/token against a 3,125 µs budget
— 121× inside. A gate that cannot fail is not a gate; it is retired and its real content
(converter-per-column area) moved into the area and energy budget.

7B/INT4 frontier (dies / converter static / tile time / ms per token / ADC area fraction):
R=1 → 24 / 670.8 W / 0.20 µs / 0.007 / 0.98 · R=16 → 2 / 41.9 W / 0.60 / 0.019 / 0.73 ·
**R=64 → 1 / 10.5 W / 1.80 / 0.058 / 0.37 (the knee)** · R=256 → 1 / 2.6 W / 6.6 / 0.211 / 0.09.

### Gate 3 — energy: **CONDITIONAL, resolved only as a range**

Frozen: ≥1.5× at equal model quality, batch 1. The contract names equal *quality*, never equal
*throughput*, and never says how static power is charged. The three defensible readings:

| convention | best 7B config | ratio | area | fits |
|---|---|---|---|---|
| own-duration | INT8, dev=2, R=128, KV on chip | **3.619×** | 601 mm² | yes |
| matched-throughput | same | **1.508×** | 601 mm² | yes |
| matched, ungated bias | same | 1.404× | 601 mm² | yes |

Across both independent models and the named parameter ranges the ratio spans **1.117× to 3.013×**
(spread factor 2.70). Both models agree INT8 > INT4. Neither is a measurement.

**At a coherent device count (dev=16 for INT8):** own 1.975×, matched 0.755×, area 1,196 mm² —
**does not fit**. INT4 at dev=16 degrades to 0.786×. **Both encodings fail Gate 3 when the device
count is consistent with the precision claimed.**

---

## 9. FPGA readiness

Score **0.1385 / 1.00** (weights READY 1.0, NEEDS-REWRITE 0.4, SPEC-ONLY 0.15, ABSENT 0.0; three
cross-cutting penalties × 0.05).

| status | count | blocks |
|---|---|---|
| READY | **0** | — |
| NEEDS-REWRITE | 9 | controller, scheduler, tile interface, accumulator, bit-serial logic, memory interface, ADC interface, quantizer/dequant/pack, attention datapath |
| SPEC-ONLY | 1 | buffering |
| ABSENT | 3 | valid/ready handshake, reset, error handling |

**Zero `.sv` or `.v` files exist in `/home/meth/norn`.** Everything that "exists" is a Python model.

**Accumulator width — derived, not guessed.** Authority is `norn/digital/mac.py:bits_needed`:
`B ≥ a + w − 2 + ceil(log2 K) + 1`. For a 32×32 INT8×INT8 tile pass, `B = 20`; for the full-K
reduction at `bits_needed(4864, 8, 8)` it is **28**, so the register is 32 bits. The critical detail:
`TileMap.run` accumulates across row-tiles, so a 20-bit register **overflows on the second row-tile
of every K=4864 layer**. And an ADC that reaches −128 (which the model permits, though the quantiser
never emits it) needs 21 bits, one code beyond 20-bit signed.

**Minimal tile spec:** 32×32 INT8×INT8, 32-bit accumulator, 8-bit output, 100 MHz, 39 ports in 8
groups, 99 cycles per pass at batch 1 (10.34 MACs/cycle), five buffers totalling 3,616 B, two weight
buffers required. Protocol rule P2 is the one K-8 violated: `X_ready` must be a function of
downstream state only, never `assign ready = enable`.

**Verification ladder, six rungs:** golden vectors → Verilator (`cycle_count_o` must equal 99/132/
330/1122) → Yosys with a flip-flop-pricing liberty (a 20-bit accumulator shows up as **384 missing
flops**) → SymbiYosys F1–F6, where F6 asserts `accumulator == Σ act·w so far` and would have caught
K-8 → 1,000 random workloads against `simulator/digital` → FPGA cycles within 25% of model and
identical tokens over one 512-token window.

**The binding gap, in Agent E's words:**

> "There is no wire-level contract. Not a handshake, not a reset contract, not an error contract —
> the three ABSENT blocks are one missing page. Until it exists, 'the tile computes the same thing
> as the model' has no meaning at a port … which makes the FPGA result unfalsifiable."

**What an FPGA can prove:** the tile datapath, the accumulator width, requantisation rounding, the
cycle model, and that the token stream is bit-identical.
**What it cannot:** anything about device levels, converter bias, IR drop, array energy, or any
number in §7.

---

## 10. Hardware feasibility

### 10.1 Die area, after resolving a 1.76× self-contradiction

Four area laws existed in four files. "Periphery multiple" meant `×2.0` (a direct multiple) in the
energy model, `×6.0` in `norn/core/architecture.py`, and `×2.8–3.6` in the memory model — the last
because it **added a fraction where the others multiplied**. Standardised on a direct multiple with
converters excluded (they are already charged separately, and at R=1 they are 97% of the die, so
including them in a storage multiple double-counts):

| model | precision | technology | array mm² | total mm² | dies | fits |
|---|---|---|---|---|---|---|
| 7B | INT8 | mask ROM 4F² | 177.4 | 248.3 | 0.29 | yes |
| 7B | INT8 | mask ROM 6F² | 266.1 | 372.5 | 0.43 | yes |
| 7B | INT8 | ReRAM 1T1R 6F² | 296.4 | 548.3 | **0.64** | **yes** |
| 7B | INT8 | ReRAM 1T1R 10F² | 493.9 | 913.8 | **1.06** | **no** |
| 7B | INT8 | mask ROM 4F² @7nm | 11.1 | 15.5 | 0.02 | yes |
| 13B | INT8 | ReRAM 1T1R 6F² | 550.4 | 1,018.2 | 1.19 | no |
| 100B | INT8 | mask ROM 4F² | 2,533.9 | 3,547.4 | 4.13 | no |
| 100B | INT4 | mask ROM 4F² | 1,266.9 | 1,773.7 | 2.07 | no |

**The corrected memory law agrees with the energy model's law to 2%** (527.7 vs 517.5 mm²), and not
by coincidence: 12F²@20 nm = 4.800e-3 µm² and 6F²@28 nm = 4.704e-3 µm².

**7B fits one die at INT8 on every class except 10F² ReRAM**, which misses by 6%. 100B never fits a
single die at 28 nm; at 7 nm a 100B mask ROM would be 0.26 dies, which is the real argument for an
advanced node if the budget ever allows it.

### 10.2 The physical requirement that moved with the precision

Because Gate 1 forces 5–8 bits, the array's requirements tighten on four axes at once. Measured by
real nodal solve with actual Qwen2.5-0.5B FFN weight statistics:

| requirement | INT4 | INT8 |
|---|---|---|
| device levels | 15–32 | **255** |
| column converter | 6-bit | **8-bit** |
| converter sharing | any | **≥128:1** |
| wire resistance | ≤5 Ω tolerable | **≤1–2 Ω** |
| die at 7B | 716 mm² | 804 mm² |
| Gate 3 ratio | 2.197× | 2.815× |

**The array can hold INT8 weights:** 34.5 dB at K=64 against a 30.24 dB requirement. Calibration is
worth **11.4 dB** at INT8 and only 1.0 dB at INT4 — so program-and-verify is not optional at the
precision we now need. Converter coupling is tight: at 8-bit weights a 6-bit column converter gives
24.86 dB, **failing** the requirement; Phase 4 costed INT8 against exactly that converter.

**IR drop is the wall.** INT8 loses ~6 dB per 2–4× of wire resistance (0 Ω 40.6 → 1 Ω 34.6 →
2 Ω 29.7 → 5 Ω 22.3 dB), crossing the threshold between 1 and 2 Ω, where INT4 was flat to 20 Ω.

### 10.3 What is not demonstrated

- A ≥16-level ReRAM element stable across process spread. Everything in §7's hybrid arm assumes one.
- A converter bias below 50 µW/6-bit at multi-GS/s. 20 µW is plausible; 5 µW is not.
- Any wire resistance figure from a real PDK.
- Any energy figure, measured.

---

## 11. Architecture comparison

### A — Fully digital, NVM-resident weights

*Advantages:* exact arithmetic; no converter bank; no analog nonidealities; FPGA-implementable today;
area 264 mm² at 7B/INT4 and 522 mm² at INT8.
*Disadvantages:* reads every weight bit from NVM on every token; leakage-dominated (55.6% of token);
521 tok/s at 7B.
*Risks:* NVM read energy and endurance; nothing exotic.
*Evidence required:* none beyond standard memory characterisation.
*Status:* **the reference to beat, and it beats the hybrid in most of the parameter space.**

### B — Hybrid (analog FFN + digital everything else)

*Advantages:* 2.3× lower latency than A; 2.9× shorter NVM stream; advantage **grows** with NVM read
cost (1.31× → 1.96× over a 1–16× multiple).
*Disadvantages:* converter bank is 97% of die area at R=1 and 16.8% of token energy at R=32; needs
a 255-level device for INT8; IR-drop-limited to ≤2 Ω; **both encodings fail 1.5× at a coherent
device count**.
*Risks:* the entire energy case rests on an undemonstrated device; the area case rests on converter
sharing; the accuracy case rests on one 0.5B model.
*Evidence required:* measured converter bias, a demonstrated multi-level cell, a PDK wire resistance.
*Status:* **1.19×–3.62× depending on convention, 0.76×–1.98× at a coherent device count.**

### C — Analog for selected FFN layers only

*Advantages:* the 0.070%-of-token analog datapath is where it costs least; gradient of risk — worst
case the chip is a digital accelerator with an idle block.
*Disadvantages:* needs a mode-switch and two memory formats; no measured accuracy margin over B.
*Status:* **the recommended physical scope**, unchanged from Phase 4 — but now with 5–8-bit weights
rather than 4, and with the caveat that its energy advantage is the same 1.19×–3.62× range.

**Nothing in Phase 5 distinguishes B from C on evidence.** C is preferred on risk-management
grounds only, and that should be said plainly rather than presented as a result.

---

## 12. Critical risks

| # | risk | severity | status |
|---|---|---|---|
| R1 | **The whole hybrid energy case rests on a ≥16-level ReRAM cell that has never been demonstrated to us** | CRITICAL | open |
| R2 | Gate 1 rests on one 494 M-parameter model; 7B/13B unvalidated | CRITICAL | blocked on hardware |
| R3 | Converter static bias is unmeasured; it decides whether 1.5× is reachable at all at ctx 2048 | CRITICAL | open |
| R4 | No wire-level contract exists, so an FPGA result would be unfalsifiable | HIGH | fixable in software this month |
| R5 | 5-bit weights cost 5.5 b/w; the memory budget must use 1.10× the nominal, and "4-bit" claims 1.12× | HIGH | measured, needs restating in specs |
| R6 | IR-drop tolerance collapses from 5 Ω (INT4) to ≤2 Ω (INT8) exactly when precision rises | HIGH | measured |
| R7 | Gate 3's threshold is met only inside a corner where the area case fails | HIGH | measured |
| R8 | Three area laws coexisted; a fourth 1.76× discrepancy could recur | MEDIUM | fixed + pinned by tests |
| R9 | `sram_mm2_per_mb = 1.0` is 26× worse than a real 6T bitcell; KV-on-chip magnitudes move 15% | MEDIUM | recorded; direction survives |
| R10 | SQNR contract sentinels (`undefined_0_0`, `-inf`) unimplemented in code | MEDIUM | known |
| R11 | `derive_tau` emits a threshold that promotes 100% of blocks while its own rate rule affords 0% | MEDIUM | known; formats excluded |
| R12 | Packer 16/32-bit fast paths emit little-endian against an MSB-first docstring | MEDIUM | known |

---

## 13. Final decision

# CONTINUE WITH CHANGES

**Four changes, in binding order:**

1. **Weight format: 8-bit, or 5-bit if memory forces it. Never 4-bit.** Measured, both regions,
   20 windows each, CIs excluding the threshold.
2. **Gate 2 retired.** It cannot fail; its real content (converter-per-column area) belongs in the
   area and energy budget.
3. **Gate 3 restated as a range with an explicit accounting convention**, not a single number, and
   reported alongside the device count it assumes. At a coherent device count it fails.
4. **Next build step is the wire-level contract and one digital tile — not the analog array.**

**Why not STOP:** the digital half's open questions are all answerable in software within weeks, and
the analog half is now narrowly posed (one device parameter, one converter parameter, one wire
resistance) rather than open-ended.

**Why not GO to FPGA today:** there is no RTL, no handshake, no reset, no error contract. An FPGA
built on the current specification would produce a result nobody could falsify.

**Analog prototype: still NO-GO**, now for a sharper reason — the energy case passes only where the
area case fails, and a 255-level device is the load-bearing assumption of the entire hybrid argument.

---

## 14. Next 30 days

**Week 1 — make the digital side falsifiable (software only, no hardware needed)**
- Write `norn/digital/protocol.py`: valid/ready handshake, `X_ready` a function of downstream state
  only.
- Write `norn/digital/reset.py` and `norn/digital/errors.py`: explicit reset state, in-band error
  codes, no bare `raise` on the datapath.
- Write `norn/memory/pack.py`: a real packing model (INT4/INT5/INT8 nibble and byte layouts) with
  round-trip tests, MSB-first to match the docstring.
- Fix the SQNR sentinels and the clip-policy divergence (±2³¹ vs ±(2³¹−1)), or record one as
  authoritative.

**Week 2 — golden vectors and the first RTL**
- Emit `e_golden_vectors.npz` from `simulator/digital` for the 32×32 INT8 tile: activations, weights,
  per-pass products, accumulators at every pass boundary, requantised outputs, cycle counts.
- Write `rtl/norn_tile.sv` (32×32, 32-bit accumulator, 8-bit out) and `tb/tb_norn_tile.cpp` for
  Verilator. Exit criterion: **0 mismatches and `cycle_count_o` ∈ {99, 132, 330, 1122}**.
- Install Verilator, Yosys and SymbiYosys (none are present on this machine).

**Week 3 — formal and differential**
- SymbiYosys F1–F6, with F6 asserting the running accumulator equals Σ act·w so far.
- Yosys synthesis with a flip-flop-pricing liberty; the flop count must equal the prediction (a
  20-bit accumulator shows as 384 missing flops).
- 1,000 randomised workloads against `simulator/digital`, every coverage bucket non-empty.

**Week 4 — the measurements that unblock the rest**
- Run `GPU_HANDOFF.md` on the RTX 4060 / 32 GB machine: 0.5B control (must reproduce 1.002 / 1.522 /
  1.243), then 1.5B, 3B, 7B. **This is the single highest-value experiment available and it needs no
  new engineering.**
- Test a 5-bit non-uniform codebook with per-block scaling targeting 5.0 b/w at ≤1.05.
- Obtain or estimate a converter bias figure from a published SAR survey; re-run the 1.5× ladder with
  it. If bias > 100 µW/6-bit, 2.0× is unreachable and the specification must say so.

---

## 15. Appendix — commands, configs, hashes, raw data

**Environment.** AMD Ryzen 7 PRO 3700U (4C/8T), 13,852 MiB RAM (~5.4 GiB free), no GPU, 402 GiB
disk, Python 3.13.15, torch 2.15.0+cpu, numpy 2.5.4, scipy 1.18.1. Repo HEAD `934b1ff4e335`, clean.

**Model.** `Qwen2.5-0.5B`, `/home/meth/norn_chip/phase4/models/Qwen2.5-0.5B`, 494,032,768 params,
24 layers, d=896, d_ff=4864, GQA 14/2, vocab 151,936. bfloat16 on disk, loaded float32 (exact upcast).

**Corpus.** `/home/meth/norn_chip/phase4/data/wikitext2_test.txt`, sha256
`696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83`, 299,078 tokens.
Context 512, non-overlapping windows, all positions except index 0 scored.
Region 1 = windows 0–19; region 2 = windows 300–319. **Explicitly not independent** — adjacent
windows share topic and style; region 2 is a different corpus *region*, not a different corpus.

**Aggregation.** `scripts/phase5/coordinator_a_aggregate.py`; paired bootstrap over **windows** (not
tokens — tokens within a window are correlated, and resampling tokens would understate the interval
by ~√511), 4,000 resamples, seed 20261113.

**Key artefacts** (`raw_data/phase5/`):

| file | content |
|---|---|
| `START_STATE.json` | frozen starting state, 306 source files hashed |
| `PHASE4_BASELINE.sha256` | 18 Phase-4 artefacts, all verified |
| `a_formats.json`, `a_per_format/*/` | 18 formats consolidated; 720 per-window PPL rows, one dir per format |
| `coord_a_aggregate.json` | consolidated Gate-1 table (720 rows, 19 source files) |
| `coord_energy_audit.json` | component decomposition + 6 dimensional invariants |
| `coord_energy_reconciliation.json` | both models, both accounting conventions, share minima |
| `coord_share_ladder.json` | integer bisection, every point evaluated |
| `coord_precision_frontier.json` | INT4 vs INT8 across devices-per-weight × sharing |
| `coord_analog_int8.json` | 42 real nodal solves + converter/calibration/IR/sigma sweeps |
| `coord_area_law.json` | four legacy laws reproduced, one standardised, 2% cross-check |
| `coord_memory_area.json` | 30 rows across 5 technologies × 3 models × 2 precisions |
| `coord_gate2_frontier.json` | 48 rows, R=1…1024 × 4 models × 2 precisions |
| `coord_kv_placement.json` | spill vs hold, 18 points |
| `c_*.json` (11 files) | Agent C's independent energy model |
| `d_*.json` (9 files) | Agent D's independent audit |
| `e_readiness.json` | 13-block readiness, accumulator widths, cycle model |

**Scripts:** `scripts/phase5/coordinator_{a_aggregate,a_sweep,energy_audit,energy_sensitivity,
energy_frontier,gate3_equal,kv_placement,precision_frontier,share_ladder,memory_area,area_law,
omitted_terms,agent_c_decomposition,model_reconciliation,gate2_geometry,gate2_frontier,manifest}.py`;
`scripts/phase5/agent_{a_quant,c_energy,e_readiness}.py`; `scripts/phase5/audit_*.py` (9 files).
`experiments/phase5/can_analog_hold_int8.py`.

**Report traceability:** `scripts/phase5/trace_check_phase5.py` → **486 numeric claims checked
across 9 reports, 0 untraceable.** Every PPL ratio, confidence interval, clipping percentage,
energy total, accounting-convention row, readiness count and die-size row printed in the reports is
matched against the artefact that produced it. Run it after any edit to a report.

**Tests:** 269 collected in `tests/phase5/` across 11 files, and **all executed**:
268 passed, 1 skipped, 0 failed.

| file | result |
|---|---|
| `test_agent_a_quant.py` | 53 passed (3 m 51 s — loads the 2.4 GB checkpoint) |
| `test_agent_e_readiness.py` | 41 passed |
| `test_agent_c_energy.py` | 35 passed |
| `test_audit_findings.py` | 35 passed |
| `test_a_aggregate.py` | 17 passed |
| `test_energy_scripts.py` | 17 passed |
| `test_energy_reconciliation.py` | 15 passed |
| `test_gate2_frontier.py` | 15 passed |
| `test_area_law.py` | 13 passed |
| `test_memory_area.py` | 13 passed |
| `test_supporting_scripts.py` | 14 passed, 1 skipped (one guarded on an absent artefact) |

`test_agent_a_quant.py` can only be run when no other process holds the checkpoint;
a concurrent run OOM-kills both, which is how earlier phases lost measurements.

**Provenance labels used:** `SIMULATED` (our own models executed), `ESTIMATED` (published constants
applied arithmetically), `ANALYTIC` (closed-form over stated assumptions), `REPOSITORY-DERIVED`
(grepped from source). **No artefact is labelled `measured`.** The Phase-4 premise test enforces
this for `*.py`, and audit D04 caught one markdown file that violated it — corrected.

**On running the suite:** `pytest tests/phase5/` in one invocation still fails on this machine,
because `test_agent_a_quant.py` loads the 2.4 GB checkpoint while other suites hold memory (13 GiB
total, ~5.4 GiB free). The files are green individually; the single-invocation run is recorded as a
limitation, not presented as a pass. On a machine with 16 GiB the whole suite runs in one go.

---

## 16. The seven closing answers

The brief ends with seven questions that must be answered directly rather than distributed through
the report. They are below, in its order, with the evidence each rests on.

### 16.1 What we know with high confidence

"High confidence" here means: measured on a real model with a real corpus, both regions agreeing,
confidence interval excluding the threshold, and reproducible from a named artefact.

1. **4-bit uniform weights do not hold 1.05× on Qwen2.5-0.5B.** Per-channel 1.522, g128 1.2255,
   g64 1.1505, g32 1.1251, asymmetric g32 1.0697, superblock 1.0835, Lloyd–Max g32 1.0843. Every CI
   in both regions excludes 1.05. *(§5, `coord_a_aggregate.json`)*
2. **The binding quantity is level count, not group size.** Going from group 896 to group 32 — 28×
   finer — buys 0.40 of ratio; the remaining 0.125 needs group ≈8, which is effectively lossless.
   Meanwhile 32 levels at group 32 (5.5003 b/w) reaches 1.0324. *(§5)*
3. **5 bits passes; 8 bits is lossless for practical purposes.** 5.5003 b/w → 1.0324
   CI [1.0260, 1.0389]; 6.5003 b/w → 1.0068; 8.5002 b/w → 1.0011. *(§5)*
4. **The Q4_K_M mechanism is the non-uniform level shape.** A Lloyd–Max 16-level codebook alone
   reaches 1.0843 versus the full superblock format's 1.0835 at *lower* overhead. The 256/32
   superblock plumbing is not what produces llama.cpp's result. *(§5)*
5. **An 8-bit SAR converter is ~320,000× the area of one 6F² cell.** A 512-cell column is 2.41 µm²;
   at 1:1 sharing the converter is 623× the cell area it reads, so the die is 98% converter, 2%
   memory. Sharing ratio is a first-class design parameter. *(§8, `coord_gate2_frontier.json`)*
6. **The analog array can hold INT8 weights.** 34.50 dB at K=64 with 255 levels, against a 30.24 dB
   requirement derived from the measured INT8 Gate-1 point. Calibration is worth 11.4 dB there. *(§7,
   `coord_analog_int8.json`)*
7. **The Phase-4 Gate-3 number was computed at INT4 while Gate 1 rejected INT4**, and at
   `analog_devices_per_weight = 2`, a device count the model's own note calls 4-bit-only. *(§7, audit
   D02)*
8. **There is no RTL.** Zero `.sv`/`.v` files in the repository; readiness 0.1385; handshake, reset
   and error contract absent entirely. *(§9)*

### 16.2 What remains hypothesis

1. **That a 255-level ReRAM or PCM device exists with the retention and process spread the accuracy
   case needs.** No artefact in this project demonstrates it. It is the single load-bearing physical
   assumption of the whole hybrid argument, and it is *assumed*, not measured.
2. **That wire resistance can be held at ≤1–2 Ω per segment.** At INT8 the array loses 6 dB per 2–4×
   of wire resistance and fails 30.24 dB between 1 Ω and 2 Ω. At INT4 the same change costs ~0.3 dB.
   Phase 2's optimistic IR-drop conclusion was an artefact of the coarse format. *(§7)*
3. **That converter static bias is ≤50 µW per 6-bit converter.** This is the parameter that decides
   Gate 3: at 10 µW the passing share is 9, at 50 µW it is 43, at 200 µW 2.0× becomes unreachable at
   any share. No measured value exists. *(§7)*
4. **That Gate-1 behaviour transfers beyond 0.5B.** Every accuracy number here is one 494M-parameter
   model. Larger models quantise better in the literature, but this project has not shown it.
5. **That a 5-bit non-uniform codebook reaches 1.05 at ≤5.0 b/w.** The natural next experiment; not
   run. It is plausible from the level-count result but unmeasured.
6. **That the hybrid's energy advantage survives at a coherent device count.** At dev=16 — full
   bit-sliced INT8, eight differential pairs — both INT4 and INT8 fail Gate 3 (0.79× and 0.76×
   matched-throughput) and INT8 needs 1,162–1,399 mm², i.e. 1.4–1.6 reticles.
7. **Every area figure.** The 7B single-die claim depends on which of four periphery conventions is
   read; the corrected range is 430–630 mm² for 6F² ReRAM at INT8, but the convention itself was a
   vocabulary bug this phase had to fix (D01), so the number should be re-derived by anyone who
   depends on it.

### 16.3 What is showable to an investor

1. **A reproducible, refutable quantisation study**: 18 formats, 2 corpus regions, 20 windows each,
   720 per-window results, paired bootstrap CIs, real bits/weight from packed bytes rather than
   nominal. The negative result is the deliverable.
2. **A measured mechanism**: level count beats group size, and the Q4_K_M advantage is the level
   shape. This is a genuine, transferable engineering insight, not a Norn-specific claim.
3. **A verified analog solver**: 6,750 circuits cross-validated against ngspice-45 to 1.68e-16 A
   absolute, with an independent KCL auditor reporting a defect of exactly zero and Tellegen power
   balance to 3e-11.
4. **A discipline claim that is itself the product**: every number carries a provenance label; no
   artefact is labelled `measured`; an independent auditor reproduced five headline ratios from
   scratch to four decimals and then had one of its own conclusions refuted by arithmetic.
5. **The architecture narrowing**: the analog case is now posed as three parameters (device levels,
   wire resistance, converter bias) instead of an open question. That is what a fundable next
   experiment looks like.

### 16.4 What must NOT be presented as proven

1. **Any energy number as a measurement.** Nothing here was measured; there is no power meter and no
   silicon. The correct labels are SIMULATED, ESTIMATED, ANALYTIC.
2. **"1.5× energy advantage" as a single figure.** It spans 1.19×–3.62× across accounting
   conventions the frozen contract never specified, and the 1.5× crossing requires a converter bias
   and a device count that are both assumptions.
3. **"A 255-level analog device works."** Unverified. It is the assumption the hybrid rests on.
4. **"7B fits on one die."** Depends on the area convention; the honest form is a range with the
   technology named, and even then the periphery multiple is assumed.
5. **"Gate 2 passes at 813 tok/s."** Gate 2 cannot fail — it passes by 100× at every configuration.
   Quoting a number from it implies discrimination it does not have.
6. **Any multi-model result.** §3 is blocked, not passed. A single 0.5B model is not a trend.
7. **The K-8 lineage.** Its RTL never instantiated the analog macro and drove ADC data as a constant;
   nothing from it validates anything here.
8. **"INT4 is dead everywhere."** It is dead at 1.05× on this model. On a 7B model with a different
   weight distribution, the result could differ — and that is exactly the untested experiment.

### 16.5 What to implement next

In dependency order, and the first three need no hardware at all:

1. **`norn/digital/protocol.py`** — valid/ready handshake where `X_ready` is a function of downstream
   state only. Without it "the tile computes the same thing as the model" has no meaning at a port.
2. **`norn/digital/reset.py`, `norn/digital/errors.py`** — explicit reset state and in-band error
   codes, replacing 93 bare `raise` sites.
3. **`norn/memory/pack.py`** — a real packing model with MSB-first round-trip tests. No packing model
   exists today (zero hits for `pack`/`nibble`/`unpack`).
4. **Golden vectors from `simulator/digital`** for the 32×32 INT8 tile: activations, weights, every
   pass boundary, cycle counts. Exit criterion 0 mismatches and `cycle_count_o` ∈ {99, 132, 330, 1122}.
5. **`rtl/norn_tile.sv`** plus a Verilator testbench, then SymbiYosys F1–F6 with F6 asserting the
   running accumulator equals Σ act·w so far — the check that would have caught K-8.
6. **A 5-bit non-uniform codebook** targeting ≤5.0 b/w at ≤1.05.
7. **A converter-bias survey** from published SAR data, to replace the 50 µW assumption.

### 16.6 Which experiments need the RTX 4060 / 32 GB machine

Only the multi-model axis, and it is the highest-value experiment available because it needs no new
engineering:

| model | footprint | fits 32 GB? | why it matters |
|---|---|---|---|
| Qwen2.5-0.5B | 2.0 GB fp32 | yes | **control** — must reproduce 1.002 / 1.522 / 1.243 or the GPU path is invalid |
| Qwen2.5-1.5B | 6.2 GB fp32 / 3.1 fp16 | yes | first scale point |
| Llama-3.2-3B | 12.4 GB fp16 | yes | mid-scale |
| Mistral-7B / Llama-3.1-8B | 14.5 / 16.1 GB fp16 | yes (CPU offload) | the model class the architecture targets |

The procedure is `reports/phase5/GPU_HANDOFF.md`, including the rule that **4/8-bit weight loading is
forbidden for the baseline** — a GPTQ/AWQ checkpoint has already absorbed its own error, and a GGUF
file contains no fp16 model at all, so dequantising it yields "fp32 of an INT4-dequantised model" and
the comparison would silently measure the pre-quantisation.

### 16.7 What can be done without a GPU

Everything else in this report, and everything in §16.5. Specifically, on this machine:

- the protocol, reset, error and packing modules (pure Python, no model needed);
- golden vectors from the existing digital simulator;
- the 5-bit codebook experiment (0.5B fits in 5.4 GiB; ~4 min per region);
- a converter-bias literature survey;
- the area-law and energy-model re-derivation at whichever constants the user's foundry data implies;
- RTL authoring and reading, though **not** Verilation, synthesis or formal — Verilator, Yosys,
  iverilog and SymbiYosys are all absent and must be installed first (they are available in nixpkgs,
  as ngspice was).
