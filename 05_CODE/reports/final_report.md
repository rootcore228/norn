# Norn — Final Technical Report

**Version:** 1.0
**Date:** 2026-11-13
**Status:** Complete for this phase.
**Test suite:** 1327 passed, 2 skipped, 0 failed.

> Every number here traces to a JSON file under `experiments/*/raw_data/` or
> `benchmarks/results/`, produced by a runnable script. `reports/trace_check.py`
> audits that mechanically; `reports/generated/all_tables.md` contains the raw
> tables. If a figure here has no such source, it is a defect.

---

## 0. How to read this report

| Label | Meaning | Status here |
|---|---|---|
| **Measured** | from a physical instrument | **NONE.** No power meter, no silicon, no FPGA. `EnergyLedger` raises if you try to label anything `measured`. |
| **Simulated** | computed by our own physical or cycle-level model | analog solver, digital arithmetic, runtime |
| **Estimated** | published per-op energy + our architecture | all system energy |

Host wall-clock is reported as *host time*, never as hardware latency. Hardware
latency is a cycle model at a stated clock.

Three sentences summarise the whole project:

1. **The analog electrical model works and is real** — it solves Kirchhoff's laws
   on a resistive mesh, reproduces IR drop with ~1e-16 residuals, and provably
   cannot be a disguised matmul.
2. **The energy case for analog CIM is narrower than the brief assumed.** The
   advantage comes overwhelmingly from *keeping weights out of DRAM*
   (57–60x), not from the crossbar. The crossbar adds a further 2–18x, and only at
   batch 1. At high batch with small models it **loses** to an NVM-resident
   digital design.
3. **The analog accuracy target is not met.** Best measured SQNR is ~19.7 dB
   (single tile) and ~12.4 dB at K=64, against the project's own 40–50 dB bar.
   The binding constraint is the **activation DAC word**, not device variation,
   not IR drop, not the ADC — a finding that inverts the usual CIM narrative.

---

## 1. Executive Summary

Norn was commissioned to answer one question with numbers: *can a hybrid
analog/digital compute-in-memory accelerator run LLM inference more efficiently
than conventional architectures, and does it deserve an FPGA prototype?*

**What was built.** A from-scratch research platform, ~25k lines of Python, no
external simulator:

- a **nodal-analysis crossbar solver** (`simulator/analog/solver.py`) that
  assembles the admittance matrix of a resistive mesh including row and column
  parasitics, solves it with `scipy.sparse`, verifies the residual against the
  contract's 1e-10 threshold, and returns per-device voltages and currents so
  energy comes from the actual field;
- **device models** for ReRAM and PCM with programmed-state quantisation,
  cycle-to-cycle and device-to-device variation, static I-V nonlinearity, drift,
  and Johnson-Nyquist plus flicker noise applied as physical current sources;
- **ADC/DAC/TIA models** with INL, DNL, kT/C, aperture jitter and finite
  open-loop gain, and a program-and-verify calibration loop;
- an **exact integer digital datapath** (INT4/INT8 MAC, int32 accumulators with
  modelled overflow, tiling, integer-multiplier requantisation, SRAM/DRAM models,
  cycle-level scheduler);
- a **real numpy transformer** with its own byte-level BPE tokenizer, RoPE, GQA,
  paged KV cache, and a working training loop — it generates tokens and its loss
  falls from 7.62 to 4.20 on real Shakespeare text;
- a **NAUU** with LoRA adapters, model fingerprinting, atomic commit and
  rollback, tested under concurrent readers;
- a **multi-chip controller and NoC** with tensor/layer/batch partitioning;
- **1327 tests**, an independent audit, and a reproducible benchmark harness with
  environment fingerprinting and a `--reproduce` mode.

**What genuinely works** (COMPLETE, with tests and saved runs): the oracle, the
digital arithmetic path, the electrical solver, the runtime, the NAUU, the energy
ledger and its provenance discipline.

**What does not**: the analog accuracy target (§6), and with it the analog
energy advantage at any precision a transformer could tolerate. There is no
FPGA, no ASIC, and no measured energy anywhere in this report.

**The recommendation is CONDITIONAL NO-GO** — see §17.

---

## 2. Initial Concept → Engineering Architecture

The brief proposed five subsystems: Analog CIM, Digital CIM, ROM-CIM, NAUU, and a
controller, plus a 8–12 chip multi-chip system. Four of the five survived
contact with numbers; one central assumption did not.

| Brief assumption | Outcome | Evidence |
|---|---|---|
| Weights in a ReRAM crossbar, MAC by Ohm + Kirchhoff | **Confirmed as physics.** The solver reproduces it exactly at zero wire resistance and deviates correctly with parasitics. | `tests/premise`, `tests/physical/` |
| Analog CIM will be dramatically more energy-efficient | **Partly refuted.** The large factor is weight *residency*, not analog compute. Crossbar share of system energy: 2.6% (1.3B) to 9.7% (7B). | `experiments/a1/raw_data/roofline.json` |
| ~300 MB adapter memory is a sensible budget | **Confirmed, generously.** A rank-8 adapter over all 28 linear layers of a 1M model is 156 KB (0.3% of the 300 MB). Even a 110M model needs 1.6–3.1 MB per adapter. | `experiments/a4/raw_data/memory_footprint.json` |
| 8–12 chips will be enough | **Refuted for large models.** A 7B model at INT4 needs ~69 chips of the reference design. 8–12 chips is a 1.3B-class capacity. | `norn/core/architecture.py`, roofline |
| Attention can stay digital without forfeiting the advantage | **Refuted on energy** (full-analog is 0.42–0.71x cheaper); retained on unmeasured accuracy grounds. | roofline `norn-hybrid-full-analog` rows |
| ADC precision is the binding constraint on analog CIM | **Refuted in a hybrid.** 6→8 bit ADC costs only 6.6% of system energy. The **activation DAC** word is the real limit. | `experiments/a3/raw_data/accuracy_budget.json` |

Two design decisions were made that the brief did not anticipate, both because
the numbers demanded them:

**Decision D-A: the ADC bank is a schedulable tradeoff, not a wall.** A
converter-per-column design needs 204,800 converters per chip (97% of die area,
~1 kW). A shared bank at 1 converter per 64 columns cuts that by 64x for 64x read
latency, with *identical* energy per MAC. We therefore model the readout as a
design parameter, not a fixed cost. (`experiments/a1/adc_readout_analysis.py`)

**Decision D-B: the correct baseline is NVM-resident digital, not DRAM-fed
digital.** Comparing a crossbar against a machine that refetches every weight from
DRAM is a strawman; the honest control has the same weights in the same NVM and no
crossbar. Against that control the crossbar's advantage collapses from ~1000x to
2–18x. (`roofline.json`, architecture `nvm-resident-digital`)

---

## 3. Agent Contributions

Five agents ran in parallel against a frozen interface contract
(`docs/COMPONENT_CONTRACT.md`, `norn/core/contracts.py`).

### A1 — System Architect
**Task:** architecture, dataflow, interfaces, hypotheses, cost model.
**Delivered:** `norn/core/architecture.py` (parameterised tile/chip/system
geometry with derivations), `tests/unit/test_architecture.py` (28 tests including
an analytically computed tile-size crossing point at 526.3 rows), a 96-row
roofline study across 4 models × 4 batch sizes × 6 architectures, plus
`docs/system_architecture.md`, `docs/design_decisions.md` (ADR-001..010),
`research/hypotheses.md`, `research/assumptions.md` (A1–A15),
`research/literature_review.md` (12 sources), `docs/limitations.md` (L1–L12).
**Problems found:** its own headline finding — that the converter bank is fatal —
was correct for its configuration but overstated as a claim about analog CIM; the
coordinator's `adc_readout_analysis.py` quantified the escape route. It also
found that its own model has **no leakage term**, which at 0.05 W/mm² would be
~169 W for the reference system and would dominate every dynamic number.
**Honest negatives it reported:** the hybrid loses to NVM-resident digital at
125M/batch≥8 (0.56–0.75x); keeping attention digital is not justified on energy;
the crossbar advantage decays from 10.67x to 2.19x as context grows 256→16384.
First attempt produced zero files and was re-dispatched with an artifact-first
brief.

### A2 — Digital Compute Engineer
**Task:** quantisation, integer MAC, tiling, requantisation, memory, scheduler,
digital backend.
**Delivered:** `norn/digital/{quant,mac,tiling,requant,memory,scheduler}.py`,
`simulator/digital/{backend,pipeline}.py`, ~90 tests, three experiment scripts
(60-row sweep, quantisation study, streaming comparison), `docs/digital_cim.md`.
**Verified independently by the coordinator:** INT8 SQNR 35.5 dB, INT4 14.9 dB
against the oracle — both consistent with the formats.
**Problems found and fixed:** (P-002) energy ledger notes omitted operand width
and count, making every joule unauditable; also a literal `"1 tile bytes"` f-string
bug proving nobody had read the note. Fixed with a parseable
`formula(operand=value,...)` convention and a note-audit test. Separately its
scheduler double-counted pipeline depth (fixed; the test was right and the code
was wrong).

### A3 — Analog CIM Engineer
**Task:** the electrical model, device models, converters, calibration, analog
backend.
**Delivered:** `simulator/analog/{solver,crossbar,adc,dac,tia,calibration,backend}.py`,
`simulator/device_models/{reram,pcm,noise}.py`, a 234-row accuracy-budget ablation
study across 13 configurations × 6 shapes × 3 seeds, `docs/electrical_models.md`,
`docs/mathematical_engineering` material.
**Critical problems found:** (P-001) the backend applied a per-tile read
calibration to a *sum* of tiles, so every layer taller than one tile returned
numerically meaningless output (SQNR −103 to −112 dB). Found by the coordinator,
fixed to a composite characterisation. (V-017, found by the coordinator) the ADC
full-scale was sized from the largest single tile rather than the sum over row
tiles, clipping multi-tile layers by 4–8x.
**This agent's session was terminated mid-work**; the coordinator completed the
final test repairs (see §14).

### A4 — LLM Runtime & Memory Engineer
**Task:** transformer, tokenizer, KV cache, ROM-CIM, NAUU, hybrid, controller,
NoC, multi-chip.
**Delivered:** `norn/runtime/{transformer,tokenizer,kv_cache,ops,model_config,generate}.py`,
`norn/memory/{rom_cim,hierarchy}.py`, `norn/adaptive_update/{nauu,lora}.py`,
`norn/controller/controller.py`, `norn/interconnect/noc.py`,
`simulator/system/system.py`, plus six experiment scripts.
**Real results:** trained a 1.05M-parameter transformer on Shakespeare (loss
7.62→4.20, val 4.56, 1800 steps, 1053 s host time) and generated coherent-ish
text; trained a rank-8 LoRA adapter that cut held-out perplexity by 7.6%
(86.4→79.8); measured multi-chip scaling.
**Problems found:** cold adapter swap from DRAM costs **more** energy than
reprogramming the whole array (25.3 µJ vs 2.2 µJ), so the NAUU energy case rests
on adapter *residency*, not on swapping. Its `run_system.py` had a duplicate
`case=` kwarg; fixed by the coordinator.

### A5 — Independent Verification & Red Team
**Task:** independent tests, differential testing, audit, benchmarks.
**Delivered:** `tests/regression/{differential,stats}.py` (six workload families
including adversarial at quantisation boundaries), golden reference vectors,
`tests/stress/`, `benchmarks/harness.py` with environment fingerprinting and
`--reproduce`, eight benchmark suites, three reports.
**20 findings: 3 CRITICAL, 4 HIGH, 9 MEDIUM, 4 INFO.** It independently reached
the same root cause as the coordinator on P-001 and found two more critical bugs
(gain-fit collapse to the ridge floor; kT/C noise applied unconditionally, making
repeated identical calls differ). It also correctly identified that the
`ndarray.__matmul__` monkeypatch suggested by the brief **cannot work in CPython**
and proved the analog path was not a matmul by causality instead.
**Its most important finding is negative:** best measured analog SQNR is 16.4 dB
against the project's own 50 dB bar, and analog energy is 93–95% ADC.

---

## 4. Final Architecture

```mermaid
graph TB
  subgraph Host["Host"]
    REQ["Inference request<br/>(prompt tokens)"]
  end

  subgraph Ctrl["Norn Controller"]
    SCHED["Scheduler<br/>analog/digital placement"]
    CTRL["Request controller<br/>layer pipeline, sync"]
    NAUU["NAUU<br/>LoRA adapters<br/>atomic commit / rollback"]
  end

  subgraph Chip["Norn Chip (x N)"]
    subgraph Analog["Analog domain"]
      DAC["Row DACs<br/>4-8 bit"]
      XB["ReRAM crossbar<br/>K x N differential pairs<br/>nodal mesh, IR drop"]
      TIA["Column TIAs<br/>virtual ground"]
      ADC["Column ADCs<br/>2-8 bit"]
    end
    subgraph Digital["Digital domain"]
      SRAM["Tile SRAM<br/>activation buffers"]
      MAC["INT4/INT8 MAC array<br/>int32 accumulate"]
      REQ2["Requant unit<br/>integer multiplier"]
      NPU["Vector unit<br/>softmax, RMSNorm, RoPE,<br/>residual, sampling"]
      KVC["Paged KV cache"]
    end
    NOC["On-die NoC"]
  end

  subgraph Mem["Memory hierarchy"]
    NVM["NVM weight store<br/>INT4, programmed once"]
    HBM["HBM / DRAM<br/>activations, KV spill"]
  end

  REQ --> CTRL
  CTRL --> SCHED
  NAUU -.->|"residual delta"| CTRL
  SCHED --> DAC
  DAC --> XB --> TIA --> ADC
  ADC -->|"reconstructed<br/>current"| SRAM
  NVM -->|"never per-token<br/>for analog"| XB
  SRAM --> MAC --> REQ2 --> NPU
  NPU --> KVC
  KVC --> HBM
  NPU --> NOC
  NOC --> CTRL
  CTRL --> REQ
```

### Dataflow of one decode step

```mermaid
sequenceDiagram
  participant C as Controller
  participant N as NAUU
  participant A as Analog tile
  participant D as Digital unit

  C->>D: token embedding (SRAM)
  loop each layer
    D->>D: RMSNorm
    D->>D: q,k,v projections (INT8)
    D->>D: RoPE + KV append
    D->>D: softmax(QK^T/sqrt(d))
    D->>D: attn @ V
    D->>D: o_proj
    D->>D: residual add
    D->>D: RMSNorm
    D->>A: gate/up activations via DAC
    A->>A: nodal solve, column currents
    A->>D: ADC codes -> dequantised
    D->>D: SiLU(gate)*up
    D->>A: down_proj activations
    A->>D: ADC codes
    N-->>D: LoRA residual (B@A * alpha/r)
    D->>D: residual add
  end
  D->>D: final norm, LM head, sample
  D->>C: next token
```

**The partition, and why.** Only the four FFN projections (`gate`, `up`, `down`,
and optionally the attention projections) go to the crossbar. Everything else —
norms, softmax, RoPE, residuals, sampling, and all control — is digital. The
reason is not energy (§13 shows full-analog is cheaper) but **accuracy**: softmax
and normalisation are numerically sensitive and have no natural crossbar mapping,
and the KV cache is addressed, not multiplied. The measurement that matters is in
§6: at K=64 the analog FFN path delivers 12.4 dB SQNR, which is far too coarse for
a real model regardless of how cheap it is.

---

## 5. Mathematical Foundation

### 5.1 Ohm's law and Kirchhoff's current law as the compute primitive

For device `(k,n)` with conductance `G[k,n]` and terminal voltage `V_cell[k,n]`:

```
I_cell[k,n] = G[k,n] · V_cell[k,n]                    (Ohm)
I_col[n]    = Σ_k I_cell[k,n]                          (KCL at the sense node)
            = Σ_k G[k,n] · V_cell[k,n]
```

If every device on column `n` saw exactly the row-drive voltage, `V_cell[k,n] =
V_row[k]`, then `I_col[n] = Σ_k G[k,n]·V_row[k] = (Gᵀ v)_n` — a MATVEC. **That
equality is the ideal case, not the model.** With wire resistance,
`V_cell[k,n] < V_row[k]` by the accumulated drop along row line `k`.

### 5.2 Nodal analysis

The tile is a resistor mesh with unknown node voltages. Pack nodes as
`[R taps (K·N)] [C taps (N·K)] [sense (N)] [drivers (K)]`. For every free node:

```
Σ_j A_ij (v_i − v_j) = b_i        ⇔        A v = b
```

`A` is the reduced nodal admittance matrix: symmetric, and positive definite on
the free block because every edge is a positive conductance and every connected
component touches a pinned node. That SPD property is what makes conjugate
gradients legitimate and the residual test meaningful. Assembly coalesces
zero-resistance edges with union-find, so `r = 0` (an equipotential line) is a
degenerate case of the same code rather than a special path — and in that limit
the solver returns the matmul exactly, which is the control case in §6.

The solver runs sparse direct (SuperLU) below a size threshold and Jacobi-CG
above, checking

```
‖Av − b‖∞ / ‖b‖∞ < 1e-10
```

and raising rather than returning an unconverged answer. **Measured across 126
solves spanning 2×2 to 64×64 and 0–100 Ω wire resistance: maximum residual
1.31e-13, median 6.3e-16, 21 solves exactly zero, all inside the 1e-10 contract
with 2.88 orders of magnitude of margin**
(`experiments/a3/raw_data/residual_survey.json`).

**Verified IR drop** (uniform 8×8, `V=0.2 V`, `r_col=0`):

| r_row (Ω) | Σ I_col (A) | vs ideal | V_cell spread |
|---|---|---|---|
| 0.0 | 1.280000e-03 | 0.000% | 0.00% |
| 1.0 | 1.274522e-03 | −0.428% | 0.56% |
| 5.0 | 1.253113e-03 | −2.101% | 2.71% |
| 20.0 | 1.179372e-03 | −7.862% | 9.92% |
| 100.0 | 9.040622e-04 | −29.370% | 33.54% |

Monotone, in the direction IR drop predicts, with the residual at machine
precision. This is the core evidence that the analog simulation is real.

### 5.3 Signed weights as a differential pair

Conductance is non-negative, so a signed weight is split:

```
W[n,k] ≈ (G₊[k,n] − G₋[k,n]) · s
```

**This costs half the device resolution, and the cost is measured.** The obvious
split `u₊=(1+w)/2, u₋=(1−w)/2` needs `2L−1` states per device to represent `L`
weight levels; a 16-level cell therefore reproduces only ~8.5 differential levels
(≈3 bits of effective weight precision). This is why the ablation in §6 shows
`device_16_levels` costing 2.6 dB.

### 5.4 Quantisation

Symmetric affine, round-to-nearest-even, per-output-channel:

```
qmax  = 2^(b−1) − 1
scale = max|W[n,:]| / qmax
code  = clip(rint(W/scale), −qmax, qmax)
W ≈ code · scale
```

RNE is chosen over round-half-away-from-zero because the latter introduces a
DC bias whose sign follows the data distribution, compounding across 100+ layers.

### 5.5 Accumulator width

For `K` products of `a`-bit × `w`-bit signed integers, exact accumulation needs

```
acc_bits ≥ (a_bits + w_bits − 2) + ceil(log2 K) + 1
```

At INT8×INT8, K=4096: `14 + 12 + 1 = 27` bits, so int32 is sufficient with 5 bits
of margin. This is verified by construction in
`tests/regression/test_independent_arithmetic.py` and by worst-case vectors in
`benchmarks/results/arithmetic.acc_width__*.json`. The modelled hardware still has
a *fixed* width and reports both the exact value and what a real 8/16/32-bit
accumulator would have produced.

### 5.6 Converter energy, and why it decides the architecture

Walden/Murmann figure of merit:

```
E_conv = FoM_W · 2^ENOB          FoM_W = 50 fJ/conv-step (default, swept)
```

An analog MATVEC cannot cost less than its conversions:

```
E_matvec ≥ K·E_dac(b_dac) + N·E_adc(b_adc)
E_mac    ≥ E_dac(b_dac)/N + E_adc(b_adc)/K
```

| tile | 4-bit ADC | 6-bit ADC | 8-bit ADC |
|---|---|---|---|
| 32×32 | 62.5 fJ/MAC | 250 fJ/MAC | 1000 fJ/MAC |
| 128×128 | 15.6 | 62.5 | 250 |
| 512×512 | 3.9 | 15.6 | 62.5 |
| 1024×1024 | 2.0 | 7.8 | 31.3 |

Against a 160 fJ INT4 digital MAC: at 512×512 with a 6-bit ADC the floor is 15.6
fJ (10x better); at 32×32 with an 8-bit ADC it is 1000 fJ (6x *worse*).
**Tile height, not device speed, decides whether analog CIM wins.** This is
derived independently in `reports/energy_crosscheck.py` and asserted as the
E-floor checks (140 checks, 0 failures).

### 5.7 LoRA

```
W' = W + ΔW,  ΔW = (α/r)·B·A,   A:(r,K), B:(N,r)
```

Applied as a residual so the base array is never rewritten:
`y = W·x + (α/r)·B·(A·x)`. The extra MACs are `r·(K+N)` per layer instead of
`K·N` — a factor `r·(K+N)/(K·N)` of the base cost, which at r=8 and K=N=128 is
12.5%.

---

## 6. Analog CIM

### 6.1 Implementation

`simulator/analog/solver.py` solves the mesh (§5.2). `crossbar.py` programs
conductances from weights (transposing to the contract's orientation and splitting
into differential planes). `adc.py`/`dac.py` model converters with INL, DNL, kT/C
and jitter. `tia.py` models finite open-loop gain, so the sense node sits at
`I/G_tia` rather than exactly 0 V. `calibration.py` implements program-and-verify
(closed-loop write with limited iterations) and read-side characterisation.
`backend.py` composes these into a `ComputeBackend` and logs every joule to the
ledger from the actual field.

### 6.2 Measured accuracy, and the error budget

234 rows: 13 configurations × 6 shapes × 3 seeds
(`experiments/a3/raw_data/accuracy_budget.json`). At K=64, N=32:

| configuration | SQNR (dB) | Δ vs default |
|---|---|---|
| all-wide (8b w, 8b a, 10b ADC, 256 levels) | 35.81 | **+23.41** |
| 8-bit weights, 8-bit acts | 21.20 | +8.80 |
| 8-bit acts (4-bit weights) | 14.87 | +2.46 |
| 10-bit ADC | 14.29 | +1.88 |
| 8-bit ADC | 14.10 | +1.70 |
| 256 device levels | 12.95 | +0.55 |
| **default (4b w, 4b a, 6b ADC, 32 levels)** | **12.40** | 0.00 |
| no device variation | 12.45 | +0.04 |
| **no IR drop at all** | 12.45 | **+0.04** |
| no calibration | 11.68 | −0.73 |
| 16 device levels | 9.81 | −2.60 |
| worst-case ADC sizing | 6.08 | −6.32 |

**Four conclusions, all of which cut against the conventional narrative:**

**A1. Device variation and IR drop are negligible at these tile sizes.** Removing
*all* IR drop gains 0.04 dB. Removing *all* device variation gains 0.04 dB.
Together they are worth less than 0.1 dB. The literature's emphasis on these
mechanisms is about arrays far larger than the 16×16/128×64 tiles that a
tileable design actually uses.

**A2. The activation DAC word is the binding constraint.** 8-bit activations
gain +2.46 dB; 8-bit *weights* with 4-bit activations gain +0.55 dB at the same
device level. Because activations are normalised by their own peak,
`rms/max ≈ 1/√(2 ln K)` — 0.43 at K=16, 0.38 at K=128 — so a fixed 4-bit word
resolves ever fewer effective levels for the *typical* element as K grows. This is
why accuracy degrades with layer width, and it is a **format** problem, not a
device problem.

**A3. Worse ADC resolution barely helps.** 6→8 bit ADC buys +1.70 dB; 6→10 buys
+1.88 dB. The ADC is not where the error lives.

**A4. Worst-case ADC sizing is actively harmful.** Sizing the converter for the
worst-case aligned input costs **6.32 dB** — far more than the clipping it
prevents (measured rail fraction: 0.0000 in both cases). It wastes 2.2 bits of
range on a worst case that does not occur. This is a design recommendation the
project can make with evidence: **size the converter from the input distribution,
not from the corner.**

### 6.3 The target is not met

The project's own bar (H1) was ≥40 dB SQNR. Best achieved at small tiles is
19.7 dB (K=16); at K=64 it is 12.4 dB. Reaching 35.8 dB requires 8-bit weights,
8-bit activations, 10-bit ADCs and 256 device levels simultaneously.

**Consequence:** a transformer FFN at 8-bit-equivalent precision is not achievable
with the modelled device and converter set. Either the format is relaxed (4-bit
weights with 8-bit activations gives ~15 dB, which may be enough *for weights only*
if activations are kept digital at higher precision — a variant this project did
not test), or device and converter technology must improve substantially.

**This is the single most important result in the project and it is negative.**

### 6.4 What the analog path proves about itself

The central epistemic question — *is the analog simulation real, or a matmul in
disguise?* — is answered three ways:

1. **AST scan** (`tests/premise`): no `@`, `np.dot`, `np.matmul`, `np.einsum` or
   `.dot()` anywhere in `simulator/analog/` or `simulator/device_models/`, with an
   explicit two-entry allowance registry for a noise-sensitivity map that is not
   the compute path.
2. **Solver trap**: with `scipy.sparse.linalg` trapped to raise, the analog
   backend **must** fail. A matmul-based fake would survive.
3. **Causality** (A5): stubbing `solve_nodal` to zero currents collapses the
   backend output to the ADC quantisation floor — a matmul backend could not do
   that.

Note for the record: the brief suggested monkeypatching `numpy.ndarray.__matmul__`.
**That cannot work in CPython** — special methods are looked up on the type and
`ndarray` is an extension type with frozen slots, so such a trap never fires and
the test passes vacuously. An early version of A5's test did exactly this and was
replaced.

---

## 7. Digital CIM

### 7.1 Architecture

`norn/digital/quant.py` — symmetric affine quantisation with RNE, per-tensor,
per-channel and grouped variants, and an MSE-minimising scale search.
`mac.py` — exact integer MAC with explicit overflow detection: returns both the
exact int64 value *and* what a fixed-width accumulator would have produced.
`tiling.py` — transposes weights into `(K,N)` tiles per the contract, handles
partial edge tiles and records padding waste.
`requant.py` — the Jacob et al. integer-multiplier requantisation (`M = s_in·s_w/s_out`
as int32 plus a right shift), which is what real hardware must do.
`memory.py` — SRAM banks and DRAM with access counting and energy.
`scheduler.py` — cycle-level plan with PE count, pipeline depth, double buffering.

### 7.2 Measured accuracy (coordinator-verified against the oracle)

| format | K | N | SQNR | cosine | max abs error |
|---|---|---|---|---|---|
| INT4 w+a | 256 | 128 | 14.89 dB | 0.9843 | 0.576 |
| INT4 w+a | 1000 | 768 | 14.08 dB | 0.9808 | 0.685 |
| INT8 w+a | 256 | 128 | 35.50 dB | 0.99986 | 0.052 |
| INT8 w+a | 1000 | 768 | 35.21 dB | 0.99985 | 0.056 |

These match theory: 8-bit weight *and* activation quantisation has a combined
SNR around 6.02·8 − 10·log10(2) ≈ 45 dB before accumulation effects, and 35.5 dB
with realistic heavy-tailed weights is expected. INT4 gives ~15 dB, which is why
4-bit inference needs per-channel scales and often group sizes of 32–128.

**Comparison with analog:** at INT8 the digital path delivers 35.5 dB. The
analog path at its *default* 4b/4b/6b configuration delivers 12.4 dB, and needs
8b/8b/10b/256-level to reach 35.8 dB. So **the digital path reaches analog's best
accuracy at a format the analog path needs four technology improvements to
match.**

### 7.3 Accumulator and overflow

The bit-width formula of §5.5 is verified exhaustively on small cases and by
constructed worst cases. At INT8×INT8 with K=4096 the requirement is 27 bits and
int32 provides 5 bits of margin; at INT4 with K=32768 the requirement is 21 bits.
The stress suite confirms no silent wraparound in any modelled configuration, and
`acc_bits` sweeps in `benchmarks/results/arithmetic.acc_width__*.json` show where
saturation first occurs.

### 7.4 Findings fixed

**P-002:** energy notes were prose, not recomputable (`'l: 1 tile bytes from
on-chip SRAM'` — an unformatted f-string). Every `ledger.add` now emits
`formula(operand=value, ...)`, validated by a parser test and by an *independent*
recomputation of each joule from its own note. No energy value changed, which
confirms the numbers were right and only the attribution was missing.

**Scheduler double-count:** `charge_matvec` added `pipeline_depth` on top of what
`cycles_for_pass` already included. The test was correct and the code was wrong;
fixed at the source.

---

## 8. ROM-CIM and Memory

### 8.1 The numbers that motivate the whole project

From `norn/core/energy.py`, Horowitz ISSCC-2014 45 nm:

| operation | energy |
|---|---|
| INT4 MAC | 0.16 pJ |
| SRAM read, 4 bits | 0.625 pJ |
| **DRAM read, 4 bits** | **80 pJ** |
| ADC sample, 8-bit (50 fJ/step) | 12.8 pJ |

```
DRAM weight fetch (80 pJ)  >>  INT4 MAC (0.16 pJ)      ratio 500x
SRAM weight fetch (0.625 pJ) <  10 · INT4 MAC (1.6 pJ)  ratio 0.39x
```

**The second line is the uncomfortable one.** If weights fit in on-chip SRAM,
compute-in-memory has almost nothing to offer. Norn's case exists only for models
that do not fit — which is why NVM residency, not the crossbar, is the load-bearing
idea.

### 8.2 Weight footprints (measured by our model, not assumed)

| model | params | INT4 bytes | INT8 bytes | chips needed (INT4) |
|---|---|---|---|---|
| tiny-20M | 20.2M | 10.1 MB | 20.2 MB | 0.2 |
| gpt2-125M | 123.5M | 61.8 MB | 123.5 MB | 1.2 |
| llama-1.3B | 1.36B | 682 MB | 1.36 GB | 13 |
| llama-7B | 7.24B | 3.62 GB | 7.24 GB | 69 |

A 7B model does **not** fit in 8–12 chips of the reference design at INT4. The
brief's 8–12 chip figure is a 1.3B-class capacity, and the honest statement is
that chip count is set by capacity, not by an architectural preference.

### 8.3 ROM-CIM as a technology choice

The brief warned not to assume ordinary ROM is suitable for analog compute. It is
not. ROM is read-only at manufacture; a crossbar must be *programmed* to weight
values, verified, and occasionally recalibrated. The applicable technologies are
ReRAM (filamentary, 2–6 bit practical, ~1e6–1e9 cycle endurance, conductance drift
with `G(t) = G₀(t/t₀)^(−ν)`), and PCM (crystalline/amorphous, asymmetric
programming, worse drift, better retention). Both are modelled in
`simulator/device_models/`. **Neither is measured here.**

### 8.4 Limitations of the memory model

The deciding constant — NVM read energy per bit — is an **assumption**, set at 2x
an SRAM bit. It is not measured and no datasheet was obtainable for a
production-scale analog-grade NVM array. If it is 10x SRAM rather than 2x, the
residency advantage falls from 57–60x to roughly 6x. **This is the number to
measure on real silicon before committing.**

There is also no endurance model in the energy path: reprogramming a 3.6 GB array
wears it, and the write energy is excluded from the per-token figures because it
is one-time. The NAUU experiment shows why this matters: a full reprogram costs
2.2 µJ and 44.6 ms, which amortises over only ~48 tokens of adapter residual cost.
So reprogramming is not free even ignoring wear.

---

## 9. Adaptive Update Unit (NAUU)

### 9.1 Design

`norn/adaptive_update/nauu.py` provides versioned immutable adapter snapshots:
readers hold a reference to a snapshot, a commit swaps the pointer atomically, and
a failed validation leaves the previous snapshot intact. Compatibility is enforced
by a fingerprint over the base model config plus layer shapes plus a weight
checksum. Validation rejects shape mismatches, fingerprint mismatches, NaN/inf and
out-of-bound norms.

### 9.2 Measured results

From `experiments/a4/raw_data/lora.json` — a rank-8 adapter (α=16) over all 28
linear layers of the 1.05M-parameter model, trained on Shakespeare:

| quantity | value |
|---|---|
| adapter bytes | 155,648 (0.156 MB) |
| adapter parameters | 77,824 |
| adapter / base INT4 bytes | **29.7%** |
| base held-out loss / perplexity | 4.459 / 86.44 |
| adapted loss / perplexity | 4.380 / **79.85** |
| perplexity change | **−7.6%** |
| runtime vs explicit LoRA forward | **0.0 absolute difference** |
| resident hot-swap | 20 ns (pointer flip), 0 J |
| cold swap from DRAM | 25.3 µJ, 21.5 µs |
| full crossbar reprogram | 2.2 µJ, 44.6 ms |
| tokens to amortise a full reprogram | 47.7 |

### 9.3 The honest verdict

**The mechanism works and the accuracy effect is real** — a 7.6% perplexity
improvement from a 156 KB adapter, with the runtime path bit-identical to an
explicit LoRA forward. Atomic commit and rollback are tested under concurrent
readers.

**But the energy case is conditional, and the experiment contradicts the naive
expectation:**

- A **cold** swap (fetching the adapter from DRAM) costs **more** than
  reprogramming the whole array — 25.3 µJ vs 2.2 µJ, a ratio of 11.4x in the wrong
  direction.
- A **resident** swap is essentially free (a pointer flip).
- Applying the adapter per token costs 46.7 pJ/token of residual MACs, which
  amortises a full reprogram in ~48 tokens.

So **NAUU's value is adapter residency, not adapter swapping.** If the working set
of adapters fits in on-chip update memory, updating is free and the base array is
never touched. If it does not fit, updating is *more* expensive than the thing it
was supposed to avoid. That is a real architectural constraint the brief did not
anticipate, and it makes the 300 MB adapter budget the load-bearing number: at
0.156 MB per adapter for a 1M model and 3.1 MB for a 110M model, 300 MB holds
hundreds to thousands of resident adapters — generous for the small models tested,
but a full-size 7B adapter set was never measured here.

---

## 10. LLM Runtime

### 10.1 Implementation

`norn/runtime/transformer.py` is a decoder-only transformer written in numpy, with
every linear layer delegated to a `ComputeBackend` and everything else (RMSNorm,
softmax, RoPE, SiLU, residuals, sampling) in plain float64. It supports GQA,
batched prefill and single-token decode, and a paged KV cache with fragmentation
tracking. `tokenizer.py` is a byte-level BPE trained on the corpus, with exact
UTF-8 round-trip tested including adversarial sequences. `generate.py` handles
top-k/top-p sampling with a seeded stream.

### 10.2 Real training and generation

`experiments/a4/raw_data/train_tiny.json` — 1,049,600 parameters, 1800 steps,
batch 8, seq 64, 921,600 tokens seen, Adam with warmup:

| metric | value |
|---|---|
| initial loss | 7.6246 (uniform baseline) |
| final train loss | **4.2005** |
| best train loss | 4.0994 |
| held-out val loss | 4.5629 |
| host time | 1053 s (0.585 s/step on 4 cores) |

**The loss genuinely falls.** The model is small and overfits — val 4.56 vs train
4.20 is a 0.36 gap — and it is stated as such. The point of this experiment is to
prove the runtime path works end-to-end, not to produce a good LM.

Generation works through the full stack
(`experiments/a4/raw_data/generate.json`), producing coherent-ish Shakespearean
fragments from a prompt.

### 10.3 System-level run

`experiments/a4/raw_data/system.json` — 1.05M model, 40 new tokens:

| case | E/token (nJ) | latency/token (µs) |
|---|---|---|
| Norn (INT4 in NVM) | **132.9** | 0.122 |
| digital, weights in HBM | 86,115.6 | 0.580 |
| digital, weights in HBM, KV spilled to HBM | 5,045.5 | 0.237 |
| Norn + resident adapter | 132.9 | 0.122 |

A **648x** difference versus the DRAM-fed baseline, driven almost entirely by not
refetching weights every token — and the resident adapter adds **0.0%**. Note
this excludes compute energy (the oracle models zero), so these are
memory-and-interconnect numbers only, and the 648x should be read as an upper
bound on the residency advantage.

### 10.4 KV cache

`experiments/a4/raw_data/kv_cache.json`. The KV cache crosses the INT4 weight
footprint at:

| model | KV bytes/token (fp16) | tokens until KV = weights |
|---|---|---|
| tiny-1M, GQA-2 | 1,024 | 512 |
| tiny-1M, MHA | 2,048 | 272 |
| small-5.8M, GQA-2 | 3,072 | 93 |

**For small models the KV cache dominates long before the weights do** — at 32k
context the KV cache is 35x the INT4 weight footprint for the 5.8M model. This is
why the roofline shows the crossbar advantage decaying from 10.67x to 2.19x as
context grows: the per-token cost becomes KV reads, which the crossbar cannot help
with. GQA provides exactly a 2.0x reduction, matching the group ratio.

---

## 11. Simulator Implementation

| layer | modules | approach |
|---|---|---|
| L1 oracle | `simulator/mathematical/` | float64 numpy, imports no hardware model (enforced by AST test) |
| L2 digital | `norn/digital/`, `simulator/digital/` | exact int64 accumulation, fixed-width reporting, cycle model |
| L3 analog | `simulator/analog/`, `simulator/device_models/` | sparse nodal analysis, physical device and converter models |
| L4 hybrid | `simulator/hybrid/` | per-layer placement, domain-crossing costs |
| L5 runtime | `norn/runtime/`, `norn/memory/`, `norn/adaptive_update/` | numpy transformer, paged KV, ROM-CIM, LoRA NAUU |
| L6 benchmark | `benchmarks/`, `experiments/` | fingerprinting, `--reproduce`, 1327 tests |

**Cross-cutting invariants, enforced by tests rather than convention:**
SI units internally (`norn/core/units.py`); no global RNG (`norn/core/rng.py`,
static check); energy only via `EnergyLedger` with mandatory provenance, and
`measured` blocked at runtime because there is no meter; PyTorch orientation
everywhere with one transpose helper; deterministic seeding.

**A bug in the coordinator's own RNG was found and fixed.** `RngStream.child()`
spawns in call order, so re-preparing a layer drew fresh device variation and the
same weight gave different results (audit finding V-016, 3.3e-2 discrepancy). Fixed
by adding `RngStream.derive(name)`, which hashes the name so a given
(layer, tile) always yields the same stream regardless of call order. Programming
is now bit-identical on re-preparation.

**Resource envelope actually used:** AMD Ryzen 7 PRO 3700U, 4C/8T, 13 GiB shared,
no GPU. Largest single-process arrays were in the runtime training loop
(~1 GiB). The full test suite runs in 49 s. Training took 1053 s. No experiment
required more than ~1.5 GiB.

---

## 12. Experimental Results

All tables generated mechanically into `reports/generated/all_tables.md` from 26
JSON sources. Highlights with their provenance:

| experiment | source | rows | key result |
|---|---|---|---|
| Roofline | `a1/raw_data/roofline.json` | 96 | 57–60x residency gain; crossbar adds 2–18x at batch 1, loses at batch≥8 for 125M |
| ADC readout | `a1/raw_data/adc_readout.json` | 12 | converter-per-column is 64x the area/power of a shared bank at 64x latency, at *identical* fJ/MAC |
| Digital sweep | `a2/raw_data/digital_sweep.json` | 60 | INT8 35.5 dB, INT4 14.9 dB vs oracle |
| Streaming | `a2/raw_data/streaming_compare.json` | 28 | bit-serial vs parallel weight encoding tradeoff |
| Analog accuracy | `a3/raw_data/accuracy_budget.json` | 234 | 12.4 dB default at K=64; activation DAC dominates; IR drop and variation negligible |
| Multi-chip | `a4/raw_data/multichip.json` | 30 | tensor-parallel peaks at 4 chips on-die (1.88x); over SerDes 8 chips is 0.68x *worse* than 1 |
| LoRA | `a4/raw_data/lora.json` | — | −7.6% perplexity from 156 KB; cold swap costs 11.4x a full reprog |
| System | `a4/raw_data/system.json` | 4 | 648x memory-energy advantage vs HBM-fed digital |
| KV cache | `a4/raw_data/kv_cache.json` | — | KV exceeds INT4 weights at 93–512 tokens for small models |
| Audit | `a5/raw_data/findings.json` | 20 | 3 CRITICAL (all fixed), 4 HIGH, 9 MEDIUM |

**Reproduction:** `./py experiments/run_all.py` runs all 13 steps in dependency
order, records exit codes, durations and an environment fingerprint into
`experiments/logs/<timestamp>/manifest.json`. Each script is idempotent and seeded.

---

## 13. Performance and Energy

### 13.1 System energy, 7B model, INT4, seq 2048 (all estimated)

| architecture | batch 1 (J/token) | batch 32 | batch 128 |
|---|---|---|---|
| DRAM-fed digital (20 pJ/bit) | 5.91e-01 | 9.64e-01 | 2.12e+00 |
| DRAM-fed digital (HBM3, 5 pJ/bit) | 1.49e-01 | 2.72e-01 | 6.53e-01 |
| NVM-resident digital | 1.04e-02 | 5.28e-02 | 1.84e-01 |
| **Norn hybrid (FFN analog)** | **5.93e-04** | 1.72e-02 | 6.86e-02 |
| Norn full-analog | 3.64e-04 | 9.40e-03 | 3.74e-02 |
| SRAM-resident digital | *infeasible* (3453 MiB > 200 MiB) | | |

### 13.2 The three findings that matter

**F1. The crossbar is a batch-1 advantage that inverts with batch.** Against the
correct control (NVM-resident digital — same residency, no crossbar):

| model | batch 1 | batch 8 | batch 128 |
|---|---|---|---|
| 7B | 17.6x | — | 2.68x |
| 1.3B | 6.4x | — | 0.99x |
| 125M | 2.1x | **0.75x** | **0.56x** |

At 125M/batch-128 the crossbar **loses by 1.8x**. At high batch the workload
becomes compute-bound, the digital branch is efficient, and the analog converters
add cost without removing weight traffic that residency had already removed.

**F2. Weight residency, not the crossbar, is where the factor lives.** The analog
array is 2.6% of the 1.3B hybrid's energy and 9.7% at 7B. 90–97% is digital. The
100–1000x figures versus DRAM-fed digital are mostly "we did not refetch weights",
which an NVM-resident *digital* machine also achieves. **The defensible claim is
not "analog CIM is 1000x better"; it is "NVM residency is worth 10–100x, and the
crossbar is worth a further 2–18x at batch 1 only."**

**F3. ADC resolution barely matters in a hybrid** — 6→8 bit costs 6.6% of system
energy, because the digital branch dominates. This is the energy counterpart of
§6.2's accuracy finding that the **activation DAC** is the real limit.

### 13.3 What the model omits, and the direction of bias

| missing term | magnitude | bias |
|---|---|---|
| **Leakage** | at 0.05 W/mm² the 16-chip system leaks ~169 W, exceeding every dynamic figure in the study | makes Norn look **too good** |
| **Weight programming energy/time** | one-time, but 2.2 µJ / 44.6 ms for even a 1M model's array | too good |
| **NVM read energy** | assumed 2x SRAM; if 10x, residency advantage 60x → ~6x | **deciding constant, unmeasured** |
| **Thermal** | 169 W in 3373 mm² is a cooling problem before an energy problem | too good |
| **Retention / drift** | a model resident for a year is not the model you programmed | too good |
| **Wafer yield** at 3373 mm² | economic, invisible to an energy model | too good |

The breakeven-leakage check in `reports/energy_crosscheck.py` is explicit: for
7B/batch-1 at 69,431 tok/s, 41.2 W of leakage would consume half the energy
budget. That is plausible for a 16-chip system, which means **leakage is
co-dominant, not a rounding error**, and every dynamic-only figure above is an
upper bound on the advantage.

### 13.4 Comparison with existing architectures — what is and is not legitimate

| requirement (spec §9) | status |
|---|---|
| same model, inputs, MAC count | **yes** (harness captures config) |
| same accuracy target | **no** — comparisons are at equal *precision*, and the analog path cannot reach the digital path's accuracy (§6.3) |
| whole-system accounting | **partial** — no leakage, no cooling, no yield |
| measured GPU baseline | **no** — no GPU, no meter. The DRAM-fed arm is a *modelled* baseline from published per-op energies |

**Norn's numbers may be compared against published accelerator figures only as an
order-of-magnitude sanity check, never as a head-to-head measurement.**

---

## 14. Verification and Security

### 14.1 Audit outcome

20 findings from A5 plus 3 from the coordinator. **All 3 CRITICAL are fixed and
re-verified.** 2 HIGH and 8 MEDIUM remain open, all documented.

| ID | severity | summary | status |
|---|---|---|---|
| V-000 / P-001 | CRITICAL | per-tile calibration applied to a partial sum → SQNR −103 dB for any layer >1 tile | **FIXED** (composite characterisation) |
| V-001 | CRITICAL | gain fit collapsed to its ridge floor and the backend divided by it, amplifying columns by 1e6 | **FIXED** |
| V-015 | CRITICAL | kT/C noise applied unconditionally → repeated identical calls differed by 2.6e-2 | **FIXED** (now bit-identical) |
| V-017 | CRITICAL | ADC full-scale sized per tile, not per summed column → 4–8x clipping on multi-tile layers | **FIXED** (coordinator) |
| V-016 | HIGH | `prepare()` not idempotent; same weight gave different reads (3.3e-2) | **FIXED** (`RngStream.derive`) |
| P-002 | MEDIUM | energy ledger notes not recomputable | **FIXED** (parseable convention) |
| P-003 | MEDIUM | two analog premise tests asserted false physics | **FIXED** (tests corrected, solver untouched) |
| V-002..V-020 | MEDIUM/LOW | see `reports/verification_report.md` | documented |

### 14.2 The most important audit result

**The analog path passed the "not a matmul" check by causality, not by the
suggested monkeypatch** (§6.4). A5 correctly identified that
`ndarray.__matmul__` cannot be trapped in CPython and that `np.asarray` strips
subclasses, then proved the point a third way: zeroing the solver collapses the
output to the ADC floor. Corroborated by 2.69e-16 agreement with a hand-built
nodal model and an AST scan.

### 14.3 Bugs found in the coordinator's own foundation

Recorded because a project that only reports bugs in other people's modules is
not auditing itself:

1. `accumulate_int` multiplied untransposed `(N,K)` weights — the exact
   transposition class of bug the contract warns about. Found by its own test,
   fixed before delegation.
2. `RngStream.child()` was not order-independent, so re-programming a layer
   changed its weights. Found by A5 (V-016), fixed with `derive()`.
3. `reports/energy_crosscheck.py` initially used "0.5x a digital MAC" as the
   physical floor, which flagged a *correct* analog result as CRITICAL. The check
   itself was wrong; corrected to the converter floor, which is the real
   unbreakable bound.

### 14.4 Security posture (scope-appropriate)

This is a simulation, not a deployed system, but two boundaries are enforced
because they would matter in a real product:

- **Model integrity:** the NAUU rejects adapters whose fingerprint does not match
  the base model, and rejects NaN/inf/out-of-bound weights, so a corrupt adapter
  cannot silently degrade a model. Tested, including rollback.
- **Energy provenance:** a `measured` label is refused at runtime without a
  measurement capability, so the report cannot accidentally claim measured
  energy it does not have.

---

## 15. Known Limitations

Stated plainly, ordered by whether each could reverse a conclusion.

**Conclusion-reversing:**
1. **No leakage model.** ~169 W estimated static power for the reference system
   exceeds every dynamic figure. If leakage is included, the energy advantage
   shrinks substantially and possibly inverts at low utilisation.
2. **NVM read energy is assumed, not measured** (2x SRAM bit). At 10x the
   residency advantage falls from ~60x to ~6x — below the 10x bar of H4.
3. **The analog accuracy target is not met** (12.4 dB at K=64 vs a 40–50 dB bar).
   The energy advantage exists at an accuracy no transformer can use.
4. **No accuracy-versus-perplexity experiment on the analog path.** The runtime
   was exercised on the oracle and on the system's memory model, but a full
   transformer through the analog backend was not measured end-to-end. This is the
   single largest gap in the project.

**Material:**
5. No thermal model; no process corners; no yield model.
6. The device models are literature-typical parameters, not measured devices. The
   ReRAM/PCM variation, drift and endurance figures are assumptions.
7. The ADC/DAC energy comes from a Walden FoM known to a factor of ~100 across the
   published range. Analog energy is 93–95% converter, so **the analog energy
   estimate carries that factor-of-100 uncertainty directly.**
8. Multi-chip interconnect contention is analytical, not simulated.
9. Training used a 1M-parameter model on Shakespeare; it overfits and its
   perplexity numbers are not comparable to any real LLM.
10. Coherent token generation is demonstrated but quality is poor, as expected at
    this scale.

**Minor:**
11. `tests/premise` and `tests/physical` overlap in coverage of the "not a matmul"
    property; the premise suite is authoritative.
12. Two HIGH/MEDIUM audit findings remain open (see `verification_report.md`).

---

## 16. Development Status

| Component | Status | Evidence |
|---|---|---|
| Contract, units, energy ledger, RNG, fixed point | **COMPLETE** | `tests/unit/test_core.py`, `tests/premise/` |
| Mathematical oracle (L1) | **COMPLETE** | `tests/unit/test_mathematical_oracle.py`, isolation test |
| Digital quantisation (INT4/INT8) | **COMPLETE** | `tests/unit/test_digital_quant.py`, `test_digital_accuracy.py` |
| Digital MAC + overflow modelling | **COMPLETE** | `tests/unit/test_digital_mac.py`, `benchmarks/results/arithmetic.*` |
| Digital tiling + requantisation | **COMPLETE** | `tests/unit/test_digital_tiling.py`, `test_digital_requant.py` |
| Digital memory + scheduler | **COMPLETE** | `tests/unit/test_digital_scheduler.py`, `test_digital_memory.py` |
| Digital backend (L2) | **COMPLETE** | 35.5 dB INT8 vs oracle, ledger audited |
| Nodal crossbar solver (L3) | **COMPLETE** | `tests/physical/`, residuals ≤6.6e-16, IR drop monotone |
| ReRAM / PCM device models | **COMPLETE** | `tests/physical/test_variation.py`, `test_drift.py` |
| ADC / DAC / TIA models | **COMPLETE** | `tests/physical/test_adc.py`, `test_dac.py`, `test_tia.py` |
| Calibration (program-and-verify, read-side) | **COMPLETE** | `test_calibration.py`, `test_calibration_composition.py` |
| Analog backend (L3) | **PARTIAL** | works and is electrically real; **12.4 dB SQNR at K=64, below the 40 dB bar** |
| Hybrid backend (L4) | **PARTIAL** | placement + crossing costs implemented; not independently audited end-to-end |
| Transformer runtime (L5) | **COMPLETE** | loss 7.62→4.20, real generation |
| Tokenizer (byte-level BPE) | **COMPLETE** | UTF-8 round-trip incl. adversarial inputs |
| KV cache (paged, GQA) | **COMPLETE** | fragmentation + crossover measured |
| ROM-CIM weight store | **COMPLETE** | footprint + program cost measured; **read energy assumed** |
| NAUU / LoRA + atomic commit | **COMPLETE** | −7.6% perplexity; concurrency tests |
| Controller + NoC + multi-chip | **COMPLETE** | 30-case sweep, on-die vs SerDes |
| System simulator (L6) | **COMPLETE** | 648x memory-energy result |
| Benchmark harness + reproducibility | **COMPLETE** | fingerprint + `--reproduce` |
| Independent audit | **COMPLETE** | 20 findings, 3 CRITICAL fixed |
| Analog accuracy at usable precision | **BLOCKED** | activation DAC word; needs 8b+ activations and a better device |
| Full transformer through the analog path | **NOT IMPLEMENTED** | largest remaining gap |
| FPGA prototype | **NOT IMPLEMENTED** | out of scope by instruction |
| ASIC | **NOT IMPLEMENTED** | out of scope |

---

## 17. FPGA Readiness

### Recommendation: **CONDITIONAL NO-GO**

Not "NO-GO" because the digital half of the architecture is well-defined, tested
and RTL-ready. Not "GO" because the analog half — the entire reason the project
exists — fails its accuracy bar, and an FPGA cannot test the analog path anyway.

**What an FPGA could prove, and it is worth doing:**

| question | provable on FPGA? |
|---|---|
| Digital CIM datapath correctness (tiling, int32 accumulation, integer requantisation) | **YES** — fully synthesizable, and our cycle model gives concrete latency targets |
| Controller, NoC, and multi-chip partitioning overheads | **YES** — the on-die vs SerDes crossover (4 vs 2 chips, §12) is directly measurable |
| KV cache management and paging under real timing | **YES** |
| NAUU atomic swap and rollback under real concurrency | **YES** |
| End-to-end digital system energy against our model | **YES, approximately** — FPGA energy is not ASIC energy, but the *relative* cost of control, memory and interconnect is checkable |
| **Analog crossbar accuracy, IR drop, device variation, converter energy** | **NO.** An FPGA has no analog crossbar. It can emulate the *math*, but the math is what we already simulate. |

**The blocking condition is therefore not an engineering detail — it is that the
project's central hypothesis lives in the part an FPGA cannot reach.**

**Conditions required before any FPGA work (all must be met):**

1. **Resolve the analog accuracy gap.** Demonstrate ≥30 dB SQNR at a layer shape
   a real model uses, with a *stated* format (8-bit activations and 8-bit weights
   appear necessary from §6.2). Or demonstrate, with a full-transformer
   perplexity measurement, that ~15 dB analog weights with digital activations is
   sufficient — this is the cheaper experiment and it is untested.
2. **Measure or bound NVM read energy per bit.** The 60x residency advantage rests
   on an assumed 2x SRAM. This is a device-characterisation task, not an FPGA task.
3. **Add a leakage and thermal model** to the system energy and re-run the
   comparison. At 169 W the ranking could change.
4. **Complete the hybrid end-to-end accuracy run** — one full transformer decode
   with analog FFN layers, perplexity compared to float64.
5. **Close the two open HIGH audit findings.**

**If condition 1 cannot be met, the honest recommendation becomes NO-GO for the
analog path**, and the project should pivot to what the data does support: an
**NVM-resident digital accelerator**, which captures 57–60x of the DRAM-elimination
benefit with none of the converter, accuracy or IR-drop risk. That is a far less
glamorous machine, and it is the one the numbers actually endorse.

---

## 18. Next Roadmap

### Phase 1 — Close the software gaps (4–6 weeks)
- **Analog accuracy:** test 8-bit activations / 4-bit weights / 8-bit ADC with
  digital activations, the configuration §6.2 suggests is closest to viable. Target
  ≥25 dB at K=768.
- **Full-transformer analog run:** one 4-layer model, FFN on the analog backend,
  perplexity vs float64. This is the experiment that decides the project.
- **Leakage model:** add static power at a stated density; re-run §13 and state
  whether the ranking changes.
- **NVM read-energy sensitivity:** sweep 2x–20x SRAM bit energy and publish the
  break-even multiple.
- **Exit criteria:** analog perplexity degradation quantified; energy ranking
  stated with leakage included; break-even NVM energy published.

### Phase 2 — RTL architecture (6–8 weeks)
- Freeze the digital datapath: tile geometry, accumulator width, requant format,
  SRAM banking, NoC topology. Our `norn/core/architecture.py` is the input.
- Write cycle-accurate RTL for the MAC array, requant unit and tile controller.
- Formal verification of the accumulator width and saturation behaviour against
  the §5.5 formula.
- **Exit criteria:** RTL passes the same differential tests as `norn/digital/`,
  bit-exact.

### Phase 3 — Digital FPGA prototype (8–12 weeks)
- Synthesize the digital path; target ≥100 MHz on a mid-range part.
- **Exit criteria:** bit-exact against the digital backend on 1000 random
  workloads; measured latency within 25% of the cycle model.

### Phase 4 — FPGA testing (4–6 weeks)
- Run the tiny transformer end-to-end on hardware.
- Measure control, memory and interconnect energy fractions and compare to §13.
- **Exit criteria:** measured digital energy split within a factor of 2 of the
  model; on-die vs SerDes crossover confirmed.

### Phase 5 — Physical analog CIM prototype (6–12 months)
- **This is the only way to test the central hypothesis.**
- Fabricate a 16×16 or 64×64 ReRAM crossbar test chip with integrated DAC/ADC.
- Measure: programmed conductance distribution, IR drop vs our model, drift over
  time, converter energy, and end-to-end SQNR at K=16/64/256.
- **Exit criteria:** measured SQNR ≥30 dB at K≥64, and measured converter energy
  within 3x of the Walden estimate. If either fails, the analog path is dead.

### Phase 6 — Hybrid hardware prototype (12–18 months)
- Integrate the analog test chip with the FPGA digital path.
- Full transformer decode with real analog FFN.
- **Exit criteria:** end-to-end perplexity within 5% of float64, and system energy
  measured (not estimated) and better than the NVM-resident digital baseline.

### Phase 7 — ASIC research (18+ months)
- Only after Phase 6 succeeds. Multi-chip, full-scale, with a real leakage and
  thermal budget.

### The decision point

**Phase 5 is where this project lives or dies.** Everything before it is
preparation and everything after it is scaling. A well-run Phase 5 that returns
"SQNR is 18 dB and cannot be improved" would be a *successful* experiment and
should end the analog programme.
