# Phase 2 — FPGA and Silicon Readiness

**Author: coordinator. Two separate verdicts, because the two halves of Norn have
completely different readiness.**

---

## 1. Why two verdicts

Norn is a hybrid. Its digital half is an ordinary fixed-point accelerator; its
analog half is a novel device with an unproven accuracy ceiling. An FPGA can verify
the first and **cannot touch the second** — an FPGA has no ReRAM crossbar, no
conductance variation, no IR drop in a resistive mesh, no analog converter energy.

Collapsing these into one "ready/not ready" answer would be the single most
misleading thing this report could do.

| | Level A: digital RTL | Level B: full hybrid |
|---|---|---|
| **Verdict** | **GO** | **NO-GO** |

---

## 2. Level A — Digital RTL readiness: **GO**

### 2.1 What is ready

| item | evidence |
|---|---|
| Fixed-point arithmetic | INT4/INT8 MAC, exact int32 accumulation, saturating add — verified against an independent int64 oracle and against the SPICE-validated analog path for shared conventions |
| Accumulator width | `acc_bits ≥ (a+w−2) + ceil(log₂K) + 1` derived and exhaustively checked on small cases; int32 verified sufficient at K=4096 INT8 with 5 bits margin |
| Requantisation | Jacob et al. integer-multiplier form implemented and measured against float requant; error bounded and pinned by test |
| Tiling / dataflow | (K,N) tiling with the PyTorch orientation, edge-tile handling, padding waste measured; one transpose helper, no hand-rolled transposes |
| Memory model | SRAM banking, DRAM access, byte-accurate traces, energy per event |
| Scheduler | Cycle-level plan with PE count, pipeline depth, double buffering; the double-counting bug found in phase 2 (pipeline depth added twice) is fixed and pinned |
| NAUU | LoRA adapter load/validate/atomic-commit/rollback; fingerprinting; concurrent-reader test; measured −7.6% perplexity from a 156 KB adapter |
| Controller / NoC | Tensor/layer/batch partitioning; on-die vs SerDes crossover measured (4 chips vs 2) |
| Interfaces | `norn/core/contracts.py` frozen and enforced; `ComputeBackend` protocol implemented by 4 backends with conformance tests |
| Testbenches | 1500+ tests including differential, adversarial, stress and regression suites; a reproducible harness with environment fingerprinting |
| Determinism | Named RNG streams; `derive()` for idempotency; same seed → bit-identical |

**Measured accuracy that RTL must reproduce:** INT8 35.5 dB SQNR, INT4 14.9 dB
against float64, cosine 0.9999 / 0.984 respectively.

### 2.2 What an FPGA would prove

1. That the datapath is bit-exact against the software model on 1000 random
   workloads (the reference model exists and is independent).
2. The real cost of control, memory addressing and interconnect — the parts the
   cycle model guesses at.
3. The on-die-vs-SerDes crossover, which the model puts at 4 vs 2 chips. This is a
   concrete, falsifiable prediction.
4. That KV-cache paging and NAUU atomic swap work under real timing and real
   concurrency.
5. Relative energy of control vs datapath, which the Horowitz table estimates but
   cannot resolve for a specific implementation.

### 2.3 What blocks GO from becoming "ship it"

Two open items, neither architectural:

* **D-1**: the digital backend's `output_sigma=6.0` default clips the LM-head logit
  tail, inflating perplexity by 32% at a 64-token context. The fix is a
  configuration change (wider bound at the final projection), but RTL must
  implement a per-layer output range, not one global constant.
* The scheduler's cycle model has been validated only against itself. An FPGA run
  must be compared to it, and phase 3 acceptance is "measured latency within 25%
  of the model".

### 2.4 Why GO and not CONDITIONAL GO

The digital architecture needs no design change to be implemented in RTL. Its
interfaces are frozen, its arithmetic is verified, its accuracy is known, and its
open issues are configuration-level. The usual reason for a conditional verdict —
"we might have to change the architecture" — does not apply here.

---

## 3. Level B — Full hybrid: **NO-GO**

### 3.1 The blocking measurements, in order of severity

**B-1. Analog accuracy is 7.5–19.5 dB against a 40 dB requirement. NO-GO on its own.**

Measured on the real trained model through the real nodal solver, 28 layers:
median **15.1 dB**, worst **7.5 dB** (`h2.down`, K=384). The 40 dB target requires
8-bit weights, 12-bit activations, a 12-bit ADC and ≥256 device levels
*simultaneously* (best measured: 42.7 dB at 1024 levels). There is no configuration
within plausible hardware that reaches 40 dB.

| configuration | SQNR | plausible? |
|---|---|---|
| shipped (4b/4b/6b/32) | 12.4 dB | yes, but unusable |
| 8b/8b/8b/255 | ~30 dB | maybe |
| 8b/10b/10b/255 | ~35 dB | expensive |
| 8b/12b/12b/1023 | 42.7 dB | no — 12-bit ADC × 204,800 converters |

**Best realistic ceiling: 25–30 dB.** At 15 dB the measured correlated perplexity
degradation is **+67%**; extrapolating, 25–30 dB would be roughly +4–10%. Still too
much for a production model.

**B-2. The converter bank is not buildable as specified. NO-GO on its own.**

204,800 converters per chip, **97.1% of die area**, and **10.24 W of static bias
per chip** (50 µW each) — **716.8 W for a 16-chip system, independent of leakage
density.** No power-gating duty cycle helps, because the converters must be biased
to be usable.

Phase 2 also showed this is **schedulable**: a shared bank at 1 converter per 64
columns cuts area and static power 64× for 64× read latency, at *identical* dynamic
energy per MAC. So the problem is solvable — but the solution costs latency that
the current model has not evaluated against a real workload.

**B-3. The energy advantage is 1.05–4.75×, not 2–18×, and the baseline was wrong.**

Phase 1's hybrid energy was understated by 1.6× (125M), 5.7× (1.3B) and 8.5× (7B)
because the digital branch was charged for one layer instead of all layers. Three
of twelve verdicts flip. Corrected, the crossbar's contribution over an
NVM-resident digital machine is **1.05–4.75×**, and the phase-1 claim that the
crossbar *loses* at high batch was an artefact of comparing two different dataflow
conventions (defect B3).

**B-4. Leakage requires 97% power gating for the batch-1 product case.**

Under compute exposure the hybrid has 100–1,900× latency headroom and survives
easily. Under *service* exposure (batch-1, 1 token/s, ungated) it loses by 34× at
the nominal 0.05 W/mm², and reaches parity only if powered less than 2.9% of the
time. That is achievable but must be a stated requirement.

**B-5. The nonlinear device model has never been validated.**

`solve_nodal` operates on the linear programmed conductance. The ReRAM nonlinearity,
drift and endurance are modelling assumptions that are not exercised by the solver
and have never been compared with a measured device.

### 3.2 What an FPGA cannot settle — the decisive point

| question | FPGA | physical silicon |
|---|---|---|
| Is the analog SQNR actually 15 dB, or better/worse? | **no** | yes |
| Does IR drop match the model? | **already answered by SPICE** — it does match the *model* | yes, against real wires |
| What is real device variation and drift? | **no** | yes |
| What is real ADC/DAC energy? | **no** | yes |
| Does 25 dB analog preserve model quality? | **no** — this needs a model run on real analog hardware, or a much cheaper software experiment (§4) | yes |
| Is the converter bank area/power real? | **no** | yes |

An FPGA can emulate the *mathematics* of the crossbar — but the mathematics is
already simulated and SPICE-validated. What is unknown is the physics, and an FPGA
has none.

### 3.3 Why NO-GO rather than CONDITIONAL GO

A conditional verdict implies "proceed if these tests pass". Here the primary
blocker (B-1) is a **measured** result at the current operating point, not a
missing test. Proceeding to a hybrid hardware prototype now would spend silicon
budget on an architecture whose central premise — that this accuracy is
sufficient — is already known to be false at the shipped configuration.

The right next move is not an FPGA, and not a tape-out. It is §4.

---

## 4. The cheapest experiment that could change the verdict

**Run the transformer with 4-bit analog *weights* and exact digital activations.**

Every measurement in phase 2 put a 4-bit DAC on the activations, and the
activation word is the dominant loss mechanism for wide layers. But the
architecture does not require analog activations to get the residency benefit: the
weight-stationary property comes from the conductance, not from the DAC. If the
activation path is digital (a higher-precision row driver, or the multiply done
post-conversion), the crest-factor penalty disappears.

This is a **software experiment**, costs hours not silicon, and would answer: *does
the analog error that actually matters fit in the budget?* The DAC study suggests
4-bit weights with 8-bit activations is worth ~+2.5 dB at K=64 and ~+2.1 dB at
K=256 — not enough alone, but it moves the operating point into the range where
25–30 dB is plausible with 8-bit devices.

Only after that should anyone consider a test chip.

---

## 5. Recommended sequence

| step | what | cost | decides |
|---|---|---|---|
| 1 | **Digital FPGA prototype** | 8–12 weeks | Level A: bit-exactness, real control/memory cost, 4-vs-2 chip crossover |
| 2 | **4-bit-weight / digital-activation experiment** | hours, software | whether the accuracy gap is a DAC problem or a fundamental one |
| 3 | **Device characterisation on a test structure** | needs a foundry partner | real σ, drift, endurance, NVM read energy |
| 4 | **Analog test chip: 16×16 and 64×64** | 6–12 months | real SQNR at K=16/64/256; real converter energy |
| 5 | **Hybrid prototype** | only if step 4 meets ≥30 dB | end-to-end perplexity on real analog |

**Phase 4 of this list is where the project lives or dies**, and it is the only
place the central question can be answered.

---

## 6. Summary verdict

```
Digital FPGA prototyping                     GO
  Rationale: architecture frozen, arithmetic verified, accuracy known,
             interfaces enforced, open issues are configuration-level.

Analog physical prototype                    NO-GO
  Rationale: measured 7.5-19.5 dB against a 40 dB target, and no plausible
             converter/device configuration reaches it; converter bank is
             97% of die area and 717 W of unavoidable bias power.

Complete hybrid Norn architecture            NO-GO
  Rationale: inherits both blockers above. The energy case that survives
             (10-60x from NVM residency) does not require the analog array,
             and the arrays's own contribution is 1.05-4.75x after the
             phase-2 baseline correction.
```

**One sentence:** build the digital FPGA, because that half is ready and worth
having; do not build the analog silicon yet, because the accuracy measurement says
it cannot work as specified, and there is a cheap software experiment that should
be run before any silicon budget is committed.
