# FINAL ARCHITECTURE DECISION

**Date:** 2026-11-15
**Scope:** old K-8 (`~/norn_chip/norn`, `~/norn_chip/norn1`) versus current Norn (`~/norn`)
**Decision:** Architecture C — Reconciled Norn. **Conditional**, pending two software gates.

---

## 1. What must be kept from K-8

**Four things, in order of value:**

1. **Digital (exact) activations.** Measured in this audit at **+5.66 dB** (11.71 → 17.37 dB on a real FFN shape, current Norn backend). Larger than any converter improvement available. K-8's single best decision.

2. **Analog restricted to FFN.** Attention's softmax is exponentially sensitive to logit-tail error. Confirmed twice independently: K-8 by design, Norn by measurement (phase-2 finding D-1: a 49% logit-range clip from a requantiser default caused +32% PPL).

3. **Write-once ROM for base weights.** Eliminates drift, endurance limits, refresh and write energy. Norn's phase-2 audit found its ReRAM drift law is **dead code** — every accuracy number assumes a never-drifted array — and wiring it up can only reduce accuracy.

4. **Evaluation on real pretrained checkpoints.** K-8 measured Qwen2.5-0.5B/1.5B, SmolLM-135M, TinyLlama-1.1B on WikiText-2 with 100–1000 runs. Norn measured a 1M random-init model on Shakespeare. Only the former can answer "does this work on an LLM".

**Explicitly NOT kept from K-8:** the energy arithmetic, the fabricated `cim.json`, the RTL verification claims, the 128-tile scaling story, the abstract σ model, and the missing calibration.

---

## 2. What must be kept from current Norn

**Five things:**

1. **The nodal solver.** Validated against ngspice on 6,750 circuits: max residual 9.15e-14, KCL defect 0, column currents matching to 1.68e-16 A. This is the only independently validated analog component in either project.

2. **Physical device and periphery models.** IR drop, per-device variation, converter nonidealities, noise — all tied to physics rather than to an abstract knob.

3. **Correct per-MAC energy accounting.** `energy_breakdown_j()` divides by `rows × cols`. K-8's did not, producing a 92× error.

4. **The test discipline.** 1,520 tests, oracle isolation enforced by AST, SPICE cross-validation, provenance-labelled energy with `measured` blocked at runtime.

5. **The NAUU**, as an optional L1 mechanism — measured that cold swap costs 11× a full reprogram, so residency is what matters, and a small separate memory provides it.

**Explicitly NOT kept from Norn:** the 4-bit activation DAC, the all-layers-analog scope, the 1M random model as evidence, and the converter-per-column readout.

---

## 3. What must be discarded

| item | reason |
|---|---|
| K-8 `results/cim/` and `accuracy_comparison.csv` | **fabricated** — literals in a script, no computation |
| K-8's 4,233 fJ/MAC | **92× arithmetic error** — DAC/ADC summed per-MAC instead of per-row/column |
| K-8's 47× / 140× vs GPU | built on the above |
| K-8's "±0.03% RTL↔Python match" | tautology on one 8×4 vector; no PPL in RTL |
| K-8's SVA / CDC / formal claims | never executed |
| K-8's "128-tile production" | config says 8, synthesis used 2 |
| K-8's `k8_cim_macro_bb` as verification | never instantiated; ADC data is `0xABABAB…` |
| Norn's 4-bit analog activation DAC | caps accuracy at 11.7 dB |
| Norn's all-linear-analog scope | attention sensitivity |
| Norn's converter-per-column readout | 97% die area, 717 W bias at 16 chips |
| Both projects' assertion of readiness beyond a digital prototype | neither has physical design |

---

## 4. What must be reconsidered

1. **The 40 dB SQNR goal was arbitrary.** The measured requirement is **~20–25 dB with digital activations**. 40 dB is not needed for LLM quality; it was an engineering target that drove Norn toward 12-bit converters.

2. **The 100B target as a first product.** 100B INT4 needs 57.8 GB across 4–5 reticle-limited dies. A 7B or 13B first product would fit in 1–2 dies and validate the architecture at a fraction of the NRE.

3. **Whether base weights need to be updatable at all.** K-8's ROM forbids it. Norn's ReRAM allows it but pays drift. The evidence says: freeze the base, keep adapters resident in a small separate memory.

4. **Whether the analog array is worth its complexity.** After the corrected accounting, the array contributes **1.05–4.75×** over an NVM-resident digital machine — not the 18× the original documents claimed. The residency benefit alone (57–60×) does not require an analog array.

---

## 5. The final architecture

**Reconciled Norn:** mask-ROM FFN weights multiplied in an analog crossbar fed by **digital activations**, read through a **shared ADC bank**, with attention, norms and everything else on a digital die, and 256 MB–1 GB of resident ReRAM/MRAM for LoRA adapters.

Full specification in `10_RECOMMENDED_ARCHITECTURE.md`.

---

## 6. How much memory

| precision | raw | with ECC + metadata |
|---|---|---|
| FP16 | 200.0 GB | 231.0 GB |
| INT8 | 100.0 GB | 115.5 GB |
| **INT4** | **50.0 GB** | **57.8 GB** |
| INT3 | 37.5 GB | 43.3 GB |

INT4 is the only precision where 100B is plausible. Higher precision costs memory for accuracy the analog array cannot deliver anyway (measured ceiling ~22 dB ≈ 4 effective bits).

---

## 7. How base weights should be stored

**Mask-programmed ROM, INT4, 4F²–6F² cells, across 4–5 reticle-limited dies** at 28 nm (or fewer at an advanced node, at prohibitive NRE).

Rationale: no drift, no endurance limit, no refresh, no write energy, highest density. The base model is by definition frozen at deployment; this is not a constraint, it is the use case.

---

## 8. How updates should be stored

**Small resident ReRAM/MRAM, 256 MB–1 GB, holding LoRA deltas applied as a digital residual.**

Sizing check: rank-8 LoRA over all linear layers of a 100B model is roughly 52 MB; rank-16 about 104 MB; 256 MB covers several adapters comfortably.

Rationale: phase 2 measured that **cold** adapter swap from DRAM costs **11× more than reprogramming the whole array**, while a **resident** swap is a pointer flip. So the value comes from residency, which a small dedicated memory provides without touching the base array.

---

## 9. Which computation should be analog

**FFN `gate`, `up`, `down` matvecs only.**

Measured justification: at K=384 with 4-bit weights and exact activations, the analog path gives **17.4 dB** (22.4 dB at 8-bit weights). That is the configuration that produces K-8's +7–14% PPL result.

---

## 10. Which computation should be digital

**Everything else**, and this is not a compromise — it is correct engineering:

| operation | why digital |
|---|---|
| attention q/k/v/o projections | numerically sensitive |
| QKᵀ, AV | softmax amplifies logit error |
| softmax | exponentially sensitive to tail |
| RMSNorm, LayerNorm | requires precise reduction |
| RoPE | positional precision matters |
| residual adds | error accumulation |
| LM head | logit tail determines sampling (D-1) |
| sampling | must be exact |
| KV cache | addressed, not multiplied |
| LoRA residual | small matrices, latency-critical |

---

## 11. Realistic first hardware prototype

**Not 100B. A single 128×256 tile.**

Contents:
- one ROM macro (characterised, not a placeholder LEF);
- row drivers with multi-bit digital input;
- one shared ADC bank (1:32), 8-bit;
- digital reference path for comparison;
- test structures for σ and IR drop.

Fabrication: MPW shuttle on a mature node (28 nm or 65 nm).

Purpose: **measure SQNR, converter energy, IR drop and device σ on real silicon.** Everything else in this document is an extrapolation until this exists.

Cost order: a few hundred thousand dollars for an MPW slot, versus tens of millions for a full 100B mask set. **This is the correct first spend.**

---

## 12. Evidence needed before FPGA

**Only the digital half needs FPGA, and it is nearly ready.**

An FPGA cannot test an analog crossbar — it has no ReRAM, no device variation, no converter energy, no IR drop in a resistive mesh. What it *can* do:

| requirement | acceptance |
|---|---|
| bit-exactness vs software model | 1000 random workloads match `simulator/digital` exactly |
| latency model accuracy | measured within 25% of the cycle model |
| on-die vs SerDes crossover | confirm the measured 4-vs-2-chip result |
| KV paging under real timing | no change in output tokens |
| NAUU atomic swap | concurrent readers never see a partial adapter |

All of these are already specified and testable. **Digital FPGA: GO.**

---

## 13. Evidence needed before ASIC

Five gates, in order. **All five must pass.**

1. **Accuracy on a real model.** Qwen-2.5-0.5B through Norn's backend with digital activations. Acceptance: PPL ratio ≤1.15 at ≥17 dB.
2. **Shared-ADC latency budget.** Acceptance: 7B at ≥10 tok/s with 1:32 sharing.
3. **Energy at the working precision.** Acceptance: hybrid beats NVM-resident digital by ≥1.5× at batch 1 across the leakage band.
4. **Real device characterisation.** Acceptance: measured σ gives ≥17 dB at K≥128; converter energy within 3× Walden.
5. **Tile prototype.** Acceptance: measured MVM within the modelled error of the digital reference.

Gates 1–3 are software and can be closed in days. Gates 4–5 need silicon.

**Do not proceed to a 100B mask set until gates 1–5 pass.** A 100B mask is a one-off expense that cannot be revised.

---

## 14. The three highest-priority experiments

### 1. Accuracy on a real pretrained model (software, days)
Run Qwen-2.5-0.5B with FFN weights through Norn's analog backend, **exact digital activations**, and compare PPL on WikiText-2 against the FP32 baseline. Same tokenizer, same sequences, same seed.

*Why first:* it is the only experiment that can invalidate the entire architecture, and it costs days.

*Expected:* 17–22 dB SQNR → 1.07–1.15 PPL ratio. If it comes out above 1.20, the project should stop.

### 2. Shared-ADC latency budget (software, days)
Model the full read path — row driver → settle → shared ADC → accumulate — at 7B and 100B, with 1:16/1:32/1:64 sharing, at a stated clock and conversion time. Compute tokens/second.

*Why second:* the converter bank is 97% of die area and 156 W of bias without sharing. This is the only lever that makes it viable, and nobody has checked whether the latency is acceptable.

### 3. Energy at the working precision (software, days)
Re-run the 100B energy model at the SQNR that actually passes gate 1, with leakage, converter static power, KV reads and a **fair NVM-resident digital control**.

*Why third:* every energy figure produced so far is at a configuration that fails the accuracy bar. This is the first honest energy comparison.

---

## 15. Verdicts

| area | verdict | justification |
|---|---|---|
| **Analog CIM accuracy** | **CONDITIONAL GO** | 17.4–22.4 dB measured with digital activations; gate 1 decides |
| **Real LLM quality** | **INCONCLUSIVE** | no pretrained model has been run through this configuration |
| **Analog CIM energy advantage** | **CONDITIONAL GO** | 1.05–4.75× over NVM-resident digital, 40–60× over DRAM, **conditional on converter sharing and power gating** |
| **Hybrid CIM** | **GO for FFN-only** | measured twice; attention must stay digital |
| **Digital FPGA** | **GO** | digital half is specified, tested and ready for RTL |
| **Physical chip (100B)** | **NO-GO** | 4–5 dies, 156 W bias without sharing, no device data, no gate passed |
| **Physical chip (single tile)** | **GO after gates 1–3** | the correct first spend |

---

## 16. The single most important sentence

**K-8 was architecturally right and evidentially broken; Norn is evidentially strong and architecturally wrong; the correct project is K-8's architecture implemented with Norn's methods — and it has not yet been built.**
