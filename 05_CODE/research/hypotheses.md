# Norn Hypotheses — falsifiable statements and the experiments that decide them

**Status of this document:** the thresholds and experiment assignments are set;
the "current verdict" column is filled only where `experiments/a1/raw_data/roofline.json`
actually speaks. Everything measured in this file is a **cost model**, not silicon.

**Reading the verdict column.** `UNTESTED` means nobody has run the deciding
experiment. `cost-model only, not measured` means a number exists but it comes from
the arithmetic in `norn/core/energy.py` and `norn/core/architecture.py` applied to a
shape — it is an *estimate*, has never been checked against a device, and must not be
quoted as a result about hardware.

All numbers below are traceable to `experiments/a1/raw_data/roofline.json`; the
section "Evidence file" names the file that will hold the real evidence later.

---

## H1 — Analog CIM wins for FFN MATVECs

**Falsifiable statement.** At a batch size of 1, for a ≥1.3B-parameter decoder-only
transformer at 4-bit weights, running the three FFN projections on a ReRAM crossbar
uses strictly less energy per token than running the same projections with the weights
resident in on-chip NVM and read out digitally.

**Pass threshold.** `E(norn-hybrid) / E(nvm-resident-digital) < 0.9` at batch 1 for
the 1.3B and 7B presets — i.e. the crossbar must beat *weight residency alone* by
more than the 10% noise floor of the estimate, not merely beat DRAM.

**Fail threshold.** Ratio ≥ 1.0 at batch 1 means the analog MATVEC has no energy
case at all: the residency benefit is doing all the work.

**Deciding experiment.** `experiments/a1/run_roofline.py`, rows with
`arch == "norn-hybrid"` vs `arch == "nvm-resident-digital"`, batch 1. This is the
control that isolates the crossbar from weight residency — without it, a win over
DRAM is attributed to the crossbar by mistake.
**Evidence file.** `experiments/a1/raw_data/roofline.json` (this run), then
`experiments/a3/raw_data/` for the electrically-solved version.

**Current verdict — cost-model only, not measured: HOLDS at batch 1, FAILS at batch ≥32.**

| preset | batch | Norn J/token | NVM-resident digital J/token | crossbar gain |
|---|---|---|---|---|
| llama-1.3b | 1 | 3.275e-04 | 2.096e-03 | **6.40x** |
| llama-1.3b | 8 | 2.620e-03 | 4.827e-03 | 1.84x |
| llama-1.3b | 32 | 1.048e-02 | 1.419e-02 | 1.35x |
| llama-1.3b | 128 | 4.192e-02 | 5.166e-02 | 1.23x |
| llama-7b | 1 | 5.933e-04 | 1.042e-02 | **17.56x** |
| llama-7b | 8 | 4.746e-03 | 1.999e-02 | 4.21x |
| llama-7b | 32 | 1.899e-02 | 5.282e-02 | 2.78x |
| llama-7b | 128 | 7.594e-02 | 1.841e-01 | 2.42x |
| gpt2-125m | 1 | 9.793e-05 | 2.078e-04 | 2.12x |
| gpt2-125m | 8 | 7.834e-04 | 5.813e-04 | **0.74x** |
| gpt2-125m | 32 | 3.134e-03 | 1.862e-03 | **0.59x** |
| gpt2-125m | 128 | 1.253e-02 | 6.985e-03 | **0.56x** |
| tiny-20m | 1 | 1.105e-05 | 3.488e-05 | 3.16x |
| tiny-20m | 8 | 8.838e-05 | 1.024e-04 | 1.16x |
| tiny-20m | 32 | 3.535e-04 | 3.338e-04 | **0.94x** |
| tiny-20m | 128 | 1.414e-03 | 1.260e-03 | **0.89x** |

The model says the crossbar wins only where the workload is weight-bound *and* the
model is large enough that the fixed per-MATVEC conversion cost amortises. For the
125M model at batch ≥8 the digital NVM read is cheaper than the crossbar at every
point. **This is the most important single result in the study and it cuts against
the project's premise for small models and batched serving.**

---

## H2 — Attention stays digital

**Falsifiable statement.** Moving the four attention projections and the LM head from
digital arithmetic into the analog crossbar does not reduce system energy per token.

**Pass threshold (hypothesis holds).** `E(norn-hybrid-full-analog) / E(norn-hybrid)
>= 1.0` at every (preset, batch) point: i.e. keeping attention digital is never worse.

**Fail threshold.** Any point where the full-analog variant is more than 10% cheaper,
which would mean the "attention must stay digital" partition is wrong and should be
revisited.

**Deciding experiment.** Same script, rows `arch == "norn-hybrid-full-analog"` vs
`arch == "norn-hybrid"`.

**Current verdict — cost-model only, not measured: HOLDS. Full-analog is always
cheaper on energy, which is the opposite of what this hypothesis as written claims.**

| preset | batch | hybrid J/token | full-analog J/token | full-analog / hybrid |
|---|---|---|---|---|
| llama-7b | 1 | 5.933e-04 | 3.644e-04 | **0.61x** |
| llama-7b | 128 | 7.594e-02 | 3.740e-02 | **0.49x** |
| llama-1.3b | 1 | 3.275e-04 | 2.163e-04 | **0.66x** |
| gpt2-125m | 1 | 9.793e-05 | 4.122e-05 | **0.42x** |

**Honest reading.** The cost model says the *energy* case for keeping attention
digital is weak — the crossbar is simply a cheaper way to multiply than an INT4 MAC
plus an NVM read. The case for keeping attention digital is therefore **not energy**;
it is (i) accuracy, because softmax is exquisitely sensitive to projection error and
attention errors compound through the KV cache, and (ii) the write/endurance cost of
storing per-request-varying weights. Neither is modelled here. H2 as an *energy*
hypothesis is falsified by this run; it survives only as an accuracy hypothesis, which
is H3/A3's job. This must not be quietly dropped from the report.

---

## H3 — The hybrid beats all-digital, system-wide

**Falsifiable statement.** For the 7B preset at batch 1, whole-system energy per token
for the hybrid is at least 2x lower than the best pure-digital alternative that fits
the same model.

**Pass threshold.** `E(best digital) / E(norn-hybrid) >= 2.0`, where "best digital" is
`min(dram-fed-digital-hbm3, nvm-resident-digital, sram-resident-digital where feasible)`.
The 2x figure is the bar from `docs/project_vision.md` §Q2: below 2x the risk premium
of an unproven process is not worth paying.

**Fail threshold.** Ratio < 2.0.

**Deciding experiment.** `run_roofline.py`, all `arch` rows, plus the full-system
integration in `tests/integration/` once A2/A3/A4 land.

**Current verdict — cost-model only, not measured: HOLDS only for the 7B preset. FAILS
for 1.3B at batch ≥8 and for 125M at batch ≥8.**

"Best digital" is the *minimum* over all three digital rows at each point, which is
almost always `nvm-resident-digital` (weight residency without the analog tax), not
the DRAM machine. This is the fair comparison and it is much less flattering than the
DRAM-only number:

| preset | batch | best digital J/token | which row | Norn J/token | ratio | ≥2x? |
|---|---|---|---|---|---|---|
| llama-7b | 1 | 1.042e-02 | nvm-resident-digital | 5.933e-04 | **17.56x** | yes |
| llama-7b | 8 | 1.999e-02 | nvm-resident-digital | 4.746e-03 | 4.21x | yes |
| llama-7b | 32 | 5.282e-02 | nvm-resident-digital | 1.899e-02 | 2.78x | yes |
| llama-7b | 128 | 1.841e-01 | nvm-resident-digital | 7.594e-02 | 2.42x | yes |
| llama-1.3b | 1 | 2.096e-03 | nvm-resident-digital | 3.275e-04 | **6.40x** | yes |
| llama-1.3b | 8 | 4.827e-03 | nvm-resident-digital | 2.620e-03 | 1.84x | **no** |
| llama-1.3b | 32 | 1.419e-02 | nvm-resident-digital | 1.048e-02 | 1.35x | **no** |
| llama-1.3b | 128 | 5.166e-02 | nvm-resident-digital | 4.192e-02 | 1.23x | **no** |
| gpt2-125m | 1 | 1.306e-04 | sram-resident | 9.793e-05 | 1.33x | **no** |
| gpt2-125m | 8 | 5.041e-04 | sram-resident | 7.834e-04 | **0.64x** | **no** |
| gpt2-125m | 128 | 6.908e-03 | sram-resident | 1.253e-02 | **0.55x** | **no** |
| tiny-20m | 1 | 2.226e-05 | sram-resident | 1.105e-05 | 2.01x | marginal |
| tiny-20m | 128 | 1.247e-03 | sram-resident | 1.414e-03 | **0.88x** | **no** |

Against the DRAM-fed machine alone (the comparison the project vision frames) the
ratios are much larger — 250.8x at 7B/batch 1 even with an aggressive 5 pJ/bit HBM3
assumption. But that comparison is not the one that decides the project, because
putting the weights in SRAM or NVM is a *cheaper* fix than putting them in a crossbar
whenever the model fits. **The ≥2x bar is met only by the 7B preset; it is missed at
every batch for 125M and from batch 8 onward for 1.3B.**

**And it decays with context.** The baseline `seq_len = 2048` is generous to Norn.
Sweeping it (`roofline.json` → `seq_sweep`) shows the crossbar gain over NVM-digital
falling monotonically as the KV cache read grows:

| seq_len | 125M | 1.3B | 7B |
|---|---|---|---|
| 256 | 2.58x | 10.67x | 23.97x |
| 2048 | 2.12x | 6.40x | 17.56x |
| 8192 | 1.56x | 3.15x | 9.47x |
| 16384 | 1.34x | 2.19x | 6.13x |

At seq 16384 the 1.3B preset's KV read is 67.8% of its per-token energy and the
workload is KV-bound. H3's 2x bar survives only to ~8k context for 1.3B and ~32k
(extrapolated, unmeasured) for 7B.

---

## H4 — ROM-CIM (weights in NVM) removes the weight-movement cost

**Falsifiable statement.** With all weights resident in NVM and read out digitally,
the weight-movement energy per token is at least 10x lower than streaming the same
weights from DRAM, at every preset and batch size.

**Pass threshold.** `E_weight_read(NVM) <= 0.1 * E_weight_read(DRAM)` for the 4-bit
weight payload at the same bit rate.

**Fail threshold.** Ratio > 0.1 — residency alone would not be worth the process cost.

**Deciding experiment.** `run_roofline.py`: the `dram` component of
`dram-fed-digital` versus the `lora_memory` component of `nvm-resident-digital`.
Then measured on silicon in `experiments/a3/`, since NVM read energy is the one number
no model here can settle.

**Current verdict — cost-model only, not measured: HOLDS per-bit, but that is entirely
an assumption, and the more useful statement is about per-token traffic.**

Per-bit comparison of the three assumed read costs:

| path | J/bit | pJ/bit | source |
|---|---|---|---|
| NVM digital readout (A10) | 3.125e-13 | **0.3125** | 2 × SRAM bit energy, **an assumption with no published basis** |
| DRAM, Horowitz 2014 (A9) | 2.0e-11 | 20.0 | ISSCC 2014, 45 nm |
| HBM3, aggressive (A9) | 5.0e-12 | 5.0 | modern PHY, order of magnitude |

So the NVM read is **64x cheaper per bit than Horowitz DRAM** and **16x cheaper than
HBM3** — it passes the 10x threshold on either baseline. But that is a statement about
`NVM_READ_J_PER_BIT`, a constant with no published support (A10 is labelled the weakest
assumption in the study). If a real sense-amp readout costs 10 pJ/bit rather than
0.31 pJ/bit, the per-bit ratio against DRAM collapses to 2x and against HBM3 it
*inverts*.

The robust part of H4 is not the per-bit cost but the **traffic**: DRAM traffic is
re-read every token (`weight_bytes` per token, 3.62 GB for the 7B preset), whereas NVM
contents are physically reused. That traffic argument holds regardless of the per-bit
constant, and it is worth 4-5 orders of magnitude. So:

- **Per-token traffic removed: certainly yes** (it is a structural property, not an
  assumption).
- **Net energy win: conditional on a device measurement that does not exist in this
  repo.** Marked accordingly.

The `seq_sweep` result in `roofline.json` sharpens this: as context grows the KV read
comes to dominate, and at seq 16384 the 1.3B hybrid spends 67.8% of its energy on the
KV cache. At that point residency of *weights* is not the binding term at all, and H4's
benefit — while real — is no longer the thing that sets the energy.

---

## H5 — NAUU avoids full reprogramming of the array

**Falsifiable statement.** For a LoRA adapter with rank r=8 applied to all linear
layers of the 7B preset, updating the model by writing an adapter into a separate
memory costs less than 1% of the energy and 1% of the time of reprogramming the base
crossbar.

**Pass threshold.** `E(adapter write + adapter apply) / E(full array reprogram) < 0.01`
and adapter bytes < 1% of base weight bytes.

**Fail threshold.** Ratio ≥ 0.01, or adapter bytes ≥ 1% of base weight bytes.

**Deciding experiment.** `experiments/a4/` NAUU run: adapter byte count from
`norn/adaptive_update/nauu.py`, write energy from the device model in
`experiments/a3/`, and base reprogram energy for the same array. The A1 cost model has
no write-energy model, so it **cannot** speak to this.

**Current verdict — UNTESTED.** Not in scope for this run. A1's contribution is the
adapter *size* arithmetic, which is a necessary precondition and is favourable: a rank-8
LoRA on the 7B preset's linear layers is
`2*8*(sum of in+out features) * bits/8` bytes, which is ~0.02% of the base weights at
4 bits. So the byte-budget half of the threshold is expected to pass easily; the
energy half needs the device data.

---

## H6 — Multi-chip scaling is efficient

**Falsifiable statement.** Distributing the 7B preset over multiple chips costs less
than 5% extra energy per token relative to a single hypothetical chip with the same
total array, and scales throughput at least 0.85x linearly in chip count.

**Pass threshold.** Inter-chip overhead ≤ 5% of total energy per token; throughput
efficiency ≥ 0.85 at 16 chips.

**Fail threshold.** Overhead > 5% or efficiency < 0.85.

**Deciding experiment.** `simulator/system/` and `norn/interconnect/noc.py` sweeps in
`experiments/a4/`; the A1 script already charges a SerDes term for the activation
broadcast, which is the necessary first-order check.

**Current verdict — cost-model only, not measured: SerDes is 14.1% of the 7B hybrid
energy at batch 1 — ABOVE the 5% threshold, so H6 fails on this model as configured.**

From `roofline.json`, `llama-7b`, batch 1, `arch == "norn-hybrid"`:

| component | J/token | share |
|---|---|---|
| digital_sram (KV + digital weight readout) | 3.002e-04 | 50.6% |
| digital_mac | 1.136e-04 | 19.1% |
| **serdes (activation broadcast)** | **8.389e-05** | **14.1%** |
| controller (fp32 non-linear) | 3.791e-05 | 6.4% |
| adc | 3.523e-05 | 5.9% |
| crossbar | 1.459e-05 | 2.5% |
| tia | 7.054e-06 | 1.2% |
| dac | 8.808e-07 | 0.1% |
| **total** | **5.933e-04** | |

The SerDes term is charged at 5 pJ/bit (Horowitz) for a per-layer activation
broadcast across a 70-chip mesh. It exceeds the 5% bar because the hybrid spreads a
single token across 70 chips while sending only one token's worth of activation —
the classic fine-grained-partitioning problem: at batch 1 there is no traffic to
amortise the link cost. **H6 therefore fails at batch 1 and improves with batch**,
which is the opposite of H3's direction. That tension (bigger batch helps scaling,
hurts the crossbar's energy advantage) is the central design conflict this study
found and is recorded in `docs/limitations.md` L6.

---

## Summary

| id | hypothesis | verdict from this run | would be settled by |
|---|---|---|---|
| H1 | analog CIM wins FFN MATVEC | cost-model only, not measured: **holds at batch 1 (6.4x/17.6x), fails at batch ≥32 for 125M** | `experiments/a3/` electrical solve + `experiments/a2/` digital |
| H2 | attention stays digital | cost-model only, not measured: **falsified on energy** (full-analog 0.42-0.66x); survives only as an accuracy claim | accuracy study in `experiments/a4/`, not energy |
| H3 | hybrid beats all-digital ≥2x | cost-model only, not measured: **holds for 7B only; fails for 1.3B at batch ≥8 and 125M everywhere (vs best digital = NVM-resident)** | `benchmarks/energy/` whole-system |
| H4 | ROM-CIM removes weight movement | cost-model only, not measured: **per-token traffic removal holds structurally; the net energy win depends on an unmeasured NVM read energy (A10)** | `experiments/a3/` device characterisation |
| H5 | NAUU avoids reprogramming | **UNTESTED** | `experiments/a4/` NAUU |
| H6 | multi-chip scales efficiently | cost-model only, not measured: **fails at batch 1 (SerDes 14.1% > 5%)** | `experiments/a4/` interconnect |
