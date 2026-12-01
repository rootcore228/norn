# Norn — Research Hypotheses and their Verdicts

> Companion to `docs/project_vision.md` §4. Each hypothesis is stated so that it can
> be **refuted**, with a numeric bar and the file that holds the evidence. A
> hypothesis that cannot fail is not a hypothesis.
>
> Status vocabulary: `SUPPORTED` / `PARTIAL` / `REFUTED` / `UNTESTED` / `BLOCKED`.
> Where only a cost model has spoken, the verdict says `COST-MODEL ONLY` — that is
> weaker than a simulation result and must not be quoted as one.

---

## H1 — Analog CIM can perform FFN/MLP matrix products accurately and cheaply enough to matter.

| | |
|---|---|
| **Claim** | An analog crossbar can execute a transformer FFN layer at ≥40 dB SQNR (≈6.5 effective bits) with system energy per MAC below a same-precision digital INT8 MAC. |
| **Bar** | SQNR ≥ 40 dB **and** E/MAC ≤ 100 fJ at the tile size used. |
| **Decided by** | `experiments/a3/` crossbar sweep; `experiments/a1/raw_data/roofline.json` for the energy half. |
| **Refuted if** | SQNR < 40 dB at any tile size that meets the energy bar, i.e. the accuracy and energy operating points do not intersect. |
| **Verdict** | **PARTIAL — COST-MODEL ONLY for energy; accuracy BLOCKED then in repair.** |
| Energy half: at 512×512 with a 6-bit ADC the converter floor is 15.6 fJ/MAC, ~10x better than a 160 fJ INT4 digital MAC. At 32×32 with an 8-bit ADC it is 1000 fJ/MAC, a 6x loss. So the energy claim is conditional on tall tiles and low-resolution converters. |
| Accuracy half: the analog backend had a **critical composition bug** (Finding P-001: per-tile read calibration applied to partial sums, so every layer with K > 16 rows returned numerically meaningless output). Until that is fixed and re-measured, no accuracy claim can be made. |

## H2 — Digital CIM can efficiently execute attention and the rest of the Transformer.

| | |
|---|---|
| **Claim** | The non-FFN part of a decoder step (attention projections, QK^T, AV, softmax, norms, LM head) is cheap enough in the digital domain that leaving it digital does not forfeit the analog advantage. |
| **Bar** | Digital share of system energy ≤ 50% for a model ≥1B params at batch 1. |
| **Decided by** | `experiments/a1/raw_data/roofline.json` (`analog_frac` per row). |
| **Refuted if** | The digital branch dominates so completely that the crossbar's contribution is negligible. |
| **Verdict** | **SUPPORTED as a necessity, REFUTED as an energy argument.** |
| The digital branch is 90.3% of system energy at 7B and 97.4% at 1.3B, batch 1. So attention *must* stay digital for accuracy reasons, and it correctly does — but the claim "leaving it digital does not forfeit the advantage" is false: the digital branch *is* the energy. Moving attention to the analog array (the `norn-hybrid-full-analog` arm) is 0.42–0.71x cheaper at every operating point measured. **The decision to keep attention digital survives only on unmeasured accuracy grounds** (ADR-006). |

## H3 — A hybrid analog/digital split beats a fully digital architecture.

| | |
|---|---|
| **Claim** | Hybrid is ≥2x better in system energy than the best all-digital design at equal precision on the same workload. |
| **Bar** | ≥2x vs **NVM-resident digital** (the correct control: same weight residency, no crossbar). Not vs DRAM-fed digital, which would be a strawman. |
| **Decided by** | `experiments/a1/raw_data/roofline.json`; later `benchmarks/harness.py run energy.system_comparison`. |
| **Refuted if** | Hybrid ≤ 1.0x the NVM-resident digital control at the workload the product targets. |
| **Verdict** | **PARTIAL — holds at batch 1, fails at high batch for small models.** |
| 7B/batch-1: 17.6x. 1.3B/batch-1: 6.4x. 125M/batch-8: **0.75x (loses)**. 125M/batch-128: **0.56x (loses)**. The advantage is real but narrow: large model, small batch. That is precisely batch-1 latency-sensitive inference, and it is *not* the throughput regime. |

## H4 — ROM-CIM reduces the cost of storing and moving the bulk of the weights.

| | |
|---|---|
| **Claim** | Keeping weights in NVM instead of DRAM reduces per-token weight-movement energy by ≥10x for a model that does not fit in on-chip SRAM. |
| **Bar** | ≥10x. |
| **Decided by** | `experiments/a1/raw_data/roofline.json` (DRAM-fed vs NVM-resident digital, same MACs). `experiments/a4/raw_data/memory_footprint.json` for footprint. |
| **Refuted if** | The NVM read energy per bit is high enough that residency saves <10x. |
| **Verdict** | **SUPPORTED, with the deciding constant unmeasured.** |
| 7B: 5.91e-01 → 1.04e-02 J/token = **57x**. 1.3B: 1.26e-01 → 2.10e-03 = **60x**. But this hinges on `NVM_READ_J_PER_BIT` = 2x an SRAM bit, which is an **assumption** (A10 in `research/assumptions.md`), not a measurement. If real NVM readout is 10x SRAM rather than 2x, the advantage falls to roughly 6x and H4's bar is not met. **This is the single most important number to measure on real hardware.** |
| Footprint: a 7B model at INT4 needs 3.45 GiB; at 1.3B, 650 MiB. The brief's ~300 MB adapter budget therefore cannot hold a full model — it can only be an adapter budget, which is what NAUU is for. |

## H5 — The NAUU allows model updates without rewriting the main weight array.

| | |
|---|---|
| **Claim** | A LoRA adapter resident in separate update memory can change model behaviour, with adapter memory < 10% of base weight memory, at lower energy than reprogramming the base array. |
| **Bar** | adapter bytes / base bytes < 0.10 **and** update energy < reprogram energy **and** adapter application measurable. |
| **Decided by** | `experiments/a4/run_lora.py`; `norn/adaptive_update/`. |
| **Refuted if** | Adapters must be so large that they exceed the budget, or application costs more than the reprogram it avoids. |
| **Verdict** | **PARTIAL.** Mechanism implemented with atomic commit and rollback; see `experiments/a4/report_section.md`. The *energy* comparison needs a credible NVM write-energy and endurance model, which the project has only as an assumption. |

## H6 — A multi-chip architecture scales Norn.

| | |
|---|---|
| **Claim** | Going from 1 to 8–12 chips increases throughput near-linearly, with interconnect energy < 5% of system energy. |
| **Bar** | interconnect energy share < 5% at the target chip count. |
| **Decided by** | `experiments/a4/run_multichip.py`; `norn/interconnect/noc.py`. |
| **Refuted if** | Interconnect energy or latency eats the compute gain before 8 chips. |
| **Verdict** | **PARTIAL — FAILS its own bar at batch 1.** |
| SerDes is 9.6% (1.3B) and 14.1% (7B) of per-token energy at batch 1, against a 5% threshold. Multi-chip is necessary for capacity (7B at INT4 needs ~69 chips of the reference design, not 8–12), but it is **not energy-free**, and the brief's 8–12 figure is capacity-infeasible for a 7B model at any tile size modelled here. |

---

## What the hypotheses collectively say

Three findings survive all four:

1. **The advantage is weight residency, not the crossbar.** 90–97% of hybrid energy is digital. The crossbar adds a further 2–18x *at batch 1 only*.
2. **The operating point is narrow:** large model, small batch, and it degrades with context length (crossbar gain falls 10.67x → 2.19x from seq 256 to 16384, because KV reads grow linearly).
3. **Two constants decide everything and neither is measured:** NVM read energy per bit, and whether 6-bit analog preserves model quality. Both are assumptions (A10, L4). A project that bets on them without measuring them is betting on its own assumptions.

The honest summary is **H4 strong, H1 conditional, H3 narrow, H2 and H6 refuted as stated, H5 unproven.** That is a research result, and it is more useful than a clean set of confirmations.
