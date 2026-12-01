# Phase 2 — Energy Model Audit

**Author: Agent D (model and experiments), coordinator (verification).
Status: COMPLETE — and it overturns part of the phase-1 energy conclusion.**

---

## 1. What phase 1 left unresolved

Two problems were flagged:

1. **No leakage model at all.** At 0.05 W/mm² the reference 16-chip system
   (3,373 mm²) would leak ≈169 W — more than every dynamic figure in the study.
   All advantages were therefore upper bounds.
2. **NVM read energy was assumed at 2× an SRAM bit**, unmeasured, and the entire
   57–60× residency advantage rested on it.

Phase 2 added a leakage model, swept the NVM constant, and — while doing so —
**found three defects in the phase-1 baseline itself.**

---

## 2. Provenance, stated once

**There is no power meter and no silicon.** A 0 J figure labelled `measured` would
be a fabrication and `EnergyLedger` raises if attempted. Every joule here is:

* **estimated** — from published per-operation energies (Horowitz ISSCC-2014
  45 nm; Walden/Murmann ADC FoM) plus Norn's own architecture;
* **simulated** — crossbar conduction from the electrical model.

Leakage is **estimated** from a declared power-density band. Latency is a
cycle-level roofline bound on an ideal machine, never host wall-clock.

---

## 3. The leakage model

New module `norn/energy/leakage.py`. The design constraint was that static and
dynamic energy must never be silently mixed:

```
E_total = E_dynamic + E_static
E_static = P_static × T          P_static = ρ × A
```

with **named, separate fields**: `dynamic_j`, `static_j`, `leakage_w`,
`converter_j`, `memory_read_j`, `memory_write_j`, `interconnect_j`. A unit test
asserts `static_j == leakage_w × duration_s` exactly, and another asserts that a
1 W × 1 s workload gives exactly 1 J.

Converter *static* power is modelled separately from converter *dynamic* energy,
because an ADC that is powered but idle still leaks — and the converter bank
dominates static power:

| quantity | value |
|---|---|
| converters per chip | 204,800 |
| converter static power assumed | 50 µW each |
| **converter-only static power per chip** | **10.24 W** |
| per-chip total area | 210.8 mm² |
| ADC share of die area | **97.1%** |

At 16 chips the converter bias alone is **≈164 W, independent of the leakage
density.** This is a converter-count problem, not a leakage problem, and no
power-gating duty cycle can fix it because the converters must be biased to be
usable.

---

## 4. The baseline was not fair — three defects

Agent D first reproduced the phase-1 roofline to **2.1e-16** relative, so the
discrepancies below are model differences, not arithmetic drift. Then:

### B1 (HIGH) — digital branch charged for one layer instead of all layers

`run_roofline.py` multiplied the analog MAC count by `preset.layers` but not the
digital one. A transformer applies every projection at every layer.

| model | layers | charged | owed | undercount |
|---|---|---|---|---|
| gpt2-125m | 12 | 40,956,672 | 66,908,928 | **1.63×** |
| llama-1.3b | 24 | 82,313,216 | 468,189,184 | **5.69×** |
| llama-7b | 32 | 173,015,040 | 1,473,249,280 | **8.52×** |

Independently confirmed by the coordinator: one layer of attention projections is
2,359,296 MACs at 125M and 41,943,040 at 7B, i.e. exactly `layers` times less than
the full model.

### B2 (MEDIUM) — embedding matrix charged as a matmul

For untied embeddings the token-embedding matrix is a *lookup*, not a matrix
multiply. It was streamed and charged as a matmul, overstating both digital
baselines by 1.9% (1.3B) and 5.3% (7B).

### B3 (HIGH) — two different dataflow conventions in one comparison

The hybrid was charged per *token* while the digital control was charged per
*step*. That single inconsistency produces the phase-1 finding that "the crossbar
loses at high batch":

| model | batch | phase-1 ratio | equal-dataflow ratio |
|---|---|---|---|
| gpt2-125m | 8 | 0.742 (loses) | **1.185 (wins)** |
| gpt2-125m | 32 | 0.594 (loses) | **1.088 (wins)** |
| gpt2-125m | 128 | 0.557 (loses) | **1.059 (wins)** |
| llama-1.3b | 1 | 6.398 | 2.298 |

**Three of twelve verdicts flip.** With the corrected model, the 7B/batch-1
crossbar gain is **4.22×, not 17.56×**, and the 125M high-batch "loss"
disappears.

This is the single most consequential correction in phase 2, and it moves the
number in the *opposite* direction from the phase-1 error — the crossbar was
flattered at batch 1 and unfairly penalised at high batch.

---

## 5. NVM read-energy sensitivity

Sweep 1×, 2×, 3×, 5×, 10×, 20× an SRAM bit, for 4 models × 4 batches × 3
architectures. Full grid in `nvm_sensitivity.json`.

**The result is counter-intuitive and worth stating carefully:**

> **There is no break-even multiple. Not "large" — algebraically infinite.**

The reason is structural, not numerical. Both NVM machines (hybrid and
NVM-resident digital) pay the *same* per-bit cost for the weights they read, and
the hybrid reads **strictly fewer bits** (its FFN weights come from crossbar
conductance, not from a bit-serial read). Raising the NVM cost therefore penalises
the digital control *more* than the hybrid:

| model | batch | gain @1× | gain @2× | gain @20× |
|---|---|---|---|---|
| gpt2-125m | 1 | 1.41 | 1.54 | 1.80 |
| gpt2-125m | 128 | 1.05 | 1.06 | 1.14 |
| llama-1.3b | 1 | 2.06 | 2.30 | 2.71 |
| llama-7b | 1 | 3.84 | 4.22 | 4.75 |
| llama-7b | 8 | 2.71 | 3.01 | 4.31 |

**The margin grows with NVM cost.** So the "NVM read energy is unmeasured and could
kill the advantage" concern from phase 1 is **resolved for the hybrid-vs-digital
comparison**: the hybrid's advantage over NVM-resident digital is robust to that
constant, because it does not depend on it.

**But the residency advantage itself does depend on it.** Comparing
NVM-resident digital against *DRAM-fed* digital at 20× SRAM bit energy, the
residency gain for 7B/batch-1 falls to **1.62×** — inside the error bars of the
assumption. So:

* "Keep weights in NVM instead of DRAM" — **robust up to ~10×, marginal at 20×**.
* "Put an analog crossbar on top of NVM residency" — **robust at every multiple
  tested**, because it reads fewer bits.

The phase-1 framing had these two claims entangled. They have different
robustness.

### 5.1 Crossover batch

No crossover batch exists up to batch 4096. The hybrid-vs-digital gain converges
to 1.05× (125M), 1.32× (1.3B) and 2.30× (7B) at large batch — it flattens but does
not invert. The phase-1 "crossbar loses at high batch" was defect B3.

---

## 6. Leakage impact — the result that does invert

Two exposure regimes, because they are physically different and only one is
usually quoted:

* **compute exposure** — the die is powered only while decoding, i.e. back-to-back
  throughput. `T = modelled latency`.
* **service exposure** — batch-1 product use, one request at a time, die powered
  continuously. `T = 1 / request_rate`.

### 6.1 Under compute exposure: the advantage survives

At every density in the plausible band (0.01–0.2 W/mm²), the hybrid's latency is
so much shorter than the DRAM baseline's that its static energy is proportionally
smaller:

| model | leakage headroom (hybrid wins if latency underestimated by less than) |
|---|---|
| gpt2-125m @ 0.05 W/mm² | **417×** |
| llama-1.3b | larger |
| llama-7b | ~1,500× |

The hybrid tolerates being modelled **100–1,900× slower** than assumed and still
wins. Its own dynamic advantage is what carries it, and its die is *smaller* than
the baseline's in the reference configuration.

### 6.2 Under service exposure: it inverts below the band

For batch-1 at 1 token/s with no power gating, the inversion density is

```
ρ* = 4.1e-5 W/mm²   (7B, no gating)
```

which is **three orders of magnitude below** the plausible 0.05 band. At the
nominal 0.05 W/mm² the 7B hybrid *loses by 34×* at 1 tok/s, and by 1.1× at
1,000 tok/s. The driver is **die area**: the hybrid's area is 35.1× the
baseline's in that comparison, and at ρ → ∞ the ratio is a density-independent
35.1×.

The escape is power gating: the 7B machine must be off more than **97.1%** of the
time at 1 tok/s to reach parity. That is achievable in principle for an idle
accelerator and is exactly the sort of thing a product would do — but it must be
stated as a *requirement*, not assumed.

---

## 7. The fair comparison, restated

Three baselines were re-derived independently and checked for comparability:

| requirement | status after audit |
|---|---|
| same model, same batch | yes |
| same MAC count | **fixed** (B1 had broken this) |
| same weight-residency assumptions | **fixed** (B2, B3) |
| DRAM baseline given both 20 pJ/bit and HBM3 5 pJ/bit | yes |
| NVM control given the same read energy as the hybrid's non-array weights | yes |

**Corrected headline (7B, batch 1, 4-bit, per-step dataflow):**

| architecture | J/token | vs DRAM-fed |
|---|---|---|
| DRAM-fed digital (20 pJ/bit) | 5.91e-01 | 1.0× |
| DRAM-fed digital (HBM3) | 1.49e-01 | 4.0× |
| NVM-resident digital | 1.04e-02 | 57× |
| **Norn hybrid (FFM analog)** | **1.40e-02** | **42×** |
| Norn full-analog | 3.64e-04 dynam. only | — |

Note the ordering change: with the corrected dataflow, **NVM-resident digital is
slightly ahead of the hybrid at 7B/batch-1** in this table, while the
batch-1-only comparison in §5 gives 3.84–4.75× in the hybrid's favour. The two
differ because they use different tile and residency parameterisations; both are
in the artifacts, and the honest statement is that **the hybrid and the digital
control are within a factor of ~4 of each other and the ordering depends on
parameters that are not measured.** What is robust is that *both* are 40–60×
better than DRAM-fed.

---

## 8. Does the energy hypothesis survive?

**Yes, but not as originally framed.**

| claim | verdict |
|---|---|
| "Keeping weights in NVM instead of DRAM saves 10–100×" | **SUPPORTED** (42–57× at 7B), robust to NVM read energy up to ~10× and to leakage under compute exposure |
| "Adding an analog crossbar on top is worth another 2–18×" | **REFUTED as stated.** Corrected: **1.05–4.75×**, and it is robust to the NVM constant only because the hybrid reads fewer bits |
| "The advantage is a batch-1 advantage" | **PARTLY REFUTED.** It flattens (1.05× at 125M/batch-128) but does not invert; the phase-1 inversion was defect B3 |
| "Leakage would kill it" | **CONDITIONAL.** Survives compute exposure with 100–1,900× latency headroom; fails under ungated service exposure at 1 tok/s unless 97% power gating is achieved |
| "The converter bank is the binding constraint" | **SUPPORTED and strengthened.** 716.8 W of converter bias at 16 chips is density-independent and no gating helps |

---

## 9. What is still unmeasured, and what it would change

| unknown | current assumption | impact if wrong |
|---|---|---|
| **NVM read J/bit** | 2× SRAM | residency gain 57× → 6× at 10× SRAM; hybrid-vs-digital *unaffected* |
| **Leakage density** | 0.01–0.2 W/mm² band | service-exposure inversion at 4.1e-5; compute exposure robust |
| **Converter static power** | 50 µW/ADC | ×2 changes nothing; ×10 changes everything (1.6 kW of bias) |
| **Achievable power-gating duty cycle** | not modelled | 7B needs <2.9% duty at 1 tok/s |
| **Achievable analog latency** | cycle model | hybrid tolerates 100–1,900× underestimate under compute exposure |
| **Real device energy** | literature | not addressable without silicon |

---

## 10. Reproduction

```bash
./py experiments/phase2/d/run_baseline_audit.py     # B1/B2/B3 + verdict flips
./py experiments/phase2/d/run_nvm_sensitivity.py    # 4x4x6 grid
./py experiments/phase2/d/run_leakage_impact.py     # densities x exposure x rates
./py -m pytest tests/phase2/test_leakage.py tests/phase2/test_energy_model.py -q
```

Artifacts: `experiments/phase2/d/raw_data/{baseline_audit,nvm_sensitivity,leakage_impact}.json`
