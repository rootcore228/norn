# Phase 2 — Overview

**SPICE Cross-Validation & Full LLM Analog Validation**
Branch `phase2-spice-llm` · baseline commit `2be087b` · 1,515 tests passing

---

## What this phase was for

Phase 1 left seven open issues. Two of them were existential:

1. The analog solver had only ever been checked against **the project's own
   mathematics**. Two code paths written by the same author sharing a misreading of
   the circuit would agree perfectly and both be wrong.
2. **No transformer had ever run through the analog backend.** The project had
   layer-level SQNR numbers and an end-to-end model, but never the two together.

Phase 2 closes both, and the answer to the second is negative.

---

## Headline results

| | result |
|---|---|
| **SPICE cross-validation** | 6,750 circuits vs ngspice-45, **all pass**, agreement 1.68e-16 A / 2.56e-14 relative |
| **Analog path proven invoked** | 4,096 predicted nodal solves per token, **4,096 observed**, 2 negative controls |
| **Full analog decode** | performed: 8,192 solves, 337 s/token, valid tokens |
| **Per-layer SQNR on the real model** | **7.5–19.5 dB**, median 15.1, 28 layers |
| **Analog perplexity** | **measured 1.511×** reference (32 tokens, p=0.035); an earlier injection bound of [0.985, 1.666] predicted it |
| **Best achievable SQNR** | 25–30 dB in plausible hardware; 40 dB needs four simultaneous improvements |
| **Phase-1 energy error found** | digital branch charged for 1 layer not all → crossbar gain **4.22×, not 17.56×** |

```
Digital FPGA prototyping          GO
Analog physical prototype         NO-GO
Complete hybrid architecture      NO-GO
```

---

## How the perplexity number was obtained, twice

**First, by bounding.** Per-layer error was measured for real from nodal solves, then
injected into a float64 forward pass under two error models. The optimistic one
(0.985×) predicted a slight *improvement*, which is impossible — injecting
independent noise cannot help — so the pessimistic correlated model (1.666×) was
identified as the credible bound before any direct run existed.

**Then, directly.** A genuine end-to-end analog perplexity run on the same 32 tokens
for all four backends gave **1.511×**, inside the [0.985, 1.666] bound and near its
pessimistic edge. Two independent methods agreeing is worth more than either alone.

The sample is small for a real reason: analog costs **67.7 s/token** (8,192 sparse
solves of an 8k-unknown system), so the reference scores 256 tokens while analog
scores 32. The equal-input 32-token rows make the comparison apples-to-apples.
Statistical strength: +0.413 nats, t=2.17, sign test p=0.035 — significant, but
honestly weak.

---

## Reports

| file | contents |
|---|---|
| **`final_report.md`** | the complete 12-section report — start here |
| `spice_cross_validation.md` | Workstream A: solver, MNA vs elimination, 6,750 circuits |
| `llm_validation.md` | Workstream B: model, invocation proof, layerwise, perplexity bounds |
| `dac_adc_optimization.md` | converter sweeps, the K-dependent dominant converter, 40 dB analysis |
| `energy_audit.md` | leakage model, NVM sensitivity, three baseline defects |
| `fpga_readiness.md` | separate digital and hybrid verdicts |

---

## Artifacts

23 JSON files under `experiments/phase2/{a,b,c,d}/raw_data/`, each containing the
configuration, environment fingerprint and per-measurement rows. Nothing in the
reports was hand-entered.

| directory | agent | contents |
|---|---|---|
| `a/` | coordinator | SPICE sweep (6,750 rows), per-circuit comparisons, edge cases |
| `b/` | Agent B | DAC study (3,647 rows), ADC study, joint grid, device audit |
| `c/` | Agent C + coordinator | backend proof, layerwise SQNR (2 independent runs), perplexity, direct decode |
| `d/` | Agent D | baseline audit, NVM sensitivity, leakage impact |

---

## Reproduce

```bash
# ngspice (once)
nix build --no-link --print-out-paths nixpkgs#ngspice

# everything
./py -m pytest tests -q                                  # 1,515 tests
./py experiments/phase2/a/run_spice_sweep.py             # ~25 min
./py experiments/phase2/b/run_dac_adc_study.py
./py experiments/phase2/c/run_analog_llm_validation.py --stage all   # ~25 min
./py experiments/phase2/d/run_baseline_audit.py
./py experiments/phase2/d/run_nvm_sensitivity.py
./py experiments/phase2/d/run_leakage_impact.py
```

Phase 1 remains reproducible via `./py experiments/run_all.py`.

---

## Defects found

| ID | sev | what | consequence |
|---|---|---|---|
| **B1** | HIGH | digital energy charged for 1 layer, not all | hybrid understated 1.6–8.5× |
| **B3** | HIGH | two dataflow conventions in one comparison | **phase-1 "crossbar loses at high batch" was an artefact** |
| **H-1** | **HIGH** | `drift_time_s` is dead code — 0 s, 1 s, 10⁶ s give bit-identical output | every accuracy number describes a just-programmed array |
| **H-2** | **HIGH** | device I-V nonlinearity never reaches the solve (`I/V` constant to 1e-16 over 25× drive) | model flatters high-drive linearity; energy at high read voltage is optimistic |
| **D-1** | MEDIUM | digital `output_sigma=6` clips LM-head tail | +32% PPL from a default |
| **G-1** | MEDIUM | `no_calibration` costs 16.6 dB at the best point | program-and-verify is not optional |
| **F-1** | MEDIUM | differential-split level count wrong in 3 places | docstring corrected; 15/29/43 levels exact, 16/32 not |
| **S-1** | MEDIUM | KCL auditor double-counted TIA current | reported defect of exactly 1.0 |
| **P-3** | MEDIUM | two premise tests asserted false physics | tests fixed, solver untouched |

All six have regression tests in `tests/phase2/test_phase2_regressions.py`.

---

## Where to go next

**First, close the two gaps that bias the model optimistically:** wire the drift law
into the read path (H-1) and the I-V nonlinearity into the solve (H-2). Both are
currently dead code, and both can only make the measured picture *worse* — so the
numbers above are a best case and should be narrowed before anyone spends silicon.

**Then the cheapest experiment that could change the verdict:** run the model with
**4-bit analog weights and exact digital activations**. The activation DAC is the
dominant loss for wide layers; the weight-stationary benefit comes from the
conductance, not the DAC. Measured 4-bit-activation ceiling: **18.22 dB** even with
a 12-bit ADC. This is hours of software, not silicon.

Only after that should anyone consider a test chip. The digital half is ready for
RTL today.
