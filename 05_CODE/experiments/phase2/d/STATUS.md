# Phase 2 / Agent D — Energy Model Auditor

**Status: COMPLETE**

Leakage model, NVM read-energy sensitivity, leakage impact at batch 1, and a
fair-baseline audit of the A1 roofline. All four tasks delivered with computed
JSON backing every number in `reports/phase2/energy_audit.md`.

---

## Task status

| # | task | status | evidence |
|---|---|---|---|
| 1 | Leakage model in `norn/energy/leakage.py` | **COMPLETE** | 35 unit tests in `tests/phase2/test_leakage.py` |
| 2 | NVM read-energy sensitivity (1–20×, 3 models, 4 batches, 3 archs) | **COMPLETE** | `raw_data/nvm_sensitivity.json`, 2.1 MB, every row computed |
| 3 | Leakage impact on the batch-1 conclusion (0.01/0.05/0.2 W/mm²) | **COMPLETE** | `raw_data/leakage_impact.json`, 337 KB |
| 4 | Fair-baseline check | **COMPLETE** | `raw_data/baseline_audit.json`; A1 reproduced to 2.1e-16 |
| 5 | Report + deliverables | **COMPLETE** | `reports/phase2/energy_audit.md`, `HANDOFF.md` |

---

## What was found

### Headline answers

| question | answer |
|---|---|
| NVM multiple at which Norn loses to NVM-resident digital | **none, for any model or batch.** The hybrid reads fewer NVM bits at the same bit cost, so raising the cost penalises the control more. Break-even is at infinity — algebra, not a sampled result. |
| Batch at which the crossbar stops being beneficial | **none up to batch 4096.** It converges to 1.05× (125M), 1.32× (1.3B), 2.30× (7B). |
| Does NVM-resident digital stay ahead of DRAM up to 20×? | **Yes, in all 24 cells** — by 6.4–47.8× vs 20 pJ/bit DRAM, but only **1.62–12.3×** vs 5 pJ/bit HBM3. |
| Leakage density at which the batch-1 advantage inverts | **compute exposure: never inside 0.01–0.2 W/mm².** Ungated service exposure: **already inverted below the band** (ρ* = 4.1e-5 for 7B at 1 tok/s); 7B loses by 34× at the nominal 0.05 W/mm². |
| Did baseline fairness hold? | **No.** Three defects found; 3 of 12 verdicts change sign. |

### Three defects in the prior baseline

1. **A1 charges the hybrid's attention projections for one layer, not `layers`.**
   Undercounts by 1.63× (125M), 5.69× (1.3B), 8.52× (7B). Makes Norn look better.
2. **A1 uses two NVM dataflow conventions in one comparison**: hybrid reads its
   residual weights per token, digital control per step. This is what produces the
   prior "crossbar loses at high batch" finding. It is an accounting artefact.
3. **A1 streamed the embedding matrix as a matmul** for untied models. It is a
   lookup. Makes the baselines look worse (helps Norn).

Corrected: batch-1 crossbar gain falls 17.56× → 4.22× (7B), 6.40× → 2.30× (1.3B),
2.12× → 1.54× (125M); the high-batch inversion disappears (125M 0.56× → 1.06× at
batch 128).

### The result that matters most

The converter bank is 97.1% of the reference die. For the 70-chip 7B configuration
that is **14.3 M converters whose bias alone is 716.8 W** — independent of leakage
density and independent of whether the crossbar is doing anything. At 1 token/s the
whole DRAM-fed baseline costs 21.6 J/token. So under service exposure the 7B Norn
machine loses **at every leakage density including zero**, unless it is power-gated
to a duty cycle below **2.9%**. Leakage density is not the deciding constant here;
**converter count** is.

---

## Files

### Created

| path | purpose |
|---|---|
| `norn/energy/__init__.py` | public re-exports |
| `norn/energy/leakage.py` | `LeakageConfig`, `StaticPower`, `WorkloadEnergy`, 4 formulae, unit enforcement |
| `experiments/phase2/d/model.py` | independent re-derivation of the 3 baselines; `evaluate()` |
| `experiments/phase2/d/run_nvm_sensitivity.py` | task 2 |
| `experiments/phase2/d/run_leakage_impact.py` | task 3 |
| `experiments/phase2/d/run_baseline_audit.py` | task 4 |
| `experiments/phase2/d/raw_data/nvm_sensitivity.json` | 2.1 MB |
| `experiments/phase2/d/raw_data/leakage_impact.json` | 337 KB |
| `experiments/phase2/d/raw_data/baseline_audit.json` | 151 KB |
| `reports/phase2/energy_audit.md` | full report |
| `tests/phase2/test_leakage.py` | 35 tests |
| `tests/phase2/test_energy_model.py` | 69 tests |
| `experiments/phase2/d/STATUS.md` | this file |
| `experiments/phase2/d/HANDOFF.md` | handoff notes |

### NOT modified (per the brief)

`norn/core/energy.py`, `norn/core/architecture.py`, `simulator/`, `experiments/a1/` —
verified untouched. The audit reproduces A1's numbers by re-implementing its
arithmetic, not by editing it, and asserts the reproduction is exact (2.1e-16) so
the two cannot drift silently.

---

## Test state

```
./py -m pytest tests/phase2/test_leakage.py tests/phase2/test_energy_model.py -q
104 passed
```

```
./py -m pytest tests --ignore=tests/phase2/test_dac_adc_characterization.py
1474 passed, 2 skipped
```

**Note:** `tests/phase2/test_dac_adc_characterization.py` (5 failures) belongs to
another agent and was being written concurrently. It is unrelated to this work and
touches none of my files.

---

## Reproduction

```bash
cd /home/meth/norn
./py experiments/phase2/d/run_nvm_sensitivity.py
./py experiments/phase2/d/run_leakage_impact.py
./py experiments/phase2/d/run_baseline_audit.py
./py -m pytest tests/phase2/test_leakage.py tests/phase2/test_energy_model.py -q
```

All scripts deterministic: no RNG, no wall-clock in any computed value, no host
timing in any reported figure.

---

## Honesty statement

**No number in this deliverable is `measured`.** There is no power meter and no
silicon. Every joule is `estimated` from a published per-operation energy or a
declared assumption; crossbar conduction is `simulated` by Norn's own cost model.
`norn/energy/leakage.py` has no code path that can emit a `measured` label, and
`test_no_measured_label_possible` enforces it.

Two conclusions require physical measurement and are flagged in the report §8:
NVM read energy per bit (the residency magnitude) and leakage density together with
the achievable power-gating duty cycle (whether batch-1 deployment survives).
