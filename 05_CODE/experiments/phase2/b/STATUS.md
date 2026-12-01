# Agent B — Analog Simulator & Device Model Audit — phase 2

| item | status | evidence |
|---|---|---|
| ReRAM/PCM variation law vs contract §4 | **COMPLETE** | `raw_data/device_audit.json` → `rows` (80 cells × 20 000 devices) |
| √K averaging law, exponent + CI (two populations) | **COMPLETE** | `device_audit.json` → `summary.sqrt_k_fit` |
| Differential split resolution (exhaustive) | **COMPLETE** | `device_audit.json` → `sections.differential_split`, `sections.split_exactness` |
| Drift law verification + loss table | **COMPLETE** | `device_audit.json` → `sections.drift` |
| Drift *applied on the read path* | **BLOCKED** | `sections.drift_usage`; `AnalogConfig.drift_time_s` never reaches `program()` — `HANDOFF.md` H-1 |
| Nonlinearity: where it enters, double counting | **COMPLETE** | `sections.nonlinearity` |
| I-V (voltage-dependent) nonlinearity | **NOT IMPLEMENTED** in the simulator | `summary.nonlinearity`: proven absent, `i/v` spread 2.2e-16 |
| PCM statefulness audit | **COMPLETE** | `sections.pcm_state` |
| Activation DAC bit sweep | **COMPLETE** | `dac_study.json` → `activation_dac_bits` (5 seeds × 2 distributions × 3 K) |
| Activation scaling policies + clipping rate | **COMPLETE** | `dac_study.json` → `activation_scaling`, `activation_representation` |
| Batch-coupling of per-tensor scaling | **COMPLETE** | `dac_study.json` → `batch_coupling` |
| DAC/ADC dominance crossover | **COMPLETE** | `dac_study.json` → `dominance` (one change at a time, 5 seeds) |
| DAC INL sensitivity | **COMPLETE** | `dac_study.json` → `dac_inl` |
| ADC bit sweep | **COMPLETE** | `adc_study.json` → `adc_bits` |
| ADC sizing: distribution vs worst_case | **COMPLETE** | `adc_study.json` → `adc_sizing` |
| Joint DAC×ADC 3×3 grid, 3 seeds, t-CI | **COMPLETE** | `joint_grid.json` (27 rows) |
| Error budget at best config, one ablation each | **COMPLETE** | `dac_study.json` → `best_config_budget` |
| Device-level exactness priced end-to-end | **COMPLETE** | `dac_study.json` → `level_exactness` |
| Threshold pricing (25/30/35/40 dB) | **COMPLETE** | `dac_study.json` → `threshold_sweep` |
| Regression tests | **COMPLETE** | `tests/phase2/test_dac_adc_characterization.py` |
| Full report | **COMPLETE** | `reports/phase2/dac_adc_optimization.md` |
| Perplexity / end-to-end model quality | **NOT IMPLEMENTED** | out of scope; another agent owns the transformer run. Report §7 reasons without measuring |
| nsgspice cross-validation | **NOT APPLICABLE** | another agent owns `experiments/phase2/a`; I did not read or write any SPICE file |
| H1 target of ≥40 dB SQNR at K=64 | **NOT MET** | `best_config_budget`: 39.94 dB `[39.81, 40.08]` — 0.06 dB short |
| ≥40 dB at K=256 | **NOT MET** | best physical result 38.64 dB (`best_config_budget`, K=256) |

`COMPLETE` = implementation + tests + at least one saved run, per contract §7.
Nothing in this table is inferred; each row names the artifact that proves it.

**Baseline integrity:** `./py -m pytest tests` exits 0 (1327 pre-existing tests plus
this agent's phase-2 additions). No file outside
`experiments/phase2/b/`, `reports/phase2/dac_adc_optimization.md` and
`tests/phase2/test_dac_adc_characterization.py` was modified by this agent.
