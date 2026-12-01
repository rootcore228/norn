# experiments/a1 — System-level roofline study

Cost-model experiment: is analog CIM cheaper *system-wide* for LLM decode, and if so
where?

**Every energy number here is an estimate.** There is no power meter in this
environment and no silicon. `EnergyLedger.add(..., provenance="measured")` raises at
runtime for that reason. Latency numbers are roofline lower bounds, not predictions.

## How to run

```bash
cd /home/meth/norn
./py experiments/a1/run_roofline.py
```

Runtime: ~0.1 s. Memory: < 200 MiB. No arguments, no config file — the configuration is
`norn/core/architecture.py` (`MODEL_PRESETS`, `DEFAULT_SYSTEM`,
`REFERENCE_ACCELERATOR`) and the constants at the top of the script.

Run the tests that guard the model:

```bash
cd /home/meth/norn
./py -m pytest tests/unit/test_architecture.py -q     # 28 passed
```

## Outputs

Written to `experiments/a1/raw_data/`:

| file | contents |
|---|---|
| `roofline.json` | 96 rows + config + environment + 2 sensitivity sweeps |
| `roofline.csv` | flat table, one row per (model, batch, arch) |
| `fig_energy_vs_size.png` | energy/token vs parameters, one panel per batch |
| `fig_analog_digital_split.png` | analog vs digital share for the Norn case, batch 1 |
| `fig_tile_tradeoff.png` | the ADC-count vs RC-settling tradeoff, with the 526-row minimum |
| `seq_sweep.csv` | energy per token vs context length, 3 presets × 7 lengths |

`roofline.json` also carries `sensitivity` (two sweeps: NVM read cost 0.25-4x SRAM bit,
ADC 3-8 bits) and `seq_sweep` (256-16384 tokens, three presets).

Every doc number comes from `roofline.json`. Nothing is transcribed by hand.

## What is compared

Six rows per (preset, batch), four presets × four batch sizes = 96 rows.

| arch | what it is |
|---|---|
| `dram-fed-digital` | weights streamed from DRAM every token, 20 pJ/bit (Horowitz 2014) |
| `dram-fed-digital-hbm3` | same, at 5 pJ/bit (aggressive modern HBM3) — sensitivity |
| `sram-resident-digital` | weights in 200 MB on-chip SRAM; **infeasible** above that |
| `nvm-resident-digital` | weights in NVM, read out digitally — **the control that isolates the crossbar** |
| `norn-hybrid` | FFN on crossbars, attention + LM head + all non-linear work digital |
| `norn-hybrid-full-analog` | everything linear on crossbars, incl. attention projections and LM head |

The last three are not in the original brief. They exist because without
`nvm-resident-digital` a win over DRAM gets attributed to the crossbar when it is
really attributable to weight residency, and without `norn-hybrid-full-analog` the
"attention must stay digital" decision has no counterfactual.

## Headline results (batch 1, estimated)

| preset | params | Norn hybrid | DRAM-fed (5 pJ/b) | SRAM-resident | NVM-digital |
|---|---|---|---|---|---|
| tiny-20m | 20.2M | 1.105e-05 J | 5.352e-04 J | 2.226e-05 J | 3.488e-05 J |
| gpt2-125m | 123.5M | 9.793e-05 J | 3.255e-03 J | 1.306e-04 J | 2.078e-04 J |
| llama-1.3b | 1.364B | 3.275e-04 J | 3.157e-02 J | infeasible | 2.096e-03 J |
| llama-7b | 7.241B | 5.933e-04 J | 1.488e-01 J | infeasible | 1.042e-02 J |

Four findings that matter, in order of how much they should change the project:

1. **The ADC bank is the fatal flaw** — 204,800 converters per chip at 5 mW each is
   1.02 kW per chip and 97.1% of die area. See `docs/limitations.md` L3.
2. **The crossbar is a batch-1 advantage** — 17.56x over the NVM-digital control at
   7B/batch-1, but **0.56x** (i.e. losing) at 125M/batch-128.
3. **Keeping attention digital is not justified by energy** — the full-analog variant is
   0.42-0.71x cheaper at every point measured. Attention must stay digital for accuracy
   reasons, which are unmeasured.
4. **ADC resolution barely matters in a hybrid** — 8 bits costs 6.6% more than 6 bits,
   because 97.4% of the energy is digital work the ADC doesn't touch.
5. **The advantage decays with context** — the 1.3B crossbar gain falls 10.67x → 2.19x
   as seq goes 256 → 16384, because the KV read is linear in length and by 16k it is
   67.8% of the token energy. At long context decode is KV-bound and residency is
   irrelevant.

## Files

| file | contents |
|---|---|
| `run_roofline.py` | the whole experiment, single file, no imports outside `norn` + stdlib + numpy/matplotlib |
| `STATUS.md` | per-component status table with the contract's status vocabulary |
| `HANDOFF.md` | decisions, uncertainties, what not to change |
| `report_section.md` | paste-ready report section with the real numbers |
| `raw_data/` | JSON, CSV, PNGs (generated; safe to delete and regenerate) |
