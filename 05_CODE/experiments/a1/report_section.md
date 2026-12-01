# Report Section — A1 System Architecture and Roofline Study

Paste-ready. Every number below is copied from
`experiments/a1/raw_data/roofline.json`, produced by
`experiments/a1/run_roofline.py`. **All energies are estimates; there is no measured
energy in this project.** All latencies are roofline lower bounds.

---

## 1. What was asked

Is a hybrid analog/digital compute-in-memory accelerator for LLM inference cheaper
*whole-system* than (a) a conventional DRAM-fed digital accelerator, and (b) a digital
accelerator with the weights resident on-chip? The comparison must be same model, same
batch, same accuracy target, whole-system joules — not one MAC against a whole GPU.

## 2. Method

Four decoder-only transformer presets spanning two orders of magnitude, four batch
sizes, six architecture rows (96 points total). Energy is built bottom-up from
`norn/core/energy.py` (Horowitz ISSCC 2014 45 nm tables for digital/SRAM/DRAM; Walden
ADC FoM for converters) and `norn/core/architecture.py` (a per-tile cost model with RC
settling and converter energy). Latency is a cycle-level roofline bound at a stated
1 GHz with per-layer serialisation — **not** host wall-clock, which differs by six
orders of magnitude.

| preset | layers | d_model | d_ff | heads | kv heads | params | 4-bit weights |
|---|---|---|---|---|---|---|---|
| tiny-20m | 6 | 256 | 3584 | 8 | 8 | 20,185,088 | 10.1 MB |
| gpt2-125m | 12 | 768 | 2048 | 12 | 12 | 123,532,032 | 61.8 MB |
| llama-1.3b | 24 | 2048 | 5632 | 16 | 16 | 1,364,197,376 | 682.1 MB |
| llama-7b | 32 | 4096 | 14336 | 32 | 8 | 7,241,465,856 | 3.62 GB |

Three presets deviate from the brief's literal shapes because those shapes did not
derive their stated scale. `tiny-20m` needs d_ff 3584 (not 1024) to reach 20M;
`llama-7b` needs d_ff 14336 (not 11008) to reach 7B with GQA-8. **The config was fixed,
not the claim** (`norn/core/architecture.py::DEVIATIONS`).

## 3. Energy per token (batch 1, estimated)

| preset | **Norn hybrid** | DRAM-fed 20 pJ/b | DRAM-fed 5 pJ/b | SRAM-resident | NVM-digital |
|---|---|---|---|---|---|
| tiny-20m | **1.105e-05 J** | 2.124e-03 J | 5.352e-04 J | 2.226e-05 J | 3.488e-05 J |
| gpt2-125m | **9.793e-05 J** | 1.293e-02 J | 3.255e-03 J | 1.306e-04 J | 2.078e-04 J |
| llama-1.3b | **3.275e-04 J** | 1.255e-01 J | 3.157e-02 J | infeasible¹ | 2.096e-03 J |
| llama-7b | **5.933e-04 J** | 5.913e-01 J | 1.488e-01 J | infeasible¹ | 1.042e-02 J |

¹ weights exceed the 200 MB on-chip SRAM budget; reported as `feasible: false` with no
energy rather than compared against an impossible machine.

Against **DRAM-fed digital at 20 pJ/bit** the hybrid is **192x** (20M), **132x** (125M),
**383x** (1.3B), **997x** (7B) cheaper per token. Against an aggressive **5 pJ/bit HBM3**
baseline these become **48.5x, 33.2x, 96.4x, 251x**.

## 4. The control result: weight residency, not the crossbar

`nvm-resident-digital` has the *same* weight residency as Norn and none of the analog
machinery. The ratio `nvm-digital / norn-hybrid` is therefore the value of doing the
MATVEC in the analog domain:

| preset | batch 1 | batch 8 | batch 32 | batch 128 |
|---|---|---|---|---|
| llama-7b | **17.56x** | 4.21x | 2.78x | 2.42x |
| llama-1.3b | **6.40x** | 1.84x | 1.35x | 1.23x |
| gpt2-125m | 2.12x | **0.74x** | **0.59x** | **0.56x** |
| tiny-20m | **3.16x** | 1.16x | **0.94x** | **0.89x** |

Bold = the crossbar wins. **The crossbar's advantage is a batch-1 advantage.** For the
125M model at batch ≥ 8 the digital NVM read is strictly cheaper, because a tile holds
one input vector at a time and serving B tokens costs B DAC/ADC cycles while the digital
weight read amortises across the batch.

## 5. Where the analog energy actually is

Component breakdown, `llama-1.3b`, batch 1 (total 3.2753e-04 J):

| component | J/token | share |
|---|---|---|
| digital_sram (NVM readout + KV cache) | 2.2872e-04 | 69.8% |
| digital_mac (attention scores + projections) | 4.5382e-05 | 13.9% |
| serdes (activation broadcast) | 3.1457e-05 | 9.6% |
| controller (fp32 softmax/LayerNorm/SiLU/RoPE) | 1.3462e-05 | 4.1% |
| adc | 5.1905e-06 | 1.6% |
| crossbar (ideal conduction) | 2.1497e-06 | 0.7% |
| tia | 1.0393e-06 | 0.3% |
| dac | 1.2976e-07 | 0.04% |

**The entire analog path is 2.6% of the energy.** The crossbar's conduction is
0.0026 fJ/MAC against 160 fJ/MAC for a digital INT4 MAC — a real 5-order-of-magnitude
advantage *on that term* — but it is 0.7% of the total. Weight residency supplies the
large factor; the crossbar supplies a rounding error on top of it.

## 6. Two results that contradict the project's premise

### 6a. Keeping attention digital is not justified by energy

| preset | batch | hybrid (FFN analog) | full-analog | ratio |
|---|---|---|---|---|
| llama-7b | 1 | 5.933e-04 J | 3.644e-04 J | **0.61x** |
| llama-1.3b | 1 | 3.275e-04 J | 2.163e-04 J | **0.66x** |
| gpt2-125m | 1 | 9.793e-05 J | 4.122e-05 J | **0.42x** |
| tiny-20m | 1 | 1.105e-05 J | 7.828e-06 J | **0.71x** |

Moving attention into the array is cheaper on energy at **every** point measured
(0.42-0.71x). Attention must stay digital for *accuracy* and *KV dynamism* reasons, not
for energy. The accuracy case is unmeasured (limitation L4).

### 6b. ADC resolution barely matters in a hybrid

Sensitivity sweep, 1.3B/batch 1:

| ADC bits | total J/token |
|---|---|
| 3 | 3.227e-04 |
| 6 | 3.275e-04 |
| 8 | 3.441e-04 |

Five extra bits cost **6.6%**. The ADC is 61% of the analog term but 1.6% of the total,
because the digital work dominates. **This reverses the standard CIM narrative** that
the ADC wall decides feasibility: in a *hybrid* it does not, and the right answer is to
spend the bits on accuracy.

## 7. The fatal finding: the ADC bank

Reference configuration `norn-ref-1.3b`: 16 chips, 400 tiles of 512×512 each.

| quantity | per chip | 16-chip system |
|---|---|---|
| converters (one per column per tile) | 204,800 | 3,276,800 |
| ADC area at 1000 µm² | 204.8 mm² | 3,276.8 mm² |
| ADC power at 5 mW each | **1,024 W** | **16.4 kW** |
| cell array area | 6.04 mm² | 96.6 mm² |
| ADC share of die area | **97.1%** | **97.1%** |

A 1.02 kW converter bank is not a design. This is an architectural constraint, not a
modelling uncertainty: converter count is `n_tiles × n_cols` and cannot be reduced
without sharing converters across columns (16x sharing → 64 W and 12.8 mm², at 16x the
conversion time, 10.2 ns against 5.77 ns RC settling) or radically taller tiles (4x
taller → 92.3 ns settling and 44.26 fJ/MAC against 10.25). **Until a sharing
architecture is shown to work, no absolute energy claim in this project is defensible.**
This is `docs/roadmap.md` phase 4 and it is the project's critical path.

## 7b. The advantage decays with context

The main grid fixes `seq_len = 2048`. Sweeping it (`roofline.json` → `seq_sweep`)
shows the crossbar gain decaying monotonically, because the KV cache read is linear in
context length while every weight term is constant:

| seq_len | 125M gain | 1.3B gain | 7B gain | 1.3B KV bytes | 1.3B KV share |
|---|---|---|---|---|---|
| 256 | 2.58x | 10.67x | 23.97x | 12.58 MB | 8.6% |
| 512 | 2.49x | 9.68x | 22.76x | 25.17 MB | 15.5% |
| 1024 | 2.34x | 8.22x | 20.70x | 50.33 MB | 25.7% |
| 2048 | 2.12x | 6.40x | 17.56x | 100.66 MB | 38.4% |
| 4096 | 1.84x | 4.59x | 13.56x | 201.33 MB | 51.1% |
| 8192 | 1.56x | 3.15x | 9.47x | 402.65 MB | 61.1% |
| 16384 | 1.34x | 2.19x | 6.13x | 805.31 MB | 67.8% |

At seq 16384 the 1.3B hybrid spends **67.8%** of its energy reading the KV cache. The
decode loop is then KV-bound, not weight-bound, and **no weight-residency scheme helps**
— analog or digital. The H3 2x bar survives to roughly 8k context for 1.3B. Quoting a
single seq=2048 figure without this context overstates the architecture by up to 3x.

## 8. Roofline position

Reference knee: 100 TFLOP/s ÷ 1 TB/s = **100 FLOP/byte**.

| point | AI (FLOP/byte) | regime |
|---|---|---|
| any preset, batch 1, DRAM-fed | 4.0-4.4 | 25x below knee, deeply memory-bound |
| 1.3B batch 1, hybrid | 15.62 | deeply memory-bound |
| 7B batch 1, hybrid | 81.52 | just below knee |
| 7B batch 128, DRAM-fed | 161.3 | the only compute-bound point |

The hybrid raises arithmetic intensity by *moving fewer bytes* (weights never leave the
array), not by adding FLOPs — the correct intervention for a memory-bound workload.

## 9. Machine size for the endorsed configuration

| preset | chips | die area | of which ADC | 4-bit weights |
|---|---|---|---|---|
| tiny-20m | 1 | 211 mm² | 205 mm² (97%) | 10.1 MB |
| gpt2-125m | 2 | 422 mm² | 410 mm² (97%) | 61.8 MB |
| llama-1.3b | 14 | 2,952 mm² | 2,867 mm² (97%) | 682 MB |
| llama-7b | 70 | 14,759 mm² | 14,336 mm² (97%) | 3.62 GB |

## 10. Tile-size tradeoff (the quantified design decision)

Fixed 128 columns, 6-bit ADC, differential, from
`tests/unit/test_architecture.py::test_tile_size_tradeoff`:

| rows | read latency | RC settling | ADC+DAC fJ/MAC | wire+TIA fJ/MAC | total fJ/MAC |
|---|---|---|---|---|---|
| 128 | 1.000 ns | 0.360 ns | 25.62 | 1.19 | 26.81 |
| 512 | 6.407 ns | 5.767 ns | 6.88 | 3.84 | **10.71** |
| 1024 | 23.709 ns | 23.069 ns | 3.75 | 11.89 | 15.64 |
| 2048 | 92.915 ns | 92.275 ns | 2.19 | 42.07 | 44.26 |

ADC cost per MAC falls as `1/rows`; RC settling grows as `rows²`. The analytic crossing
point is **526.3 rows** — which is why the reference tile is 512 rows and not 128
(which is 17.9x faster) or 2048 (which is 4x worse on energy).

## 11. Verdict

**CONDITIONAL.** The hybrid is 33-997x cheaper per token than a DRAM-fed accelerator and
6.4-17.6x cheaper than the fairest digital alternative (NVM residency) at batch 1 for
≥1.3B models. It **loses** to NVM-resident digital for the 125M model at batch ≥ 8
(0.56x) and for 1.3B from batch 8 (1.23x at batch 128). Three conditions attach:

1. **A converter architecture must exist** that brings the ADC bank under ~50 W and
   ~50% of die area. Nothing in this study shows one does. *(phase 4, blocking)*
2. **6-bit analog must preserve accuracy** to under 5% perplexity degradation. Untested.
   The ADC-bits sweep suggests 8 bits is affordable, which helps.
3. **Batch-1 serving must be the target.** For batched serving of small models the
   crossbar loses and the project's advantage disappears.

**The cost model refutes the framing, not the hardware.** The claim that the *analog
crossbar* is what makes Norn fast is not supported: the analog path is 2.6% of energy.
The claim that *weight residency* is what makes it fast is strongly supported — and
residency can be had digitally, without DACs, ADCs, IR drop or an accuracy tax. What
remains uniquely analog is the 6.4-17.6x at batch 1 for large models, which is real and
is worth exactly as much as the converter bank is cheap.

## 12. Provenance

- Script: `experiments/a1/run_roofline.py` (deterministic, no RNG, ~0.1 s)
- Data: `experiments/a1/raw_data/roofline.json` (96 rows), `roofline.csv`
- Figures: `fig_energy_vs_size.png`, `fig_analog_digital_split.png`
- Model constants: `norn/core/energy.py` (Horowitz 2014, Walden ADC FoM),
  `norn/core/architecture.py` (geometry, A1-A15 in `research/assumptions.md`)
- Tests: `tests/unit/test_architecture.py`, 28 passed
- Limitations: `docs/limitations.md` L1-L12
