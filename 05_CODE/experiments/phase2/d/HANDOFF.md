# Handoff — Phase 2 / Agent D (Energy Model Auditor)

Read `STATUS.md` first for the headline answers. This file is about what the next
agent needs to know to use, extend, or argue with this work.

---

## 1. What you can rely on immediately

`norn/energy/leakage.py` is a standalone, tested module with no coupling to the rest
of the project except `numpy`. Use it directly:

```python
from norn.energy.leakage import LeakageConfig, WorkloadEnergy, static_power_w

cfg = LeakageConfig(density_w_per_mm2=0.05)          # band: 0.01 .. 0.2
sp  = static_power_w(area_mm2=210.84, cfg=cfg, n_converters=204_800)
w   = WorkloadEnergy.compose(duration_s=6.4e-9, static=sp, logic_dynamic_j=2.7e-9)
w.total_j          # dynamic + static
w.breakdown()      # {name: {value, unit, label}} -- never a bare float
```

`WorkloadEnergy` **refuses to construct** if `static_j != leakage_w * duration_s`.
That is deliberate. If you find yourself wanting to bypass it, you are about to add a
watt to a joule; compute the interval instead.

## 2. The one modelling decision you must carry forward

Static energy needs a **duration**, and the duration is ambiguous exactly where it
matters. This audit computes both readings and never picks one silently:

* **compute exposure** — `T` = modelled decode latency. Die powered only while
  decoding. This is what a throughput benchmark implies.
* **service exposure** — `T` = `max(1/service_rate, latency)`. Die powered between
  requests. This is what a batch-1 chat product implies.

They give **opposite answers** in §6. Every future report that adds leakage must state
which reading it uses. If it does not, the number is not interpretable.

## 3. Where the prior study was wrong — and how to check

`experiments/phase2/d/run_baseline_audit.py` reproduces A1 exactly (max relative
error 2.1e-16 over 48 triples) and then ablates four corrections. If you change
anything in the energy model:

```bash
./py experiments/phase2/d/run_baseline_audit.py | head -20
```

The first line printed is the reproduction check. **If it stops saying `REPRODUCED`,
every number in `reports/phase2/energy_audit.md` is stale** and the report must be
regenerated. This is the cheapest possible guard against silent drift; please keep it.

The three defects, in order of impact:

1. **Attention charged for one layer, not `layers`** — `digital_weight_macs` never
   multiplies by `preset.layers`. Impact: 5.69× at 1.3B, 8.52× at 7B.
2. **Two NVM dataflow conventions in one comparison** — hybrid reads per token,
   control per step. This single mismatch *is* the prior "batch inversion" finding.
   My `model.evaluate(convention="a1_mixed")` reproduces the artefact exactly so the
   claim can be checked side by side with the corrected version.
3. **Embedding matrix streamed as a matmul** — it is a lookup. 5.3% of 1.3B's
   streamed bytes, 1.9% of 7B's. Note 125M is tied-embedding so the correction is a
   no-op there; do not "fix" it twice.

## 4. Where the numbers live (do not recompute — read)

| question | file → key |
|---|---|
| Break-even NVM multiple | `nvm_sensitivity.json → headline.breakeven_table` |
| Crossover batch | `nvm_sensitivity.json → headline.crossover_table` |
| Residency vs DRAM at each multiple | `nvm_sensitivity.json → headline.residency_table` (24 rows) |
| Any single grid cell | `nvm_sensitivity.json → results.<convention>.rows` |
| Leakage ratios, compute exposure | `leakage_impact.json → compute_exposure_ratios_prior` |
| Leakage ratios, service exposure | `leakage_impact.json → service_exposure_ratios_prior` |
| Density at which residency inverts | `leakage_impact.json → residency_inversion` |
| Converter-count result (716.8 W) | `leakage_impact.json → residency_inversion_converter_models` |
| Latency-error tolerance | `leakage_impact.json → latency_headroom` |
| Gating duty cycle required | `leakage_impact.json → powered_fraction_for_parity` |
| Baseline defects with numbers | `baseline_audit.json → findings` |

`reports/phase2/energy_audit.md` cites the key path for every table, so a reader can
verify any figure without reading the scripts.

## 5. The highest-value follow-ups, in order

**5.1 Bound the NVM read energy from a published macro (highest value).**
Everything about residency magnitude hinges on L5 (1–20× SRAM bit). At 20× the
residency advantage vs HBM3 is 1.62× at 7B/batch-1, which is inside the error bars.
A literature bound on a production analog-grade NVM array's read energy would settle
the single most load-bearing unmeasured constant in the project. `docs/limitations.md`
L2 already names this as the highest-value measurement; this audit confirms it and
adds the number: **the 10× self-imposed bar is crossed between 10× and 20× vs 20 pJ/bit
DRAM, and at ~3× vs HBM3.**

**5.2 Decide the converter-count question, not the leakage-density question.**
The sharpest new result is that 14.3 M converters at 50 µW is 716.8 W of bias that no
leakage density sweep can rescue. Two levers, neither requiring new physics:

* a **shared converter bank** (`experiments/a1/adc_readout.json` already models 1/8
  sharing at 8 serialised passes) — cost is latency, gain is 8× less bias;
* a **lower-bias converter** (50 µW is a mid-range SAR; sub-10 µW is published).

Re-run `run_leakage_impact.py` with `n_converters` reduced by the sharing factor. The
`static_power_w(..., n_converters=...)` signature already supports it; the script
currently passes the unshared count.

**5.3 Model the wake-up cost of power gating.** §6.6 shows the 7B machine needs a duty
cycle below 2.9% at 1 tok/s. That is only achievable if powering the array down and
back up is cheap. For an analog array with reference/bias settling, wake-up may cost
microseconds to milliseconds, which eats the gating budget. Not modelled here. This is
the difference between "the advantage can be gated back to life" and "it cannot".

**5.4 Reconcile with the accuracy result.** Every number here is at 4-bit weights and
~12 dB SQNR (`docs/limitations.md` L3). The spec forbids comparing at unequal
accuracy. Nothing in this audit changes that; do not quote a crossbar gain without
saying which SQNR it is at.

## 6. Traps I fell into, so you do not have to

* **Tied embeddings.** My first `a1_variant` added `embedding_params` on top of the
  LM head, double-counting it for `gpt2-125m`. The reproduction check caught it at
  2.4e-1 error. If you re-derive MAC counts, remember: tied ⟹ LM head *is* the
  embedding matrix.
* **A root-based break-even classifier breaks when either side has a
  density-independent floor.** "Wins below ρ*, loses above" is false once converter
  bias does not scale with process leakage — the subject can start losing and later
  win. That is why `_classify_interval` evaluates the actual ratio at both band edges
  instead. Use it; do not reintroduce `inversion_density` as the sole classifier.
* **`T = 1/service_rate` alone credits a machine with serving faster than it can
  decode.** Hence the `max(1/rate, latency)` and the `saturated` flags. The spread is
  large enough for this to matter: A1's 7B hybrid roofline is 69,431 tok/s
  (`T` = 1.44e-5 s) while its DRAM-fed arm is 271 tok/s (`T` = 3.69e-3 s) — a **256×**
  spread that an uncorrected `T = 1/rate` would erase. On this audit's corrected
  model the same pair is 24,748 and 276 tok/s, because fixing the MAC count raises the
  hybrid's latency.
* **Dividing two areas is not a time ratio.** Under service exposure both machines
  are exposed for the *same* interval, so the ρ→∞ limit is the area ratio alone. Under
  compute exposure the intervals differ and it is `A·T`. Conflating them gives a
  factor-12 error at 7B.

## 7. Things I deliberately did NOT do

* **Did not sweep ADC resolution or FoM.** The brief scoped this to leakage and NVM
  read. `nvm_sensitivity.json` holds the ADC FoM fixed at 50 fJ; §8 row 4 of the
  report gives the one-line sensitivity (7B crossbar margin 4.22× → 3.29× at 20× FoM)
  but it is not a full grid.
* **Did not model thermal throttling.** At 738 W of estimated leakage for a 70-chip 7B
  machine, cooling is a first-order design problem (`docs/limitations.md` L7). A real
  system throttles, which would reduce dynamic energy and *increase* the relative
  weight of static energy. That pushes §6.3 further in the direction it already goes.
* **Did not assign a floorplan to the digital baselines.** 420 mm² is a documented
  assumption (L10) and swept 200–800 mm². A real accelerator's area is knowable but not
  from this repo; do not treat 420 as measured.
* **Did not touch `norn/core/energy.py` or `architecture.py`**, as instructed. The
  leakage module is additive and imports nothing from them that could create a cycle.

## 8. If you disagree with the verdict

The verdict most likely to be wrong is the **compute-exposure** one, because it
depends on the hybrid's modelled latency being within 5.1× (125M), 7.9× (1.3B) or
13.5× (7B) of reality. That latency is a roofline lower bound assuming one tile pass
per layer and no stalls — optimistic by construction. `latency_headroom` in
`leakage_impact.json` lets you test any alternative latency assumption directly:
multiply the hybrid's `T` by `k` and compare against the headroom factor.

The verdict most likely to be **right** is the structural one: the hybrid reads fewer
NVM bits than the digital control at the same bit cost, so no NVM read energy can
reverse that ordering. That is algebra and it does not depend on any assumption in
this report.
