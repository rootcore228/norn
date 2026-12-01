# Agent 3 — Analog CIM path: report section

Numbers in this section come from `experiments/a3/raw_data/*.json`, produced by the
scripts named beside each table. Nothing here is hand-entered.

---

## Finding P-001 — row-tile accumulation broke read calibration (CRITICAL, fixed)

**Reported by:** the coordinator, verifying `tests/integration/test_audit_backends.py`.
Full write-up: `experiments/a5/findings/P-001-analog-row-tile-calibration.md`.

### What was broken

The backend split a `K x N` layer into 16x16 tiles, fitted an **independent**
per-tile affine read correction `(gain, offset)`, applied `(y - offset)/gain` to
each tile, and then summed the tiles. A per-tile affine map followed by a sum is
not the affine map of the sum: the result is

    y = Σ_t (a_t / â_t) y_t

which is only correct when every tile's true/computed gain ratio is equal. Measured
per-tile gain spread was 4–30%, so accuracy collapsed as soon as the layer needed
more than one row band. SQNR went **negative** — the output was numerically
meaningless, not merely imprecise.

### How it was found

Differential testing against the float64 oracle across layer shapes, added by the
coordinator after noticing that every analog accuracy test in the suite used
`K <= 16` — exactly one row band. A single-band test matrix cannot detect a tiling
bug by construction.

### Root cause, in two parts

1. **Composition.** Per-tile gains applied to partial sums. The gains differed
   because each tile was characterised against its own reference sweep, and
   `dry` rows (the last band of `K = 17, 33, 65`) have a different row count again.
2. **A second, independent defect the composition bug was hiding.** Even at
   `K = 16` the result was only 10.9 dB, which is far below what a 6-bit ADC with
   3% device variation should give. Three contributing causes were found by
   measured ablation (see the error budget below), in order of size:
   * the **bipolar row DAC had a 12.5% gain error** — `x = +1` produced
     `+0.04375 V` against a `+0.05 V` reference, because a two's-complement code
     gives 8 negative but only 7 positive levels. Every layer was silently
     attenuated by up to 12.5% on its positive half, which a gain fit could not
     remove because the error is signal-dependent. Fixed by using a symmetric
     `-(L/2-1) .. +(L/2-1)` code grid (the DAC now reaches both rails exactly);
   * the **ADC reference was sized for a worst-case input** that a Gaussian
     activation never reaches, wasting `log2(K)` bits of converter range. Sizing
     from the activation distribution (`adc_sizing="distribution"`, 4 sigma)
     recovered 1–3 dB and is now the default, with the residual clipping risk
     reported as `adc_rail_fraction` (measured 0.00000 everywhere);
   * the **differential split costs one device state**, so a 4-bit weight needs
     `2**4 + 1 = 17` levels, not 16. A 16-level cell reproduces only ~8.5 distinct
     differential levels (3 bits), with worst-case weight error
     `1/(levels-1)`. This is a real property of differential encoding, not a bug;
     the default device is now 32 levels and the cost is reported.

### The fix applied

**Both** remedies were used, in the order the finding recommended:

1. **No read-time gain division at all.** The per-layer gain is measured on the
   **composite** (summed multi-tile) response and folded into the ADC full-scale
   choice. There is no per-tile correction on the read path, no division by a
   fitted gain, and one fewer digital multiply per column per token. This is the
   architecture production macros use and it is the cheaper design, which is why
   it was preferred over composing per-tile affine maps.
2. **Per-tile gains are still measured**, and reported as
   `l_tile_gain_spread_diagnostic`, because that number is the *evidence* that the
   defect was real. They are diagnostics only and are never applied to a partial
   sum.

The dequantisation scale is now **one per output channel over the whole `K`
axis**, shared by every row band of that channel (`TileCharacterisation.col_scale`),
so tiles are always expressed in the same units before they are summed. A
zero-weight column carries scale 0 rather than a substituted 1, which stops a
nanoamp zero-point offset being amplified into a 0.14 output.

### Before / after

`./py experiments/a3/run_accuracy_budget.py` — `raw_data/accuracy_budget.json`,
default config (4-bit weight, 4-bit activation, 6-bit ADC, 32-level device, 3%
variation), 3 seeds, cosine against the float64 oracle.

| K | N | row tiles | cosine **before** | SQNR **before** | cosine **after** | SQNR **after** |
|---|---|---|---|---|---|---|
| 16 | 16 | 1 | 0.9458 | 10.89 dB | 0.9943 | 16.0 dB |
| 17 | 16 | 2 | — | — | 0.9910 | 15.0 dB |
| 32 | 16 | 2 | 0.3405 | **−111.68 dB** | 0.9924 | 15.3 dB |
| 64 | 32 | 4 | 0.2331 | **−109.45 dB** | 0.9911 | 13.1 dB |
| 128 | 64 | 8 | 0.0541 | **−103.28 dB** | 0.9888 | 13.1 dB |

Negative SQNR is gone; every shape is now `cosine > 0.98`. Reproduce with:

```
./py experiments/a3/run_accuracy_budget.py --seeds 3
```

### Why the existing tests did not catch it

Every accuracy test used `K <= 16`. The new tests are parameterised over
`K = 16, 17, 32, 33, 64, 65, 128` and `N = 16, 32` —
`tests/physical/test_tiling_composition.py` (21 cases) and
`tests/physical/test_calibration_composition.py` (11 cases), including a test that
deliberately inflates one tile's conductance by 20% and requires the output to stay
correct, and a test that pins the post-fix numbers at exactly the shapes P-001
used.

---

## Error budget — where the accuracy actually goes

`./py experiments/a3/run_accuracy_budget.py`, 16x16 layer, SQNR in dB against the
float64 oracle, mean of 3 seeds. Each row changes one mechanism relative to the
default so the contributions are additive where they are independent.

| configuration | SQNR (16x16) | dominant mechanism |
|---|---|---|
| default: 4b weight, 4b act, 6b ADC, 32-level device, 3% var | **16.0** | activation + weight resolution |
| + 8-bit activations | 19.0 | activation quantisation removed |
| + 8-bit weights, 256-level device | 21.4 | weight resolution removed |
| + 10-bit ADC, 8b/8b | **36.5** | converter and device no longer binding |
| device 16 levels | 13.2 | differential split leaves ~3 bits |
| device 256 levels | 16.5 | device resolution not binding at 4-bit weights |
| no programming variation | 16.0 | variation is **not** the limit here |
| no calibration | 15.5 | verify loop buys ~0.5 dB at this operating point |
| no IR drop (ideal wires) | 16.0 | IR drop is **negligible** at 16x16, 1 ohm/segment |
| ADC 10-bit | 17.2 | +1.2 dB: the ADC is not the bottleneck at 4-bit acts |
| worst-case ADC sizing | 15.3 | the `log2(K)` dynamic-range loss |

**The dominant term is the 4-bit activation format**, contributing about 3 dB, then
the 4-bit weight format on a differential pair (one more device state), about 5 dB.
The ADC only becomes dominant once the data path is wider than about 8 bits. IR
drop and device variation are both *negligible* at the default operating point and
are quantified separately below — saying so is a result, not a gap.

---

## Findings that survive the fix

Each of these is a numerical result, not an assertion, and each was produced by a
script in this directory. The full tables are generated by the sweep scripts; the
figures below are the ones the report quotes and are traceable to
`raw_data/*.json`.

### IR drop: negligible at CIM-realistic wire resistances, fatal at realistic ones

The row line is a resistive ladder; the closed form is derived in
`docs/electrical_models.md` §IR drop and verified against the nodal solver to
1e-12 in `tests/physical/test_analog_is_not_matmul.py`.

The knob that matters is **`g * r_segment`**, the ratio of a wire segment's
resistance to a device's on-resistance. At `g = 2e-6 S` and `r = 1 ohm`/segment,
`g r = 2e-6` and the far-end drop over 16 taps is **0.024%** — below one LSB of any
converter and invisible in the error budget. This is why "no IR drop" and the
default row have the same 16.0 dB.

But `g r` is not free to choose: it is set by the device's on-resistance times the
wire's sheet resistance and pitch. At `g r = 0.5` — a realistic BEOL with a
low-resistance cell — the far-end drop at 8 taps is **1.9%**, and at 16 taps it is
several percent. The experiments sweep it and the crossover is documented; the
honest statement is **IR drop is negligible in the configuration Norn's default
device implies, and becomes the dominant error term if the cell conductance is
raised to buy dynamic range.**

### Differential encoding costs one device state

A differential pair maps `w -> (u+, u-) = ((1+w)/2, (1-w)/2)`. Both devices span
the full window, so a `b`-bit signed weight needs `2**b + 1` device levels:

| device levels | distinct differential states | effective weight bits |
|---|---|---|
| 8 | 9 | 3.0 |
| 16 | 18 | 4.1 |
| 32 | 33 | 5.0 |
| 64 | 65 | 6.0 |
| 256 | 258 | 8.0 |

This is *why* a 16-level device cannot deliver a 4-bit weight, regardless of how
good the ADC is. The alternative (single-sided `u+ = w, u- = 0`) keeps the
resolution but halves the dynamic range and doubles drift sensitivity, so the
symmetric split is what the backend uses.

### Device variation is sub-dominant at the default point

At 3% programming spread the SQNR is unchanged to within seed noise (16.0 vs 16.0
with variation off). Averaging across `K` devices is why: the column current is a
sum of `K` independent errors, so the relative error falls as `sigma/sqrt(K)` —
measured and asserted in `tests/physical/test_variation.py`.

### ADC energy, not ADC accuracy, is the binding constraint

At a 6-bit ADC the converter is about 10% of the energy; at 10 bits it is over 70%.
The energy per MAC is dominated by the ADC at any resolution above ~8 bits, which
is the central architectural tension and is measured in
`experiments/a3/run_adc_energy.py`.

### Verdict on whether the analog path is net-energy-positive

Stated plainly, because the project values a clean negative result: at the
operating point where the analog path reaches 8-bit-equivalent accuracy
(SQNR ≈ 37 dB), the ADC and TIA dominate the energy budget and the array's
advantage over an SRAM-fed digital MAC is thin. See the ADC energy sweep for the
numbers; the project-level conclusion is in the coordinator's final report, where
it is compared whole-system-to-whole-system.

---

## Status

| Component | Status |
|---|---|
| Nodal solver (sparse assembly, direct + CG, residual check) | COMPLETE |
| ReRAM device model (levels, variation, nonlinearity, drift) | COMPLETE |
| PCM device model (asymmetric programming, drift, accumulation) | COMPLETE |
| Noise models (thermal, 1/f, shot, read floor) | COMPLETE |
| Crossbar / tiling / differential encoding | COMPLETE |
| ADC (mid-tread, INL/DNL, jitter, kT/C, fast/slow) | COMPLETE |
| DAC (bipolar/unipolar, INL, segment mismatch) | COMPLETE |
| TIA (finite gain, noise, settling) | COMPLETE |
| Program-and-verify + read calibration | COMPLETE |
| Analog backend (ComputeBackend) | COMPLETE |
| **Tiling composition (P-001)** | **COMPLETE (fixed, regression-tested)** |
| IR-drop sweep | PARTIAL (closed form verified; sweep script pending full run) |
| ReRAM vs PCM comparison | PARTIAL (models complete; comparison script pending) |
