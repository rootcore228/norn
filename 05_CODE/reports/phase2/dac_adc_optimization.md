# Phase 2 — Converter characterisation and device-model audit

**Agent:** B (Analog Simulator & Device Model Auditor)
**Branch:** `phase2-spice-llm`
**Artifacts:** `experiments/phase2/b/raw_data/{dac_study,adc_study,joint_grid,device_audit}.json`
**Scripts:** `experiments/phase2/b/{run_dac_adc_study,run_device_audit}.py`
**Tests:** `tests/phase2/test_dac_adc_characterization.py`
**Provenance:** every number is `simulated`. No measured silicon, no perplexity,
no SPICE (another agent owns `experiments/phase2/a`).

---

## 0. Answers first

| question | answer | evidence |
|---|---|---|
| **Best SQNR at K=64** | **39.94 dB** `[39.81, 40.08]` (3 seeds, df=2) | `dac_study.json` → `best_config_budget`, `label=all_on` |
| **Best SQNR at any K** | **43.31 dB** at K=16 `[41.32, 45.29]` | same, `K=16` |
| **Is 40 dB reachable?** | **Marginally, at K=16 and K=64.** At K=64 the point estimate is 39.94 dB — **0.06 dB short of 40**, so only reachable with 8-bit weights, a 255-level cell and 12-bit converters simultaneously, and it does not survive 3σ. **At K=256 it is not reachable**: best is 38.64 dB. | `best_config_budget`, `threshold_sweep`, `ceiling_scan` |
| **Dominant mechanism at the *default* point** | **Depends on K, and the crossover is a result.** From one common base (`act4/adc6`): at K=16 ΔDAC **+3.63** vs ΔADC +1.18; at K=64 **+2.74** vs +1.37; at **K=256 it reverses**: ΔDAC +1.18 vs **ΔADC +2.55**. Prior work's "the activation DAC is the binding constraint" is true only for K ≤ 64. | `dominance` (5 seeds, one change at a time) |
| **Dominant mechanism at the *best* point** | **The device, not the converters.** Disabling device variation buys **+3.64 dB**; a 1023-level cell instead of 255 buys **+2.78 dB**. Act word 12→8 costs 1.51 dB; ADC 12→10 costs 1.11 dB. | `best_config_budget` |
| **4-bit activations: what is the ceiling?** | **18.22 dB at K=64**, 17.85 at K=256, 20.63 at K=16 — with 8-bit weights, 255 levels and a **12-bit** ADC. A wider ADC cannot rescue it (4-bit acts with 12-bit ADC = 14.27 dB). | `threshold_sweep` |
| **≥25 dB?** | Yes: 6-bit acts + 8-bit weights + 255 levels + 12-bit ADC → **30.48 dB** at K=64. | `threshold_sweep` |
| **≥30 dB?** | Yes, at that same point (30.48 dB) — thin margin, wide hardware. | `threshold_sweep` |
| **≥40 dB?** | 10-bit acts + 8-bit weights + 255 levels + 12-bit ADC → **40.90 dB** at K=64 (41.11 at 12-bit acts). | `threshold_sweep` |

**The headline result stands and sharpens:** the precision problem is *not* "make
the converters wider". At 12-bit DAC and 12-bit ADC the system still reaches only
39.9 dB at K=64, because the remaining 3.6 dB is the **cell's own programmable
resolution and variation**. 40 dB needs a better *device*, not a better converter.

---

## 1. Device-model audit

All numbers from `raw_data/device_audit.json`. Script: `run_device_audit.py`.

### 1.1 Variation law — passes, to 1.7 %

Contract §4 states `G_dev = G_ideal (1 + eps_rel) + eps_abs`, with
`G_ideal = g_min + (g_max−g_min)·u_q^n`. The audit programs **20 000 devices** per
cell for `levels ∈ {16,64}` × `sigma_rel ∈ {.01,.03,.05,.10}` ×
`u ∈ {0,.25,.5,.75,1}` × `{ReRAM, PCM}` = 80 cells.

| quantity | result |
|---|---|
| `sd(G_meas)/sd(G_theory)` over 80 cells | mean **1.0011**, range **[0.9835, 1.0155]** |
| worst deviation from 1 | **1.65 %** |
| sampling error of a std estimate at N=20 000 | 0.50 % (so 1.65 % is ~3σ of the estimator) |
| worst `│mean − G_ideal│ / G_ideal` | **1.67 × 10⁻³** |
| cells clamped at 0 S by `maximum(g,0)` | **0** of 80 |

**Two modelling notes the audit surfaced:**

1. `program()` quantises `u` to the device grid *before* the static map, so the
   law's `G_ideal` is `ideal_conductance(quantize_state(u))`, **not** at the
   requested `u`. My first pass compared against the unquantised value and
   reported a 6 % bias at `levels=16`; that was **my** error, not the model's, and
   it is kept in the JSON as `state_quantisation_error_rel` so the two cannot be
   confused.
2. The clamp at zero **truncates** the law rather than being part of it. It never
   fired at `u ≥ 0.25`; at `u = 0` a 5 % `sigma_rel` puts the clamp 20σ away, so
   it is safe for these parameters. At `g_min = 0, u = 0` the law would be
   one-sided — a latent edge case, never observed.

### 1.2 The √K averaging law — holds for one population, fails for the one that matters

Two populations are measured, because they give opposite answers and quoting only
the first is how this law gets over-claimed. K ∈ {4,16,64,256,1024}, 8 seeds per
point, t(3) intervals.

| population | definition | relative exponent | 95 % CI | absolute exponent |
|---|---|---|---|---|
| **uniform** | every device targets the same G, rows aligned | **−0.495** | **[−0.528, −0.462]** | **+0.505** |
| **matvec** | random signed `W`, random signed `x`, differential pair | **+0.178** | **[+0.078, +0.278]** | **+0.476** |

The **uniform** population confirms the law to ~1 % on the exponent (theory −0.5)
and on the magnitude (`sigma/sqrt(K)`: measured 2.22 % vs 2.50 % at K=4, 0.136 %
vs 0.156 % at K=1024).

The **matvec** exponent is **positive**. The relative output error *grows* with K.
This is arithmetic, not a defect: each device's programming error is an
**absolute** current error of order `sigma·g_mid`, independent of the small weight
it carries, so summing K of them gives `~sqrt(K)·sigma·g_mid`. The *signed* signal
is a weighted sum of K zero-mean terms and also grows as `~sqrt(K)`, but carries
the **small** weight scale. Ratio: constant to growing. The `+0.18` rather than
`0` is the extra effect of normalising `W` by `1/sqrt(K)`.

Absolutes (K=4→1024): uniform relative 2.22 %→0.136 %, absolute 2.3e-8→3.66e-7 S;
matvec relative 6.22 %→17.10 %, absolute 9.1e-7→1.24e-5 S.

**Cross-check through the nodal solver** (`uniform_solver`, 5 seeds, K∈{4,16,64}):
2.63 %, 1.26 %, 0.93 % — matches the analytic law (2.50 %, 1.25 %, 0.625 %) to
within the quantisation floor. The law is not an artefact of the analytic harness.

> **"Device variation averages away as 1/√K" is false for a signed MATVEC and must
> not be used to justify large tiles.**

### 1.3 Differential split resolution — the exact condition

The split is `u± = (1 ± w)/2`; each plane is rounded to `L` states; the pair
realises `w_hat = u₊_q − u₋_q`. Enumerating all `(u₊, u₋)` pairs gives
**`2(L−1)+1`** distinct differences (verified exhaustively for L ∈ {8,16,32}:
15, 31, 63), while restricting to the `2^b−1` weight codes of a `b`-bit format gives:

| levels | weight bits | distinct codes realised | encoder error (wLSB) | exact? |
|---|---|---|---|---|
| 16 | 4 | **15** | 0.40 | no |
| 17 | 4 | 15 | 0.38 | no |
| **15** | **4** | 15 | **0** | **yes** |
| 29 | 4 | 15 | 0 | yes |
| 32 | 8 | 33 | 4.06 | no |
| 64 | 8 | 65 | 2.00 | no |
| 255 | 8 | 255 | 0 | yes |
| 256 | 8 | 255 | 0.39 | no |

**Exactness condition (derived and measured):**
`(L − 1) ≡ 0 (mod 2^b − 2)`. Verified with no counterexample for b = 4…8 over
L ≤ 400; the smallest exact L is `2^b − 1` for b ≥ 4 (15, 31, 63, 127, 255).

**Three claims this project has made about this number, and which survive:**

1. The `backend.py` docstring **originally** said a 16-level cell gives "~8.5
   distinct differential levels (3 bits)". **Wrong** — it gives 15.
2. A later docstring revision said exactness needs `L ≥ 2^b + 1` ("a 4-bit weight
   needs 17 levels"). **Also wrong** — 15 is exact and 17 is not
   (encoder error 0.054). This is recorded in `HANDOFF.md` H-3.
3. The correct statement is the modular condition above. A **power-of-two** level
   count is systematically the *wrong* choice for a power-of-two weight format.

**This is not cosmetic.** At 8-bit weights, 255 vs 256 is worth **+2.12 dB**
measured end-to-end (§4.4). Choosing 255 is free.

### 1.4 Drift — law exact, loss large, and **never applied**

`drift_factor` is exactly `(t/t0)^(−nu)`: the closed-form difference is **0.0** in
all 48 rows to machine precision (recomputed independently, not read off the
docstring).

Loss at `t0 = 1 s` (identical for ReRAM and PCM — the law is shared):

| nu | 1 s | 1 h | 1 day | 1 year |
|---|---|---|---|---|
| 0.01 | 0.00 % | 7.86 % | 10.74 % | 15.86 % |
| 0.05 | 0.00 % | 33.60 % | 43.35 % | 57.83 % |
| 0.10 | 0.00 % | 55.91 % | 67.91 % | 82.21 % |

At the `t0 = 1 µs` that `AnalogConfig` constructs, a 1-second-old write has lost
`(1/1e-6)^-0.05 = 49.9 %` at nu=0.05. Drift is **not** a small effect here.

**But it is dead code on the read path.** `grep -rn "t_read=" simulator/analog/`
returns exactly one hit (`calibration.py:236`), and `ProgramAndVerify.run` is
called from `backend._program_tile` **without** `t_read`. Measured directly
(`sections.drift_usage`): `drift_nu=0.1, drift_time_s=3600` produces a
**bit-identical** mean conductance to `drift_nu=0` (ratio 1.000000) where the
factor should be 0.1108.

> Every accuracy number in this project describes a **just-programmed array at
> t = t0**. That is a real limitation (`HANDOFF.md` H-1), not a small one.

### 1.5 Nonlinearity — a *programming* map only; the solver is linear by construction

**(a) Static programming map.** `G_ideal(u) = g_min + (g_max−g_min)·u^n` verified
to machine precision for n ∈ {0.7, 1.0, 1.3, 2.0} (`max_abs_error = 0.0`). The
ladder warps as intended: low-`u` slope relative to high-`u` is 3.46 (n=0.7),
1.00 (n=1.0), 0.289 (n=1.3), 0.016 (n=2.0).

**(b) I-V compression is NOT modelled.** The solver computes
`i_cells = crossbar.g · v_cells` — constant conductance times the field. Verified
genuinely linear by driving the same tile at 0.002…0.05 V and measuring `i/v`: the
spread is **2.2 × 10⁻¹⁶** at both n=1 and n=2.

**No double counting is possible** (the map is consumed at program time and never
re-consulted), but that is the other half of a bad sentence: **the model has no
voltage-dependent conductance at all.** Real HfO₂ cells compress at high field,
which is *why* CIM uses mV-scale reads. Norn's solver would report *better*
linearity at higher drive than a real cell delivers — a limitation that
**flatters the design**.

### 1.6 PCM is stateful — `prepare()` is not idempotent for it

`PCMDevice.program()` increments `reset_cycles` for `direction ∈ {reset, auto}`,
and the backend programs **two planes per tile** with `direction="auto"`.
Measured: one `prepare()` → 2 RESET cycles, ceiling `1.99924e-5`; a second
`prepare()` of the same layer → 4 cycles, ceiling `1.99848e-5`, mean conductance
**−0.036 %**. Small per call, but a monotone ratchet: 1000 preparations lose ~30 %
of the ceiling. `HANDOFF.md` H-2.

---

## 2. Converter characterisation

### 2.1 Activation DAC bits

**Setup:** weight_bits=4, device_levels=32, **adc_bits=8 pinned** (isolates the
DAC), N=32, batch=4, 5 seeds, t-intervals in-script.

Gaussian activations (`experiment=activation_dac_bits`):

| K | 4-bit | 6-bit | 8-bit | 10-bit |
|---|---|---|---|---|
| 16 | 14.98 `[13.55,16.41]` | 19.15 `[18.09,20.20]` | 19.55 `[18.51,20.58]` | 19.62 `[18.71,20.52]` |
| 64 | 14.46 `[13.80,15.13]` | 17.85 `[16.96,18.74]` | 18.29 `[17.82,18.76]` | 18.20 `[17.58,18.82]` |
| 256 | 13.00 `[11.96,14.05]` | 16.07 `[15.06,17.09]` | 16.49 `[15.58,17.40]` | 16.58 `[15.83,17.34]` |

Increments at K=64: **4→6 +3.39, 6→8 +0.44, 8→10 −0.09 dB**. At K=256: +3.07,
+0.42, +0.09.

With a realistic outlier pattern (`outlier_channels`: fixed log-normal channel
gains, σ=1 in log space, so 1–2 channels per 32 are 10–30× the median):

| K | 4-bit | 6-bit | 8-bit | 10-bit |
|---|---|---|---|---|
| 16 | 13.85 `[11.43,16.26]` | 17.90 `[16.45,19.34]` | 18.65 `[17.61,19.68]` | 18.71 `[17.67,19.74]` |
| 64 | **9.54** `[7.79,11.29]` | 14.91 `[13.14,16.68]` | 15.81 `[14.14,17.48]` | 15.90 `[14.28,17.53]` |
| 256 | **6.81** `[4.42,9.20]` | 12.63 `[10.19,15.06]` | 13.44 `[10.92,15.95]` | 13.53 `[11.06,16.00]` |

1. **The DAC saturates at 8 bits**: 8→10 is −0.09 dB at K=64. Above 8 bits the
   device and weight errors dominate, so a 10-bit row DAC is waste.
2. **Outliers cost 4.92 dB at 4 bits** (14.46 − 9.54 at K=64) **but only 2.48 dB
   at 8 bits**. The "outlier problem" is real and is a *low-bit-depth* problem.

### 2.2 Which converter dominates, measured from one common base

The per-axis sweeps above pin the other axis, so their deltas are not comparable.
`experiment=dominance` fixes that: from a single `base = act4/adc6` it moves one
converter at a time, 5 seeds.

| K | base | act8 | adc8 | **ΔDAC** | **ΔADC** | winner |
|---|---|---|---|---|---|---|
| 16 | 14.17 | 17.80 | 15.35 | **+3.63** | +1.18 | **DAC** |
| 64 | 11.79 | 14.54 | 13.16 | **+2.74** | +1.37 | **DAC** |
| 256 | 10.01 | 11.20 | 12.56 | +1.18 | **+2.55** | **ADC** |

**The dominance reverses between K=64 and K=256.** Phase 1 measured at K=64 and
generalised; it holds there and fails by K=256. The mechanism is the crest factor
(§2.3) for the DAC versus a column-current dynamic range that grows with K for the
ADC. Engineering consequence, which differs by regime:

* narrow layers → widen the **input** word (one DAC per row, amortised over N);
* wide layers → widen the **converter** (one ADC per column, cost scales with N).

Real transformer widths are 768–14336, i.e. the right-hand column, so for a
production design the **ADC** is the better target — the opposite of the phase-1
advice. This is a genuine reversal of a prior conclusion, and it is measured from
one base with one change at a time rather than inferred across two sweeps.

### 2.3 The crest factor, measured — and the prior formula is only valid at batch 1

`adc_sizing="distribution"` uses `rms(x_norm) ≈ 1/sqrt(2 ln K)`. Measured
(`rms_over_max`, 64 tokens):

| distribution | K=16 | K=64 | K=256 |
|---|---|---|---|
| gaussian | 0.2963 | 0.2620 | 0.2466 |
| outlier_channels | 0.1383 | 0.1015 | 0.0575 |
| student_t3 | 0.1130 | 0.0708 | 0.0500 |
| `1/sqrt(2 ln K)` | 0.4247 | 0.3467 | 0.3003 |
| `1/sqrt(2 ln(N_total))`, N = 64·K | 0.2686 | 0.2452 | 0.2270 |

The Gaussian row tracks `1/sqrt(2 ln N_total)` where N is the **total element
count**, not K. That is the correct statistic: `max|x|` is a maximum over the
whole tensor, so `rms/max` depends on `batch × K`. At batch=1 the formula is close
(0.489 measured vs 0.425 predicted, K=16) — which is why prior work (batch=1) did
not notice. At batch=64 it over-estimates the range by 22 % at K=256, i.e. ~0.35
bits of ADC spent on range never reached. `HANDOFF.md` H-8.

**This is why the crest factor drives the K-dependence:** at K=256 the typical
element occupies 0.247 of full scale, so a 4-bit word gives roughly
`log2(0.247 × 15) = 1.9` effective bits to the typical element.

### 2.4 Activation scaling methods — the outlier problem is real; percentile clipping does not fix it

**(a) Through the full backend**, 4-bit acts, outlier-channel activations, 5 seeds
(`experiment=activation_scaling`):

| K | tensor max-abs | per-token max-abs | percentile 99.9 | percentile 99.0 | per-group 16 |
|---|---|---|---|---|---|
| 16 | 14.08 `[12.13,16.03]` | 15.75 `[14.50,17.00]` | 14.41 `[12.60,16.21]` | 14.29 `[12.19,16.39]` | 14.15 `[12.08,16.23]` |
| 64 | 12.24 `[10.67,13.80]` | **13.49** `[11.90,15.08]` | 12.24 `[10.38,14.10]` | 11.64 `[7.73,15.54]` | **14.49** `[13.34,15.64]` |
| 256 | 7.34 `[4.89,9.80]` | 9.83 `[7.91,11.75]` | 8.90 `[7.42,10.37]` | 8.69 `[6.11,11.27]` | **14.40** `[12.93,15.88]` |

Measured clipping: 99.9th → **0.391 %** at K=64; 99.0th → **1.172 %**. (At K=16 the
achievable rate is quantised to 1.562 % — only 64 samples per tensor. Reported,
not hidden.)

**(b) Representation-only**, converter model with no crossbar and no ADC, 64
tokens, K=64 (`experiment=activation_representation`):

| distribution | policy | 4-bit | 6-bit | 8-bit | 10-bit |
|---|---|---|---|---|---|
| gaussian | tensor | 16.03 | 28.94 | 41.23 | 53.30 |
| gaussian | token | 19.34 | 32.25 | 44.50 | 56.61 |
| outlier_channels | tensor | **9.61** | 20.84 | 32.89 | 44.98 |
| outlier_channels | token | **14.96** | 26.91 | 39.12 | 51.18 |
| student_t3 | tensor | **5.76** | 17.18 | 29.42 | 41.52 |
| student_t3 | token | **14.81** | 27.18 | 39.50 | 51.56 |

**The decisive table** scores the clipping policies against the **unclipped**
truth. A scheme scored against its own clipped input always wins, because it has
thrown away what it could not represent:

| distribution | bits | policy | SQNR vs clipped ref | SQNR vs **true** output |
|---|---|---|---|---|
| outlier_channels | 8 | 99.9 % | 35.10 | **26.43** |
| outlier_channels | 8 | 99.0 % | 39.74 | **12.81** |
| student_t3 | 8 | 99.0 % | 41.36 | **9.17** |
| gaussian | 8 | 99.0 % | 44.58 | **27.05** |

**Percentile clipping is not a fix.** At 8 bits it *looks* like a win
(39.74 vs 39.12 for per-token) but costs **26.9 dB** against the true output.
Clipping 1 % of a heavy-tailed distribution removes the largest *signal* terms,
and those carry the variance. A clipping scheme is viable only if outlier channels
are **separated out and handled at higher precision** (the per-group scale
architecture), not clipped.

**What does work:**
* **Per-token scaling** — free at batch 1, **+1.25 dB at K=64**, **+2.49 dB at
  K=256**. Not free at batch > 1 (needs one scale per token, a read-side multiply).
* **Per-group scaling** — **+7.06 dB at K=256** (7.34→14.40), the best of the
  three, but it is *not* a scaling policy: it re-derives the per-column weight
  scale inside each group and needs `K/G ×` the ADCs and reads. The JSON records
  `n_adc_samples` and `n_groups` beside the SQNR so the cost is visible.

### 2.5 Batch coupling — per-tensor scaling corrupts *other* tokens

The same token run twice: alone, and batched with one token 10× larger.

| seed | policy | SQNR solo | SQNR batched with a 10× token | relative output change |
|---|---|---|---|---|
| 0 | tensor | 17.80 | **1.61** | 0.8888 |
| 1 | tensor | 14.43 | **0.19** | 0.9229 |
| 2 | tensor | 14.77 | **1.92** | 0.8314 |
| 3 | tensor | 12.76 | **0.17** | 0.9153 |
| 4 | tensor | 15.65 | **2.47** | 0.7831 |
| 0–4 | **token** | 15.08 (mean) | **15.08** (mean) | **0.0000** |

A per-tensor scale loses **13.8 dB** (15.08 → 1.27 mean) because the 10× token
shrinks every *other* token's normalised activations by 10× — 3.3 bits of the
shared word thrown away. **A per-token scale is exactly invariant.** This is the
strongest argument for per-token scaling in the study, and it is invisible in a
batch-1 benchmark.

### 2.6 DAC nonlinearity (INL) — nearly irrelevant

`dac_inl_lsb ∈ {0, 0.3, 1.0}`; measured peak INL confirmed 0.0000 / 0.3000 /
0.9999 LSB (`report()["inl_lsb_measured_peak"]`), so the knob does what it says.

| K | INL 0 | INL 0.3 | INL 1.0 | 0→1.0 |
|---|---|---|---|---|
| 16 | 19.47 `[18.62,20.32]` | 19.34 `[18.42,20.26]` | 19.16 `[18.36,19.96]` | **−0.31 dB** |
| 64 | 17.93 `[17.02,18.85]` | 18.02 `[17.18,18.86]` | 17.80 `[17.03,18.57]` | **−0.13 dB** |
| 256 | 16.19 `[15.68,16.70]` | 16.14 `[15.83,16.46]` | 16.05 `[15.65,16.45]` | **−0.14 dB** |

**1 LSB of peak DAC INL costs 0.13–0.31 dB** — the same order as the seed spread
(0.4–1.2 dB), so it is not separately resolvable at 5 seeds except at K=16. A
cubic-pinned INL of 1 LSB is a *bad* converter and it is nearly free here. The
DAC's cost is **word length**, not linearity: an untrimmed current-steering DAC is
fine, and area spent on 1 LSB of INL is misallocated.

### 2.7 ADC bits — a floor at 8, then saturation

`act_bits=10` pinned (isolates the ADC):

| K | 4-bit | 6-bit | 8-bit | 10-bit |
|---|---|---|---|---|
| 16 | 9.52 `[8.49,10.56]` | 17.70 `[16.82,18.58]` | 19.49 `[18.80,20.18]` | 19.75 `[19.03,20.46]` |
| 64 | 5.06 `[4.20,5.91]` | 15.22 `[14.25,16.19]` | 18.01 `[17.14,18.88]` | 18.17 `[17.16,19.17]` |
| 256 | **−1.80** `[−3.03,−0.57]` | 11.57 `[10.14,13.00]` | 16.56 `[15.39,17.74]` | 17.18 `[16.01,18.34]` |

Increments: K=64 **4→6 +10.16, 6→8 +2.79, 8→10 +0.16**; K=256 **+13.37, +4.99,
+0.61**.

**The prior finding is confirmed *as a floor*, not as "the ADC does not matter".**
8→10 buys 0.16 dB at K=64, so there is no case for a 10-bit ADC. But at K=256 a
4-bit ADC gives **−1.80 dB** — worse than predicting the mean — because the column
range grows with K while a fixed word must span it. The honest statement is **the
ADC must be ≥ 8 bits and need not be more.**

The measured ENOB *of the whole path* (from `ADCOutput.effective_bits`) is 2.7 at
K=64 with an 8-bit ADC — a reminder that path ENOB is set by the weakest link.

### 2.8 ADC sizing — worst_case wastes range and, at large K, destroys accuracy

| K | `i_fs` dist | SQNR | `i_fs` worst | SQNR | ratio | range wasted | Δ SQNR | rail frac |
|---|---|---|---|---|---|---|---|---|
| 16 | 2.260 µA | 19.82 `[18.24,21.40]` | 4.775 µA | 19.42 `[18.02,20.81]` | 2.11 | **1.08 bits** | −0.40 dB | 0.0000 both |
| 64 | 2.869 µA | 18.26 `[17.46,19.06]` | 13.708 µA | 15.23 `[13.82,16.64]` | 4.78 | **2.26 bits** | **−3.02 dB** | 0.0000 both |
| 256 | 3.976 µA | 16.58 `[15.94,17.23]` | 44.500 µA | 4.98 `[2.62,7.33]` | 11.19 | **3.48 bits** | **−11.61 dB** | 0.0000 both |

**Proof the range is wasted, not saved:** rail fraction is **exactly 0.0000 in both
policies at every K**. `worst_case` prevents clipping that never happens and pays
`log2(ratio)` bits for it. The ratio grows as ~√K (2.11, 4.78, 11.19).

The −11.61 dB at K=256 is the important number: worst-case sizing does not merely
waste range, it **costs > 11 dB** once K is large, because a 3.5-bit oversized
range leaves an 8-bit ADC with ~4.5 effective bits.

---

## 3. Joint DAC × ADC grid at K=64

Full grid actually executed: **DAC {4,6,8} × ADC {4,6,8}, 3 seeds per cell**
(`raw_data/joint_grid.json`, 27 rows). Mean with 95 % t-interval (df=2, t=4.303).

| DAC \ ADC | 4 | 6 | 8 |
|---|---|---|---|
| **4** | 3.98 `[1.28, 6.67]` | 12.30 `[9.11, 15.49]` | 13.75 `[10.95, 16.54]` |
| **6** | 5.00 `[2.51, 7.50]` | 15.22 `[13.51, 16.93]` | 17.91 `[16.08, 19.75]` |
| **8** | 5.10 `[2.71, 7.50]` | 15.15 `[13.98, 16.33]` | **18.29 `[15.98, 20.60]`** |

* The **ADC floor is 6 bits**: every ADC=4 cell is ≤ 5.1 dB regardless of DAC.
* **Raising the DAC past 6 bits is worthless below ADC=6.** DAC 6→8 at ADC=4 is
  +0.10 dB; at ADC=6 it is −0.07 dB (noise).
* **The two interact, mildly.** ADC 6→8 is +2.76 dB at DAC=6 and +3.14 at DAC=8.
* The CI is **±2.5 dB** at 3 seeds because the dominant error is a per-seed device
  draw. No sub-dB claim from this grid is supported; the intervals are reported
  precisely so that is visible.

---

## 4. Error budget

### 4.1 The two operating points

**"Default"**: 4-bit weights, 4-bit acts, 6-bit ADC, 32 levels. K=64, 5 seeds
(`error_budget`, `label=A_reference_default`): **12.04 dB**.

**"Best"**: 8-bit weights, **255** levels, 12-bit acts, 12-bit ADC, INL off,
calibration on. K=64, 3 seeds: **39.94 dB `[39.81, 40.08]`**.

### 4.2 Budget at the default point (12.04 dB)

One change at a time from the default, K=64. Deltas are read from the
`ceiling_scan` ladder (3 seeds) so each row changes exactly one thing:

| change | SQNR after | Δ vs default |
|---|---|---|
| **default (w4, a4, adc6, lv32)** | **11.73** | — |
| acts 4 → 8 (ADC held at 6) | 14.42 | **+2.69** |
| → then ADC 6 → 8 | 17.07 | **+5.34** (cumulative) |
| weights 4→8 + levels 32→256 (acts back at 4, ADC 10) | 17.52 | +5.79 |
| **w8 + lv256 + a8 + adc8** | **36.60** | **+24.87** |

(The `error_budget` row `A_reference_default` reports **12.04 dB**, 0.31 dB above
the 11.73 in the ladder because the two experiments use different seed sets. Both
are in the JSON; the ladder is quoted here because it is internally consistent.)

At the default point the error is spread across **three comparable terms** and no
single one is a majority. That is why the default point is so bad: it is bad at
everything at once. "The DAC is the bottleneck" is true only in the narrow sense
that the DAC has the largest marginal return at small K (§2.2).

### 4.3 Budget at the best point (39.94 dB)

One mechanism disabled at a time, K=64, **3 seeds**. "Share" is
`(E_all² − E_without²)/E_all²` in linear power.

| mechanism ablated | SQNR without | Δ (cost of having it) | share |
|---|---|---|---|
| **all on** | **39.94** | — | — |
| **device variation (σ=0)** | **43.58** | **+3.64 dB** | **56.7 %** |
| **levels 255 → 1023** | **42.72** | **+2.78 dB** | **47.2 %** |
| acts 12 → 10 | 39.75 | +0.19 | 4.5 % (n.s.) |
| acts 12 → 8 | 38.43 | +1.51 | 41.5 % |
| ADC 12 → 10 | 38.83 | +1.11 | 29.3 % |
| ADC 12 → 8 | 31.49 | +8.45 | (removes most of the noise) |
| IR drop (ideal wires) | 40.24 | +0.29 | 6.5 % |
| ADC INL 0.5 LSB | 40.24 | +0.29 | 6.6 % |
| DAC INL 0.3 LSB | 39.94 | +0.01 | 0.1 % |
| worst_case sizing | 38.53 | +1.41 | 38.5 % |
| **calibration off** | **23.38** | **+16.56** | (removes the signal) |

**One-line budget at 39.94 dB:** ~3.6 dB from device variation, ~2.8 dB from the
255-level ladder, ~1.5 dB from the 12-bit activation word, ~1.1 dB from the 12-bit
ADC, ~0.3 dB from IR drop and ADC INL together, ~0.01 dB from DAC INL, and the
rest from weight quantisation. **The converters are no longer the dominant term.**

The shares sum past 100 % because the mechanisms are **not fully independent** —
device variation and level resolution both act on the same weight error, so their
quadrature shares double-count. Stated openly: the *shares* are indicative, the
*single-ablation deltas* are the hard numbers.

### 4.4 Choosing an exact device ladder is worth more than a converter bit

`level_exactness`, 4 seeds, 12-bit converters. The exactness condition is
`(L−1) ≡ 0 (mod 2^b − 2)` (§1.3), so the *same physical cell* is worth more or
less depending on which weight format it stores.

**8-bit weights** (period 254):

| levels | K=16 | K=64 | K=256 | Δ vs 255 @ K=64 | exact |
|---|---|---|---|---|---|
| 254 | 39.84 | 37.92 | 36.77 | **−2.60** | no |
| **255** | **41.95** | **40.52** | **38.75** | **0** | **yes** |
| 256 | 40.19 | 38.40 | 36.83 | **−2.12** | no |
| 257 | 40.70 | 38.97 | 38.01 | −1.55 | no |
| 511 | 42.91 | 41.85 | 39.82 | +1.33 | no |
| 1023 | 43.90 | 42.56 | 40.93 | +2.04 | no |

**4-bit weights** (period 14) — the *shipped* format, so this is the operationally
relevant table:

| levels | K=16 | K=64 | K=256 | Δ vs 15 @ K=64 | exact |
|---|---|---|---|---|---|
| **15** | 18.95 | **17.57** | 16.50 | **0** | **yes** |
| 16 | 16.50 | 14.61 | 13.81 | **−2.96** | no |
| 17 | 17.79 | 15.99 | 15.08 | −1.58 | no |
| 29 | 19.20 | **18.33** | **17.03** | +0.76 | yes |
| 32 (default) | 18.71 | 18.14 | 16.49 | +0.57 | no |

**Two actionable results:**

1. **At 8-bit weights, asking for 255 instead of the obvious round 256 is worth
   +2.12 dB** — more than 8→10-bit ADC (+1.11 dB) and more than two extra
   activation bits (+0.19 dB). Encoder error goes from 0.39 of a weight LSB to
   zero.
2. **At 4-bit weights the default 32 levels is *not exact*, and 15 beats it at
   small K.** 15 vs 32: 18.95 vs 18.71 at K=16, and 15 vs 16 is **+2.96 dB** at
   K=64. But 32 wins at K=256 (16.49 vs 16.50 — a tie) only because it has more
   raw resolution; **29 levels is exact and beats 32 at all three K**
   (19.20/18.33/17.03). So the recommendation is not "always use the fewest exact
   levels" but "**never use a power-of-two level count**": 15, 29, 43, 255, 509.

**Free: a spec change, not a process change.**

---

## 5. Ceiling and thresholds

### 5.1 Ladder to the ceiling (`ceiling_scan`, 3 seeds, gaussian)

| step | configuration | K=16 | K=64 | K=256 |
|---|---|---|---|---|
| L0 | default: w4, a4, adc6, lv32 | 15.58 | 11.73 | 9.85 |
| L1 | + acts 8 | 19.36 | 14.42 | 11.43 |
| L2 | + ADC 8 | 20.95 | 17.07 | 16.68 |
| L3 | acts back to 4, but w8 + lv256 + adc10 | 21.45 | 17.52 | 17.81 |
| L4 | **w8 + lv256** (a8, adc10) | **40.33** | **36.60** | **33.84** |
| L5 | + a10, adc10 | 41.42 | 37.56 | 34.48 |
| L6 | + a12, adc12 | 41.51 | 38.44 | 36.97 |
| L7 | + no device variation | 43.38 | 40.72 | 38.42 |
| L8 | + ideal wires, no calibration | 42.96 | 40.17 | 38.07 |
| L9 | lv255 instead of 256 | **47.12** | **43.94** | **41.40** |

Two things visible only from the *ladder*:

* **L3→L4 is +19 dB.** That step is only `weight_bits 4→8` **and** `levels 32→256`
  — the *weight* path, while the activation path is already wide. Once the
  converters are wide, the weight/device path is the entire problem. This is the
  mirror image of the default-point conclusion.
* **L9 > L8.** Meeting the exactness condition (255 levels) beats removing IR drop
  *and* calibration (L7→L8 *loses* 0.55 dB because calibration is doing real work
  at 40 dB).

### 5.2 Answers

**Is 40 dB reachable at K=64?** At **39.94 dB `[39.81, 40.08]`** with 8-bit
weights, 255 levels, 12-bit acts, 12-bit ADC — **0.06 dB short** of 40 and the CI
straddles it. The `threshold_sweep` rows at 10-bit acts give 39.11 / 40.90 / 41.11
for ADC 10/12/12, so 40 dB requires **≥10-bit acts and ≥12-bit ADC**.

**At any K?** Yes at K=16: 43.31 dB (best budget), 47.12 dB with 255 levels and no
variation. **No at K=256**: best physical result is **38.64 dB**.

The K-trend is negative and it is **not** a converter effect: same converters, K=64
39.94 vs K=256 38.64. It is the √K accumulation of per-device absolute error (§1.2).

**If activations must stay at 4 bits:** **18.22 dB at K=64**, 17.85 at K=256, 20.63
at K=16 — with 8-bit weights, 255 levels and a 12-bit ADC. A wider ADC recovers
only +1.84 dB over the 6-bit case (14.27 vs 12.43).

> **4-bit activations cap the analog path at ~18 dB at K=64, and no converter,
> device or calibration choice moves it more than 2 dB.** That is the hardest
> limit in the study.

| threshold | cheapest physical configuration found | K=16 | K=64 | K=256 | cost |
|---|---|---|---|---|---|
| **≥25 dB** | 6b acts, 8b weights, 255 lv, 12b ADC | 33.14 | **30.48** | 30.09 | +2 act, +4 w, +6 adc, 32→255 lv |
| **≥30 dB** | same | 33.14 | **30.48** | 30.09 | same |
| **≥35 dB** | 8b acts, 8b w, 255 lv, 10b ADC | 40.93 | 37.96 | 35.17 | + more |
| **≥40 dB** | 10b acts, 8b w, 255 lv, 12b ADC | 42.75 | **41.11** | 39.65 | +6 act, +6 adc |

No configuration in the study reaches 40 dB at K=256, and none reaches 40 dB at
K=64 with fewer than 10 bits of activation word.

**Cost in bits, stated properly.** "Bits" is not one number: the ≥30 dB point costs
**+2 activation bits, +4 weight bits, +6 ADC bits, and 32→255 device levels**. The
level count is not a converter bit but it is the cheapest of the four (+2.12 dB for
zero extra bits, just for choosing 255 over 256).

---

## 6. What this model does NOT capture

In descending order of how much it could change a conclusion.

1. **No I-V (voltage-dependent) device nonlinearity.** §1.5 proves
   `i_cells = G·v_cells` with G constant: `i/v` spread 2.2e-16 over a 25× drive
   range. Real HfO₂ compresses at high field, which is *why* CIM uses mV-scale
   reads. The model **flatters linearity at high drive** and cannot say what
   `v_read` is usable.
2. **Drift is never applied on the read path** (§1.4). Every accuracy number is a
   just-programmed, zero-elapsed-time number. At nu=0.05, t0=1 µs, one second of
   elapsed time is 49.9 % conductance loss. Whether that is a calibratable
   common-mode gain or a real loss depends on `drift_nu_spread`, which is also not
   wired up. **The largest unquantified accuracy risk in the analog path.**
3. **No write-verify cost in the accuracy or energy numbers.** Calibration is on
   and worth +16.56 dB, but `calibration_writes` is recorded in `BackendStats.extra`
   and never converted to energy or latency. A 255-level cell needing 4 verify
   iterations is 4 reads and 4 writes per device.
4. **The activation distribution is synthetic.** `outlier_channels` is a fixed
   log-normal channel gain (σ=1 log space) — the right *shape*, not a measured LLM
   distribution. It is constant across tokens (realistic) but independent across
   seeds (not a claim about any real model). Absolute SQNR depends on this choice;
   the *ordering* of scaling policies does not (token beats tensor in all three
   distributions, by +1.5 to +9 dB).
5. **No ADC jitter, DNL or kT/C.** `adc_jitter_s=0`, `adc_dnl_sigma_lsb=0`,
   `adc_sample_capacitance_f=0` in every row. These are *static* quantisers with a
   cubic INL. Real 8-bit SAR converters at CIM speeds are dynamic; untested here.
6. **Single layer, no transformer.** SQNR is `10log10(Σy²/Σe²)` on one linear layer
   with i.i.d. Gaussian weights. Does **not** predict perplexity (§7).
7. **No wire RC, only resistance.** `r_row = r_col = 1 Ω` per segment, no
   capacitance, no crosstalk. IR drop is only 0.29 dB of the budget, so unlikely to
   matter at 16×16 — but it is an omission.
8. **Calibration is a scalar per layer, not per column.** The residual per-column
   gain error is deliberately left in the budget by design and is not separately
   reported by any row; it is inside the "device variation" term.
9. **`worst_case` sizing assumes sign-aligned inputs.** That is the correct worst
   case and the study shows it never occurs, but the converse — a deliberately
   adversarial input *could* reach it — is not tested. Rail fraction is 0.0000 for
   Gaussian inputs; a sign-aligned input would clip.

---

## 7. Could a lower SQNR preserve model quality?

I did **not** measure perplexity — that is another agent's column
(`docs/limitations.md` L4 calls it the project's largest gap). This section reasons
from the numbers above and is labelled as reasoning, not measurement.

**Argument that 12–18 dB might suffice (weights only):**
Layer-level SQNR of 12 dB is a 25 % relative error against `Σy²` of a *single
random layer with i.i.d. Gaussian weights*. Real transformer weights are not i.i.d.;
attention and FFN projections are low-rank and the residual stream is additive, so
much of a deep network's output variance never passes through the analog layer.
The 4-bit digital path already runs at 14.9 dB INT4 SQNR (`final_report.md` §6.2)
and is treated as plausible.

**Argument that it will not:**
* The dropped bits are not spread evenly. §2.5 shows a per-tensor scale costs
  **13.8 dB** on a token that happens to sit beside an outlier — a *per-token*
  catastrophic error, not a uniform noise floor. Models tolerate isotropic noise
  far better than a few destroyed tokens, so mean SQNR is the wrong statistic.
* The error is **signal-correlated**: outlier channels have the largest `|x|`, so
  the error concentrates exactly on the informative dimensions (§2.1: 4.92 dB
  penalty at 4 bits).
* Quantisation error is deterministic given the weights (a rounding, not noise), so
  it does not average down across tokens. `batch_coupling` demonstrates this: the
  same token gets a different error depending on its batch neighbours.

**What would settle it, cheaply, from these artifacts:** run the FFN layers through
`AnalogBackend` at the ≥25 dB config (6b acts / 8b weights / 255 lv / 12b ADC) and
at the 4-bit-activation 18 dB config, generate ~200 tokens, compare perplexity.
Both configs exist as named dicts (`BEST`, and `A4_dac4_w8_lv255`). On available
evidence **≥25 dB is the lowest I would defend**; 18 dB is plausible but unproven,
and §2.5's per-token failure mode is a specific reason to expect it to fail in a
way layer-level SQNR understates.

---

## 8. Model findings raised (not fixed — outside my write scope)

Detailed, with reproduction, in `experiments/phase2/b/HANDOFF.md`:

| id | finding | severity |
|---|---|---|
| **H-1** | `AnalogConfig.drift_time_s` is never passed to `device.program()`; drift is dead code on the read path | **high** (accuracy claim) |
| **H-2** | `PCMDevice` mutates `reset_cycles` during `prepare()`, so `prepare()` is not idempotent for PCM (V-016 class) | medium |
| **H-3** | Both the original "~8.5 levels / 3 bits" and the revised "needs `L ≥ 2^b+1`, so 17 for b=4" are false. Correct condition: `(L−1) ≡ 0 (mod 2^b−2)`; 15 is exact and 17 is not | high (documentation + design) |
| **H-4** | `RngStream(seed, name)` ignores `name`; two streams with the same seed and different names are identical. Silently correlates weights, activations and device noise | **high** (methodology) |
| **H-5** | `derive()` does not mix the parent's entropy, so `RngStream(5).child("a").derive("x") == RngStream(5).child("b").derive("x")` | medium (latent) |
| **H-6** | Choosing 255 device levels over 256 is worth **+2.12 dB** and costs nothing | high (actionable) |
| **H-7** | `DACConfig`/`ADCConfig` reject `bits > 12`, so 16-bit activation studies are impossible | low |
| **H-8** | `adc_sizing="distribution"` uses `rms/max ≈ 1/sqrt(2 ln K)`; correct is `1/sqrt(2 ln(batch·K))`. Measured 0.2466 vs 0.3003 predicted at K=256 batch 64 → ~0.35 bits wasted | low–medium |

**H-4 invalidated my own first run.** I built the harness with
`RngStream(seed, f"w:{K}")` and `RngStream(seed, f"act:{K}")`, believing the name
made them independent. It did not — weights and activations were bit-identical,
giving a K=64 baseline of 15.3 dB instead of 12.4 dB. Every number here was
regenerated after switching to `derive()`. Any experiment in this repo using the
two-argument constructor is suspect.

---

## 9. Reproduction

```bash
cd /home/meth/norn
./py experiments/phase2/b/run_device_audit.py      # ~1 s   -> device_audit.json
./py experiments/phase2/b/run_dac_adc_study.py     # ~30 min -> dac/adc/joint
./py -m pytest tests/phase2/test_dac_adc_characterization.py -q
```

Deterministic: every draw is `RngStream(seed).derive(name)`; the seed set
(`100..1504` depending on section) is recorded on every row. Section flags
`--only ...` and `--merge` exist for incremental runs (`--merge` replaces rows by
experiment name; without it a partial run overwrites the file).

**Cross-check that this harness reproduces prior work:** with the a3 convention
(`np.random.default_rng(seed)`, batch 1, N=32, K=64, defaults) I get **12.40 dB**,
matching `experiments/a3/raw_data/accuracy_budget.json` exactly. Stated so the
cross-report comparisons above are trustworthy.
