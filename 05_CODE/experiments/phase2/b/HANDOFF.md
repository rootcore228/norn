# Agent B — Handoff

**Scope:** independent audit of `simulator/device_models/` and converter
characterisation of `simulator/analog/`. I did **not** touch SPICE, the analog
solver's physics, or any file outside
`experiments/phase2/b/`, `reports/phase2/dac_adc_optimization.md`,
`tests/phase2/test_dac_adc_characterization.py`.

---

## What works

`./py experiments/phase2/b/run_device_audit.py` — ~1 s, writes `raw_data/device_audit.json`.
`./py experiments/phase2/b/run_dac_adc_study.py` — ~25 min, writes
`raw_data/{dac_study,adc_study,joint_grid}.json`. Section flags:
`--only act_bits,scaling,...` and `--merge` (merges by experiment name; without
`--merge` a partial run **overwrites** the file).

Both scripts are deterministic, use `norn.core.rng.RngStream` exclusively, and
record the seed on every row. 16 regression tests in
`tests/phase2/test_dac_adc_characterization.py` pin the conclusions and run in
~60 s. Full suite still passes (exit 0 on `./py -m pytest tests`).

---

## Findings that need a decision from whoever owns the code

These are ordered by how much they could change a published number. I did **not**
edit `simulator/analog/` — per the brief, they are written here instead.

### H-1 (HIGH) — drift is dead code on the read path

`AnalogConfig` accepts `drift_nu` and `drift_time_s`. `AnalogConfig.device()`
passes `drift_nu` into the device. But **nothing ever passes `t_read` to
`device.program()`**:

```
$ grep -rn "t_read=" simulator/analog/
simulator/analog/calibration.py:236:  g_open = ...dev.program(u, rng=rng, t_read=t_read)
```

`ProgramAndVerify.run` is called from `backend._program_tile` **without** a
`t_read`, so the drift branch never executes. Measured
(`device_audit.json` → `sections.drift_usage`): `drift_nu=0.1`,
`drift_time_s=3600` produces a **bit-identical** mean conductance to
`drift_nu=0` (ratio 1.000000). If applied, the factor would be 0.1108.

**Consequence:** every analog accuracy number in this project describes a
just-programmed array at t=t0. The paper says drift is "a common-mode gain error
removed by calibration", which may be right — but it has never been *measured*,
because the knob does nothing.

**If you fix it**, note the ordering requirement: drift must be applied at read
time, not program time, or a re-read at a later `t` is impossible. The clean shape
is `program(u)` (no drift) + a read-path `G_effective = G * drift_factor(t)`, and
`drift_nu_spread` needs an RNG stream that is *idempotent per device* (use
`derive(f"drift:{layer}:{tile}:{k}:{n}")`, not the shared session stream) or the
same device will drift differently on every read.

### H-2 (MEDIUM) — `prepare()` is not idempotent for `device_kind="pcm"`

`PCMDevice.program()` increments `reset_cycles` when `direction ∈ {reset, auto}`.
`AnalogConfig.device()` constructs PCM with the default `direction`, and
`_program_tile` programs **two planes per tile**, so one `prepare()` consumes two
RESET cycles and lowers `ceiling()` by `(1+2e-4)^-2`.

Measured (`sections.pcm_state`): after 1 prepare `reset_cycles=2`, ceiling
`1.99924e-5`; after re-preparing the same layer `reset_cycles=4`, ceiling
`1.99848e-5`, mean conductance −0.036 %. So `prepare(w)` twice gives different
weights — the exact class of bug finding V-016 fixed for ReRAM.

Small per-call, but monotone: 1000 preparations lose ~30 % of the ceiling. The
wear counter is a legitimate model; the bug is that a *read-only* re-prepare is
treated as a write. Suggest: separate `program()` (writes, increments) from a
`read_state()` path used by `prepare()` when the target state is unchanged.

### H-3 (HIGH, documentation + design) — the level-count claim has been wrong twice

There have been three statements about how many device levels a `b`-bit weight
needs. Two are false:

1. **Original `backend.py` docstring:** a 16-level cell gives "~8.5 distinct
   differential levels (3 bits)". **False.** Exhaustive enumeration gives
   **15** distinct levels (3.91 bits) for the 15 weight codes.
2. **Current `backend.py` docstring** (`AnalogConfig.device_levels` comment line 167
   and `_split` docstring line 426): "`L >= 2**b + 1` … a 4-bit weight therefore
   needs **17** device levels". **False, and not even sufficient.** Measured:
   - `L = 15` → encoder error **0.0** (exact)
   - `L = 16` → 0.057
   - `L = 17` → 0.054 (not exact!)
   - `L = 18` → 0.050 (not exact)
   - `L = 29` → **0.0** (exact)
   So the condition is neither necessary (15 works) nor sufficient (17, 18 do
   not).
3. **Correct condition**, derived and verified with no counterexample for
   b = 4…8 over L ≤ 400: **`(L − 1) ≡ 0 (mod 2^b − 2)`**. For 4-bit weights the
   exact counts are 15, 29, 43, …; for 8-bit, 255, 509, ….

The current docstring also says "the worst-case reconstruction error is half a
step, `1/(L−1)`, i.e. 0.0667 at L=16". The *measured* worst-case encoder error at
L=16 is **0.0571**, i.e. **0.40 of a weight LSB** (LSB = 2/14), not 0.0667.

**Reproduction:**
```python
from simulator.device_models.reram import ReRAMDevice
import numpy as np
def err(L, b):
    d = ReRAMDevice(levels=L); q = (1 << (b-1)) - 1
    w = np.arange(-q, q+1) / q
    d1 = d.quantize_state(0.5*(1+w)) - d.quantize_state(0.5*(1-w))
    return np.max(np.abs(d1 - w))
for L in (15, 16, 17, 18, 29): print(L, err(L, 4))
```

**Why it matters beyond bookkeeping** — see H-6, it is worth +2 to +3 dB.

### H-4 (HIGH, methodology) — `RngStream(seed, name)` ignores `name`

```python
RngStream(5, "w").normal(size=3)  ==  RngStream(5, "act").normal(size=3)  # True
```

The two-argument constructor sets `_name` (a label) but the generator is seeded
from `SeedSequence(seed)` only. **Any code that builds independent streams as
`RngStream(seed, "a")` and `RngStream(seed, "b")` gets the same stream.**

This bit me: my first harness drew weights and activations from "different"
streams and produced a K=64 baseline of **15.3 dB instead of 12.4 dB**. Every
number in my report was regenerated after switching to
`RngStream(seed).derive(name)`, which hashes the name.

**Recommendation:** either make the constructor mix the name
(`SeedSequence([seed] + words_from_sha256(name))`), or raise/warn when `name` is
passed and differs from `"root"`. The docstring currently advertises `name` as if
it names a stream; it does not. I checked every caller in the repo and they all
use `derive()`, so no *existing* result is wrong — but the footgun is armed.

### H-5 (MEDIUM, latent) — `derive()` does not mix the parent's entropy

```python
RngStream(5).child("a").derive("x")  ==  RngStream(5).child("b").derive("x")  # True
```

`derive` builds `SeedSequence([self._seed] + hash_words + [len(parent_entropy)])`.
`len(parent_entropy)` is the same for both parents, so the parent's *identity* is
not mixed in. Two sibling streams deriving the same name collide.

No current caller does this (`grep` shows every `derive` starts from a fresh
`RngStream(seed)`), so nothing is broken today. Fix: include
`len(self._seq.spawn_key)` and the parent's spawn key in the entropy list.

### H-6 (HIGH, actionable) — never specify a power-of-two device level count

Because exactness requires `(L−1) % (2^b−2) == 0`, a power-of-two level count is
*always* wrong for a power-of-two weight format. Measured end-to-end
(`dac_study.json` → `level_exactness`, 4 seeds, 12-bit converters):

**8-bit weights:**

| levels | K=16 | K=64 | K=256 | exact |
|---|---|---|---|---|
| 255 | 41.95 | **40.52** | 38.75 | yes |
| 256 | 40.19 | 38.40 | 36.83 | no (0.39 wLSB err) |
| **255 vs 256** | +1.76 | **+2.12** | **+1.92** | |

**4-bit weights** (the shipped format):

| levels | K=16 | K=64 | K=256 | exact |
|---|---|---|---|---|
| 15 | **18.95** | 17.57 | 16.50 | yes |
| 16 | 16.50 | 14.61 | 13.81 | no |
| 29 | **19.20** | **18.33** | **17.03** | yes |
| 32 (shipped default) | 18.71 | 18.14 | 16.49 | no |

15 vs 16 is **+2.96 dB** at K=64; 29 beats the shipped 32 at all three K. Note
that "fewest exact levels" is not the rule either — 15 wins at K=16, 29 wins at
K=64 and K=256. The rule is: **pick an exact count, then pick the largest exact
count you can afford.**

Recommendation for `AnalogConfig`: change the default `device_levels` from 32 to
**29** (exact for 4-bit weights, and bigger than 15), and document that an 8-bit
weight format needs **255** not 256.

### H-7 (LOW) — `DACConfig`/`ADCConfig` cap at 12 bits

`bits` is validated `2 <= bits <= 12`, so a 16-bit activation study is impossible
without editing the model. Not a defect (12 bits is a plausible hardware limit)
but it means "the DAC is not the limit above 8 bits" cannot be tested beyond 12.

### H-8 (LOW–MEDIUM) — the ADC range formula assumes batch = 1

`backend._size_and_characterise` uses `x_rms_norm = 1/sqrt(2 ln n_rows)` where
`n_rows = shape.in_features`. That is the expected `rms/max` of a Gaussian
**vector of length K**, i.e. of one token. `max|x|` is actually taken over the
whole tensor, so for batch B the correct statistic is `1/sqrt(2 ln(B·K))`.

Measured (`activation_representation`, 64 tokens, Gaussian):
K=16 0.2963 / K=64 0.2620 / K=256 0.2466, versus the formula's 0.4247 / 0.3467 /
0.3003. At K=256 the range is over-estimated by 22 % (~0.35 bits of ADC
resolution spent on range the input never reaches).

Impact is small (it makes `v_fs` too wide, which costs a fraction of a bit) and
it is *not* the same as the worst-case bug in §2.6 — but it is a real bias in the
same direction, and it grows with batch. Fix: use `n_rows * batch` if batch is
known at prepare time, which it is not; the safe alternative is to size from the
**measured** activation rms during the characterisation sweep.

---

## What I could not verify

* **Perplexity.** Layer-level SQNR does not predict model quality. The report
  §7 argues the point but does not measure it; `docs/limitations.md` L4 already
  names this as the project's largest gap. The two configurations worth running
  are `dac_study.py:BEST` (≥40 dB) and the 4-bit-activation ceiling (~18 dB).
* **Adversarial / sign-aligned inputs.** `adc_rail_fraction` is 0.0000 for
  Gaussian activations, so `adc_sizing="distribution"` never clips *there*. A
  deliberately sign-aligned input would reach the worst case that
  `adc_sizing="worst_case"` protects against. Untested.
* **I-V nonlinearity.** Proven absent (`i/v` spread 2.2e-16 over a 25× drive
  range), so the model cannot say what `V_read` is usable on a real cell.
* **Dynamic converter effects.** Jitter, DNL and kT/C are all disabled in every
  row of this study. The converters here are static quantisers with cubic INL.
* **SPICE.** Another agent owns `experiments/phase2/a`; I did not read or write
  any SPICE file.

---

## Numbers that are easy to misquote

* **12.40 dB** is the *prior* default at K=64 with the a3 convention (batch 1,
  `np.random.default_rng`). With my convention (batch 4, `derive` streams) the
  same config gives **12.04 dB**. Both are in the JSON; quote the one whose
  convention you state. They agree to 0.36 dB, which is inside the seed spread.
* **"40 dB is reachable"** is true at **39.94 dB [39.81, 40.08]** at K=64 — i.e.
  the point estimate is 0.06 dB *short*. Do not write "40 dB achieved".
* **The best-config CIs are 3-seed intervals** (df=2, t=4.303). They are wide.
  `level_exactness` uses 4 seeds. `activation_dac_bits`, `adc_bits`,
  `adc_sizing` and `dac_inl` use 5. `activation_representation` uses 20.
* **`activation_scaling:group16` is not a scaling policy.** It re-derives the
  per-column weight scale inside each group, so it costs `K/G×` the ADCs and
  reads. The JSON records `n_adc_samples` and `n_groups` next to the SQNR so the
  cost is visible. Do not quote its +7 dB at K=256 as a free win.
* **Percentile clipping looks good only against its own clipped reference.**
  `sqnr_db` is vs the clipped input; `sqnr_vs_unclipped_db` is vs the true
  output. For outlier activations at 8 bits those are 39.74 vs **12.81**. Always
  quote the second.
* **"The DAC dominates" is only true for K ≤ 64.** From one common base
  (`dominance`, 5 seeds): ΔDAC vs ΔADC is +3.63 vs +1.18 at K=16, +2.74 vs +1.37
  at K=64, and **+1.18 vs +2.55 at K=256**. Always state the K.
* **The differential-split encoder error is 0.40 of a weight LSB at L=16**, not
  the `1/(L−1) = 0.0667` that the current `backend.py` docstring states.
* **`device_levels=29` beats the shipped default 32 at every K measured**
  (19.20/18.33/17.03 vs 18.71/18.14/16.49). If you change one line of
  `AnalogConfig`, change that default.

## Verification

`./py experiments/phase2/b/verify_report_numbers.py` re-derives **201** numeric
claims from the four JSON files and exits 1 with a list of mismatches if the
report has drifted. Run it after any edit to the report or the models.
