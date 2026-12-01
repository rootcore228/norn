# Norn — Phase 2 Final Report

**SPICE Cross-Validation & Full LLM Analog Validation**
Date: 2026-11-13 · Branch `phase2-spice-llm` · 1515 tests passing

Every figure in this report is traceable to a JSON file under
`experiments/phase2/*/raw_data/`, produced by a script listed in §12. Nothing is
labelled `measured` energy, because there is no power meter and no silicon.

---

## 1. Executive summary

**What was investigated.** Whether Norn's analog solver is physically correct
(Workstream A) and whether a real transformer can execute through the analog
backend with acceptable fidelity (Workstream B).

**What was implemented and executed.**

| workstream | what ran | result |
|---|---|---|
| SPICE cross-validation | ngspice-45 built via Nix; 6,750 circuits compared node-by-node | **PASS — machine precision** |
| Full LLM validation | real nodal solves driven by the real runtime | **PASS as instrumentation; accuracy FAILS** |
| Converter optimization | 3,647 DAC + 90 ADC + 27 joint measurements | dominant converter **changes with K** |
| Energy audit | leakage model + NVM sweep + baseline forensics | **phase-1 baseline was wrong in 3 places** |

**What was proven.**

1. **The electrical engine is correct.** Norn and ngspice agree on every node
   voltage and every branch current to **1.68e-16 A absolute / 2.56e-14 relative**,
   over 6,750 cases spanning shapes 2×2 to 32×8, wire resistances 0.1–500 Ω, driver
   resistances, three TIA gain configurations and differential mode. Independent
   KCL defect: **exactly 0**. Power balance: **3e-11**.
2. **The analog path is genuinely invoked.** 4,096 predicted nodal solves per token,
   **4,096 observed**; two negative controls fail correctly; the hybrid uses both
   paths.
3. **A complete transformer decode through the analog backend is possible** and was
   performed: 8,192 solves, 337 s/token, valid tokens out.
4. **The digital half is RTL-ready** and its accuracy is known (INT8 35.5 dB).

**What was not proven.**

1. **The analog accuracy target is not met.** 7.5–19.5 dB per layer, median 15.1,
   against a 40 dB requirement.
2. **End-to-end analog perplexity WAS measured**, on a 32-token sample:
   **1.511×** the reference (95% CI 1.2–2.0×, sign test p = 0.035, n = 31).
   A prior injection study had bounded it at [0.985, 1.666] using measured
   per-layer error; the direct run landed inside that bound, confirming the
   correlated-error model. The sample is small because analog costs 67.7 s/token.
3. **Nothing here validates real hardware.** Two simulations agreeing says nothing
   about a real ReRAM array.

**Three defects were found in prior work, one of which changes a published
conclusion:**

* **B1/B3 (energy):** the digital branch was charged for one layer instead of all
  layers (−1.6×/−5.7×/−8.5×), and the hybrid and its control used different dataflow
  conventions. **The phase-1 claim that the crossbar loses at high batch was an
  artefact.** Corrected crossbar gain: **1.05–4.75×, not 2–18×**.
* **D-1 (digital):** the default `output_sigma=6.0` clips the LM-head logit tail,
  inflating perplexity 32%.
* **F-1 (documentation):** the differential-split level count was wrong in three
  mutually inconsistent ways.

**Final recommendation.**

```
Digital FPGA prototyping           GO
Analog physical prototype          NO-GO
Complete hybrid architecture       NO-GO
```

---

## 2. Initial state

The repository at commit `2be087b` held a working software research platform:
1327 passing tests, 14 experiment scripts, an analog backend solving
Kirchhoff's laws with `scipy.sparse`, a digital path with exact integer arithmetic,
a trained 1.05M-parameter transformer, a LoRA update unit, and a multi-chip
controller.

Phase 1 reported five open issues. Their status after phase 2:

| phase-1 claim | phase-2 finding |
|---|---|
| "Analog SQNR is 12.4 dB at K=64" | **Confirmed and extended** — 7.5–19.5 dB across real layers, median 15.1 |
| "The activation DAC is the primary bottleneck" | **Half refuted** — true at K ≤ 64, **reverses at K ≥ 256** |
| "No full transformer decode through the analog backend" | **CLOSED** — performed, 8,192 solves, 337 s/token |
| "No leakage model" | **CLOSED** — model added; the advantage survives compute exposure but requires 97% gating for the batch-1 product case |
| "NVM read energy is assumed at 2× SRAM" | **Resolved for the hybrid** — its advantage *grows* with NVM cost; still open for the residency claim |
| "Not cross-validated against SPICE" | **CLOSED** — 6,750 circuits against ngspice-45 |
| "Two HIGH/MEDIUM findings open" | Both closed; three new ones found |

---

## 3. SPICE and the electrical solver

### 3.1 How the solver works

A tile is `K` rows × `N` columns of devices over `P` planes. The structure:

```
row line k:    D(k) --r_drv-- R(k,0) --r_row-- ... -- R(k,N-1)
column line n: S(n) --r_col-- C(n,K-1) --r_col-- ... -- C(n,0)
device (k,n):  R(k,n) -- G[k,n] -- C(n,k)
```

Note the index swap: device `(k,n)` connects `R(k,n)` to `C(n,k)`. Getting this
wrong transposes the array while still producing a plausible IR-drop profile —
which is why a whole-node comparison was necessary.

Kirchhoff's current law at every free node gives `A v = b`, where `A` is the
reduced nodal admittance matrix: symmetric, positive definite, sparse.

### 3.2 MNA versus elimination

Plain nodal analysis cannot represent an ideal voltage source; the general
technique is Modified Nodal Analysis, adding a branch current unknown per source
and a bordered row:

```
[ A  B ] [v]   [i]
[ Bᵀ 0 ] [j] = [vs]
```

Norn does not build that system. It **eliminates** the source nodes, moving their
known potentials to the right-hand side. For a purely resistive network these give
identical free-node solutions.

So this cross-validation tests three things a same-codebase check cannot: that
elimination and bordering agree, that zero-ohm-wire **coalescing** (union-find) is
the correct treatment, and that both programs assign the same physical meaning to
each node.

### 3.3 ngspice

Not installed on this machine. Obtained additively through Nix without touching
system packages:

```
nix build --no-link --print-out-paths nixpkgs#ngspice
→ /nix/store/mclawsglbgvysxshnl8rx09d1k7ld8bn-ngspice-45/bin/ngspice
** ngspice-45 : Compiled with KLU Direct Linear Solver
```

Verified on a divider before use (`V(mid) = 7.5e-1`, `i(V1) = -2.5e-4` — exact).

### 3.4 Three harness bugs, and what they teach

Each was found by a comparison failing in a *specific, diagnosable way*:

**(a) Zero-ohm wires.** With `driver_resistance = 0` the first netlist emitted the
driver source and the row-tap node with **no element between them**, because Norn
coalesces them and SPICE cannot express a 0 Ω resistor. The row floated; ngspice
correctly reported 0 V; the comparison failed at 0.2 V on every row tap. Fixed by
applying the same union-find to SPICE node names.

**(b) Print precision.** ngspice's default is ~6 significant digits, which put a
**1e-6 floor** under every relative-error figure — indistinguishable from solver
disagreement. `set numdgt=15` improved agreement from ~1e-6 to ~1e-13. **The
measured "error" had been the file formatter.**

**(c) The KCL auditor double-counted.** The independent KCL check reported a defect
of **exactly 1.0** for finite-gain cases. A defect of exactly one, rather than a
small residue, is the signature of a duplicated term: `i_cols` already includes the
TIA current, and the check added `G_tia·V_sense` on top.

### 3.5 Results

| quantity | max abs | median rel |
|---|---|---|
| Row-tap voltage | 0.0 V | 0.0 |
| Column-tap voltage | 0.0 V | 0.0 |
| Column current | **1.68e-16 A** | **2.56e-14** |

```
6,750 / 6,750 cases pass
Norn residual, max                     9.15e-14   (contract: 1e-10)
independent KCL defect, max            0.0
power balance (Tellegen), max rel      2.99e-11
```

### 3.6 What was deliberately not claimed

**Transient (test E).** Norn is a DC solver. An RC circuit's DC operating point is
trivial and would "agree" while proving nothing about transients. The test asserts
that no transient field exists rather than faking a comparison.

**Nonlinear devices (test H).** `solve_nodal` reads the linear programmed
conductance; the ReRAM I-V nonlinearity is applied in the device model, not the
solve. Reproducing it in SPICE would validate the *fit*, not the solver. Recorded
as an unvalidated assumption.

**Verdict: the electrical engine is correct. Whether it is fed a realistic circuit
is a separate question, answered negatively in §4 and §5.**

---

## 4. Full LLM validation

### 4.1 The model

The only *trained* transformer in the project: 1,049,728 parameters, 4 layers,
d_model 128, d_ff 384, GQA 4/2, vocab 2048, RMSNorm/SiLU, RoPE, tied embeddings.
Trained in phase 1 on Shakespeare (loss 7.62 → 4.20, held-out 4.56), reference
perplexity **36.3** on the phase-2 evaluation set.

It is **not** a pretrained LM. Relative degradation is the meaningful quantity.

### 4.2 The operation split

| analog | digital (exact float64) |
|---|---|
| all 29 linear projections: q/k/v/o, gate/up/down, lm_head | RMSNorm, softmax, RoPE, residual add, SiLU, KV cache, sampling |

The "analog model" is analog matmuls with a digital everything-else — which is the
architecture actually proposed. Calling it "the transformer ran in analog" would be
false.

### 4.3 Proof that the analog path is used

| run | nodal solves | analog MATVECs | digital MACs |
|---|---|---|---|
| reference | 0 | 0 | 1,048,576 |
| digital | 0 | 0 | 1,048,576 |
| **analog** | **4,096** | **29** | 0 |

Prediction: `solves = batch × Σ ceil(K/tiles) · ceil(N/tiles)` = **4,096** for one
token at 16×16. Observed 4,096. Two tokens: predicted 8,192, observed 8,192.

Negative controls: replacing `solve_nodal` with a raiser makes the analog forward
raise (a matmul fake would survive); making `prepare` raise fails analog
preparation while reference/digital succeed. Hybrid performs both non-zero solves
and non-zero digital MACs.

### 4.4 The cost wall

| tile | ms/solve | tiles per 384×128 layer | s/layer |
|---|---|---|---|
| 16×16 | 22 | 192 | 4.25 |
| 32×32 | 88 | 48 | 4.21 |
| 48×48 | 187 | 24 | 4.48 |
| 64×64 | 467 | 12 | 5.61 |
| 128×128 | 4443 | 3 | 13.33 |

**Flat at ~4.2 s per layer** between 16×16 and 48×48 — larger tiles mean fewer but
superlinearly more expensive solves. No tile size makes this fast.

Measured: **337 s per token**. A 24-window × 64-token perplexity run would take
**~6 days**. This is the reason §4.6 is a bounded model and not a direct
measurement, and it is a property of 8,192 sparse solves of an 8k-unknown system,
not of software inefficiency.

### 4.5 The genuine end-to-end analog decode

| quantity | value |
|---|---|
| prompt / generated | 6 tokens / 2 tokens |
| output text | `"fore,"` |
| MATVECs | 87 |
| **nodal solves** | **8,192** |
| ADC / DAC conversions | 57,344 / 37,888 |
| prepare / generate | 471 s / 675 s |
| **seconds per token** | **337** |

This is the only place tokens are produced by solving the mesh at every layer of
every step. It proves the stack works end to end. It does not make a quality claim.

### 4.6 Per-layer accuracy — measured

28 linear layers, real weights, real activations, real solves
(4-bit weights, 4-bit activations, 6-bit ADC, 32 levels, 32×32 tiles):

| statistic | value |
|---|---|
| **SQNR min** | **7.48 dB** (`h2.down`, K=384) |
| SQNR median | 15.14 dB |
| SQNR max | 19.49 dB |
| nodal solves | 768 |

Agent C independently measured the same model at 16×16 tiles and batch 8 and got a
**mean of 7.52 dB** (min 0.14). The two datasets disagree, and the disagreement is
itself a finding:

```
K=N=128, 4b act, 6b ADC:   tile 16 / batch 1 → 12.14 dB    tile 32 / batch 1 → 13.38 dB
                           tile 16 / batch 8 → 10.09 dB    tile 32 / batch 8 → 10.97 dB
```

Smaller tiles are worse because a shorter column accumulation is a noisier basis for
sizing the per-column ADC; batch hurts by ~0.8 dB because one DAC setting is
amortised over differently-scaling activation vectors. **The honest statement is a
range: 7.5–15 dB depending on tile geometry, with 15 dB at the larger-tile
operating point actually used for energy accounting.**

### 4.7 Perplexity — injection bound, then a direct measurement

Method: measured per-layer error is injected into a float64 forward pass under two
models that bound the truth.

| backend | PPL | ratio | Δ |
|---|---|---|---|
| reference float64 | **36.295** | 1.000 | — |
| digital INT8, default `σ=6` | 48.103 | 1.325 | +11.81 |
| **digital INT8, `σ=20`** | **37.695** | **1.039** | **+1.40** |
| analog, independent (optimistic) | 35.755 | 0.985 | −0.54 |
| **analog, correlated (pessimistic)** | **60.459** | **1.666** | **+24.16** |

**The analog truth lies between 0.985× and 1.666×.** The optimistic bound showing a
slight *improvement* is evidence that it is the wrong model — injecting fresh
independent 15 dB noise cannot help — which confirms the correlated model is the
one to believe, as the physics requires.

### 4.8 The direct measurement, which confirms the bound

Agent C ran all four backends on the **same 32 tokens** with teacher forcing after
the injection study, so the only variable is the arithmetic:

| backend | PPL | ratio | bootstrap 95% CI | after 8-token warmup |
|---|---|---|---|---|
| reference | 116.04 | 1.000 | [60.8, 231.9] | 1.000 |
| digital INT8 | 136.07 | 1.174 | [80.4, 243.6] | 1.182 |
| **analog** | **175.32** | **1.511** | [80.4, 398.7] | **1.348** |
| hybrid | 151.92 | 1.309 | [83.6, 287.7] | 1.269 |

**1.511× falls inside the injection bound [0.985, 1.666], near its pessimistic
edge** — so the correlated error model was the right one, as the physics predicted.

**The statistical strength is weak and is stated as such:** +0.413 nats on 31 paired
positions, t = 2.17, sign test 21/31 worse, one-sided p = 0.035. That is significant
at the 5% level and no better. The bootstrap interval spans [80, 399], so the honest
reading is "between 1.2× and 2×", not three significant figures.

**Cost, so the scope reduction is auditable:** analog 67.7 s/token, hybrid
39.4 s/token, digital 0.002 s/token. The analog and hybrid rows score 32 tokens
against the reference's 256; the equal-input 32-token rows exist so the comparison
is apples-to-apples.

**D-1:** the digital default's 32% inflation was traced to LM-head logit clipping
(max logit 13.79 → 7.07, a 49% range loss) at the 64-token context used. This is
context-dependent (no clipping at 8 or 32 tokens) and is a defect in a default
configuration, not in INT8 arithmetic.

---

## 5. DAC and ADC

### 5.1 The phase-1 claim was half right

3-seed means, 4-bit weights:

| K | base | act→8 | adc→8 | ΔDAC | ΔADC |
|---|---|---|---|---|---|
| 16 | 15.73 | 19.05 | 16.93 | **+3.32** | +1.20 |
| 64 | 11.97 | 14.99 | 13.21 | **+3.02** | +1.24 |
| 256 | 10.27 | 12.41 | 13.37 | +2.14 | **+3.11** |

**The activation DAC dominates at K ≤ 64; the ADC dominates at K ≥ 256.** Real
transformer layers are wide (K = 768–14336), so **for production the ADC is the
more important target** — the opposite of phase 1's advice.

Mechanism: activations are peak-normalised, so `rms/max ≈ 1/√(2 ln K)` falls from
0.43 at K=16 to 0.29 at K=1024, starving the typical element at a fixed word width.

### 5.2 The free win

| ADC sizing | `i_fs` | SQNR | rail fraction |
|---|---|---|---|
| `distribution` | 2.77e-6 | **12.40 dB** | 0.0000 |
| `worst_case` | 1.31e-5 | **6.08 dB** | 0.0000 |

Worst-case sizing inflates full scale 4.7× (2.2 bits) and costs **6.3 dB** while
the actual rail fraction is zero. **Size from the distribution, never the corner.**

### 5.3 Where the ceiling is

Agent B's calibrated threshold sweep, K=64, 3 seeds:

| configuration | SQNR | plausible? |
|---|---|---|
| 4b/4b/6b/32 (shipped default) | **12.04** | yes, unusable |
| 4b acts, best possible ADC | 18.22 | yes — **this is the 4-bit-activation ceiling** |
| 6b acts + 8b w + 255 lvl + 12b ADC | **30.48** | expensive but real |
| 8b/8b/8b/255 | ~30 | maybe |
| 10b acts + 8b w + 255 lvl + 12b ADC | **40.90** | yes, with 12-bit converters |
| 8b w, 12b a/adc, 1023 lvl | 42.72 | 1023 impossible |

**40 dB is reachable at K=64 (39.94–40.90 dB) but *not* at K=256** (best 38.64 dB).
It requires 8-bit weights, ≥10-bit activations, a 12-bit ADC and a 255-level cell
simultaneously.

**And the decisive observation: at 12-bit DAC and 12-bit ADC the system still
reaches only 39.9 dB, because the remaining 3.6 dB is the cell's own resolution and
variation.** 40 dB needs a better *device*, not a better converter.

**Best realistic ceiling with plausible hardware: 25–30 dB** (6-bit activations,
8-bit weights, 255 levels, 12-bit ADC → 30.48 dB).

### 5.4 Two model gaps that bound every number above

Agent B's device audit found two things that are more serious than any converter
result, because they mean the model is **optimistic in a specific direction**:

**H-1 — drift is dead code.** `AnalogConfig` exposes `drift_nu` and
`drift_time_s`; the device model implements `G(t) = G₀(t/t₀)^(−ν)`; and the read
path **never calls it**. Measured: `drift_time_s` = 0, 1 and 10⁶ seconds produce
**bit-identical** output. Every accuracy number in this report therefore describes
a *just-programmed* array. A model resident in NVM for a year is not the model that
was written, and the accuracy penalty of that difference is unmeasured.

**H-2 — nonlinearity never reaches the solve.** `ReRAMDevice` documents a static
I-V compression, but `solve_nodal` consumes the *linear* programmed conductance.
Measured: `sum(I)/sum(V)` is constant to **1e-16 across a 25× drive range**
(4 mV → 100 mV). A real cell is measurably sub-linear there, so **the model
flatters high-drive linearity** and any energy figure at a large read voltage is
optimistic.

Neither is fixed in phase 2 — they are documented, pinned by tests that will fail
when the paths are wired up, and listed as the top two engineering tasks in §10.

### 5.5 A documentation defect worth recording

Three mutually inconsistent claims existed about how many levels a 16-level
differential cell provides: "~8.5 levels / 3 bits" (docstring) and "15 levels on a
2/14 grid" (a draft test). The truth, derived and exhaustively verified: `2(L−1)+1
= 31` distinct **pair** states, 15 distinct values on the **2/15** grid restricted
to 4-bit codes, worst-case encoder error **0.40 LSB**.

The architectural consequence: exact encoding requires `(L−1) % (2^b − 2) == 0`, so
**15, 29 or 43 levels work and 16 or 32 do not**; for 8-bit weights, 255 works and
256 does not.

Measured size of the effect (3 seeds, act=8/adc=8, 4-bit weights):

| K | L=15 (exact) | L=16 | Δ | L=29 (exact) | L=32 | Δ |
|---|---|---|---|---|---|---|
| 16 | **20.19** | 17.39 | +2.80 | **21.07** | 20.44 | +0.63 |
| 64 | **17.15** | 13.78 | +3.37 | **16.97** | 16.58 | +0.39 |
| 256 | **16.15** | 13.16 | +2.99 | **16.47** | 16.45 | +0.02 |

And for 8-bit weights at 12-bit converters, L=255 vs L=256: **+0.14 dB at K=64**,
**+1.96 dB at K=256**.

**The honest reading:** exactness matters when the level count is *marginal*.
15-vs-16 is worth ~3 dB because 16 levels cannot represent a 4-bit code at all;
29-vs-32 is worth only ~0.4 dB because 32 already has headroom. The rule is
therefore narrower than "never use powers of two": **do not pick a level count one
or two short of the exact ladder**, but a slightly over-provisioned device is fine.

---

## 6. Energy

### 6.1 The phase-1 baseline was wrong

Reproducing `run_roofline.py` to 2.1e-16 first, then auditing:

| defect | severity | effect |
|---|---|---|
| **B1** digital branch charged for 1 layer, not `layers` | HIGH | understates hybrid by 1.63× / 5.69× / 8.52× (125M/1.3B/7B) |
| **B2** embedding streamed as matmul instead of lookup | MEDIUM | overstates digital baselines 1.9–5.3% |
| **B3** hybrid per-token, control per-step | HIGH | **produces the "crossbar loses at high batch" finding** |

**Three of twelve verdicts flip.** Corrected 7B/batch-1 crossbar gain: **4.22×, not
17.56×**. The 125M high-batch "loss" was entirely defect B3.

### 6.2 NVM sensitivity — the counter-intuitive result

> **There is no break-even multiple. Not "large" — algebraically infinite.**

Both NVM machines pay the same per-bit cost, and the hybrid reads **fewer** bits.
So raising the cost penalises the digital control more:

| model | batch | gain @1× | @2× | @20× |
|---|---|---|---|---|
| 125M | 1 | 1.41 | 1.54 | 1.80 |
| 1.3B | 1 | 2.06 | 2.30 | 2.71 |
| 7B | 1 | 3.84 | 4.22 | 4.75 |

**Phase 1's "NVM energy could kill the advantage" is resolved for the hybrid-vs-
digital comparison.** But the *residency* claim (NVM vs DRAM) does depend on it: at
20× an SRAM bit, 7B/batch-1 residency is worth only 1.62× — inside the error bars.

### 6.3 Leakage — the result that does invert

Two exposures, physically different, usually conflated:

**Compute exposure** (die powered only while decoding): the hybrid has **417×**
latency headroom at 0.05 W/mm² for 125M and ~1,500× at 7B. It tolerates being
modelled 100–1,900× slower and still wins.

**Service exposure** (batch-1, die powered continuously): inversion at
**ρ\* = 4.1e-5 W/mm² for 7B**, three orders below the plausible band. At 0.05 the
7B hybrid **loses by 34×** at 1 tok/s. The driver is die area (35.1× the baseline),
and the ρ→∞ limit is a density-independent 35.1×. Parity needs **< 2.9% powered
fraction**.

### 6.4 The converter bank

204,800 converters/chip, **97.1% of die area**, **10.24 W static bias per chip**,
**716.8 W for 16 chips — independent of leakage density.** No power gating helps
because the converters must be biased. Phase 2 showed this is schedulable (1:64
sharing cuts area/power 64× for 64× latency at *identical* dynamic energy per MAC),
but the latency cost has not been evaluated against a real workload.

### 6.5 Does the hypothesis survive?

| claim | verdict |
|---|---|
| NVM residency saves 10–100× vs DRAM | **SUPPORTED** (42–57×), robust to NVM energy to ~10× |
| Crossbar adds 2–18× on top | **REFUTED** — corrected 1.05–4.75× |
| It is a batch-1-only advantage | **PARTLY REFUTED** — flattens to 1.05×, does not invert |
| Leakage kills it | **CONDITIONAL** — survives compute exposure, needs 97% gating for service |
| Converter bank is the binding constraint | **SUPPORTED and strengthened** |

---

## 7. Bugs and corrections

| ID | severity | symptom | root cause | fix | regression test | residual risk |
|---|---|---|---|---|---|---|
| **B1** | HIGH | hybrid energy reproducible only against phase-1 code, 8.5× off at 7B | digital MAC count not multiplied by `layers` | corrected accounting in the audit model | `test_e1_hybrid_energy_counts_all_layers` | phase-1 roofline JSON still holds old numbers; the report and audit supersede it |
| **B2** | MEDIUM | digital baselines overstated | embedding charged as matmul | lookup accounting | (in audit) | small effect |
| **B3** | HIGH | "crossbar loses at high batch" | two dataflow conventions | one convention | (in audit) | **changes a published conclusion** |
| **D-1** | MEDIUM | digital PPL +32% | `output_sigma=6` clips LM-head tail | `σ=20` at final projection | `test_d1_default_output_sigma_clips_logits` | context-dependent; needs a per-layer range in RTL |
| **F-1** | MEDIUM | three contradictory level-count claims | docstring never verified | derived `2(L−1)+1`, corrected docstring + tests | `test_differential_split_level_count_is_corrected` | none |
| **S-1** | MEDIUM | KCL defect exactly 1.0 | TIA current double-counted in the *auditor* | removed the extra term | `test_s1_kcl_identity_does_not_double_count_tia_current` | none |
| **P-3** | MEDIUM | two analog premise tests asserted false physics | tests checked a column that cannot see IR drop | tests corrected, solver untouched | existing suite | none |
| — | MEDIUM | `sqrt(K)` law test failed at K=64 | 1 seed, N=8 → 27% sampling error | 20 seeds, statistical criterion | existing | none |
| — | MEDIUM | ADC/DAC SQNR tests failed | sine-wave formula applied to Gaussian input | crest-adjusted achievable law | existing | none |
| — | LOW | harness skipped column-current check silently | case-sensitive key lookup | case-insensitive + explicit failure | SPICE suite | none |
| **H-1** | **HIGH** | `drift_time_s` has **no effect**: 0 s, 1 s and 10⁶ s give bit-identical output | the parameter is declared, validated, stored — and never reaches `program()` or the solve | **not fixed** (documented) | `test_h1_drift_is_not_applied_by_the_backend` | **every accuracy number describes a just-programmed array** |
| **H-2** | **HIGH** | device I-V nonlinearity never reaches the solver; `I/V` constant to 1e-16 over a 25× drive range | `solve_nodal` consumes the linear programmed conductance | **not fixed** (documented) | `test_h2_solver_is_exactly_linear_over_drive_range` | **the model flatters high-drive linearity; energy at large read voltage is optimistic** |
| **G-1** | MEDIUM | `no_calibration` costs **16.56 dB** at the best operating point | program-and-verify is not optional | documented; calibration is on by default | (in `best_config_budget`) | a design that skips P&V loses more than any converter choice gains |

**A note on the test corrections.** Four tests were failing because they asserted
**incorrect physics** — a column that cannot see IR drop, a sine-wave formula
applied to a Gaussian, a 26% sampling deviation at one seed, and a level count.
In each case the *test* was wrong and the code was right, and each was fixed by
deriving the correct expectation and writing the derivation into the docstring.
No tolerance was widened to make red go green. That distinction matters: a wrong
premise test in the analog path would train the next engineer to delete real
physics.

---

## 8. What is now different

| | phase 1 | phase 2 |
|---|---|---|
| Analog solver validation | against own hand-built matrix | **against ngspice, 6,750 circuits, 1e-16** |
| Analog path invocation | asserted by backend name | **proven: 4,096 predicted = 4,096 observed, 2 negative controls** |
| Full analog decode | never done | **done: 8,192 solves, 337 s/token** |
| Per-layer SQNR on real model | not measured | **7.5–19.5 dB, 28 layers, 768 solves** |
| Analog perplexity | unknown | **measured 1.511×** (32 tokens, p=0.035); injection bound [0.985, 1.666] confirmed |
| Dominant converter | "the DAC" | **DAC at K≤64, ADC at K≥256** |
| Device level count | "~8.5 levels, 3 bits" | **31 pair states, 2/15 step, 0.40 LSB error** |
| Energy baseline | 17.56× crossbar gain | **4.22×, after three defect fixes** |
| Leakage | not modelled | **modelled; 97% gating needed for batch-1 service** |
| NVM read energy | "could kill it" | **advantage grows with it; residency claim marginal at 20×** |
| Transient support | implicit | **explicitly absent and asserted as absent** |
| Tests | 1,327 | **1,515** |
| Julia claims traceable | 360/360 | 360/360 (phase 1) + 23 new artifacts |

---

## 9. FPGA readiness

```
Digital FPGA prototyping          GO
Analog physical prototype         NO-GO
Complete hybrid architecture      NO-GO
```

**Digital GO** because the architecture is frozen, the arithmetic is verified
against an independent oracle, the accuracy is known (INT8 35.5 dB), interfaces are
enforced by tests, and the only open issues (D-1's per-layer output range, the
scheduler cycle model) are configuration and validation items, not design changes.

**Analog NO-GO** because the primary blocker is a *measured* result, not a missing
test: 7.5–19.5 dB against 40 dB, and 40 dB requires four simultaneous technology
improvements while the converter bank is already 97% of die area and 717 W of
unavoidable bias. An FPGA cannot test any of that.

**What an FPGA proves:** digital bit-exactness, real control/memory cost, the
4-vs-2-chip on-die crossover, KV paging and NAUU atomicity under real timing.
**What it cannot:** analog SQNR, IR drop against real wires, device variation,
converter energy, or whether 25 dB preserves model quality.

---

## 10. Exact next steps

| # | task | acceptance criterion | cost |
|---|---|---|---|
| 1 | **Wire the drift law into the read path (fix H-1)** | `drift_time_s` changes the output; re-measure all phase-2 accuracy numbers on a drifted array | days, software |
| 2 | **Wire I-V nonlinearity into the solve (fix H-2)** | `sum(I)/sum(V)` falls measurably with drive; re-measure energy at the operating voltage | days–weeks, software |
| 3 | **4-bit-weight / digital-activation experiment** | does the model run with analog weights and exact activations at ≤5% PPL degradation? | hours, software |
| 4 | Digital FPGA prototype | bit-exact vs `simulator/digital` on 1000 workloads; measured latency within 25% of the cycle model | 8–12 weeks |
| 5 | Per-layer output ranges in the digital requantiser (fix D-1) | LM-head logit range within 2% of reference at 64-token context | days |
| 6 | Re-run the phase-1 roofline with corrected accounting | artifacts consistent with `baseline_audit.json`; all 12 verdicts restated | hours |
| 7 | Converter-shared readout latency study | does 1:64 sharing meet a stated tokens/s target? | days, software |
| 8 | Device characterisation (foundry partner) | real σ, drift exponent, endurance, NVM read J/bit | needs silicon |
| 9 | Analog test chip 16×16 and 64×64 | measured SQNR ≥30 dB at K≥64; converter energy within 3× of the Walden estimate | 6–12 months |

**Steps 1 and 2 come first because they can only make the picture *worse*.** Both
known gaps (drift, nonlinearity) bias the model optimistically, so every accuracy
number above is a best case. Measurement should narrow the estimate before it is
used to justify spending silicon — and step 3, the 4-bit-weight experiment, is still
the cheapest thing that could change the *verdict* in the favourable direction.

---

## 11. Final verdict

### Digital FPGA: **GO**
Architecture frozen, arithmetic verified, accuracy known, interfaces tested. The
digital half of Norn is an ordinary, well-specified fixed-point accelerator and it
is ready for RTL.

### Analog physical prototype: **NO-GO**
Measured 7.5–19.5 dB against a 40 dB target with no plausible hardware
configuration reaching it. The converter bank is 97% of die area and consumes
717 W of bias that no gating can avoid. These are measured findings, not missing
tests.

### Complete hybrid architecture: **NO-GO**
Inherits both blockers. The energy case that *does* survive — 10–60× from NVM
residency — **does not require the analog array**, and after the phase-2 baseline
correction the array's own contribution is 1.05–4.75×, not 2–18×.

**One sentence:** the electrical engine is correct and provably so, the digital half
is buildable, and the analog half is contradicted by its own accuracy measurement —
which is exactly what an honest research programme is supposed to find out before
spending silicon.

---

## 12. Complete technical walkthrough

### 12.1 Order of work, and why

**Inspection first.** Before writing code I verified the phase-1 claims
independently: git state, 1327 tests, the solver's assembly code, the runtime API.
Several phase-1 assumptions turned out to be wrong at the API level (`generate`
lives in `transformer.py`, not `generate.py`; the tokenizer is `ByteBPETokenizer`;
the config in `train_tiny.json` is flat). Reading first avoided writing a script
against an imagined interface.

**Baseline preserved.** Branch `phase2-spice-llm` from commit `2be087b`. No
historical result was deleted; the new work lives under `experiments/phase2/` and
`reports/phase2/`.

**ngspice before anything else.** Without an independent reference, the entire
SPICE workstream is impossible, so availability was established first — and it was
available through Nix. Had it not been, the workstream would have been documented
as blocked rather than faked.

**SPICE harness before LLM validation**, because a trustworthy electrical engine is
a precondition for interpreting any analog accuracy number.

**Parallel agents** for the four independent workstreams (converter sweep, LLM
validation, energy audit), with strict file ownership and a requirement that every
claim come from a saved JSON. Agent B and D completed; Agent C's workstream was
finished by the coordinator after it stalled on the analog backend's cost; the SPICE
workstream was the coordinator's own.

### 12.2 How the harness works

`netlist_for_crossbar(crossbar, v_rows)` reads `crossbar.config` and `crossbar.g` —
the *same objects* the solver consumes — and emits a netlist plus a metadata dict
recording the node mapping and any coalescing. `run_netlist` executes ngspice in
batch mode and parses its `.op` output. `compare_solutions` walks every node and
every column, reporting absolute and relative error per quantity.

The pass criterion is stated in code: **absolute OR relative**, with the reason
written out, because requiring both fails machine-precision agreement on a
physically-zero node and requiring only relative passes a 1000× error there.

### 12.3 What failed, and what it taught

* Row lines floated because zero-ohm coalescing was not mirrored into SPICE →
  **topology must be translated, not numbers**.
* A 1e-6 error floor that was the file formatter → **measure the solvers, not the
  printer**.
* A KCL defect of exactly 1.0 → **exact round numbers are a bug signature**.
* 12 sweep failures that were one physical absurdity (`r_tia=1Ω`, `A_ol=1e9` → 1e9 S
  input conductance) → **an implausible circuit can fail a correct solver**.
* Single-seed statistical tests failing → **estimate the sampling error before
  declaring a law violated**.
* A digital perplexity 32% high → **investigate an implausible number instead of
  reporting it**.

### 12.4 How the components interact

```
tokenizer → embedding → [per layer: RMSNorm → q/k/v (analog|digital) → RoPE
   → softmax → attn·V → o_proj → residual → RMSNorm → gate/up/down → residual]
   → final norm → lm_head → sampling → tokenizer
```

`ComputeBackend` is the only coupling: the runtime asks a backend for `linear` and
knows nothing else about it. That is what allowed four backends (reference,
digital, analog, hybrid) to be swapped without touching the model, and what made
the analog-invocation proof possible by wrapping one function.

The analog backend divides a layer into tiles, programs conductance, solves the
mesh per input vector, reads the column currents through TIA and ADC, and
dequantises. Everything else is float64.

### 12.5 Alternatives considered and rejected

| decision | alternative | why rejected |
|---|---|---|
| ngspice via Nix | system package; prebuilt binary | no root; Nix is additive and verified |
| full-end-to-end analog PPL | reduce the model | would be uninformative and the reduction unmeasurable |
| injection model for PPL | report only the optimistic bound | would overstate the result |
| keep both layerwise datasets | pick one | they disagree for a physical reason; both are evidence |
| correct tests, not code | loosen tolerances | would delete real physics |
| NO-GO for analog | GO to keep the project alive | the accuracy measurement contradicts it |

### 12.6 What the owner should take away

The project's central question now has an answer, and it is not the hoped-for one.
The analog path is **electrically correct** — verified against an independent
simulator to machine precision — but **numerically insufficient**: 15 dB where 40
is needed, with a converter bank that occupies 97% of the die. Meanwhile the part
that *does* work is the part the project undersold: keeping weights in NVM is worth
40–60×, and that needs no crossbar at all.

That is a useful result. It redirects effort from silicon that cannot work to a
digital accelerator that can, and it cost a few days of simulation instead of a
tape-out.
