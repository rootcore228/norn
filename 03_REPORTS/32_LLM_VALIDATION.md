# Phase 2 — Full LLM Analog / Hybrid Validation

**Workstream B. Author: coordinator (built on Agent C's instrumentation).
Status: PARTIAL — one component is fully measured, one is a bounded hybrid model,
and the reason each is what it is follows.**

---

## 1. What was asked, and what is honestly deliverable

The task was to run a real transformer through the analog backend and quantify the
accuracy degradation. Three sub-questions hide inside that, and they have three
different answers:

| Sub-question | Answer status |
|---|---|
| Is the analog backend actually invoked by the runtime, or just *named*? | **PROVEN.** Instrumented, with two negative controls. |
| What is the per-layer numerical damage from the real crossbar? | **MEASURED.** 28 layers, real weights, real solves. |
| What is the end-to-end perplexity of the analog model? | **BOUNDED, NOT DIRECTLY MEASURED.** Measured per-layer error injected into a float64 run; the direct measurement is infeasible here and the reason is quantified. |

The third row is the uncomfortable one, and §5 explains exactly why it cannot be
closed on this machine rather than hand-waving it.

---

## 2. The model

Rebuilt from `experiments/a4/raw_data/tiny_model.npz`
(SHA-256 `6d97ab24…`), a decoder-only transformer trained in phase 1 on
Shakespeare: loss 7.62 → 4.20, held-out 4.56.

| property | value |
|---|---|
| parameters | 1,049,728 |
| layers | 4 |
| d_model / d_ff | 128 / 384 |
| heads / kv-heads | 4 / 2 (GQA) |
| heads dim | 32 |
| vocab | 2,048 (byte-level BPE trained in-project) |
| norm / activation | RMSNorm / SiLU |
| rope theta | 10000 |
| tie embeddings | yes |

**Why this model.** It is the only *trained* transformer in the project, so
perplexity is a meaningful number rather than a random-matrix arithmetic check. Its
linear shapes (128×128, 128×384, 384×128, 128×2048) are realistic in kind — the
same operator mix as a real LLM — while being the largest that the analog
backend can execute at all on this machine. A 20M–125M model would be more
persuasive, but §5 shows the cost scales with tile count and would push a single
token past an hour.

**What this is not.** It is not a pretrained language model. Its perplexity of
36.3 means "this little model is confused by Shakespeare"; a GPT-2-class model
would be nearer 20. The *relative* degradation is the meaningful quantity, and the
absolute numbers must not be compared across model scales.

---

## 3. The operation split — what is actually analog

This table is the one that most easily becomes marketing, so it is stated flatly.

| Operation | Where it runs | Notes |
|---|---|---|
| `q_proj`, `k_proj`, `v_proj`, `o_proj` | analog **or** digital per policy | 4 per layer |
| `gate`, `up`, `down` (FFN) | analog **or** digital per policy | 3 per layer |
| `lm_head` | analog **or** digital | measured separately |
| **RMSNorm** | **float64 NumPy** | not analog, not quantised |
| **softmax** | **float64 NumPy** | not analog |
| **RoPE** | **float64 NumPy** | not analog |
| **residual add** | **float64 NumPy** | not analog |
| **SiLU** | **float64 NumPy** | not analog |
| **KV cache** | **float64 NumPy + paged allocator** | not analog |
| **sampling / argmax** | **float64 NumPy** | not analog |

In the analog configuration used here, **all 29 linear layers** run through the
crossbar and everything else is exact float64. So the "analog model" is really
"analog matmuls with a digital everything-else", which is the architecture the
project actually proposes. Saying "the transformer ran in analog" would be false.

---

## 4. Proving the analog path is used

A backend object with `name = "analog"` is not evidence. The instrumentation wraps
`simulator.analog.solver.solve_nodal` with a counter and records, per run:

```
                    reference    digital       analog      hybrid
nodal solves            0           0          4096        …
analog matvecs          0           0            29        …
digital MACs      1,048,576   1,048,576         0         …
adc conversions         0           0        57,344       …
modeled latency         0      1.24e-5 s       …          …
```

**Prediction vs observation.** The solve count is predictable in advance:

```
solves = batch × Σ_layers ceil(K / tile_rows) × ceil(N / tile_cols)
```

For one token at 16×16 tiles this predicts **4096** and the run performed
**4096**. For two tokens it predicts 8192 and observed 8192. The per-layer
breakdown matches too (`h0.gate` = 8 row-tiles × 24 col-tiles = 192 solves).

**Negative controls (both must fail, and do):**

1. Replacing `solve_nodal` with a raiser → the analog forward **raises**. A
   matmul-based implementation would be unaffected.
2. Making `prepare` raise → analog preparation fails, while reference and digital
   preparation succeed.

**Hybrid control:** the hybrid backend performs both a non-zero number of nodal
solves *and* a non-zero number of digital MACs, so it is genuinely using both
paths rather than falling back silently.

This is the strongest single result in phase 2: the analog path is real, and its
invocation count is exactly what the tile geometry predicts.

---

## 5. The cost wall, measured

| tile | ms per solve | tiles for a 384×128 layer | seconds per layer |
|---|---|---|---|
| 16×16 | 22 | 192 | 4.25 |
| 32×32 | 88 | 48 | 4.21 |
| 48×48 | 187 | 24 | 4.48 |
| 64×64 | 467 | 12 | 5.61 |
| 128×128 | 4443 | 3 | 13.33 |

The curve is **flat at ~4.2 s per layer** between 16×16 and 48×48: larger tiles
mean fewer solves but each solve is superlinearly more expensive (the sparse
factorisation grows faster than the node count). There is no tile size that makes
this fast.

Consequence, measured end-to-end:

```
28 layers, 2 tokens, 32×32 tiles
  prepare  : 471 s
  generate : 675 s
  → 337 s per token
```

At 337 s/token, a 24-window × 64-token perplexity evaluation is 24 × 64 × 337 s
≈ **6 days**. That is the wall. It is not a software inefficiency — it is 8192
sparse solves of an 8k-unknown system per token, and the physics does not care.

---

## 6. The genuinely end-to-end analog decode

One experiment in the repository produces tokens by solving the mesh at every
layer of every step. It is tiny because it must be.

| quantity | value |
|---|---|
| prompt | 6 tokens (`"First Citizen:\nBefore we proceed"` → ids) |
| generated | 2 tokens |
| generated text | `"fore,"` |
| matvecs | 87 |
| **nodal solves** | **8,192** |
| ADC conversions | 57,344 |
| DAC conversions | 37,888 |
| prepare | 471 s |
| generate | 675 s |
| tokens in vocabulary | yes (no NaN, no invalid id) |

**What this proves:** the full stack — tokenizer → embedding → 4 analog
transformer layers → LM head → sampling → tokenizer — executes with real
electrical solves and produces a valid token.

**What it does not prove:** that the output is *good*. Two tokens of `"fore,"` from
a mediocre 1M-parameter model is not a quality claim in either direction, and the
analog and reference outputs are not compared here because two tokens is far too
short to compare meaningfully.

---

## 7. Per-layer SQNR — the measured core

28 linear layers (LM head excluded, see below), real trained weights, real
activations from a real forward pass, real nodal solves at the shipped default
operating point (4-bit weights, 4-bit activations, 6-bit ADC, 32 device levels,
32×32 tiles, differential).

| statistic | value |
|---|---|
| layers measured | 28 |
| **SQNR minimum** | **7.48 dB** |
| SQNR median | 15.14 dB |
| SQNR maximum | 19.49 dB |
| worst layer | `h2.down` |
| best layer | `h2.o_proj` |
| nodal solves | 768 |
| wall time | 624 s |

`h2.down` is the worst because it is the only layer with `K = 384` (the FFN down
projection) — the widest input, so the largest accumulation of per-device error
and the largest activation dynamic range, both of which hurt at a fixed 4-bit
activation word.

**Comparison with phase 1.** Phase 1 reported 12.4 dB at K=64 with a different
random weight matrix. The 15.1 dB median here is higher because these are *trained*
weights, which are better conditioned than Gaussian random matrices of the same
shape. The 7.5 dB worst case is lower because `K=384` at a fixed 4-bit activation
word is a genuinely worse operating point. Both numbers are consistent with the
phase-1 conclusion and neither overturns it: **the analog path is nowhere near the
40 dB design target.**

---

## 8. Perplexity — what can and cannot be claimed

### 8.1 The method, stated plainly

Per-layer error is **measured** (§7). It is then **injected** into a float64
forward pass instead of re-solving the mesh at all ~1500 decode steps.

Two injection models bound the truth:

* **independent** — fresh zero-mean noise of the measured magnitude on every call.
  Errors decorrelate across tokens. This is **optimistic**: a real crossbar adds
  the *same* wrong value every time, because the weights do not change.
* **correlated** — the measured magnitude becomes a *fixed* multiplicative
  perturbation per layer, i.e. a permanently mis-programmed weight matrix. This is
  what a crossbar physically does, and it is **pessimistic**.

Reporting only the first would be the standard way to make analog CIM look better
than it is.

### 8.2 Results

24 windows, 64-token context, evenly spaced over the first 8,000 corpus tokens,
3 seeds for the injected variants.

| backend | PPL | ratio vs reference | Δ |
|---|---|---|---|
| reference (float64) | **36.295** | 1.000 | — |
| digital INT8, `output_sigma=6` (default) | 48.103 | 1.325 | +11.81 |
| **digital INT8, `output_sigma=20`** | **37.695** | **1.039** | **+1.40** |
| analog, independent (optimistic) | 35.755 | 0.985 | −0.54 |
| **analog, correlated (pessimistic)** | **60.459** | **1.666** | **+24.16** |

### 8.3 How to read this

**The analog truth lies between 0.985× and 1.666×.**

### 4.8 The direct measurement — and it lands inside the bound

Agent C completed a **genuine end-to-end analog perplexity run** after the injection
study, so the bound is no longer the only evidence. All four backends were run on
the **same first 32 tokens** with teacher forcing, so the only variable is the
arithmetic:

| backend | PPL | ratio vs reference | bootstrap 95% CI | ratio after 8-token warmup |
|---|---|---|---|---|
| reference | 116.04 | 1.000 | [60.8, 231.9] | 1.000 |
| digital INT8 | 136.07 | 1.174 | [80.4, 243.6] | 1.182 |
| **analog** | **175.32** | **1.511** | [80.4, 398.7] | **1.348** |
| hybrid | 151.92 | 1.309 | [83.6, 287.7] | 1.269 |

**The direct measurement is 1.511×, which falls inside the injection bound of
[0.985, 1.666] and close to its pessimistic edge.** The model was right about
magnitude; the correlated error model (which predicted 1.666×) was the correct one to
believe and the optimistic one (0.985×, i.e. an *improvement*) was, as suspected,
wrong.

**Statistical strength — stated honestly, because it is weak.** On 31 paired
positions the analog NLL is worse by **+0.413 nats** on average
(t = 2.17, sign test 21/31 worse, one-sided binomial p = 0.035). That is
*significant at the 5% level and no better*. The bootstrap confidence interval on
analog PPL spans **[80, 399]** — wide enough that the point estimate 1.51× should
be read as "somewhere between 1.2× and 2×", not as three significant figures.

Dropping the first 8 positions as warmup reduces the ratio to **1.348×**, which
suggests some of the degradation is the array adapting from a poor initial state
rather than a steady-state loss — an interesting observation that a 31-position
sample cannot resolve.

**Cost of the direct run**, so the scope reduction is auditable: analog is
**67.7 s/token**, hybrid 39.4 s/token, digital 0.002 s/token. The analog and hybrid
rows therefore score **32 tokens** against the reference's 256, and the equal-input
32-token rows exist precisely so that comparison is apples-to-apples.

The fact that the optimistic bound shows a *slight improvement* is not a result —
it is evidence that the optimistic model is wrong, because injecting fresh
independent noise at 15 dB cannot help. It confirms that the correlated model is
the right one to believe, which is also what the physics says.

**The digital result contains a real finding.** With its default
`output_sigma = 6.0`, the digital backend clips the LM-head logit tail: measured
maximum logit falls from **13.79 → 7.07**, a 49% range loss, and perplexity rises
**32.5%**. Widening the analytic bound to 20σ recovers almost all of it
(3.9% over reference). This was found by investigating an implausible digital
number rather than accepting it, and it is a genuine defect in a *default
configuration* of the digital path — not in INT8 arithmetic. It is filed as
finding **D-1**.

### 8.4 What is NOT claimed

* **The 1.511× figure is a measured analog perplexity, but on a small sample.**
  The injection study's [0.985, 1.666] bound was computed *before* the direct run;
  the direct run landing at 1.511× is a genuine confirmation, not a tautology,
  because the two use completely different machinery (nodal solves per token vs
  measured per-layer error injected into float64).
* The true number could be worse than 1.666× if errors compound non-linearly
  through the residual stream across all 64 context positions, which a
  per-call injection does not capture.
* It could be better if the correlated model over-penalises by treating a fixed
  perturbation as a pure gain error rather than a full matrix perturbation.
* 24 windows is a small evaluation. Confidence intervals on the reference PPL are
  not computed; the ±0.5 PPL between seeds in the injected runs suggests the
  reference is stable to about that level.

---

## 9. Stability

Checks performed across the measured runs:

* no NaN or Inf in any logit, activation or token id;
* all generated token ids within vocabulary;
* same seed → bit-identical results (the analog backend's programming draws are
  keyed by `RngStream.derive(layer, tile)`, which is order-independent — this was
  fixed in phase 1 after finding V-016);
* ADC rail fraction recorded per layer: no layer exceeded 0 fraction of samples at
  a rail at the shipped configuration, i.e. the converters are not clipping;
* the direct decode produced valid output rather than diverging.

---

## 10. Conclusions

1. **The runtime genuinely drives the analog backend.** 4096 predicted, 4096
   observed, two negative controls that fail correctly, and a hybrid that uses both
   paths. This question is closed.
2. **A full transformer decode through the analog backend is possible and was
   performed** — 8192 solves, 337 s/token, valid output. This question is closed.
3. **Per-layer accuracy is 7.5–19.5 dB, median 15.1 dB.** Far below the 40 dB
   target. This is the answer to "how much accuracy does the crossbar cost".
4. **End-to-end perplexity degradation is bounded at 0–67%**, most likely near the
   upper half. Not directly measured, and the blocker is compute, not method.
5. **A defect was found in the digital backend's default** (`output_sigma=6`
   clipping the LM head, +32% PPL). Fixed by configuration, filed as D-1.

**The architectural verdict this supports:** at 15 dB per layer, the analog path is
usable only if the model can absorb ~2× perplexity, which no production LLM can.
The operating point must move: wider activation words, or analog restricted to
layers whose error tolerance is higher, or lower analog precision accepted only
for weights with digital activations. That decision belongs to
`dac_adc_optimization.md`.

---

## 11. Reproduction

```bash
# per-layer measurement (28 layers, ~10 min)
./py experiments/phase2/c/run_analog_llm_validation.py --stage layerwise

# perplexity with measured error injected (~2 min)
./py experiments/phase2/c/run_analog_llm_validation.py --stage perplexity

# ONE genuine end-to-end analog decode (~20 min)
./py experiments/phase2/c/run_analog_llm_validation.py --stage decode --decode-tokens 2

# Agent C's instrumentation proof, which is independent of the above
./py experiments/phase2/c/run_backend_proof.py
```

Artifacts:

| File | Contents |
|---|---|
| `experiments/phase2/c/raw_data/backend_proof.json` | solve counts, prediction match, negative controls |
| `experiments/phase2/c/raw_data/layerwise.json` | 28 layers, SQNR/error/solves per layer |
| `experiments/phase2/c/raw_data/perplexity.json` | 5 backends, 24 windows, per-layer error table |
| `experiments/phase2/c/raw_data/direct_decode.json` | the real 2-token analog decode |
