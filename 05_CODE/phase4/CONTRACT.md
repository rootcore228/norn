# PHASE 4 — COMPONENT CONTRACT (FROZEN)

Every agent codes against this. Do not change it without telling the coordinator.

---

## 0. Environment (verified, do not re-derive)

```
Repo root      /home/meth/norn_chip/phase4/
Interpreter    /home/meth/norn/py          ← ALWAYS use this, never .venv/bin/python
CPU            AMD Ryzen 7 PRO 3700U, 4C/8T
RAM            13 GiB total, ~6 GiB available (shared with other agents)
GPU            none
Disk           405 GiB free
torch          2.15.0+cpu   (installed in /home/meth/norn/.venv, NOT system)
transformers   5.23.0
numpy          2.5.4
scipy          1.18.1
```

Installed assets:
```
models/Qwen2.5-0.5B/           real pretrained checkpoint, 494,032,768 params
data/wikitext2_test.txt        WikiText-2 test split, 1,294,336 chars
```

**Resource discipline:** keep each process under ~2.5 GiB. Do not run two model-loading
jobs at once. torch thread count is 4; do not raise it.

---

## 1. The model (verified by loading it)

```
Qwen2.5-0.5B
  n_layers        24
  hidden (d)      896
  ffn (d_ff)      4864
  n_heads         14      (head_dim 64)
  n_kv_heads      2       (GQA, repeat 7)
  vocab           151,936
  tie_embeddings  true    (lm_head shares embed_tokens)
  params          494,032,768

FFN layer shapes (per layer, 24 layers):
  gate_proj  (4864, 896)     in=896   out=4864
  up_proj    (4864, 896)     in=896   out=4864
  down_proj  (896, 4864)     in=4864  out=896

Attention (per layer):
  q_proj (896,896)  k_proj (128,896)  v_proj (128,896)  o_proj (896,896)
```

FFN parameters per layer = 3 × 896 × 4864 = 13,074,432
Total FFN              = 24 × 13,074,432 = **313,786,368** (63.5% of the model)
Attention params       = 24 × (896·896 + 128·896·2 + 896·896) = 55,050,240
Embedding (tied)       = 151,936 × 896 = 136,134,656

---

## 2. Required published numbers

Every number that leaves your work must carry one of these:

| tag | meaning |
|---|---|
| `VERIFIED` | independently reproduced by a different code path |
| `REPRODUCIBLE` | runs from your script, not independently checked |
| `SIMULATED` | output of a simulator |
| `ESTIMATED` | calculation from published constants + architecture |
| `ASSUMED` | a declared assumption |
| `UNVERIFIED` | asserted, no artifact |
| `CONTRADICTED` | conflicts with other evidence |

**Never write `VERIFIED` because a script exited 0.** It means *someone else built a
second implementation and it agreed*.

---

## 3. The metric definitions (fixed, no renegotiation)

**SQNR** of a reference tensor `y` and approximation `ŷ`:

```
SQNR_dB = 10 · log10( Σ y² / Σ (ŷ − y)² )
```

Properties that must hold and be tested:
- If `ŷ == y` exactly → `+inf`, reported as the string `"inf"`, not a large float.
- If `Σ y² == 0` and `Σ (ŷ−y)² == 0` → report `"undefined_0_0"`.
- If `Σ y² == 0` and error > 0 → report `"-inf"`.
- Never silently clamp or clip.

**NRMSE** = `‖ŷ − y‖₂ / ‖y‖₂`.

**Perplexity** = `exp( mean over scored tokens of NLL )`, where NLL is the negative
log-likelihood of the *true* next token under teacher forcing.

**PPL ratio** = `PPL_variant / PPL_fp32_baseline`, same tokens, same model, same split.

These four are not interchangeable. A report that quotes "SQNR" when it means
"cosine similarity" is a defect.

---

## 4. The evaluation protocol (frozen — every agent uses exactly this)

```python
MODEL        = "models/Qwen2.5-0.5B"
TOKENIZER    = same checkpoint's tokenizer
CORPUS       = "data/wikitext2_test.txt"
CONTEXT      = 512 tokens per window
N_WINDOWS    = 20  (default); 40 for the final Gate-1 run
STRIDE       = 512 (non-overlapping)
SCORING      = every position except position 0 of each window
```

Window `i` uses tokens `[i*512, (i+1)*512)` of the tokenized corpus.
Total scored tokens at N_WINDOWS=20 is 20 × 511 = **10,220**.

The baseline PPL of FP32 on this exact protocol must be computed once and shared; every
variant is compared against **its own run of the same windows**, never against a
literature number.

**Any deviation from this protocol must be stated in the results file and in the report.**

---

## 5. Injection model for analog error (the shared mechanism)

An analog FFN layer perturbs the digital computation. We model this by replacing, at
each FFN `Linear`, the exact matmul with a perturbed one:

```python
y_true = x @ W.T                    # fp32 reference
W_dev  = quantize(W, weight_bits)   # weight quantisation (device programming)
y_dev  = x @ W_dev.T
y_ana  = y_dev + perturbation       # analog-domain error
```

The **perturbation** is what your component models. Three mandatory variants:

| variant | what it models | who owns it |
|---|---|---|
| `noise_additive` | per-device independent conductance error, propagated as output noise | Agent 2 |
| `noise_correlated` | fixed per-weight error (a mis-programmed matrix), so error repeats every token | Agent 2 |
| `dac_quantised` | activations pass through a b-bit converter before the matmul | Agent 1 |

**The correlated variant is the physically honest one** — a crossbar does not re-randomise
its weights per token. Reports must show both and say which they believe.

---

## 6. Activation encoding variants (Gate 1 + Agent 1)

Digital activations still need a physical representation at the row driver. Model each:

| encoding | model | conversion count |
|---|---|---|
| `multi_bit_dac` | `x → RNE quantise to b bits over ±full_scale` | 1 per row per matvec |
| `bit_serial` | `x` decomposed into b binary planes, each driven as 0/V_ref, accumulated in digital | b per row per matvec |
| `binary_weighted` | same as bit_serial with weighted current reuse | b per row per matvec |
| `pwm` | duty-cycle encode over T cycles; noise ∝ 1/√T | T per row per matvec |
| `time_domain` | pulse-width with jitter; model jitter as timing noise | 1 per row per matvec |

Each must report: SQNR, NRMSE, PPL, conversions per matvec, DAC energy per matvec,
latency per matvec, and the digital control cost.

---

## 7. File ownership

| path | owner |
|---|---|
| `scripts/common.py`, `scripts/gate1_protocol.py` | **coordinator** (nobody edits) |
| `scripts/agent1_encoding.py`, `raw_data/a1_*.json` | Agent 1 |
| `scripts/agent2_llm.py`, `raw_data/a2_*.json` | Agent 2 |
| `scripts/agent3_adc.py`, `raw_data/a3_*.json` | Agent 3 |
| `scripts/agent4_energy.py`, `raw_data/a4_*.json` | Agent 4 |
| `scripts/agent5_memory.py`, `raw_data/a5_*.json` | Agent 5 |
| `reports/phase4/NN_*.md` | see each agent's brief |

**Never write outside your own files.** If you need a change in `common.py`, put the
request in `raw_data/<agent>_NEEDS.md` and work around it in your own script.

---

## 8. What each gate decides

```
GATE 1  Does analog FFN + digital activations keep PPL ratio ≤ 1.15?
        FAIL (>1.20) → the analog FFN hypothesis is dead. Stop.

GATE 2  Can a shared ADC bank deliver ≥10 tok/s at 7B, batch 1?
        FAIL → converters make the architecture unbuildable. Stop.

GATE 3  Is the hybrid ≥1.5× more energy-efficient than NVM-resident digital
        at equal model quality, batch 1?
        FAIL → the analog array adds nothing over residency. Consider
              keeping only the NVM-resident digital architecture.
```

**Thresholds are set now and may not be changed after seeing results.**
