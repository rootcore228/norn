# Phase 5 — Multi-Model Validation Report

**Status: BLOCKED on this machine. Not a failed experiment — an experiment that
cannot be run here without producing a meaningless number.**

Phase 5 §3 asks for the INT8/INT4 finding to be validated on models larger than
Qwen2.5-0.5B. That requires loading each model at full precision and running a
genuine forward pass. This machine cannot hold any of the requested models, and
the one shortcut that would fit — loading a pre-quantised checkpoint — measures a
different question, so it is refused rather than substituted.

---

## 1. What §3 asked for

| Requirement | Source |
|---|---|
| Validate the INT4/INT8 boundary on at least one model > 0.5B | brief §3 |
| Same corpus, same windows, same scoring rule as the 0.5B run | `phase4/CONTRACT.md` |
| fp32 baseline for every model, measured not assumed | brief §1 |
| A second corpus region so the result is not one contiguous slice | `phase5/reports/00_PLAN_AND_RESOURCES.md` §4 |

## 2. What this machine can hold

Measured, not estimated:

| Resource | Value | How measured |
|---|---|---|
| CPU | AMD Ryzen 7 PRO 3700U, 4 cores / 8 threads | `/proc/cpuinfo` |
| RAM | 13,852 MiB total, **~5.4 GiB available** idle | `free -m` |
| GPU | **none** | `nvidia-smi` absent from `PATH` |
| Disk | 402 GiB free | `df -h` |
| torch | 2.15.0+cpu | `torch.__version__` |

Peak resident set for the 0.5B run itself was **2.4 GB** for the model plus 1.25 GB
for the weight-clone inside `QuantizedFFN.__enter__` plus the packed payload for
one format. Two full sweeps died of OOM at the second format on this machine
(exit −9), which is the empirical proof that there is no headroom.

Model footprint at full precision (weights + fp32 copies + activations):

| Model | fp16 weights | fp32 weights | Fits in 5.4 GiB? |
|---|---:|---:|---|
| Qwen2.5-0.5B | 1.0 GB | 2.0 GB | **yes** |
| Qwen2.5-1.5B | 3.1 GB | 6.2 GB | no (fp16 marginal, fp32 no) |
| Llama-3.2-3B | 6.2 GB | 12.4 GB | no |
| Mistral-7B / Llama-3.1-8B | 15.2 / 16.1 GB | — | no |

So §3 is unreachable here for every model the brief names.

## 3. The substitution that is refused, and why

A quantised checkpoint (GPTQ, AWQ, GGUF Q4_K_M) fits in 5 GiB and would let the
sweep run tonight. It is refused for a specific reason, stated in the brief
(§3.2) and true on its own merits:

> Comparing "INT4 of a model that was already quantised to 4 bits" against
> "INT8 of that same pre-quantised model" measures the pre-quantisation, not the
> array.

A GPTQ checkpoint has already absorbed its own error into the weights. Loading it
at fp16 recovers an approximation of the original model, not the original model.
Every subsequent INT4-of-that and INT8-of-that comparison is then relative to a
baseline whose own PPL ratio against true fp32 is unknown and unmeasured. The
INT8 leg would look artificially good (it can only add error to something already
damaged, and the damage is small for INT8), and the INT4 leg's error would be
partly pre-existing.

There is a second, subtler trap: a GGUF file does not contain an fp16 model at
all. It contains quantised blocks plus scales. Dequantising it to fp16 produces a
tensor that differs from the true fp16 weights by the quantiser's own error — so
the "fp32 baseline" would silently be "fp32 of an INT4-dequantised model", and
every ratio downstream would be measured against a baseline that is already ~4-bit.

`raw_data/phase5/START_STATE.json` records the GGUF artifact present in the HF
cache and marks it explicitly as **not a valid fp16 baseline**.

## 4. What was done instead

1. `GPU_HANDOFF.md` — a complete, runnable procedure for the target machine
   (RTX 4060 + 32 GiB), including the exact commands, expected runtimes, the
   control experiment that must reproduce the 0.5B numbers before any new result
   is trusted, and an outcome→decision table.
2. `scripts/gpu_handoff_suite.py` — the suite itself, parameterised by model so
   the same code path produces every row. It has not been executed here; that is
   stated in the file header and in the report it writes.
3. The control requirement: the 0.5B rows must reproduce **INT8 per-channel
   1.002, INT4 per-channel 1.522, INT4 group-128 1.243** on the new machine. If
   they do not, the GPU path is wrong (different tokenizer, different corpus
   slice, different dtype path) and no larger-model number from it may be quoted.

## 5. What is known without the larger models, and what is not

**Known with high confidence (measured on 0.5B, 20 windows, 10,220 tokens):**

- INT8 weights are effectively lossless: ratio 1.002 [0.999, 1.004], SQNR 30.24 dB,
  argmax agreement 0.975.
- INT4 uniform weights are not: ratio 1.226 [1.207, 1.243], SQNR 13.56 dB,
  argmax agreement 0.749.
- Finer grouping does not rescue INT4: 1.522 (per-channel) → 1.243 (group-128) →
  1.164 (g64) → 1.117 (g32). The binding constraint is precision, not scale
  granularity, because the weight distribution has no outliers to isolate
  (crest factor 3.8, zero weights beyond 5σ).
- The error is monotone in width: 3/4/5/6/8 bits give 9.1/16.3/22.9/29.2/41.5 dB.

**Hypothesis, NOT established:**

- That the INT4 failure is *worse* on 7B. The plausible mechanism is that larger
  models have flatter weight distributions (less redundancy), which would make
  uniform 4-bit worse, not better. But the opposite is also argued in the
  literature for models with stronger outlier channels, and this machine cannot
  measure which holds for these checkpoints.
- That a Q4_K_M-class non-uniform format passes at ≤4.5 effective bits. Phase 5
  measures the uniform and superblock families (see `QUANTIZATION_REPORT.md`);
  the answer for this model is expected to be no, but a larger model could differ.
- That the 0.5B perplexity ratio transfers to any other architecture or tokenizer.

## 6. What the RTX 4060 machine will and will not settle

| Question | 4060 + 32 GiB settles it? |
|---|---|
| Does INT8 hold at 3B / 7B / 8B? | **Yes** — 7B fp16 is 13.5 GB, fits in ~27 GB usable |
| Does uniform INT4 fail worse or better as scale grows? | **Yes** |
| Does group-32/group-16 change the answer at 7B? | **Yes** |
| Does a superblock format reach ≤1.05 at ≤4.5 b/w at 7B? | **Yes** |
| Whether an analog array can hold 8-bit weights | **No** — needs silicon |
| Converter bias below 20 µW at 1.5 GS/s | **No** — needs a test chip |
| Wire resistance under 2 Ω in a real macro | **No** — needs a PDK and a layout |

The 4060's 8 GB VRAM cannot hold 3B/7B/8B, so those run with CPU offload. That is
acceptable for a *quality* measurement (the arithmetic is identical, just slower),
but 4/8-bit weight loading for the fp32 baseline is not acceptable, per §3.

## 7. Honest statement of the gap

Phase 5's Gate-1 conclusion rests on **one model of 494 million parameters**. It
is a real pretrained checkpoint, the corpus is real, the forward pass is
unmodified PyTorch with physically overwritten weights, and the baseline
reproduces Phase 4 to 5.7e-5 in NLL. What it is not is *multiple models*. Any
statement of the form "Norn needs INT8, not INT4" is currently a one-model
result with a stated mechanism, and must be presented that way until the larger
runs exist.
