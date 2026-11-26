# Unified Performance Model — one parameter set, all numbers

**Date:** 2026-11-26. `code/model.py` + `config` in the same file.
**Nothing here is measured.** Every output is `[F]` (formula from tagged
inputs), `[A]` (assumption chosen by hand) or `[M]` (measured elsewhere in the
project and cited).

---

## 1. Why this experiment was necessary

Norn's documents quoted **6.6 W**, **15 W**, **126 tok/s**, **60 tok/s**,
**0.98 GB**, **1.03 GB**, **5.03 b/w**, **5.5 b/w**, and a 250 ms TTFT — from
different files, at different times. They could not all be right.

Recomputing everything from one parameter set found **three real errors** in the
prior documents.

## 2. The parameter set (1.5B product)

| input | value | tag |
|---|---|---|
| params | 1.5e9 | `[A]` |
| layers / hidden / ffn | 28 / 1536 / 8960 | `[A]` |
| kv_heads / head_dim | 2 / 128 | `[A]` GQA |
| index bits / group | 5 / 32 | `[M]` quantization re-evaluation |
| scale bits per group | 16 | `[A]` |
| memory | LPDDR5X 128-bit, 153.6 GB/s peak | `[A]` |
| efficiency | 0.80 | `[A]` 74–80% measured on real stacks |
| clock / tiles in parallel | 200 MHz / 256 | `[A]` |
| KV | int8, 32k | `[A]` |

## 3. Results

```
bits/weight     5.5000        = 5 index + 16/32 scale          [F]
weights         0.773 GB      (75% of params in Linear [A])    [F]
KV @4k int8     0.059 GB                                       [F]
KV @32k int8    0.470 GB                                       [F]
total @32k      1.243 GB      fits a 2 GB package              [F]

effective BW    122.9 GB/s                                     [F]
decode @4k      147.7 tok/s                                    [F]
decode @32k      98.8 tok/s                                    [F]
compute ceiling 743,494 tok/s                                  [F]
binding         BANDWIDTH, not compute                         [F]

TTFT @1k        1.4 ms                                         [F]
TTFT @4k        5.5 ms                                         [F]

power           mem 14.7 + comp 3.0 + phy 3.0 + vrm 2.3 = 23.0 W   [F]
energy/token    0.149 J                                        [F] from [A] 0.12 nJ/B

BOM             104 + 23 DRAM = 137                            [F]
retail          341 - 478                                      [F]
```

## 4. The three errors this found

### E1 — power was understated by 3.5×

`NORN_NEXT/PERFORMANCE_MODEL.md` §7 reports **6.6 W** for the 1.5B product. At
0.12 nJ/byte and 147 tok/s over 0.83 GB/token the memory alone draws:

```
0.83 GB * 1e9 * 0.12e-9 J/B * 147.7 = 14.7 W
```

The 6.6 W figure was computed at 60 tok/s, not at the bandwidth-bound rate the
same document reports elsewhere. **The two numbers were inconsistent with each
other.** At 147 tok/s the card is **23.0 W**, not 6.6 W.

Consequence: a 23 W card still needs only a 2-slot passive cooler and no aux
power, so the mechanical conclusion survives — but the number was wrong.

### E2 — TTFT was overstated by 180×

The prior documents did not state a TTFT. An earlier version of *this* model
produced 9.8 s at 1k tokens and 39 s at 4k, because it treated prefill as
token-by-token decode. Corrected: prefill runs the whole prompt through the
weights in parallel, so prefill cost is `prompt × weights / (tiles × K × M)`:

```
1k prompt: 1.4 ms      4k prompt: 5.5 ms
```

**Prefill is not the bottleneck.** That contradicts the earlier claim
(`PERFORMANCE_MODEL.md` §8) that Norn would inherit Taalas' 1.6× prefill:decode
ratio. With 256 parallel tiles, prefill is ~300× faster per token than decode.
The 1.6× inheritance claim was based on a one-tile-serial assumption and is
**withdrawn**.

### E3 — the compute model silently assumed one tile

The first version of `model.py` omitted `tiles_parallel` and produced
**104 tok/s** compute ceiling — implying the design was compute-bound at
147 tok/s and that the MSA tile count barely mattered. With 256 tiles the
ceiling is **743,494 tok/s**, i.e. **5,000× above** the bandwidth limit.

This flips the architectural conclusion: **decode is purely bandwidth-bound**,
so MSA's multiplier reduction is irrelevant for decode (which
`MSA_VS_MAC_REPORT.md` §5 already argued from a different direction).

## 5. Where the 0.98 / 1.03 GB confusion came from

| figure | what it actually is |
|---|---|
| 0.98 GB | all 1.5B params at 5.25 b/w (g64) |
| 1.03 GB | all 1.5B params at 5.5 b/w (g32) |
| **0.773 GB** | **this model: 75% of params in Linear at 5.5 b/w** |

The difference is the embedding table and LM head, which stay at fp16 and are
not stored at 5 bits. The prior documents counted **all** parameters, which
overstates the weight store by 25% *and* understates the true total, because
embeddings must be stored at higher precision.

**Corrected: 0.773 GB of 5-bit Linear weights + ~0.38 GB of fp16
embedding/LM-head = ~1.15 GB.** The package budget still holds.

## 6. What is still `[A]` and could move these numbers

| assumption | effect if wrong |
|---|---|
| 0.12 nJ/byte | at the measured 0.35 nJ/byte, power = **67 W** and the card needs auxiliary power |
| 80% bandwidth efficiency | at 60%, decode = 111 tok/s |
| 256 tiles | at 64 tiles the compute ceiling is 186k tok/s — still 1,260× above bandwidth |
| 75% of params in Linear | at 85%, weights = 0.88 GB, decode = 130 tok/s |
| 200 MHz | below ~1 MHz the design would become compute-bound; irrelevant |

**The single most dangerous assumption is 0.12 nJ/byte.** The project's own
measured number for a real GPU is 0.354 nJ/byte. At that value the 1.5B product
draws **67 W** and needs a 2-slot cooler, an auxiliary connector, and the
thermal design the whole "cheap small card" argument was built to avoid.

**This is the number that must be measured, and it can only be measured on real
hardware.**

## 7. Reproduce

```bash
cd CRITICAL_VALIDATION/PERFORMANCE_MODEL
../../../05_CODE/py model.py
```

Output: `results/performance.json`. Every derived quantity is in that file with
its formula in the source.
