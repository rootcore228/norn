# E2 — Realistic Tile Count, TTFT and Throughput

**Date:** 2026-11-27. **L1** (computed from published model configs and LPDDR5X
specs). No hardware.

---

## 1. The error this experiment corrects

The previous phase used **256 tiles** as an input and reported **1.4 ms TTFT**
and **147.7 tok/s**. Both came from an unvalidated tile count and a TTFT
formula that never checked whether bandwidth or compute binds.

Deriving the tile count instead gives **2–5 tiles**, and TTFT in the
**seconds**, not milliseconds.

## 2. Bytes per token — exact, per model

Linear weights counted layer by layer (q, k, v, o, gate, up, down), plus
embeddings and LM head at fp16 because they are lookup tables, not matmul
weights.

| model | Linear params | 5-bit weights | KV @32k int8 | total/token |
|---|---|---|---|---|
| Qwen2.5-0.5B | 402 M | 0.821 GB | 0.403 GB | **1.223 GB** |
| Qwen2.5-1.5B | 1,310 M | 1.834 GB | 0.470 GB | **2.304 GB** |
| Qwen2.5-3B | 2,775 M | 3.152 GB | 0.604 GB | **3.756 GB** |

`[L1]` Note the 0.5B case has **more KV than weights at 32k context** — a 0.5B
model with a long context is KV-dominated, which no previous report noted.

## 3. Decode is bandwidth-capped — tile count does not change it

```
decode tok/s = sustained_BW / bytes_per_token
```

LPDDR5X-256 @ 9.6 Gb/s = 307.2 GB/s theoretical. At four efficiency points:

| model | 50% (154) | 70% (215) | 85% (261) | 95% (292) |
|---|---|---|---|---|
| 0.5B | 125.5 | 175.8 | **213.4** | 238.5 |
| 1.5B | 66.7 | 93.3 | **113.3** | 126.7 |
| 3B | 40.9 | 57.3 | **69.5** | 77.7 |

**These numbers are independent of tile count and architecture.** They are a
property of DRAM and the 5.5-bit format only.

## 4. How many tiles are actually needed — derived, not assumed

One tile at M=32/K=8/200 MHz consumes 256 weights per clock. For a model with
`P` Linear weights:

```
tokens/s per tile = 200e6 / (P / 256)
```

| model | 1 tile | tiles to match 85% BW | tiles at 95% |
|---|---|---|---|
| 0.5B | 127.4 tok/s | **2** | 2 |
| 1.5B | 39.1 tok/s | **3** | 4 |
| 3B | 18.5 tok/s | **4** | 5 |

**Answer: 2–5 tiles saturate DRAM. The previous 256 is 50–128× more than can
possibly help.**

Adding tiles past this point cannot increase decode throughput by even 1%,
because DRAM is already the limit. It only adds area and power.

## 5. TTFT — the number that changed by 1,000×

With 4 tiles, prefill is **compute-bound**, not bandwidth-bound:

| model | prompt 128 | 512 | 1024 | 4096 | 8192 |
|---|---|---|---|---|---|
| 0.5B | 251 ms | **1.0 s** | 2.0 s | 8.0 s | 16.1 s |
| 1.5B | 819 ms | **3.3 s** | 6.6 s | 26.2 s | 52.4 s |
| 3B | 1.7 s | **6.9 s** | 13.9 s | 55.5 s | 111 s |

Bandwidth time for the same prefill is 1.1–7.3 ms — **three orders of magnitude
smaller**. Prefill reads the weights **once per prompt**, not once per token,
so it is compute-bound by construction.

**The previous 1.4 ms TTFT is withdrawn.** It assumed 256 tiles; at 4 tiles the
real figure is 1.0–3.3 s for a 512-token prompt.

### Is 256 tiles the answer to TTFT?

At 256 tiles the TTFT for a 512-token prompt on 1.5B would be 51 ms — but then
the compute would be 200× over-provisioned for decode and the chip would be
enormous (see E1: one tile is already 185× a MAC tile in logic). **The
architectural tension is real: decode wants 3 tiles, prefill wants 256.**

## 6. Answers to the required questions

**How many tiles are really needed?**
**2–5 for decode.** 3 for a 1.5B target at 85% DRAM efficiency.

**How many tiles saturate DRAM?**
2 (0.5B), 3 (1.5B), 4 (3B) at 85%.

**How many tiles are needed for acceptable TTFT?**
Many more — 64–256 — because prefill is compute-bound. This is the central
design tension and no previous report identified it.

**How many tiles fit the projected area?**
`[L1]` From E1: an MSA tile at M=32/K=8 needs ~285k generic cells for the
gather alone, which is already beyond an Artix-7. A MAC tile of the same shape
is 1,541 cells. **Neither 64 nor 256 tiles fit any plausible consumer die** at
MSA's gather cost; MAC at 1,541 cells × 256 = 394k cells is feasible.

**How many tiles are pointless?**
Everything beyond the DRAM crossover for decode: **more than ~4**.

**Is there a need to increase compute after the bandwidth ceiling?**
**Yes, but only for prefill.** That is the one place extra compute pays, and it
is exactly the workload where MSA's multiplier reduction would help — if the
gather did not cost 185× a MAC tile.

## 7. What this changes

1. **Tile count drops from 256 to 2–5** for the decode product.
2. **TTFT rises from 1.4 ms to 1–7 seconds**, which changes the product from
   "instant" to "noticeably slow to start" for long prompts.
3. **Prefill is the compute-bound workload**, hence the only one where a
   compute-optimised datapath matters.
4. **A 0.5B model at 32k is KV-dominated**, so the memory budget must be sized
   for KV, not weights.

## 8. Files

`EXPERIMENTS/E2/tile_count_model.py`, `EXPERIMENTS/E2/ttft_model.py`,
`RESULTS/e2_tiles.json`, `RESULTS/e2_ttft.json`.
