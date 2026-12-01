# Norn Technical Specification

**Version 0.1 — first FPGA prototype.** Nothing here is silicon-validated. Every
numeric limit is either derived from a formula (shown) or measured by a script in
this repository (named).

---

## 1. Scope

This specification covers the **digital datapath and its interfaces**. It does not
specify:

- the analog crossbar (excluded from the product; see `ARCHITECTURE.md` §7);
- the compiler that maps a model to a schedule (not started);
- the mechanical/thermal design (see `BOM.md`).

## 2. Numerical formats

| quantity | format | range | notes |
|---|---|---|---|
| activation (weights side) | int8 symmetric | −128…127 | per-tensor scale |
| weight codebook level | int8, **32 entries** | codebook-dependent | `B = 5` |
| weight index | uint5 | 0…31 | packed |
| per-group scale | Q4.12 signed | −8.0…+8.0 | one per 32 weights |
| accumulator | int32 | −2³¹…2³¹−1 | exact, provably no overflow |
| scale output | int32 | | `round_half_away(acc·s / 4096)` |
| KV cache | int8 symmetric | | per-head scale |
| attention scores | int32 → fp32 | | requantise before softmax |
| softmax | fp32 | | exactness matters; see §6.3 |
| residual stream | int8 + fp32 skip | | skip path stays fp32 |

### 2.1 The accumulator bound (the one hard arithmetic guarantee)

For `|act| ≤ 2^(ACT_W−1)` and `|level| ≤ 2^(LVL_W−1)`, every product obeys
`|p| ≤ 2^(PROD_W−2)`, so a K-term sum obeys `|acc| ≤ K · 2^(PROD_W−2)`. A signed
`ACC_W` register holds `2^(ACC_W−1)−1`, hence:

```
K_max = ((2^(ACC_W−1)) − 1) >> (PROD_W − 2)
```

With `ACT_W = LVL_W = 8`, `ACC_W = 32`: **K_max = 131,071**. The tile refuses to
elaborate above it (`msa_pkg.sv`), so overflow is impossible by construction
rather than by testing. This bound is verified twice — once in the package, once
in the reference model's self-check — after an earlier draft got the inequality
backwards at exactly K = 131,072.

### 2.2 Rounding

```
wide    = acc * scale                      (int48 in the RTL)
shifted = (wide + 2048) >> 12   if wide >= 0
        = (wide + 2047) >> 12   if wide <  0
```

`>>` is arithmetic. This is round-half-away-from-zero, matching
`verification/model/msa_ref.py` exactly. **A one-LSB difference here is caught by
both the vector testbench and formal property P4**, which is why the property
exists: an earlier formal harness used a codebook of multiples of 8, every
accumulator was even, the rounding term never mattered, and the proof passed even
with the constants set to zero. The harness now loads **odd** codebook levels.

## 3. Tile parameters

### 3.1 Reference implementation (`rtl/msa_tile.sv`)

| parameter | default | range | constraint |
|---|---|---|---|
| `B` (codebook bits) | 5 | 2…6 | `M ≥ 2^B` else the datapath does not pay |
| `K` (reduction per tile) | 32 | 1…131071 | see §2.1 |
| `M` (output channels) | 64 | ≥ 2^B | |
| `ACT_W`, `LVL_W` | 8, 8 | 8 | |
| `ACC_W` | 32 | 32 | |
| `SCALE_FMT` | 1 | 0/1 | 0 = raw accumulator |

### 3.2 Prototype tile shape for the first FPGA build

| parameter | value | reason |
|---|---|---|
| `B` | 5 | measured accuracy floor (§4 of ARCHITECTURE) |
| `K` | 64 | one LPDDR burst is 64 B = 64 int8 activations |
| `M` | 256 | `M/2^B = 8×` multiplier win, and 256 fits one tile's select network |
| clock target | 100 MHz | conservative for a first build on 28 nm FPGA fabric |

`[ESTIMATED]` At `B=5, K=64, M=256`: multipliers `= 32·64 + 256 = 2304`, adders
`= 256·63 = 16128`, index bits `= 256·64·5 = 81,920`, i.e. 10 KB of weight
indices in BRAM. Multiply count against a classical array at the same shape:
`256·64 = 16384`, so the win is **7.1×** — close to the `M/2^B = 8×` limit, as
expected.

## 4. Interfaces

### 4.1 Activation port

| signal | width | meaning |
|---|---|---|
| `act_i` | `K × 8` bit | K int8 activations, lane-major |
| `act_valid_i` | 1 | transaction present |
| `idx_i` | `M × K × B` bit | M channels × K lanes of B-bit codebook indices |
| `idx_valid_i` | 1 | transaction present |
| `scale_i` | 16 bit | Q4.12 (or `NG × 16` for the grouped tile) |
| `result_o` | `M × 32` bit | M int32 results, registered |
| `result_valid_o` | 1 | result valid this cycle |
| `ovf_o` | 1 | **sticky** saturation flag |

**Protocol:** the reference tile is fully parallel and has no backpressure — one
vector in, one registered vector out next cycle. A production version needs a
`ready` path; the contract for it is in `../05_CODE/norn/digital/protocol.py`
(the `X_ready` must not be a function of `enable` rule, 32 tests).

**Bandwidth implied:** `M·K·B/8` bytes of indices per vector. At `B=5, K=64,
M=256` that is 10 KB per cycle. At 100 MHz that is **1 TB/s of index bandwidth**,
which is the real constraint on this architecture and is why the tile cannot be
arbitrarily wide. `[ESTIMATED]` On an FPGA this must come from BRAM with very
wide ports; on an ASIC it is the mask-ROM array's natural read width. **This
number is the first thing the FPGA build must measure** (`FPGA_ROADMAP.md`
stage 5), because if index bandwidth cannot be supplied the tile shape is wrong.

### 4.2 Host interface

| item | spec |
|---|---|
| link | PCIe Gen4 x8 (fallback Gen3 x8) |
| BAR0 | control registers, 4 KB |
| BAR2 | descriptor ring (host-visible), 64 KB |
| DMA | scatter-gather, IOMMU-mapped, 64 descriptors in flight |
| interrupts | MSI-X, 4 vectors (completion, error, watchdog, telemetry) |
| driver | Linux char device `/dev/norn0` |

### 4.3 Control interface

| command | args | effect |
|---|---|---|
| `NORN_CMD_LOAD_WEIGHTS` | offset, len, dma_addr | copy weights to LPDDR |
| `NORN_CMD_LOAD_CODEBOOK` | tile_id, 32 × int8 | program a tile's codebook |
| `NORN_CMD_LOAD_SCALE` | tile_id, 32 × int16 | program a tile's scales |
| `NORN_CMD_RUN` | prompt_len, max_tokens, seq_id | start generation |
| `NORN_CMD_ABORT` | seq_id | stop and drain |
| `NORN_CMD_TELEMETRY` | — | return counters (§7) |

## 5. Memory map (on-card)

| region | 1.5B product | 8B product | contents |
|---|---|---|---|
| weights | 0.98 GB | 5.23 GB | 5-bit packed + scales |
| KV cache | 0.47 GB | 2.15 GB | int8, 32k context |
| activations | 4 MB | 4 MB | ping-pong buffers |
| codebook/scales | 64 KB | 256 KB | per-tile registers |
| schedule | 256 KB | 1 MB | instruction stream |
| **total** | **1.45 GB** | **7.5 GB** | |

`[ESTIMATED]` 1.45 GB fits a single 128-bit LPDDR5X channel (typically 8–16 GB).
7.5 GB needs 256-bit and a 16 GB package, which is where the cost curve turns
up — see `BOM.md`.

## 6. Blocks other than the MSA tile

Each is specified here so an implementer knows what to build, and marked with its
true status.

### 6.1 Vector unit — **NOT IMPLEMENTED**

| op | precision | method | accuracy requirement |
|---|---|---|---|
| RMSNorm | fp32 accumulate | sum of squares, rsqrt LUT + 1 Newton step | < 0.1% relative |
| RoPE | fp32 | cos/sin table, 4096 entries, pair rotate | exact enough that PPL-Δ < 0.01 |
| SiLU | fp32 | LUT + linear interpolation | |
| residual add | fp32 skip, int8 main | | skip path must not quantise |
| softmax | fp32 | max-subtract, exp2 LUT, Newton-Raphson reciprocal | see §6.3 |

**The softmax is the numerically dangerous one.** `../03_REPORTS/60_ARCHITECTURE.md`
records that a 49% logit-range clip from a requantiser default caused **+32% PPL**
in phase 2. Softmax must be computed on fp32 logits with a max-subtraction, not
on quantised scores.

### 6.2 Attention engine — **NOT IMPLEMENTED**

```
scores[i] = dot(Q, K_cache[i]) / sqrt(head_dim)     int8 × int8 -> int32
p         = softmax(scores)                          fp32
O         = sum_i p[i] * V_cache[i]                  fp32 × int8 -> fp32
```

`[ESTIMATED]` Bandwidth: for 8B at 32k context and int8 KV, one token reads
5.23 GB of weights **plus 2.15 GB of KV** — KV is 41% of the weight traffic, not
negligible. At 245 GB/s that is `245.8/7.38 = 33 tok/s` at 32k against
`245.8/5.23 = 47 tok/s` at 4k (where KV is 0.27 GB). **Long context costs 30% of
throughput**, and at 128k it would be `245.8/(5.23+8.6) = 18 tok/s`. That is the
quantitative argument for GQA, int8 KV, and a 32k cap — and the argument against
assuming long context is free.

### 6.3 Requantiser — **NOT IMPLEMENTED**

Contract: one fp32 scale per output tile, saturating int8 output, `status_ovf`
sticky on saturation (not an error). The error/sticky policy already exists as
tested code in `../05_CODE/norn/digital/errors.py` (47 tests) and
`requant.py` (490 lines); it should be reused rather than rewritten.

### 6.4 Scheduler — **NOT IMPLEMENTED**

Executes a per-model instruction stream: layer index, block type, tile ids,
scale ids, KV pointers, dependency barriers. Double-buffered so layer `n+1`'s
weights prefetch during layer `n`.

## 7. Measurable metrics

Every row is something the FPGA build must report. No row may be reported from a
model — only from the board.

| metric | how measured | target (1.5B product) |
|---|---|---|
| decode tok/s @4k / @32k | timed generation, 512 tokens, 5 runs | ≥60 / ≥50 |
| TTFT at 1k prompt | host timestamp → first token | < 250 ms |
| energy/token | shunt resistor on 12 V, or wall meter | < 0.15 J |
| card power idle / load | same | < 3 W / < 12 W |
| MSA tile fmax | Vivado timing report | ≥100 MHz |
| index bandwidth achieved | counter in the tile | ≥ 800 GB/s |
| LUT / DSP / BRAM used | Vivado utilisation | fits XC7A200T |
| bit-exactness vs model | `scripts/run_verif.sh` on the board | 0 mismatches |
| tokens identical to GPU | same prompt, greedy, 512 tokens | identical |

**"Tokens identical to GPU" is the acceptance test that matters.** If the card
produces different tokens than a reference implementation at temperature 0, the
numerics are wrong regardless of speed.

## 8. Explicit non-guarantees

- No thermal design is validated; §7's power targets are estimates.
- No EMC, no PCIe compliance, no certification.
- No multi-card behaviour is specified.
- No model larger than the memory map in §5 is supported.
- No claim is made that the tile shape in §3.2 is optimal; it is a starting point
  chosen so the FPGA build can fail cheaply.
