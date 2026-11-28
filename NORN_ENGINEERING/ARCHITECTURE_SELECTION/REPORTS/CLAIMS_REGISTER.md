# Claims Register — all Norn numerical claims, re-audited

**Date:** 2026-11-28. Every claim from the project's history, with what was
actually verified this phase.

Statuses: **VERIFIED** (independently re-measured) · **REPRODUCED** (re-run,
agrees) · **SUPPORTED** (consistent, weaker evidence) · **UNVERIFIED** (not
checked) · **CONTRADICTED** (measurement disagrees) · **WITHDRAWN** (retracted,
reason kept).

---

## Withdrawn — must not be used

| claim | was | why withdrawn | replaced by |
|---|---|---|---|
| "MSA halves weight memory" | 5-bit index vs 8-bit value | **comparison error**: MAC also stores 5 bits | storage is **identical**; no MSA bandwidth advantage |
| "1.4 ms TTFT" | 256-tile assumption | 256 tiles is 50–128× the DRAM crossover | **1.0–3.3 s** at 4 tiles for a 512-token prompt |
| "256 tiles" | input assumption | never derived | **2–5 tiles** to saturate DRAM |
| "6.6 W for 1.5B" | computed at 60 tok/s | the same document reports 147.7 tok/s elsewhere | **23.0 W** at 0.12 nJ/B; **55 W** at measured 0.354 |
| "5.1875 bits/weight" | `D_asym_g128_i5` | codebook table charged once per macro, not per group | **5.5 b/w** for uniform g32; per-group Lloyd is +16 b/w and unaffordable |
| "Norn inherits Taalas' 1.6× prefill:decode ratio" | 1-tile serial assumption | prefill is parallel across prompt tokens | prefill is **~300× faster per token** than decode at 4 tiles |
| "0.98 / 1.03 GB weight store" | counted all params at 5 bits | embeddings/LM head stay fp16 and are not matmul weights | **0.77 GB** linear weights + ~0.38 GB fp16 embeddings |
| "576 DSP = 78% of Artix, fits" | multiplier count only | the select network is the real constraint | see FPGA row |

## Contradicted

| claim | was | measured now | evidence |
|---|---|---|---|
| "INT5 passes accuracy (1.0324)" | phase-5, 2 windows, fp32 | **1.0669, CI [1.0575, 1.0764]** in the integer path; gate **failed** | `e3_int5g32.json` |
| "grouping does not matter" | phase-5 P11 | true at 4 and 6 bits, **false at 5 bits** (g32 1.0669 vs g64 1.0889) | `grouping.json`, `e3_*` |
| "MSA is 39–88× worse than MAC" | generic-cell counts | **FPGA yes (39×), ASIC no (3.6×)** | `e6_asic.json` |
| "saturation was verified" | shipped suite | unreachable at K=32; all 62 vectors pass with a broken saturator | `tb_msa_saturation` |
| "reset is a solved contract" | assumed | reset **clears the codebook**; driver must reload 32 levels | `tb_b34_tile` |

## Reproduced

| claim | value | method |
|---|---|---|
| INT4 fails | 1.1998–1.4007 | 20 windows × 2 segments, CI |
| INT5 g32 weight-only | 1.0414 | independent reimplementation |
| ternary PTQ catastrophic | 13,603× | independent reimplementation |
| bit-exact RTL vs model | 6,976 comparisons, 0 mismatch | shipped suite re-run |
| multiplier formula | `2^B·K+M` and `M·K+M` at 6 shapes | Yosys |
| analog CIM 1.117–3.013× | traced to `verdict.ratio_min/max` | artefact trace |

## Supported (new this phase)

| claim | value | level |
|---|---|---|
| MSA ≡ INT5 MAC | 0 mismatches, 10,000 vectors | L2 |
| mux cost | 1,113 cells per 32:1×16b | L3 |
| ASIC ratio MSA/MAC | **3.63×** | L1 |
| break-even multiplier price | 2,048–3,968 tr | L1 |
| **INT6 g64 passes, minimum** | **1.0372 [1.0297, 1.0444]** | L2, n=1 model |
| tile count to saturate DRAM | 2 (0.5B), 3 (1.5B), 4 (3B) | L1 |
| TTFT at 4 tiles | 1.0 s / 3.3 s / 6.9 s (512 tok) | L1 |
| decode ceiling @85% | 213 / 113 / 70 tok/s | L1 |

## Unverified / L0 — the honest gaps

| claim | why unknown |
|---|---|
| **INT5 vs INT6 at 1.5B and 3B** | 1.5B blocked: OOM in fp32, >57 min in bf16 on a GPU-less host |
| **ASIC area in mm²** | no PDK synthesis has ever been run |
| **energy per token, either design** | never measured on any hardware |
| **achievable index bandwidth** | never measured; needs the board |
| **int8 KV PPL cost** | unmeasured, yet KV is 33% of bytes at 32k on 0.5B |
| **fmax** | never measured |
| **60 mm² die** | a guess; no layout exists |
| **Ankhdjet throughput** | three published figures (191k / 699k / 3,461) disagree |

## History preserved

The original `02_CLAIMS.md` in `/home/meth/NORN/` is **unchanged**. This
register supersedes it for the current phase; nothing was deleted from the
original.

---

## The five claims that survive and can be presented

1. **MSA and INT5 MAC are mathematically identical**, proven on 10,000 vectors
   across 5 shapes.
2. **MSA's select network costs 3.6× an entire MAC tile in transistors** (39×
   in LUT fabric), and its break-even multiplier price is 2,000+ transistors
   against a realistic 300–800.
3. **INT4 fails, INT5 is marginal-failing, INT6 passes** — with confidence
   intervals, on one model.
4. **Decode needs 2–5 tiles**, not 256; the design is DRAM-bound.
5. **The analog CIM advantage is 1.1–3.0×, not 18×** — the project's own
   measurement, traced to its artefact.
