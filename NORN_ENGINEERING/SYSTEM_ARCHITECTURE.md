# System Architecture — what Norn must become

**Agent E.** No silicon, no board, no measurements. This is an architecture
document grounded in the measurements that DO exist in this repository.

---

## 1. The system Norn is trying to build

```
 user's computer
 ┌──────────────────────────────────────────────────────────────┐
 │  application (chat, editor, agent)                            │
 │        │ OpenAI-compatible HTTP over localhost                 │
 │  ┌─────v──────────────────────────────────────────────────┐   │
 │  │ norn-server  (userspace daemon)                        │   │
 │  │   tokeniser · sampler · chat template · model registry  │   │
 │  └─────┬──────────────────────────────────────────────────┘   │
 │  ┌─────v──────────────────────────────────────────────────┐   │
 │  │ libnorn  (userspace API, mmap + ioctl)                 │   │
 │  └─────┬──────────────────────────────────────────────────┘   │
 │  ┌─────v──────────────────────────────────────────────────┐   │
 │  │ norn.ko  Linux char driver, IOMMU DMA, MSI-X           │   │
 │  └─────┬──────────────────────────────────────────────────┘   │
 │        │ PCIe Gen4 x8                                         │
 └────────┼──────────────────────────────────────────────────────┘
          │
 ┌────────v──────────────────────────────────────────────────────┐
 │ Norn card                                                     │
 │  ┌─────────────────────────────────────────────────────────┐  │
 │  │ 1. PCIe endpoint + DMA engine                           │  │
 │  │ 2. command processor: layer schedule, tile enable, KV   │  │
 │  │ 3. MSA tile array  (verified arithmetic)                │  │
 │  │ 4. vector unit: RMSNorm, RoPE, SiLU, softmax, residual  │  │
 │  │ 5. attention engine over int8 KV                        │  │
 │  │ 6. requantiser  (contract exists in 05_CODE)            │  │
 │  │ 7. LPDDR5X controller: weights + KV + adapters          │  │
 │  └─────────────────────────────────────────────────────────┘  │
 └───────────────────────────────────────────────────────────────┘
```

Blocks 3 is verified; block 6's *policy* exists as tested Python; blocks 1, 2,
4, 5, 7 do not exist at all.

## 2. What the dataflow costs per token

`[ESTIMATED]` from formulas in `PERFORMANCE_MODEL.md`, 1.5B at 5 bits:

| stage | bytes moved | cycles @ 200 MHz | notes |
|---|---|---|---|
| weight read (24 layers) | 0.98 GB | 1.02e9 / (BRAM/DRAM BW) | **dominant** |
| KV read at 32k | 0.035 GB | small | ~3.5% |
| attention QKᵀ + AV | — | O(ctx·d) | hidden by weight streaming if pipelined |
| activations over PCIe | 8 KB | — | negligible |

**The system is a weight-streaming machine.** Every other block exists to keep
the weight stream fed. That is the correct mental model and it is why the old
project's focus on per-MAC energy was the wrong axis.

## 3. The three-tier update model

The user's concept — immutable base + updateable extensions — is correct, but
the measurements constrain *which* base can be immutable.

| tier | contents | mechanism | available now? |
|---|---|---|---|
| **T0 base weights** | the model | LPDDR5X, rewrite freely (90 GB/s load from host in ~11 s) | **yes** |
| **T1 adapters** | LoRA (rank 8–16) | 5.5 MB, applied in the MSA tile residual | yes, no new HW |
| **T2 facts** | documents, RAG index | host-side retrieval, prepended to context | yes, no HW at all |
| **T3 frozen base** | mask-ROM weights | requires a QAT-trained ternary model | **no** — see MEMORY_ARCHITECTURE §5 |

**Key conclusion:** T1 and T2 give the user "new skills" and "new facts" with
zero weight changes and zero new hardware. Only T3 (a physically frozen base)
is unavailable, and it is unavailable because of a *training* limitation, not a
hardware one.

That means the architecture question "can Norn update models?" is answered:
**yes, completely, at T0.** The mask-ROM variant is the only thing that can't,
and it is optional.

## 4. Hardware acceleration of LoRA: not justified

| metric | value | conclusion |
|---|---|---|
| LoRA params, rank 16, all projections, 1.5B | 8.8 M | 5.5 MB @ 5b |
| extra bandwidth @ 60 tok/s | 1.1 GB/s | **2%** of the 61 GB/s weight stream |
| extra FLOPs | ~2% | below noise |
| dedicated array cost | ~5% die | not worth 2% |

**Apply LoRA as one extra matmul in the existing tile and add to the residual.**
No dedicated hardware. This is a quantitative rejection, not a preference.

## 5. What must be built, ordered by dependency

```
must exist before any model runs:
  1. controller FSM + tile array top        (no RTL today)
  2. LPDDR5X controller integration         (vendor IP)
  3. requantiser RTL                        (policy exists as Python)
  4. vector unit: RMSNorm, RoPE, SiLU       (no RTL)
  5. softmax                                (no RTL — the numerically risky one)
  6. attention engine + KV manager          (no RTL)
  7. PCIe endpoint + DMA + driver           (no RTL, no driver)
  8. model->schedule compiler               (does not exist; largest piece)
  9. tokeniser/sampler host daemon          (does not exist)
```

Eight of nine blocks are missing. The verified MSA tile is roughly 10% of the
system by engineering effort.

## 6. Interfaces that must be frozen now

Because changing these later costs a respin:

| interface | decision | reason |
|---|---|---|
| tile port | `act[K×8]`, `idx[M×K×B]`, `scale` per group | matches verified RTL |
| tile output | `result[M×32]` registered, sticky `ovf` | matches verified RTL |
| codebook load | 32 × int8 via write port; **reset clears it** | measured property, driver must reload |
| KV format | int8, per-head scale | 32k affordable only at int8 |
| host protocol | descriptor ring, 64 in flight | mirrors what Taalas' job ads describe for a comparable device |

## 7. What would make the project infeasible

Ranked, with the test that would settle each:

| # | risk | kills it if | test |
|---|---|---|---|
| 1 | index bandwidth unachievable | <200 GB/s per tile | FPGA stage 5 |
| 2 | 5-bit floor is really 5.5 at 3B | memory grows 10% | one week of software |
| 3 | model-churn makes any fixed design obsolete | users need new base models weekly | market question |
| 4 | LPDDR5X cost in a DRAM shortage | >$20/GB sustained | market |
| 5 | softmax in hardware costs >5% PPL | ratio >1.10 | one week software |

Risks 2 and 5 are free to test. Risk 1 costs $400. Risk 3 is the one that
decides whether a *hardware product* makes sense at all.
