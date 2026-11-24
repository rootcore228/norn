# Memory Architecture

**Agent E.** No measurements. Every number is sourced or computed from a
stated formula. Prices carry dates from the earlier research phase
(`NORN_RESEARCH/AGENT_4_INDUSTRY_MARKET.md` §7.1) and are not re-verified here.

---

## 1. What Norn actually needs from memory

Three separate streams, and conflating them is the mistake that made the old
project's energy numbers wrong:

| stream | size (1.5B model) | reads per token | access pattern |
|---|---|---|---|
| **weights** | 0.98 GB @ 5 bits | every weight, once | streaming, sequential within a layer |
| **KV cache** | 0.47 GB @ 32k, int8 | every prior token's K and V | random-ish within a contiguous buffer |
| **activations** | 4–64 KB | once per layer | tiny, on-chip |

```
bytes_per_token = weight_bytes + KV_bytes_read
                = 0.98 GB + 0.035 GB (32k int8, 1.5B GQA)
                ≈ 1.02 GB
```

At 60 tok/s that is **61 GB/s sustained**. This number decides everything below.

## 2. Candidate technologies

| tech | $/GB (2026) | BW | density | rewrite | controller complexity | verdict |
|---|---|---|---|---|---|---|
| **LPDDR5X 128-bit** | $6–20 | 153.6 GB/s peak, ×0.8 = 123 | high | yes | **high** (PHY + training) | **chosen** |
| LPDDR5X 256-bit | same | 307 GB/s | high | yes | high | for 3B+ |
| DDR5 DIMM | $4–8 | ~90 GB/s/ch | low | yes | medium | no: huge connector, server-shaped |
| SO-DIMM | $4–8 | same | medium | yes | medium | possible, but socket cost + height |
| GDDR7 | $11–20 | 448–1792 GB/s | medium | yes | **very high** | only >14B |
| SRAM (on-die) | — | TB/s | **very low** | yes | trivial | only for buffers, not weights |
| MRAM | not retail | ~1 GB/s | medium | yes | high | **not procurable** at any volume |
| ReRAM | not retail | — | high | yes | very high | **not procurable** (old Norn's bet) |
| NAND (raw) | $0.19–0.25 | ~0.5 GB/s | highest | yes (block) | medium | store-only, never decode |
| NVMe SSD | $0.08–0.15 | 7–14 GB/s | highest | yes | low (standard) | **store-only**: 0.2 tok/s if streamed |

### The arithmetic that eliminates most of them

```
needed     : 61 GB/s sustained for 60 tok/s on 1.5B
LPDDR5X-128: 123 GB/s effective  -> 2.0x headroom   PASS
NVMe Gen5  :  14 GB/s            -> 0.23 tok/s       FAIL (230x short)
NAND raw   :   0.5 GB/s          -> 0.008 tok/s      FAIL
SRAM only  : fits 0.26% of model -> impossible
```

**Only LPDDR5X (or wider GDDR7) can feed decode.** NVMe and NAND are for
*storing* models between sessions, never for reading during generation. This
is the single most consequential memory fact and it rules out most "cheap
storage" proposals.

## 3. Why not DDR5 DIMM / SO-DIMM

`[ESTIMATED]` A DIMM socket is 133 mm wide, needs 1.2 V rails with tight
tolerance, a fly-by topology with termination, and SPD EEPROM handling. It is
the right answer for a desktop motherboard and the wrong answer for a PCIe
card: it costs board area, height (bracket limit is ~2 slots), and brings a
controller whose reference design assumes a 4-layer-plus DIMM topology.

SO-DIMM is smaller but adds a socket (connector reliability under thermal
cycling) and still costs ~$5–8 in connector alone.

**LPDDR5X is soldered** — no socket, shortest traces, lowest power per bit,
and it is what every consumer laptop uses. It is also what the previous
research phase costed at $11.5/GB central. **Chosen.**

## 4. KV cache: the stream that grows

| context | 1.5B int8 | 1.5B fp16 | 8B int8 |
|---|---|---|---|
| 4k | 0.06 GB | 0.12 GB | 0.27 GB |
| 32k | 0.47 GB | 0.94 GB | 2.15 GB |
| 128k | 1.88 GB | 3.76 GB | 8.60 GB |

At 32k on 1.5B, KV is **48% of the weight bytes** and therefore ~33% of the
bandwidth. int8 KV is not an optimisation, it is a requirement.

**Recommendation: int8 KV, 32k cap, GQA mandatory.** With MHA (32 KV heads
instead of 8) every figure above is 4× larger and the product stops working.

## 5. The "immutable base + updateable extension" split

This is the concept worth taking seriously, and it maps onto memory tiers:

| tier | what lives there | tech | size | why |
|---|---|---|---|---|
| **L0 immutable** | base weights, if a frozen model is acceptable | mask ROM | 0.98 GB @ 5b | 24–71× lower energy per byte |
| **L1 updateable** | LoRA adapters, RAG index, new facts | LPDDR5X | 32–256 MB | must be rewritable every session |
| **L2 session** | KV cache | LPDDR5X | 0.47 GB | grows with context |
| **L3 storage** | multiple models, checkpoints | NVMe | 10–100 GB | load-time only |

### The critical distinction the user asked about

Three different kinds of "update", and they need different mechanisms:

| update type | size | can live in ROM base? | mechanism |
|---|---|---|---|
| **new facts / documents** | MB–GB | yes, base unchanged | RAG — retrieve and prepend to context. **No weight change at all.** |
| **new skills / behaviour** | 10–100 MB | yes, base unchanged | LoRA adapter in L1. Trained offline. |
| **new base model** | 1–100 GB | **no** | full weight swap in LPDDR5X, or a new mask |

**This is the key finding for the architecture question:** facts and skills do
not require touching the base weights at all. Only a genuinely new base model
does. So a ROM base plus adapters covers two of the three update classes.

### But: does a frozen base survive?

`[MEASURED, this project]` Ternary PTQ of a dense model is catastrophic:

```
Qwen2.5-0.5B dense, WikiText-2:
  ternary PTQ  ->  PPL 234,820   (13,603x baseline)
  INT5 g32     ->  PPL 17.997    (1.043x — PASS)
```

So a ROM base is only viable if the model was **trained** for that precision
(BitNet-style QAT). Norn has no QAT pipeline and no GPU budget for one. The
mask-ROM tier is therefore **unavailable for arbitrary models** and only
relevant for a captive, pre-trained ternary model — a business decision, not
an engineering one.

## 6. LoRA hardware acceleration

| approach | cost | benefit | verdict |
|---|---|---|---|
| apply LoRA in the existing MSA tile | 0 extra hardware (one more matmul) | adapters run at tile speed | **do this** |
| dedicated LoRA MAC array | ~5% die | marginal, since LoRA is 0.3% of FLOPs | defer |
| LoRA in host CPU | 0 die | adapter matmuls at ~1% of tile speed | acceptable fallback |

`[ESTIMATED]` A rank-16 LoRA over all projections of a 1.5B model is ~8.8M
parameters = 5.5 MB at 5 bits. It costs **1.1 GB/s** of extra bandwidth at
60 tok/s, i.e. **2% of the weight stream**. **No dedicated hardware is
justified.** Apply it in the same tile and add it to the residual.

## 7. Recommendation

```
1.5B product, first silicon:
  weights   : LPDDR5X 128-bit, 2 GB package   (0.98 GB used, 1 GB headroom)
  KV        : same package, int8, 32k cap
  adapters  : same package, 64 MB reserved
  storage   : none on card (models loaded from host over PCIe at install)
  base ROM  : NONE for v1 — see section 5, it requires a QAT model Norn lacks

Total on-card: 2 GB LPDDR5X, 1 die at 28 nm, ~6.6 W (PERFORMANCE_MODEL §7).
```

**Do not put mask ROM on the first card.** It buys 24–71× energy per byte but
requires a frozen model, and the measurements above show that for arbitrary
models the ternary encoding destroys quality. Revisit only with a QAT-trained
captive model.
