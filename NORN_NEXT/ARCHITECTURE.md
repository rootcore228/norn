# Norn — Architecture

**Status:** first digital datapath implemented and verified; no FPGA build yet; no
silicon. Read `IMPLEMENTATION_STATUS.md` before believing anything in this file
that sounds finished.

This document describes the architecture that was *chosen*, why it was chosen
over the alternatives that were on the table (including Norn's own previous
analog Compute-in-Memory design), and what its dataflow actually is.

---

## 1. The decision in one paragraph

Norn builds a **PCIe card that runs one fixed-size local LLM at batch 1, from
weights held on the card, with a digital select-based multiply datapath fed by a
5-bit codebook.** The first product targets a **1.5–3B model at 32k context,
≥60 tok/s, ≤12 W, ≤$350 retail**. The weights live in LPDDR5X (not mask ROM, not
ReRAM) because a consumer card must be able to change models; the compute is
**digital MSA** — `2^B` precomputed products per activation lane, selected by a
B-bit weight index — because that removes the multiplier from the weight path and
is the only part of the Taalas technique that survives without a mask respin;
attention, norms, RoPE, softmax, sampling and the KV cache are conventional
digital blocks. The analog crossbar is **not** in the product architecture, and
section 7 explains why with numbers.

## 2. Block diagram

```mermaid
flowchart TB
  subgraph HOST["Host PC"]
    API[REST/OpenAI-compatible API]
    TOK[tokeniser + sampler<br/>CPU, fp32]
    DRV[norn.ko<br/>PCIe char driver]
  end

  subgraph CARD["Norn PCIe card"]
    direction TB
    PCIE["PCIe Gen4 x8 endpoint<br/>+ DMA engine"]
    CTRL["command processor<br/>layer/graph scheduler<br/>descriptor ring"]
    subgraph MEM["Memory subsystem"]
      LPDDR[("LPDDR5X 128/256-bit<br/>weights (5-bit packed)<br/>KV cache (int8)<br/>activations")]
      SRAM[("on-FPGA SRAM<br/>candidate bank registers<br/>codebook, scales, tile scratch")]
    end
    subgraph COMPUTE["Compute"]
      MSA["MSA tiles<br/>2^B x K candidate bank<br/>M x K select network<br/>K-deep adder tree"]
      VEC["vector unit<br/>RMSNorm, RoPE, softmax,<br/>residual add, SiLU"]
      ATTN["attention engine<br/>QK^T and AV over KV cache"]
      QNT["requantiser<br/>fp32 <-> int8/int5, scales"]
    end
  end

  API --> TOK --> DRV --> PCIE
  PCIE --> CTRL
  CTRL --> MSA
  CTRL --> VEC
  CTRL --> ATTN
  LPDDR <--> CTRL
  LPDDR <--> ATTN
  SRAM <--> MSA
  MSA <--> QNT <--> VEC
  ATTN <--> VEC
  PCIE -. tokens + KV pointers only .-> DRV
```

**One design rule is visible in the diagram and worth stating:** the host talks
to the card in *tokens*, not in tensors. Per token, ~8 KB of activations and one
token id cross PCIe (≈130 MB/s at 16k tok/s), which is three orders of magnitude
below the link. Every weight byte stays on the card. That is the entire reason a
PCIe card can work at all — see section 8.

## 3. Dataflow for one decoded token

```
 1. host: prompt tokens ──PCIe──> card
 2. card: embedding lookup from LPDDR (or a small on-card table)
 3. for each of L layers:
      a. RMSNorm(x)                         [vector unit, fp32 in / int8 out]
      b. QKV projections                    [MSA tiles, 5-bit weights]
      c. RoPE on Q,K                        [vector unit, table lookup]
      d. append K,V to KV cache             [LPDDR write, int8]
      e. scores = Q·K_cache^T / sqrt(d)     [attention engine]
      f. softmax(scores)                    [vector unit, exp2 LUT + NR divide]
      g. O = softmax · V_cache              [attention engine]
      h. O projection                       [MSA tiles]
      i. residual add                       [vector unit]
      j. RMSNorm(x)
      k. gate = SiLU(W_gate x), up = W_up x [MSA tiles]
      l. hidden = gate * up                 [vector unit]
      m. down projection                    [MSA tiles]
      n. residual add                       [vector unit]
 4. final RMSNorm, LM head                  [MSA tiles, or host if vocab tile]
 5. argmax / top-k over logits              [host]
 6. token id ──PCIe──> host
```

Steps 3b/3h/3k/3m are the MSA tiles and are the only place the weight format
matters. Everything else runs at int8 activations and fp32 accumulation.

## 4. The MSA tile: why the multiplier leaves the weight path

### 4.1 The arithmetic

For a weight matrix `W[M][K]` quantised to a codebook of `2^B` levels:

```
classical:   y[m] = sum_k  x[k] * W[m][k]              -> M*K multiplies
MSA:         cand[k][i] = x[k] * level[i]              -> 2^B*K multiplies
             y[m] = sum_k  cand[k][ idx[m][k] ]        -> M*K selects, no multiplies
             y[m] = scale * y[m]                       -> M multiplies
```

The multiply count goes from `M*K` to `2^B*K + M`, i.e. a factor `M/2^B` for
`M >> 2^B`. **The weight is stored as a B-bit index, not a value**, so the weight
store is `B` bits per weight plus one shared codebook — which is exactly the
5-bit format that accuracy requires (section 4.3).

### 4.2 What is verified, and what "verified" means here

`rtl/msa_tile.sv` is implemented and:

- matches an independent Python model on **3,968 channel comparisons** across 62
  adversarial vectors, bit-exactly (`RESULT: PASS`);
- synthesises in Yosys with **`$mul` count exactly `2^B·K + M`** and **zero
  inferred latches**, confirmed across 9 shapes (`scripts/measure_area.sh`);
- passes **four formal properties** at bounded depth 14, including a rounding
  property that a one-LSB bug falsifies;
- **fails** when three deliberate bugs are injected (rounding constant, sign
  extension, adder leaf) — the mutation test in `scripts/run_verif.sh` step 8.

That is a real verification story and it is the strongest thing in this
repository. It says nothing about FPGA resources, timing, or power (section 9).

### 4.3 Why 5 bits and not 4

`[MEASURED]` (`scripts/exp_codebook_sqnr.py`, real Qwen2.5-0.5B weights, full
table in `PERFORMANCE_MODEL.md` §2):

| format | bits/weight | SQNR |
|---|---|---|
| best 4-bit measured (INT4 g32) | 4.50 | 19.86 dB |
| **MXFP4 E2M1 + E8M0 blk32** | **4.25** | **18.57 dB** |
| worst 5-bit that passes | 5.25 | 25.52 dB |
| **INT5 g32** | **5.50** | **26.43 dB** |

The gap is ~7 dB, and it is the difference between a model that works and one
that does not (phase 5 measured PPL-ratio 1.2255 at 4 bits and 1.0324 at 5 bits).
MXFP4 — the format Taalas moved to for HC2 — was measured specifically because it
was the strongest 4-bit candidate, and it does not close the gap. **5 bits, 32
levels, `B = 5`.** This is not a preference; it is the measured accuracy floor,
and it sets the multiplier win at `M/32`.

### 4.4 Per-group scales: the architectural contribution

Taalas uses one scale per weight matrix, because a scale indexed by the *output
channel* would break candidate sharing. A scale indexed by the *reduction group*
does not:

```
y[m] = sum_g  s[g] * ( sum_{k in g} x[k] * level[idx[m,k]] )
```

The candidates are still shared across all `M` channels; the cost is `M · NG`
extra multiplies for `NG` groups instead of `M`. `rtl/msa_tile_grouped.sv`
implements this and is verified the same way (3,008 channel comparisons, plus a
mutation that reads only `scale[0]` and is caught with 2,748 mismatches).

**This is `[HYPOTHESIS]` in one specific sense:** it is proven to compute what it
claims, but whether the accuracy gain from per-group scaling survives to PPL on a
3B model is `OPEN_QUESTIONS.md` Q2, unrun. Until that runs, the grouped variant
is a verified block, not a validated architecture choice.

## 5. Memory hierarchy

| level | technology | size (1.5B / 8B) | why there |
|---|---|---|---|
| weights | LPDDR5X on card | 0.98 GB / 5.23 GB | must be rewritable; see §6 |
| KV cache | same LPDDR5X, int8 | 0.47 GB / 2.15 GB @32k | grows with context, bandwidth-critical |
| activations | on-FPGA SRAM | 8–64 KB per tile | one token's residual stream |
| codebook + scales | FPGA registers | ~1 KB per tile | read every cycle |
| candidate products | registers / DSP outputs | 2^B × K × 16 bit | combinational, not stored |
| graph schedule | instruction ROM | few KB | one model = one schedule |

**Total for the 1.5B product at 32k: 1.45 GB.** That fits comfortably in a
128-bit LPDDR5X package, which is why the 1.5B is the recommended first product.

## 6. Why LPDDR5X and not mask ROM or ReRAM

This is where Norn departs from Taalas, and the reason is the *product*, not the
technology.

| option | density | energy/byte read | rewritable | respin per model | verdict |
|---|---|---|---|---|---|
| mask ROM (Taalas) | highest | ~4.9 pJ/byte measured-equivalent | **no** | **2 masks, ~2 months** | wrong for a consumer card |
| ReRAM (old Norn) | high | low | yes, with drift | none | analog noise not solved; see §7 |
| **LPDDR5X** | low | 120–350 pJ/byte | **yes, instantly** | **none** | **chosen** |
| GDDR7 | low | similar | yes | none | needed only above ~30B |

`[ESTIMATED]` The energy penalty for rewritability is large: Taalas' ~4.9 pJ/byte
against LPDDR5X's 120–350 pJ/byte is a **24–71× disadvantage**. Norn accepts it
and buys back model agility.

`[FACT]` Agent 4's market research makes the same trade from the other side: in a
2026 DRAM shortage, mask ROM converts a market-priced cost into an amortised
fixed one, which is genuinely attractive — but the buyer of a $300 consumer card
cannot be told "your model is frozen". The three independent HN critiques of
Taalas' approach (`alcasa`, `pjc50`, `WhitneyLand`, quoted in
`../NORN_RESEARCH/AGENT_4_INDUSTRY_MARKET.md` §4.2) all make this point, and
Taalas' own CEO concedes it: *"the assumption that the customer is willing to
commit to this for a year."*

**`[HYPOTHESIS]` that decides the business:** if Norn's buyers would accept a
frozen model, mask ROM is 20–70× better on energy and Norn should build it. The
evidence available says they would not. `OPEN_QUESTIONS.md` Q1 is the experiment
that would settle it before any tape-out.

## 7. Why the analog crossbar is not in the product

The previous Norn was an analog Compute-in-Memory design: weights as
conductances, Ohm's law doing the multiply. Phase 5 measured it thoroughly, and
the measurements are the reason it is out:

| finding | number | source |
|---|---|---|
| INT4 is not accurate enough, regardless of grouping | PPL-ratio 1.0575 at 6.00 b/w | `../02_CLAIMS.md` D1 |
| INT8 analog needs 255 conductance levels | 34.50 dB achieved vs 30.24 required | `../02_CLAIMS.md` P18/P19 |
| at INT5 the array misses the requirement | 24.09 dB vs 26.4 dB required | P22b |
| INT5 with an ideal 12-bit ADC and zero wire R | ceiling 26.755 dB, falls below 26.4 at 1 Ω | P22d |
| one 8-bit SAR ADC is ~320,000× the area of one 6F² cell | 1500 µm² vs 0.0047 µm² | P24 |
| hybrid energy advantage over a digital NVM machine | **1.117–3.013×**, methodology-dependent | `../02_CLAIMS.md` E5 |

**The decisive number is the last one.** After correcting the accounting, the
analog array's advantage over a *digital* NVM machine is 1.1–3.0×, not the 18×
originally claimed, and it requires device parameters that do not exist in
production (255 levels, ≤1–2 Ω wire, ≤50 µW ADC offset). Norn would be spending
an analog design and a custom process on a 1.1–3.0× energy win, in exchange for
losing rewritability, testability and time to market.

`[HYPOTHESIS]` The honest conclusion: **analog CIM is a research programme, not a
product roadmap.** If it is ever revisited it should be one tile on an MPW
shuttle (`../06_NEXT/ROADMAP.md` step 6), not the architecture.

## 8. Interfaces

| interface | spec | why |
|---|---|---|
| host bus | PCIe Gen4 x8 (Gen3 x8 acceptable) | 12 GB/s is ~100× more than tokens need |
| host driver | Linux char device, IOMMU-mapped DMA | matches what Taalas' own job ads describe |
| userspace | `libnorn` + an OpenAI-compatible local HTTP server | users install a card, not a framework |
| on-card | AXI4 between DMA, MSA tiles, vector unit, LPDDR controller | FPGA-native, maps to ASIC |
| debug | JTAG + a UART console | bring-up without a logic analyser |

**PCIe is not the bottleneck and must not be treated as one.** `[ESTIMATED]`
Per token: 8 KB of activations up, 4 bytes of token id down. At 100 tok/s that
is 800 KB/s. The reason to use Gen4 x8 is *weight loading* at install time
(5 GB in ~0.5 s), not inference.

**What kills a design that streams weights over PCIe** `[ESTIMATED]`: an 8B model
at 5 bits is 5.23 GB per token, so Gen4 x8 (12 GB/s) gives **2.3 tok/s** and Gen5
x16 (45 GB/s) gives **8.7 tok/s** — slower than a Raspberry Pi on a 1.5B. Weights
must be resident. This is the single most important interface constraint and it
is why the card has DRAM at all.

## 9. What is not specified yet

- **FPGA resource fit.** No build has run. `FPGA_ROADMAP.md` stage 5 produces it.
- **Clock frequency.** The reference tile is combinational-accumulate and will
  not close timing at 200 MHz on a large shape; a pipelined variant is required
  and is not written.
- **The attention engine.** Specified in `TECHNICAL_SPEC.md` §6, not implemented.
- **The vector unit.** Specified, not implemented.
- **The scheduler.** Specified, not implemented.
- **Numerical formats inside attention.** int8 KV is assumed; the accuracy cost
  is unmeasured.
- **Prefill behaviour.** Section 8 of `PERFORMANCE_MODEL.md` explains why a
  fixed-throughput datapath inherits Taalas' 1.6× prefill:decode ratio unless a
  wide-matrix mode is built. That mode is not designed.

A reader should treat sections 2–4 as the architecture and sections 5–8 as the
constraints it must satisfy, and should not treat any unbuilt block as designed.
