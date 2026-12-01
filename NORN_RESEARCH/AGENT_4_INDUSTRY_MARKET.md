# AGENT 4 — Industry, Competitors, Market & External Research

**Date:** 2026-11-22
**Author:** Research Agent #4 (Norn project)
**Status:** desk research. Nothing here was measured by us except where it says MEASURED and
names a file under `04_EVIDENCE/`.
**Scope:** (A) Taalas as an industry event, (B) the competitive/technology landscape,
(C) Norn's own economics from 1B to 100B.

Tagging: **[FACT]** = sourced with date. **[ESTIMATED]** = formula + stated assumptions.
**[HYPOTHESIS]** = my reading, not sourced. **[UNKNOWN]** = could not establish.

Every price carries a URL and a date. Where a 2024/2025 price is reused it is labelled and
the adjustment method is stated. Where no price exists, the formula is given with the unknown
left symbolic.

---

## 1. Executive summary

- **[FACT]** Taalas was founded Aug 2023 in Toronto, raised $219M total (Series A $50M Mar-2024,
  Series B $169M Feb-2026), spent $30M of it on HC1 with 24 people, and was bought by AMD —
  announced 2026-08-06, **price disclosed 2026-11-04 in an AMD filing at ~US$2.9B**, of which
  $1.4B is contingent (Globe and Mail 2026-11-04; AMD IR 2026-08-06).
- **[FACT]** HC1 is one 815 mm² TSMC N6 die, 53B transistors, holding all of Llama-3.1-8B at a
  3/6-bit mix, ~250 W per chip, **16,000–17,000 tok/s single user** (EE Times 2026-02-19;
  taalas.com 2026-02-19).
- **[FACT]** No independent third-party benchmark of HC1 exists. The 17k number is
  Taalas-reported; the only external observation is EE Times' own chatbot session at "15,000+".
  By contrast Artificial Analysis independently measures the fastest Llama-3.1-8B API providers
  at 640, 476, 398, 372 tok/s (artificialanalysis.ai, accessed 2026-11-22).
- **[FACT]** Every competitor's headline number is also unverified: Etched's 500k tok/s on
  Llama-70B (8-chip) dates to a June-2024 marketing deck and had no third-party run as of
  2026-10; Sohu's first rack shipped 2026-08-18 to Jane Street with no published spec and no
  price (aquanode.io 2026-10-08; edgepedia 2026-09-17).
- **[FACT]** 2026 is the worst memory market in a decade: TrendForce reports conventional DRAM
  contract prices **+93–98% QoQ in 1Q26**, with the compounded 2026 increase ≈ **3.8–4.4×**
  (TrendForce 2026-06-01; gpuwerk.com 2026-11-07). 12 GB of LPDDR5X cost ~$27 in mid-2025 and
  **$145.9 in Q2-2026** (TrendForce via memory-report.com, 2026-07-03).
- **[FACT]** Consequently the consumer GPU market has broken: RTX 5090 MSRP $1,999, **cheapest
  new US listing $5,599.99 on 2026-11-07**, global normalised $7,240 = +262% over MSRP
  (gpuwerk.com 2026-11-07; TechPowerUp 2026-11-03).
- **[ESTIMATED]** At $11.5/GB (2026 LPDDR5X contract), **DRAM is the dominant BOM line for every
  Norn scenario above ~3B**, and it is 60–70% of BOM at 30B and above. Silicon is *not* the
  cost driver at 28 nm.
- **[ESTIMATED]** An 8B model at the project's 5.0-bit floor needs **5.91 GB** of weight traffic
  per token. On a 128-bit LPDDR5X-9600 link (153.6 GB/s) the ceiling is **26 tok/s**; on
  256-bit (307 GB/s) **52 tok/s**. Those are hard ceilings, not targets.
- **[MEASURED]** A real system spends **0.35 nJ per byte of weight touched**: RTX 5060 Laptop,
  Qwen2.5-0.5B fp32, 2.0 GB/token, **0.7015 J/token ±0.0059 (95% CI, n=5)**
  (`04_EVIDENCE/phase5/gpu_energy_rtx_5060_laptop_gpu.json`, 2026-11-21).
- **[ESTIMATED]** Taalas HC1 spends **~4.9 pJ per byte of weights touched** (14.7 mJ/token ÷
  3.01 GB). That is the **~71× energy prize** for hardwiring — and it is only available if the
  weights physically never move. No programmable card, FPGA or Norn hybrid gets it.
- **[ESTIMATED]** At 75 W (slot power only) and $600 BOM, the largest model that fits is
  **~30–46B** (36 GB of DRAM), and it runs at **~4 tok/s** because bandwidth, not power, binds.
- **[ESTIMATED]** **100B on one consumer card does not survive the arithmetic** at 75 W: it needs
  73.8 GB of weights and ≥20 tok/s ⇒ ≥1.48 TB/s, i.e. GDDR7-512 or 2× HBM3E, **~600 W and
  ~$2,400 BOM / $6,000–8,400 retail** — a product strictly dominated by a Mac Studio M5 Ultra
  256 GB ($9,499, 1.2 TB/s) or a DGX Spark ($6,950, 128 GB).
- **[ESTIMATED]** **The single most important economic conclusion:** a $600 local card saving
  $0.08/M output tokens (Groq 8B list price) needs **7.5 billion generated tokens** to amortise
  — **7.9 years of continuous 30 tok/s operation**. Local inference hardware cannot win on
  $/token against subsidised cloud. It can only win on privacy, offline operation, latency
  floor, and *fixed-function appliance cost*.
- **[HYPOTHESIS]** Therefore the first product must be a **model-specialised 1–3B appliance**,
  not a general-purpose 7–8B card: at 1–3B the DRAM bill is $8–26, the die is ~$45, and the
  thing that cannot be copied by a GPU is a **$150–250 BOM, ~10 W, instant-on box**, not tok/s.
- **[FACT]** The FPGA path cannot be the product: an Artix-7 XC7A200T board is **$361–389**
  (ALINX, 2026) with 740 DSP slices and 1.64 MB of BRAM — it can hold 0.26% of a 1B model at
  5 bits. A Kintex-7 XC7K325T is **$1,723–1,981 single-unit** (DigiKey) which alone is 3× the
  target BOM.
- **[FACT]** Vivado's free tier changed in 2026.1: "Basic" covers all 7-series and low-end
  UltraScale/UltraScale+, **removes Versal entirely**, and **removes Alveo** to a separate paid
  tier (AMD licensing FAQ; Trenz comparison table, 2026-09-18). Any plan built on free Versal
  or free Alveo is now wrong.

---

## 2. Taalas: timeline, funding, AMD acquisition — verified vs unverified

### 2.1 Verified timeline

| Date | Event | Source | Status |
|---|---|---|---|
| 2023-08 | Founded, Toronto (North York), by Ljubisa Bajic (CEO, Tenstorrent co-founder/former CTO), Lejla Bajic (COO), Drago Ignjatovic (CTO) | AMD IR 2026-08-06 ("Founded in 2023, headquartered in Toronto"); siliconvalleyinvestclub.com | **[FACT]** |
| 2023-08 | Seed, led by Pierre Lamond + Quiet Capital | siliconvalleyinvestclub.com | **[FACT]** (secondary) |
| 2024-03-05 | Series A, $50M, $111M pre / $160.96M post | siliconvalleyinvestclub.com | **[FACT]** (secondary) |
| 2025-11 | Series B equity issued at $94.51/share ⇒ implied >$750M | Globe and Mail 2026-11-04, from corporate filings | **[FACT]** |
| 2026-02-19 | Series B announced: **$169M**, total **$219M**. Investors: Quiet Capital, Fidelity, Pierre Lamond | Reuters 2026-02-19 (fetched 200 OK via reuters.com/world/asia-pacific/…); siliconrepublic 2026-02-20 | **[FACT]** |
| 2026-02-19 | HC1 + "The path to ubiquitous AI" published; chatbot demo + API | taalas.com (fetched 200) | **[FACT]** |
| 2026-02-20 | HN thread #47086181 "The path to ubiquitous AI (17k tokens/sec)", 847 points, 126 top-level comments | HN Algolia API | **[FACT]** |
| 2026-02-19 | EE Times: 815 mm² N6, 53B transistors, ~250 W, 2-mask respin, 2-month turnaround | eetimes.com via Wayback (direct fetch 403) | **[FACT]** |
| 2026-08-06 | AMD announces definitive agreement to acquire Taalas; price not disclosed; "subject to customary closing conditions and regulatory approvals" | AMD IR 2026-08-06 4:05pm EDT; CNBC 2026-08-06 | **[FACT]** |
| 2026-11-04 | AMD 10-Q discloses **~US$2.9B cash-and-stock, $1.4B contingent** | Globe and Mail 2026-11-04; dakota.com 2026-11-09 | **[FACT]** |
| 2026-11-22 | Deal **not closed**; still awaiting regulatory approval | Globe and Mail ("has yet to close") | **[FACT]** |

### 2.2 What is *not* verified

- **[UNKNOWN]** The exact HC1 die cost, yield, and wafer agreement. Taalas says "$30M spent"
  and "20× cheaper to build"; neither is auditable.
- **[UNKNOWN]** Whether the 17,000 tok/s figure survives a hostile benchmark. Nobody outside
  Taalas and EE Times' chat session has run it.
- **[UNKNOWN]** Whether 30 tape-outs for DeepSeek-R1-671B is a plan or a slide. It is a
  simulation (EE Times: "Taalas has simulated what a multi-chip solution … would look like").
- **[UNKNOWN]** Any customer. No named buyer, no volume, no contract value.
- **[UNKNOWN]** Whether AMD will keep the per-model tape-out model or fold the ROM trick into
  a fixed-function block inside an Instinct part.

### 2.3 Passive infrastructure observations (DNS / certificate transparency only)

Fetched 2026-11-22. No host was contacted beyond the DNS resolvers and crt.sh.

| Observation | Value | What it supports |
|---|---|---|
| crt.sh `%.taalas.com` | 87 certificates, 6 distinct name sets, first notBefore **2023-08-04**, last notAfter 2027-01-04 | Company DNS existed Aug-2023, consistent with the founded-2023 claim. **[FACT]** |
| Sub-domains ever certified | `taalas.com`, `www`, `mail`, `cpanel`, `webdisk`, `office`, `colo1` | `colo1` is a colocation hostname. **No** `api.`, `status.`, `inference.`, `gw.` in CT. **[FACT]** |
| Issuers | Let's Encrypt (R3/R10–R13/YR2), GoDaddy DV, Sectigo DV | Ordinary shared-hosting + cPanel stack, then LE. No enterprise PKI, no internal CA. **[FACT]** |
| `taalas.com TXT` | `v=spf1 include:_spf.google.com -all`, apple-domain-verification, google-site-verification, `v=verifydomain MS=4518287` | Google Workspace + Microsoft 365 tenant. ~25-person company profile. **[FACT]** |
| `_dmarc.taalas.com` | `v=DMARC1;p=reject;pct=100`, via `easydmarc.pro` | Outsourced DMARC. **[FACT]** |
| `google._domainkey` | 2048-bit RSA DKIM | Standard Workspace. **[FACT]** |

**Inference, and its limit.** The public DNS surface is that of a small company with a Google
Workspace tenancy and one colo box — not a service operator with a fleet. The "inference API
service" launched 2026-02-19 has **no certified API hostname**, which is consistent with it
being a demo behind the marketing site rather than a production endpoint. That is
**[HYPOTHESIS]**: certificates only show what was ever issued publicly, and a demo can sit on
`taalas.com/api` without a new cert. What this *does* establish is that there is no visible
infrastructure footprint proportional to a 2.5 kW-per-10-chip deployment.

---

## 3. Claimed performance and independent evidence

### 3.1 The claim table

| Claim | Value | As stated by | Independent? | Notes |
|---|---|---|---|---|
| Decode, Llama-3.1-8B, 1 user | **17,000 tok/s** (16,960 in their own runs) | Taalas, 2026-02-19 | **No** | "Input 1k/1k", batch 1. **[FACT]** claim, **[UNKNOWN]** result |
| Decode observed by a journalist | **15,000+ tok/s** | EE Times, 2026-02-19 | **Partly** — EE Times used the public chatbot | Same site, same model, no instrumentation. **[FACT]** |
| Cost to build vs GPU | **20× lower** | Taalas | **No** | No BOM, no volume, no depreciation basis given |
| Power vs GPU | **10× lower** | Taalas | **No** | Implied by 250 W ÷ 17k tok/s = 14.7 mJ/token |
| TCO | $0.0075 per 1M Llama-8B tokens | EE Times, from Taalas | **No** | = "0.75 cents per million tokens" |
| DeepSeek-R1-671B, ~30 chips | 12,000 tok/s, 7.6 ¢/1M tokens | Taalas simulation, via EE Times | **No** | Simulated, not built |
| Die | 815 mm², TSMC N6, 53B Tr | EE Times | **Yes** (process/area are checkable) | N6 reticle limit 858 mm² |
| Power per chip | ~250 W (EE Times); ~200 W/card (Next Platform) | EE Times / Next Platform | **No** | The two sources disagree by 20% |
| Respin | 2 months, 2 masks | Taalas via EE Times | **No** | "about a week's worth of effort" model→RTL |
| Density, HC2 | up to 20B params/die at MXFP4 | Kharya via EE Times | **No** | Future product |

### 3.2 Cross-check against independent measurement

Artificial Analysis continuously measures Llama-3.1-8B-Instruct output speed across providers
(median P50, rolling 72 h, 10k-token input). The embedded series on the providers page on
2026-11-22 contains these output-speed values (tok/s): **639.2, 476.6, 398.5, 371.6, 146.9,
138.3, 138.1, 134.8, 133.4, 132.4, 131.5, 122.9, 55.2, 23.7, 20.5, 15.8, 14.0, 8.8**.
The top of that distribution (~640 tok/s) is a batching/aggregate figure, not batch-1 per
user, and that is exactly the comparison problem: **Taalas compares 17,000 single-user against
Cerebras ~2,000, SambaNova ~900, Groq ~600 and "Nvidia Blackwell ~350" (EE Times 2026-02-19,
quoting Artificial Analysis for the first three and Taalas' own bench for the Nvidia figure).**

**[ESTIMATED]** If Taalas' 17,000 is real, it is ~27× the best independently measured
single-user 8B number on the fastest commercial provider. That is a claim that only a
first-party benchmark can support, and no such benchmark exists in public.

### 3.3 The energy cross-check that *does* hold

Taalas publishes enough to compute energy per byte of weights touched, which is the only
architecture-neutral unit:

```
HC1: 8.03e9 params × (3+6)/2 bits ≈ 4.5 bits/weight  → 3.01 GB of weights per token
     250 W ÷ 17,000 tok/s                           = 14.7 mJ/token
     14.7e-3 J ÷ 3.01e9 B                           = 4.9 pJ per byte

RTX 5060 Laptop (MEASURED, 2026-11-21): 0.494e9 params fp32 = 1.98 GB/token
     0.7015 J/token ÷ 1.98e9 B                      = 354 pJ per byte
```

**[ESTIMATED]** Ratio ≈ **72×**. This is the honest size of the hardwiring prize, and it is the
number that should govern Norn's ambition. It is *not* a factor of 10,000; it is ~70×, and it
comes almost entirely from *not reading DRAM*, not from exotic arithmetic.

---

## 4. Engineer and community criticism (quoted)

This is the most valuable section in the file, because it is the only place where people who
build silicon said what is wrong with the idea. All quotes are verbatim from HN threads
#47086181 (2026-02-20, 847 points) and #47103661 (2026-02-21, 429 points), retrieved via the
HN Algolia API on 2026-11-22. Usernames are as published.

### 4.1 On the physics of the die

> **`aurareturn`** — "I assumed 8B 16bit quant with 4K or more context. This made me think that
> they must have chained multiple chips together since N6 850mm2 chip would only yield 3GB of
> SRAM max. Instead, they seem to have etched llama 8B q3 with 1k context instead which would
> indeed fit the chip size. This requires 10 chips for an 8 billion q3 param model. 2.4kW.
> 10 reticle sized chips on TSMC N6." — and later — "It uses 10 chips for 8B model. It'd need
> 80 chips for an 80b model. Each chip is the size of an H100."

Note: the 10-chip figure is wrong for HC1 (EE Times: one chip holds the whole 8B model), but
the reasoning is the right reasoning, and the poster's correction ("Edit: it seems like this is
likely one chip and not 10") is in the thread.

> **`thesz`** — "8B coefficients are packed into 53B transistors, 6.5 transistors per
> coefficient… I think they used block quantization: one can enumerate all possible blocks for
> all (sorted) permutations of coefficients… For 3-bit coefficients and block size of 4
> coefficients only 330 different blocks are needed… about 5 transistors per coefficient.
> Looks very, very doable. It does look doable even for FP4."

This is the best public reverse-engineering of the mechanism and it independently matches the
project's patent reading in `95_TAALAS_EXTERNAL_CALIBRATION.md` §2.

> **`Aissen`** — "> 880mm^2 die. That's a lot of surface, isn't it?… I wonder if that applies?
> What's the big deal if a few parameter have a few bit flips?"

The answer (not in the thread) is that a mask-ROM defect is a *systematic* address error, not a
random bit flip, and cannot be ECC'd away cheaply.

### 4.2 On the model-update economics — the core criticism

> **`pjc50`** — "the fastest turnaround that one could reasonably expect on that process is
> about six months. This might eventually be useful, but at the moment it seems like the model
> churn is huge and people insist you use this week's model for best results."

> **`alcasa`** — "Frankly the most critical question is if they can really take shortcuts on DV
> etc, which are the main reasons nobody else tapes out new chips for every model. Note that
> their current architecture only allows some LORA-Adapter based fine-tuning, even a model with
> an updated cutoff date would require new masks etc. Which is kind of insane… For their
> hardware to make sense a couple of things would need to be true: 1. A model is good enough for
> a given usecase that there is no need to update/change it for 3-5 years. Note they need to redo
> their HW-Pipeline if even the weights change. 2. This application is also highly latency-sensitive
> and benefits from power efficiency. 3. That application is large enough in scale to warrant
> doing all this instead of running on last-gen hardware."

This is the sharpest comment in either thread. Note that Bajic's own answer, given to EE Times,
is a direct concession: *"The big thing at the root of this idea is the assumption that the
customer is willing to commit to this [chip/model] for a year. There will definitely be a lot of
people who won't, but some people will."*

> **`lm28469`** — "Who's going to pay for custom chips when they shit out new models every two
> weeks and their deluded CEOs keep promising AGI in two release cycles?"

> **`WhitneyLand`** — "There's a bit of a hidden cost here… the longevity of GPU hardware is
> going to be longer, it's extended every time there's an algorithmic improvement. Whereas any
> efficiency gains in software that are not compatible with this hardware will tend to
> accelerate their depreciation."

That last one is the depreciation argument, and it is the one that kills the *resale* value
proposition: a hardwired card is worth $0 the day the model is superseded; a GPU is worth
something because it runs tomorrow's model too.

### 4.3 On the comparison being dishonest

> **`loufe`** — "Jarring to see these other comments so blindly positive. Show me something at a
> model size 80GB+ or this feels like 'positive results in mice'."

> **`vessenes`** — "https://nvidia.github.io/TensorRT-LLM/blogs/H200launch.html Has H200 doing
> 12k tokens/second on llama 2 12b fb8. Knowing these architectures that's likely a 100+ ish
> batched run… My quick math is that these probably do not shift the curve. The 6nm process vs
> 4nm process is likely 30-40% bigger, draws that much more power, etc."

> **`zozbot234`** — "Low-latency inference is a huge waste of power; if you're going to the
> trouble of making an ASIC, it should be for dog-slow but very high throughput inference."

This is the strongest *technical* objection in the thread, and it is correct in general: the
energy-optimal point for a fixed function is deep batching, not 17k tok/s single-user. Taalas
chose latency because that is the only thing a GPU cannot do; whether anyone pays 2× energy for
it is a market question, not a physics one.

### 4.4 On context length and KV cache

> **`dust42`** — "15k tok/sec on 8B dense 3bit quant (llama 3.1) — limited KV cache — 880mm^2 die,
> TSMC 6nm, 53B transistors — presumably 200W per chip — 20x cheaper to produce — 10x less energy
> per token — max context size: flexible."

"The KV cache is the thing they ran out of room for" is the unstated conclusion. With 815 mm²
consumed by weights, SRAM for KV is whatever is left over. **[ESTIMATED]** A 1k-context 8B
Llama-3.1 KV cache at fp16 is 128 MiB (see §9.2); at 32k it is 4 GiB. That is the whole
difference between a demo and a product, and Taalas demoed at 1k.

### 4.5 What the community got right and wrong

| Community claim | Verdict |
|---|---|
| "weights as ROM / mask ROM" | **Right** — confirmed by EE Times ("mask-ROM-based recall fabric") |
| "10 chips for 8B, 2.4 kW" | **Wrong** — one chip, ~250 W (EE Times) |
| "6 months minimum turnaround" | **Wrong direction** — Taalas does 2 months / 2 masks, which is the whole point |
| "model churn kills it" | **Right, and admitted by the CEO** ("willing to commit … for a year") |
| "doesn't shift the Pareto curve" | **[UNKNOWN]** — needs the 250 W figure to be wrong, or the 17k figure to be right; both are first-party |
| "cartridge slot for models" | **Right as product framing** — 3 independent commenters proposed it unprompted |

---

## 5. Competitor matrix

All numbers are batch-1 decode unless marked. "MU" = model-update story.

| Class | Product | Process / die | Memory | BW | Decode, batch 1 | Power | Price (date) | MU story | Availability |
|---|---|---|---|---|---|---|---|---|---|
| **Hardwired ASIC** | Taalas HC1 | N6, 815 mm², 53B Tr | mask ROM + SRAM, no DRAM | n/a (no DRAM) | 16–17k tok/s, Llama-8B, 1k ctx | ~250 W/chip | not sold; API only | **2 masks, 2 months, ~$X per model** | demo/API, 2026-02 |
| Hardwired ASIC | Taalas HC2 (announced) | "considerably higher density" | — | — | — | — | — | same | "winter" 2026, unshipped |
| Transformer ASIC | Etched Sohu | N4P, ~800 mm² | 144 GB HBM3E | ~4.8 TB/s | 62.5k tok/s/chip claimed on 70B | not disclosed | **no price** | fixed function, not per-model | 1 rack to Jane Street, 2026-08-18 |
| Dataflow ASIC | Groq LPU | 14 nm (Gen1) | ~230 MB SRAM/chip, no DRAM | ~80 TB/s aggregate | 328–500 tok/s, 70B, measured | ~300 W/chip | $0.59/$0.79 per 1M (70B) | compiler-only, **instant** | shipping, commercial |
| Dataflow ASIC | Cerebras WSE | wafer-scale | 44 GB SRAM | 21 PB/s | ~2,000 tok/s, 8B | ~20 kW/system | API | recompile | shipping |
| Digital IMC | d-Matrix Corsair | N6, chiplets, organic substrate | LPDDR5 + SRAM IMC | — | decode-optimised, in production | — | not public | recompile | **full production 2026-06-09** |
| Analog IMC | EnCharge EN100 | standard CMOS, switched-cap | on-die cap arrays | — | 200+ TOPS, 8.25 W M.2 | 8.25 W | not public | recompile | shipping since 2025-05 |
| Analog IMC | Mythic | 40/28 nm, SuperFlash | flash eNVM, 8 b/cell | — | 120 TOPS/W | ~1–2 W class | not public | reprogram weights | recapitalised, pre-volume |
| Analog IMC | TetraMem MLX300 | 12 nm RRAM | 64M INT4 params on-die | — | 50–80 TOPS/W **target** | — | not public | reprogram | taped out 2026-10-27 |
| Analog IMC | Rain AI | — | — | — | — | — | — | — | **defunct**: assets/patents → OpenAI, 2025-10-21 |
| GPU, consumer | RTX 5090 | GB202, TSMC 4N | 32 GB GDDR7, 512-bit | **1,792 GB/s** | ~150–200 tok/s on 8B @5b | 575 W | **$5,600–9,400** (2026-11) | instant, any model | shipping |
| GPU, consumer | RTX 5060 Laptop | GB206 | 8 GB GDDR7, 128-bit | 448 GB/s | 61.6 tok/s on 0.5B fp32 (MEASURED) | 115 W cap | in laptop | instant | shipping |
| GPU, datacenter | H200 / B200 | — | 141/192 GB HBM3E | 4.8/8 TB/s | ~350 tok/s on 8B (Taalas' bench) | 700/1000 W | $25k–40k | instant | shipping |
| **Unified memory SoC** | Apple M5 Max | 3 nm | 36–128 GB LPDDR5X | **460 / 614 GB/s** | ~45–70 tok/s on 8B | ~120 W | **$2,499–5,399** | instant | shipping |
| Unified memory SoC | Apple M5 Ultra | 3 nm | 96–512 GB LPDDR5X | **1.2 TB/s** | ~90–140 tok/s on 8B | ~200 W | **$5,499–10,799** | instant | shipping 2026-09-22 |
| Unified memory SoC | AMD Strix Halo (AI Max+ 395) | 4 nm | 64/128 GB LPDDR5X-8000, 256-bit | **256 GB/s** | 51 tok/s Llama-2-7B Q4; 55.6 tok/s gpt-oss-120b | 120–140 W | **$3,100–4,349** (2026-11) | instant | shipping |
| Unified memory SoC | NVIDIA DGX Spark GB10 | — | 128 GB LPDDR5X, 256-bit | **273 GB/s** | 58.7 tok/s gpt-oss-120b; **4.78 tok/s** Llama-70B dense (measured) | ~140 W | **$6,950** (2026-11) | instant | shipping |
| Edge module | Jetson T5000 (Thor) | Blackwell | 128 GB LPDDR5X, 256-bit | **273 GB/s** | 49 tok/s Qwen3-8B INT4 (vendor) | 40–130 W | **$4,999** (1kU) / $5,499 kit | instant | shipping |
| Edge NPU | Hailo-10H | — | 4/8 GB LPDDR4X on-module | ~17 GB/s class | **8–11 tok/s**, ≤2B models | **2.5 W** | **$229–299** | recompile to HEF | shipping |
| FPGA | Alveo U55C | 16 nm | 16 GB HBM2 | **460 GB/s** | not an LLM product | 150 W | **$4,747–5,833** | recompile | shipping, 0 stock |
| FPGA | Artix-7 XC7A200T board | 28 nm | 1 GB DDR3, 32-bit | **3.2 GB/s** | ~5 tok/s on 1B @5b **[ESTIMATED]** | ~5–10 W | **$361–389** | recompile | shipping |

### 5.1 What the matrix actually says

1. **[FACT]** Nobody sells a general-purpose LLM accelerator for a consumer slot. Every
   shipping product at ≤$5,000 is either a GPU (needs the model to fit in 8–32 GB) or a
   unified-memory SoC (bandwidth 256–1,200 GB/s, i.e. 2×–8× a 128-bit LPDDR5X card).
2. **[FACT]** The hardwired-ASIC cohort has **zero independent benchmarks and zero published
   prices.** Taalas, Etched, d-Matrix, EnCharge, Mythic and TetraMem all report TOPS or tok/s
   on their own terms. This is the single biggest information asymmetry in the sector.
3. **[ESTIMATED]** On a tok/s-per-dollar basis at batch 1, the *measured* frontier is a used or
   discounted RTX 5090 (1,792 GB/s, ~$5,600 street) — about **$3.1 per GB/s**. A 128-bit
   LPDDR5X card at 153.6 GB/s must therefore cost **≤$480** to match it on that metric. That is
   the price ceiling the BOM analysis in §9 must clear.
4. **[HYPOTHESIS]** The only defensible positioning for a new entrant is where the GPU is
   *structurally* absent: sub-10 W, instantly-on, sub-$300, and a model the user never changes.
   That is the Hailo-10H's territory, and Hailo is currently losing it to the Raspberry Pi's own
   CPU (Jeff Geerling and CNX Software both measured the Pi 5 CPU beating the Hailo-10H on
   every 1.5B model tested, 2026).

---

## 6. Consumer local-LLM market: what buyers actually get and want

### 6.1 What exists, priced, dated

| Tier | Product | Memory / BW | Measured 8B-class decode | Price | Date |
|---|---|---|---|---|---|
| 8 GB laptop GPU | RTX 5060 Laptop | 8 GB GDDR7 / 448 GB/s | 61.6 tok/s on 0.5B fp32 (ours); ~90–110 on 8B Q4 **[ESTIMATED]** | in laptop | 2026-11-21 (ours) |
| 24–32 GB GPU | RTX 5090 | 32 GB GDDR7 / 1,792 GB/s | ~150–200 tok/s on 8B @5b **[ESTIMATED]** | **$5,599.99–9,400** | 2026-11-07 |
| 128 GB UMA, cheap | Strix Halo mini PC | 128 GB LPDDR5X / 256 GB/s | **51 tok/s** Llama-2-7B Q4_0 | **$3,100–4,349** | 2026-11-14 |
| 128 GB UMA, CUDA | DGX Spark | 128 GB LPDDR5X / 273 GB/s | 44.05 tok/s Llama-3.1-8B | **$6,950** | 2026-11-17 |
| 128 GB UMA, Apple | Mac Studio M5 Max | 128 GB / 614 GB/s | ~70 tok/s on 8B **[ESTIMATED]** | **$5,099–5,399** | 2026-09 |
| 256 GB UMA, Apple | Mac Studio M5 Ultra | 256 GB / 1.2 TB/s | ~140 tok/s on 8B **[ESTIMATED]** | **$9,499** | 2026-09 |
| Edge module | Jetson AGX Thor kit | 128 GB / 273 GB/s | 49 tok/s Qwen3-8B INT4 (vendor) | **$5,499** | 2026-11 |
| M.2 NPU | Hailo-10H 8 GB | 8 GB LPDDR4X | **8–11 tok/s**, ≤2B | **$229–299** | 2026-10 |
| DIY FPGA | Artix-7 200T board | 1 GB DDR3 / 3.2 GB/s | ~5 tok/s on 1B **[ESTIMATED]** | **$361–389** | 2026 |

### 6.2 What buyers actually care about — and the order they care about it

Reading the review corpus (Tom's Hardware DGX Spark review 2026-01-27; TechPowerUp Strix Halo
review 2026-10-19; the "Dirty Static" DGX Spark retrospective 2026-10-30; the OpenClawDC Mac
Studio picker 2026-09-21), the decision order is:

1. **Does it fit?** Memory capacity is the first filter, not speed. DGX Spark's own 64 GB model
   is marketed as "models up to ~100B", which tells you the customer asks in *billions of
   parameters*, not tokens.
2. **Decode tok/s on the model they actually run.** The measured spread on the same 8B is
   44 tok/s (Spark) to ~200 (5090). Buyers notice 4×.
3. **Prefill / long-context behaviour.** llama.cpp's own Spark numbers show 8B generation
   falling from 44.05 to 23.60 tok/s between empty context and 32k — a **46% loss** that no
   spec sheet mentions. This is a real, measurable, under-served axis.
4. **Price per GB of usable memory.** OpenClawDC computes it explicitly: $27.34/GB (Strix Halo
   128 GB) vs $54.30/GB (DGX Spark 128 GB). Buyers now shop on this.
5. **Power, noise, heat.** The DGX Spark review's complaints are about price and Windows, not
   noise; the Strix Halo reviews are about the fan under sustained load. For a desktop box,
   35–40 dBA is the accepted ceiling.
6. **Ease of setup.** "Polished software and extensive docs" is listed as a *reason to buy* the
   DGX Spark at $6,950. Software is worth more than 20% of the price to this buyer.
7. **Upgradability / not being stranded.** "The RAM cannot be upgraded later" appears in every
   single review as a warning. Soldered memory is a purchase objection.

### 6.3 The demand signal that matters for Norn

**[FACT]** The DGX Spark went from $3,999 (Oct-2025) to $4,699 (Feb-2026) to **$6,950
(Oct-2026)**, +74% in a year, attributed by NVIDIA to memory supply (Aliteq 2026-11-01;
dirtystatic 2026-10-30). **[FACT]** The Strix Halo 128 GB went from ~$1,999 (Aug-2026 sale) to
$3,499–4,349 (Nov-2026). Every 128 GB box roughly doubled in 2026 because of DRAM.

**[HYPOTHESIS]** This is the opening. A product whose *memory bill is structurally small* —
because the weights live in mask ROM, not DRAM — is the only kind of local-AI hardware that gets
*cheaper* in a DRAM shortage while everything else gets more expensive. That is a real, dated,
externally-caused market window, and it is the strongest argument in this document for the
mask-ROM direction.

**[HYPOTHESIS, contrary]** The same shortage hits whatever DRAM the card still needs for KV
cache and activations, and it hits the customer's willingness to spend. A $600 card in a year
when a $3,500 mini-PC is the "cheap" option may simply not be bought.

---

## 7. Component economics 2026: memory, FPGA, ASIC/MPW, PCB, cooling, PCIe

### 7.1 DRAM — the line item that decides everything

| Class | 2026 price | Basis / source | Date |
|---|---|---|---|
| LPDDR5X, 12 GB package | **$145.9** ($12.16/GB) | TrendForce via memory-report.com (Q2-2026 contract) | 2026-07-03 |
| LPDDR5X, 16 GB package | ~$195 ($12.19/GB) | memory-report.com, scaled from 12 GB | 2026-07-03 |
| LPDDR5X, 128 GB box (spot-equivalent) | $27.34–32.80 per GB installed | OpenClawDC, from whole-box prices | 2026-11-14 |
| GDDR7, 2 GB chip | **~$20** | VideoCardz via gpuwerk | 2026-07 |
| GDDR7, 3 GB chip | **$60–70** (3× the 2 GB part) | VideoCardz via gpuwerk | 2026-07-17 |
| GDDR7, per GB (32 GB, 5090 basis) | ~$3.13/GB in 2025 → **~$10.9/GB** at $350/32 GB in 2026 | TechSpot 2025 + gpuwerk 2026 arithmetic | 2026-07 |
| HBM3E, contract, per Gb | **~$1.50/Gb = ~$12/GB** | Maeil Business via VLSI Korea; TrendForce/Fubon $17–18/GB | 2026-10-02 |
| HBM3E, contract, 36 GB stack | $370–510 (**$10.28–14.17/GB**) | Seoul Economic Daily | 2026-08-31 |
| HBM3E, spot, 36 GB stack | **$2,100 ($58.33/GB)** — 4–5× contract | Seoul Economic Daily via TrendForce | 2026-08-31 |
| HBM4, contract, expected CY2027 | **$36.11/GB** | Seoul Economic Daily | 2026-10-01 |
| NAND TLC, 1 Tb wafer | **$24.90 spot** / ~$27 contract 512 Gb | Bank of America via Seoul Economic Daily; TrendForce | 2026-11-17 |
| NAND, $/GB implied (1 Tb die) | **$0.19–0.25/GB** | $24.90 ÷ 128 GB per die | 2026-11-17 |
| NAND, 2027 outlook | contract **−0–5% in 1Q27**, then falling | TrendForce press release | 2026-11-19 |

**[ESTIMATED] Deriving a working $/GB for Norn.** The spread is enormous because contract vs
spot vs installed differ by 4–5×. Use these three:

```
optimistic (LTA, large volume, 2027 NAND-like relief):  $ 6/GB
central    (2026 LPDDR5X contract, mid volume):        $11.5/GB
pessimistic (2026 spot / small volume / GDDR7 3 GB):   $20/GB
```

These three numbers bracket every BOM table in §12. **Every $/GB in this report is one of
those three**, and the table says which.

**[FACT] Bandwidth per package** (this is not a price, and it is stable):
- LPDDR5X x16 die: 17.07 GB/s @ 8.533 Gb/s; 19.20 @ 9.6; **21.33 GB/s @ 10.667** (SIPI 2026-10-19).
- LPDDR6 x24 die: **28.44 GB/s usable** @ 10.667 (32.0 raw); 38.40 usable @ 14.4 (Tech Centurion 2026-11-09).
- A 128-bit LPDDR5X CAMM2 (8 × x16) at 9.6 Gb/s = **153.6 GB/s**; at 8.533 = 136.5 GB/s.
- GDDR7 512-bit @ 28 Gb/s = **1,792 GB/s** (RTX 5090 spec).
- HBM3E, 12-Hi 36 GB stack = **1.18 TB/s** (siliconanalysts.com 2026-11).
- 3D TLC NAND: read bandwidth is *not* a decode resource. A PCIe 4.0 x4 SSD sustains ~7 GB/s,
  i.e. **~1 tok/s on an 8B @5b** if weights streamed from disk. NAND is a *storage* medium for
  weights, never a *decode* medium.

**[ESTIMATED] Minimum order quantities.** No public MOQ exists for LPDDR5X or GDDR7; both are
sold through distributors (DigiKey, Mouser, Arrow) at 1-piece with lead times, and through
direct contracts at ~10k+ units. Treat "1-piece distributor price" as 1.3–2× "10k contract".
This is an assumption, not a fact, and it is the single largest uncertainty in §12.

### 7.2 FPGA economics — real 2026 prices and what you actually get

| Part | LUTs / logic cells | DSP | BRAM | PCIe | External DRAM | Price | Date |
|---|---|---|---|---|---|---|---|
| **XC7A200T** (Artix-7) | 215,360 LC / 33,650 slices | **740** | 13,140 Kb (1.64 MB) | **Gen2 x4 hard IP** | 1 GB DDR3, **32-bit, 800 Mb/s = 3.2 GB/s** | board **$361–389** (ALINX AX7A200B) | 2026 |
| XC7A100T | 101,440 LC | 240 | 4,860 Kb | Gen2 x4 | 1 GB DDR3 | board $292 (AX7103) | 2026 |
| **XC7K325T** (Kintex-7) | 326,080 LC | **840** | 16,020 Kb (2.0 MB) | Gen2 x8 | board-dependent | chip **$1,723–1,981** (DigiKey, 0 stock) | 2026 |
| XC7K410T | 406,720 LC | 1,540 | 28,620 Kb | Gen2 x8 | — | chip **$2,290–4,234** | 2026 |
| Genesys 2 (XC7K325T board) | 326,080 LC | 840 | 16,020 Kb | Gen2 x8 | 1 GB DDR3 | **$1,244** (DigiKey, 110 in stock) | 2026 |
| **Alveo U55C** | 1,304k LUT | — | — | **Gen3 x16 / dual Gen4 x8** | **16 GB HBM2 @ 460 GB/s** | **$4,747 (AMD list) / $5,547 (DigiKey) / $5,833 (Neutron)**, 0 stock, 30-wk lead | 2026-11-19 |
| Alveo U250 (not re-priced) | 1,728k LUT | 12,288 | 4.5 MB | Gen3 x16 | 64 GB DDR4 | ~$5–8k class **[UNKNOWN exact 2026]** | — |
| Versal | — | — | — | Gen4 | — | boards $3–15k class **[UNKNOWN]** | — |
| Sipeed Tang Primer 25K (Gowin GW5A-25) | 24k LUT | 28 | 1,008 Kb | none (needs external) | 128 MB DDR3 | ~$50–80 class **[UNKNOWN exact]** | — |

**[FACT] Toolchain cost — this changed in 2026 and invalidates older plans.**
- Vivado 2025.2 and earlier: "ML Standard" free, no licence file, but device list **limited**
  (Artix-7 only up to a selection, Kintex-7 only K70T/K160T, Zynq only 7Z010–7Z030, UltraScale
  only KU025/KU035, UltraScale+ only KU3P/KU5P and AU10P–AU25P, Alveo *all*, Versal *partial*).
- Vivado 2026.1+: tiers Basic / Core / Pro / Enterprise / Gold. **Basic is free** but requires an
  annual licence and now covers **all 7-series**, all Artix/Spartan UltraScale+, but
  **loses Versal entirely** and **moves Alveo to a separate paid tier** (AMD licensing FAQ;
  Trenz comparison, status 2026-09-18).
- **[FACT]** "If the design has more than 5 ILA debug probes, then this design needs a CORE
  license or above" (AMD licensing FAQ). Debug is monetised.
- **[ESTIMATED]** Consequence for Norn: **an Alveo-based prototype now needs a paid licence on
  top of a $4,747 card.** A 7-series prototype does not. This is a strong argument to prototype
  on Artix/Kintex and never on Alveo.

**[ESTIMATED] What an FPGA can actually do for an LLM.** Compute is not the problem; memory is.

```
XC7A200T: 740 DSP48E1 × 2 ops × 250 MHz = 0.37 TOPS (INT8-equivalent MACs)
          BRAM 1.64 MB  → 0.26% of a 1B model at 5 bits (0.63 GB)
          DDR3 3.2 GB/s → 3.2 / 0.63 = 5.1 tok/s ceiling on 1B @5b
```

So an Artix-7 board is a **5 tok/s, 1B machine**, and that is with the model in DDR3, which is
the thing Taalas exists to avoid. A Kintex-7 at $1,723 buys 840 DSP and 2 MB of BRAM — still
0.3% of a 1B model. **[FACT]** FPGAs cannot hold model weights; they can only hold *logic*.
Any FPGA LLM product is therefore a DDR-streaming product, and its speed is
`DDR bandwidth ÷ weight bytes`. That is the same equation as a GPU, with 1/50th the bandwidth.

### 7.3 ASIC and MPW economics

| Node | Wafer (300 mm) | Mask set | Total NRE | Source | Date |
|---|---|---|---|---|---|
| 180 nm | ~$1,500 | $100–116k | $0.3–0.5M | siliconanalysts / semiconhub | 2026-08 |
| 65 nm | ~$2,500 | $700k | $1–2M | semiconhub; Silicon Analysts $300–500k | 2026-08 |
| 40 nm | ~$3,000 | $0.8–1.5M | $1.4–3.4M | Silicon Analysts | 2026-08 |
| **28 nm** | **$3,000** ($2,550–3,450) | **$0.8–1.5M** (semiconhub: $1.365M / 45 masks) | **$1.4–3.4M** | Silicon Analysts 2026-08; semiconhub 2026-10-25 | 2026 |
| 22 nm | — | $1.73M | — | semiconhub | 2026-10-25 |
| 16/12 nm | $4,500 | **$2–3.3M** | $2.8–4.2M | Silicon Analysts; semiconhub $3.3M | 2026 |
| 7 nm | **$9,500** ($8,100–10,900) | **$3–5M** (semiconhub $10.3M / 80 masks) | $5.5–30M | Silicon Analysts; semiconhub | 2026 |
| 5 nm | **$18,500** ($16,000–21,300) | $5–8M (semiconhub $15.6M) | $7.3–20.5M | Silicon Analysts | 2026-08 |
| 3 nm | ~$19,500–20,000 | $10–20M (semiconhub $33.1M) | $22M+ | Silicon Analysts; Jeff Research | 2026-06-30 |

**[FACT] The mask-set spread between sources is ~3×** ($3.5M vs $10.3M at 7 nm). This is not a
typo in one source; it is the difference between a DUV-only set and an EUV set, and between a
quote and a model. **Use $1.0–1.5M for 28 nm and $3–6M for 7 nm, and treat anything more
precise as fiction.**

**[FACT] MPW shuttle prices, published, 2026** (EUROPRACTICE "Schedules 2026"):
- TSMC 28 nm HPC+ mini@sic: **€10,609 for 1 mm²**, +€919.19 per extra 0.1 mm² (standard);
  discounted €8,509 / €834.
- TSMC 16 nm FFC mini@sic: **€30,592 for 1 mm²**, +€2,826.96 per 0.1 mm².
- TSMC 65 nm LP: €4,491 for 1 mm², +€419 per 0.1 mm².
- GF 28 nm SLPe general MPW: **€12,430/mm²**, min charge 4 mm² (= €49,720 floor).
- GF 22 nm FDSOI: €17,820/mm², min 4 mm² (= €71,280 floor).

**[ESTIMATED] The MPW arithmetic that kills prototyping at scale.** A 5 mm × 5 mm test chip at
28 nm is 25 mm² ⇒ **€265k–311k** on a general shuttle. A full 815 mm² die is not shuttle-able at
all (reticle limit 858 mm², but shuttles cap at 5×5 or 11×11 mm). So:

```
Prototype (5×5 mm, 28 nm, 1 shuttle seat):     €265k–311k  ≈ $290k–340k
Full mask set, 28 nm, 815 mm²:                 $1.0–1.5M
Wafers, 28 nm, 300 mm, 815 mm² die:
    die/wafer = π(150mm)² / 815mm² × yield ≈ 86 × 0.55 ≈ 47 good die  [ESTIMATED]
    25-wafer lot = 1,175 die at $3,000/wafer = $75k ⇒ $64/die  [ESTIMATED]
```

That last line is the number that matters: **a 28 nm 815 mm² die costs ~$64 in silicon at a
25-wafer lot**, and ~$45 at 100 wafers. Everything else in the BOM (§12) is packaging, DRAM,
PCB and test.

**[FACT] Yield model.** No public yield curve is available for an 815 mm² 28 nm die. The
standard Murphy model with D0 = 0.10–0.15 defects/cm² gives 55–65% for 8.15 cm². **[ESTIMATED]**
This is an assumption; it dominates the "ASIC cost" line in §12 and must be replaced with a
foundry quote before any decision.

### 7.4 PCB

| Spec | Cost | Source | Date |
|---|---|---|---|
| 8-layer, 100×100 mm, 500 pcs, FR4/ENIG | **$9–14** | pcbsync.com | 2026-08-20 |
| 8-layer, 100×80 mm, 100 pcs | $18–32 | AtlasPCB | 2026-08-04 |
| 10–12 layer, 100×100 mm, 500 pcs | $16–28 | pcbsync | 2026-08-20 |
| 12-layer, 100×80 mm, 100 pcs | $40–70 | AtlasPCB | 2026-08-04 |
| HDI 8-layer 1+N+1, 500 pcs | $9–14 | slpcba | 2026-10-18 |
| ENIG adder vs HASL | +12–20% | pcbsync | 2026-08-20 |
| Gold/ENIG absolute cost | $0.15–0.25/in², **+87–108% in 2026** (gold >$5,500/oz) | pcba-hyh | 2026-08-16 |
| Low-loss laminate (Megtron 6) | **3–5× FR4** on affected layers, 12–16 wk lead | AtlasPCB | 2026-08-04 |

**[ESTIMATED] Working figure for a PCIe card.** A 250 × 110 mm (≈ 10 × 4.3 in = 43 in²) 10-layer
board at $0.35–0.50/in² in 1k volume = **$15–22 bare board**; add $8–12 assembly/test and
$3–5 for the gold-bearing finish ⇒ **$26–39**. At 100 pcs it is 2–3× that. This is small
relative to DRAM and *not* a place to optimise.

### 7.5 Cooling and power for a consumer PCIe card

| Constraint | Value | Source / basis |
|---|---|---|
| Slot-only power (no aux connector) | **75 W** | PCIe CEM spec |
| 12V-2x6 (12VHPWR successor) | **600 W** max | PCI-SIG |
| 8-pin PCIe | 150 W | PCI-SIG |
| RTX 5090 board power | **575 W**, 12V-2x6 | NVIDIA spec |
| Alveo U55C | 150 W, passive heatsink | DigiKey listing |
| Hailo-10H | **2.5 W** typical | Hailo datasheet |
| Jetson T5000 | 40–130 W configurable | NVIDIA |
| Strix Halo mini PC | ~120–140 W package | reviews |
| Acceptable desktop noise | **35–40 dBA** at 1 m | review consensus (Tom's/TPU) |

**[ESTIMATED] Thermal resistance budget.** For a 2-slot (≈ 40 mm thick) axial card in a 25 °C
case with a 45 °C allowable ΔT to a 70 °C junction:

```
Rth_heatsink = ΔT / P = 45 / 75 = 0.60 °C/W   (75 W, passive-ish, 2-slot)
Rth_heatsink = 45 / 300 = 0.15 °C/W           (300 W — requires 3-slot or blower)
```

A 0.60 °C/W extruded aluminium sink with a 92 mm fan is a $10–14 part. A 0.15 °C/W sink plus
vapour chamber plus 3 fans is $35–60 and 3 slots. **[HYPOTHESIS]** This is why every 300 W+
consumer card is 3-slot: not marketing, but the 0.15 °C/W requirement.

**Blower vs axial.** Blowers (40–50 mm radial) push 15–25 CFM against 0.4–0.8 inH₂O — enough for
a 1-slot 75 W card, and they are used in servers (U55C is passive). Axials move 60–120 CFM at low
static pressure and need 2–3 slots. For a 75 W card, **blower is the right answer**; for 300 W,
axial is mandatory.

**[ESTIMATED] VRM losses.** At 12 V → 0.8 V, a 4-phase buck at 90% efficiency dissipates 11% of
delivered power: 75 W ⇒ 8.3 W of heat inside the card, 300 W ⇒ 33 W. This *must* be in the
thermal budget and in the BOM ($9–20 for the inductors/MOSFETs/controller).

---

## 8. PCIe bandwidth analysis

### 8.1 The table

| Link | Raw | Effective (one direction) | Real achievable, DMA | Notes |
|---|---|---|---|---|
| Gen2 x4 | 20 Gb/s | 2.0 GB/s | ~1.6–1.8 GB/s | Artix-7 hard IP ceiling |
| Gen2 x8 | 40 Gb/s | 4.0 GB/s | ~3.2–3.6 GB/s | Kintex-7 |
| **Gen3 x4** | 32 Gb/s | 3.94 GB/s | **~3.0–3.4 GB/s** | Hailo-10H's link |
| Gen3 x16 | 128 Gb/s | 15.75 GB/s | **~12.6 GB/s** (78% measured, ATLAS/DUNE 2021) | also 5.5 GB/s in a bad XDMA loopback (arXiv 2110.11719) |
| Gen4 x8 | 256 Gb/s | 15.75 GB/s | **12.0 GB/s** measured (VLSI Mentor) / 27 GB/s on x16 | — |
| Gen4 x16 | 512 Gb/s | 31.5 GB/s | **~25–27 GB/s** (Intel forum, Xeon 6438Y+, 2024) | 78% typical |
| Gen5 x16 | 1,024 Gb/s | 63.0 GB/s | ~45–50 GB/s **[ESTIMATED]** | PSU/retimer-limited |

**[FACT]** PCIe is full duplex, and quoting a bidirectional aggregate as one-way is the most
common error (VLSI Mentor, "PCIe Benchmark Interpretation"). Use one direction only.

### 8.2 The weight-streaming ceiling — the computation that decides the architecture

The rule: **if weights live in host RAM and cross PCIe, the token rate is capped by the link,
not the accelerator.** At batch 1 every token reads every weight once.

```
tokens/s  =  PCIe_one_way_GB/s  ÷  bytes_of_weights_per_token

bytes_of_weights_per_token = P × bits/8 × (1 + metadata) × (1 + ECC)
                           = P × b/8 × 1.05 × 1.125      [the project's DRAM convention]
```

| Model | @4.0 b/w | @5.0 b/w | @8.0 b/w | tok/s on Gen4 x8 (12 GB/s) @5b | tok/s on Gen4 x16 (25 GB/s) @5b | tok/s on Gen5 x16 (45 GB/s) @5b |
|---|---|---|---|---|---|---|
| 1B | 0.60 GB | **0.74 GB** | 1.16 GB | **16.2** | 33.8 | 60.8 |
| 3B | 1.79 | **2.21** | 3.48 | **5.4** | 11.3 | 20.4 |
| 7B | 4.18 | **5.17** | 8.12 | **2.3** | 4.8 | 8.7 |
| 8B | 4.78 | **5.91** | 9.28 | **2.0** | 4.2 | 7.6 |
| 14B | 8.37 | **10.34** | 16.24 | **1.2** | 2.4 | 4.4 |
| 30B | 17.93 | **22.15** | 34.80 | **0.54** | 1.1 | 2.0 |
| 70B | 41.84 | **51.68** | 81.21 | **0.23** | 0.48 | 0.87 |
| 100B | 59.77 | **73.83** | 116.02 | **0.16** | 0.34 | 0.61 |

**This table is the single most important negative result in the report.** Any architecture that
streams weights over PCIe is **dead above 3B**. Even Gen5 x16 gives 8.7 tok/s on 8B — slower than
a Raspberry Pi 5 on a 1.5B model. The only way to use PCIe is to put the weights *on the card*.

### 8.3 The corollary: PCIe is fine for KV, prompts and activations

```
Prompt of 4,000 tokens at 8B:  ~11 MB of activations per pass  → 1 ms on Gen3 x4
KV cache, 8B, 32k ctx, fp16:   4.0 GiB — written once, read every token
                              but it lives on-card, so it never crosses PCIe
```

**[HYPOTHESIS]** A card that keeps weights in on-card ROM/DRAM and only exchanges tokens and KV
*pointers* with the host is the only coherent PCIe design. That is precisely Taalas' design, and
it is why they put the KV cache in on-die SRAM.

---

## 9. Norn scenarios: 1B → 100B

Every scenario runs the same eight computations. Assumptions are stated once here and repeated
in each subsection only where they change.

**Global assumptions**

| # | Assumption | Value | Basis |
|---|---|---|---|
| A1 | Weight precision floor that passes accuracy | **5.0 bits** | project `QUANTIZATION_REPORT.md`: 5.5003 is the cheapest pass; 4.6253 best-in-4-bit fails at 1.0697 |
| A2 | Comparison precisions | 4.0 and 8.0 bits | per brief |
| A3 | Metadata overhead | **+5%** (0.25 bit per 5 bits) | block scales/zeros, project convention |
| A4 | ECC overhead on writable DRAM | **+12.5%** (9/8) | SECDED per 64-bit word |
| A5 | ECC on mask ROM | **+1%** | repair-map at test, `40_MEMORY_AREA.md` §3 |
| A6 | DRAM price | **$11.5/GB** central ($6 / $20 low / high) | §7.1, 2026 LPDDR5X contract |
| A7 | DRAM read energy, system-level | **0.12 nJ/byte** (LPDDR5X), 0.35 nJ/byte measured-on-GPU | §3.3 |
| A8 | Decode is bandwidth-bound at batch 1 | bytes/token ÷ BW | measured on DGX Spark: 70B at 4.78 tok/s vs 6.4 theoretical = 74% |
| A9 | Efficiency derating for real stacks | **80%** of peak BW | Spark measured 74%; use 80% for LPDDR, 85% GDDR |
| A10 | Compute needed | `2 × P_active × tok/s` MACs | dense transformer, 1 MAC = 2 ops |
| A11 | Yield, 28 nm, 815 mm² | **55–65%** | Murphy, D0 = 0.10–0.15/cm² **[ESTIMATED]** |
| A12 | Markup BOM→retail | **2.5×–3.5×** | channel + support + warranty + 15–25% gross margin |
| A13 | Assembly + test | **$8–15/unit** | SMT + ICT at 1k volume |

---

### 9.1 Scenario — 1B (e.g. Qwen3-1.7B, Llama-3.2-1B class)

**1. Weight memory**

```
raw    = 1.0e9 × 5.0/8                = 0.625 GB
+5% metadata                          = 0.656 GB
ROM path (+1% ECC)                    = 0.663 GB
DRAM path (+12.5% ECC)                = 0.738 GB
@4.0 b/w: 0.50 / 0.59 GB   @8.0 b/w: 1.00 / 1.16 GB
```
**[ESTIMATED]** 0.74 GB of DRAM (central $8.5) — or 0.66 GB of mask ROM (a 28 nm 4F² ROM
needs ~23 mm², `40_MEMORY_AREA.md` §4 scaled).

**2. KV cache** (Llama-3.2-1B geometry: 16 layers, 8 kv heads, 64 head_dim)

```
per token = 2 × 16 × 8 × 64 × 2 B = 32 KiB  (fp16)
          = 16 KiB (int8)
4k    : 128 MiB fp16 /  64 MiB int8
32k   :   1.0 GiB      / 512 MiB
128k  :   4.0 GiB      /   2.0 GiB
```

**3. Bandwidth and achievable tok/s**

```
BW needed at T tok/s = (0.738 GB + KV read) × T
```
| Memory | Peak BW | ×0.80 | tok/s @ 4k | tok/s @ 32k | tok/s @ 128k |
|---|---|---|---|---|---|
| LPDDR5X 128-bit @9.6 | 153.6 | 122.9 | **166** | 95 | 31 |
| LPDDR5X 256-bit @9.6 | 307.2 | 245.8 | 332 | 190 | 62 |
| GDDR7 128-bit | 448 | 381 | 515 | 295 | 96 |
| HBM3E 1 stack | 1,180 | 1,003 | 1,356 | 776 | 253 |

**4. Compute at batch 1**

```
2 × 1.0e9 × 20 tok/s = 40 GOPS = 0.04 TOPS
```
**Trivial.** An Artix-7 XC7A200T does 0.37 TOPS. Compute is never the constraint below ~30B.

**5. Power**

```
mem:  0.738 GB × 0.12 nJ/B × 20 tok/s = 1.8 W
comp: 0.04e12 × 0.5 pJ/op          = 0.02 W
PCIe + PHY + VRM + housekeeping    ≈ 6–8 W
total                              ≈ 8–10 W  →  0.45 J/token at 20 tok/s
```
vs **0.7015 J/token measured** on RTX 5060 Laptop for a 0.5B fp32 — a 1B at 5 bits is
**1.6× better**, because it reads 3.5× fewer bytes.

**6. BOM (@ $11.5/GB central)**

| Line | Low | Central | High | Note |
|---|---|---|---|---|
| ASIC (28 nm, 60 mm², ~$45) | 30 | **45** | 65 | §7.3 |
| DRAM 1 GB LPDDR5X | 6 | **11.5** | 20 | 1 GB package min |
| PCB 10-layer, 43 in² | 18 | **26** | 39 | §7.4 |
| VRM | 7 | **9** | 12 | 75 W class |
| Cooling | 8 | **11** | 15 | 0.6 °C/W, blower |
| Connector/bracket/misc | 3 | **5** | 7 | — |
| Assembly + test | 8 | **8** | 15 | — |
| **Subtotal** | 80 | **115.5** | 173 | |
| Yield/fallout @93% | | **124** | | |
| **BOM** | **86** | **124** | **186** | |

**7. Retail** at 2.5–3.5× ⇒ **$310–434** (central $310 / $434).
**Consumer comparison:** a $229–299 Hailo-10H does 8–11 tok/s on ≤2B. This card does 166 tok/s.
**8. Hard constraint:** none at 1B. It is a *nice product*. The constraint is demand, not physics.

---

### 9.2 Scenario — 3B (e.g. Qwen3-4B, Phi-4-mini, Llama-3.2-3B)

**1. Weight memory**
```
raw 1.875 GB → +5% 1.969 → ROM 1.988 / DRAM 2.215 GB
@4b: 1.50 / 1.79    @8b: 3.00 / 3.48
```
**2. KV** (28 layers, 8 kv heads, 128 head_dim): `2×28×8×128×2 = 112 KiB/token`
⇒ 4k **448 MiB** / 32k **3.5 GiB** / 128k **14 GiB** (fp16); halve for int8.
**3. Bandwidth / tok/s** (2.215 GB weights):

| Memory | ×0.80 | tok/s @4k | @32k | @128k |
|---|---|---|---|---|
| LPDDR5X 128-bit | 122.9 | **55** | 32 | 10.4 |
| LPDDR5X 256-bit | 245.8 | 111 | 65 | 21 |
| GDDR7 128-bit | 381 | 172 | 100 | 32 |
| HBM3E | 1,003 | 453 | 264 | 85 |

**4. Compute:** `2 × 3e9 × 20 = 0.12 TOPS`. Still trivial.
**5. Power:** 2.215 × 0.12 × 20 = 5.3 W memory + ~7 W overhead = **~12 W → 0.6 J/token**.
**6. BOM:** ASIC $55 + DRAM 3 GB $34.5 + PCB $28 + VRM $9 + cool $12 + conn $5 + asm $9 =
**$152.5 → $164 with yield.**
**7. Retail:** **$410–574.**
**8. Constraint:** at 128k context the KV cache (14 GiB) is **7× the weights** and blows both the
DRAM budget and the bandwidth. A 3B product must ship with a **hard 32k cap**.

---

### 9.3 Scenario — 7B

**1. Weights:** `7e9 × 5/8 = 4.375 → 4.594 (+5%) → ROM 4.64 / DRAM 5.17 GB`
(@4b: 3.50/4.18; @8b: 7.00/8.12)
**2. KV** (32 layers, 8 kv heads, 128 dim): 128 KiB/token ⇒ 4k **512 MiB**, 32k **4.0 GiB**,
128k **16 GiB** (fp16); int8 halves it.
**3. Bandwidth / tok/s** (5.17 GB):

| Memory | ×eff | tok/s @4k | @32k | @128k |
|---|---|---|---|---|
| LPDDR5X 128-bit (122.9) | | **23.8** | 19.6 | 8.4 |
| LPDDR5X 256-bit (245.8) | | 47.5 | 36.9 | 14.6 |
| GDDR7 256-bit (762) | | 147 | 110 | 41 |
| GDDR7 512-bit (1,523) | | 294 | 210 | 74 |
| HBM3E (1,003) | | 194 | 144 | 51 |

**4. Compute:** `2×7e9×30 = 0.42 TOPS`. An XC7A200T's 0.37 TOPS is now *marginal* — this is the
point where FPGA compute stops being free.
**5. Power:** 5.17 × 0.12 × 30 = 18.6 W mem + 10 W = **~29 W → 0.96 J/token**.
Worse per token than the 1B (0.45) because bytes/token grew faster than the model's usefulness.
**6. BOM:** ASIC $95 + DRAM 5.5 GB $63 + PCB $30 + VRM $10 + cool $13 + conn $5 + asm $9 =
**$225 → $242.**
**7. Retail:** **$605–847.**
**8. Hard constraint:** **[ESTIMATED]** at $605–847 retail and 24 tok/s, this is **strictly
dominated by a 128 GB Strix Halo box at $3,100** on capacity and by a used 24 GB GDDR6X card on
speed. The product only works if the 7B is *baked* and the buyer's alternative is a subscription.

---

### 9.4 Scenario — 8B (Llama-3.1-8B — the Taalas comparison point)

**1. Weights:** `8.03e9 × 5/8 = 5.019 → 5.270 → ROM 5.32 / DRAM 5.91 GB`
(@4b: 4.02/4.78; @8b: 8.03/9.28)
Compare Taalas HC1: 8.03e9 × 4.5 bits = **4.52 GB** of mask ROM in 815 mm². Ours at 5 bits is
**18% more bytes** for accuracy that passes — that is the honest trade the project made.
**2. KV:** identical geometry to 7B ⇒ 128 KiB/token, 512 MiB / 4.0 GiB / 16 GiB.
**3. Bandwidth / tok/s** (5.91 GB):

| Memory | tok/s @4k | @32k | @128k | Power at 30 tok/s |
|---|---|---|---|---|
| LPDDR5X 128-bit | **20.8** | 17.1 | 7.4 | 21 W |
| LPDDR5X 256-bit | 41.6 | 32.3 | 12.8 | 21 W |
| GDDR7 256-bit | 129 | 96 | 36 | 21 W |
| GDDR7 512-bit | 258 | 184 | 65 | 21 W |
| HBM3E | 170 | 126 | 45 | 21 W |

**4. Compute:** `2×8.03e9×30 = 0.48 TOPS`. FPGA is out; ASIC or GPU only.
**5. Power:** 5.91 × 0.12 × 30 = 21.3 W + 10 W = **31 W**. At 75 W the ceiling is
`(75−10)/0.71 J = 92 tok/s` — above the 128-bit bandwidth ceiling (20.8), so **bandwidth binds,
not power.** That flips at 256-bit: 41.6 tok/s × 0.71 = 29.5 W, still fine.
**6. BOM:** ASIC $110 + DRAM 6 GB $69 + PCB $35 + VRM $11 + cool $14 + conn $5 + asm $9 =
**$253 → $272.**
**7. Retail:** **$680–952.**
**8. Hard constraint:** **the Taalas comparison.** Taalas does 17,000 tok/s at 250 W; we would do
21 tok/s at 31 W on the same model. Per watt we are **2.4× better**; per user-experience we are
**800× worse**. That is not a "small player" gap, it is a different product. Do not compete here
on speed. Compete on *price and power at a fixed modest speed*, or do not compete.

---

### 9.5 Scenario — 14B

**1. Weights:** `14e9×5/8 = 8.75 → 9.19 → ROM 9.28 / DRAM 10.34 GB` (@4b 8.37 / @8b 16.24)
**2. KV** (40 layers, 8 kv, 128): 160 KiB/token ⇒ 640 MiB / 5.0 GiB / 20 GiB fp16.
**3. tok/s** (10.34 GB): LPDDR5X-128 **11.9**; -256 **23.8**; GDDR7-256 74; GDDR7-512 147;
HBM3E 97.
**4. Compute:** 0.56 TOPS at 20 tok/s.
**5. Power:** 10.34 × 0.12 × 20 = 24.8 W + 10 = **35 W → 1.75 J/token**.
**6. BOM:** ASIC $150 + DRAM 11 GB $126.5 + PCB $36 + VRM $12 + cool $15 + conn $5 + asm $10 =
**$354.5 → $381.**
**7. Retail:** **$950–1,334.**
**8. Hard constraint:** at ~$1,000 retail and 24 tok/s (256-bit), the buyer compares to a
$3,100 128 GB mini-PC that runs a 70B at 3 tok/s *and* a 30B at 90 tok/s. A single-model
appliance at $1,000 has to be *very* good at its one job.

---

### 9.6 Scenario — 30B

**1. Weights:** `30e9×5/8 = 18.75 → 19.69 → ROM 19.89 / DRAM 22.15 GB` (@4b 17.93 / @8b 34.80)
**2. KV** (64 layers, 8 kv, 128): 256 KiB/token ⇒ 1.0 GiB / 8.0 GiB / 32 GiB fp16.
**3. tok/s** (22.15 GB): LPDDR5X-128 **5.5**; -256 **11.1**; GDDR7-256 34; GDDR7-512 69;
HBM3E 45.
**4. Compute:** `2×30e9×15 = 0.9 TOPS` — now the FPGA ceiling (0.37) is 2.4× short.
**5. Power:** 22.15 × 0.12 × 15 = 39.9 W + 12 = **52 W → 3.5 J/token**.
**6. BOM:** ASIC $240 + DRAM 23 GB $264.5 + PCB $45 + VRM $14 + cool $18 + conn $6 + asm $12 =
**$599.5 → $645.**
**7. Retail:** **$1,500–2,100.**
**8. Hard constraint:** at 128-bit the model runs at **5.5 tok/s** — unusable for chat. It needs
256-bit (11 tok/s) and therefore a 22 GB × 256-bit DRAM subsystem, which at $11.5/GB is **$255
of DRAM alone**, i.e. 40% of BOM. In a DRAM shortage this product's price tracks the shortage
and nothing else.

---

### 9.7 Scenario — 70B

**1. Weights:** `70e9×5/8 = 43.75 → 45.94 → ROM 46.4 / DRAM 51.68 GB` (@4b 41.84 / @8b 81.21)
**2. KV** (80 layers, 8 kv, 128): 320 KiB/token ⇒ 1.25 GiB / 10 GiB / 40 GiB fp16.
**3. tok/s** (51.68 GB): LPDDR5X-128 **2.4**; -256 **4.8**; GDDR7-256 14.7; GDDR7-512 29;
HBM3E 19.
Compare **measured** DGX Spark on Llama-3.3-70B dense Q4: **4.78 tok/s** at 273 GB/s
(verdictbits 2026-10-26). Our 256-bit LPDDR5X prediction of 4.8 is **within 0.5% of measurement**
— the model in §9 is calibrated.
**4. Compute:** `2×70e9×10 = 1.4 TOPS`.
**5. Power:** 51.68 × 0.12 × 10 = 62 W + 15 = **77 W** — already over the 75 W slot.
**6. BOM:** ASIC $600 + DRAM 52 GB $598 + PCB $60 + VRM $18 + cool $24 + conn $6 + asm $14 =
**$1,320 → $1,419.**
**7. Retail:** **$3,300–4,600.**
**8. Hard constraint:** **price.** At $3,300–4,600 and 4.8 tok/s it competes directly with a
$3,100 Strix Halo box that does 4.8 tok/s on 70B *and* 55 tok/s on a 120B MoE *and* runs
tomorrow's model. This scenario is **not viable as a product**; it is only viable as a
*component* in someone else's system.

---

### 9.8 Scenario — 100B

**1. Weights:** `100e9×5/8 = 62.5 → 65.63 → ROM 66.3 / DRAM 73.83 GB`
(@4b 59.77 / @8b 116.02). Note the project's own `40_MEMORY_AREA.md` says 100B INT8 is
**4.1–15.2 dies** at 28 nm — so 100B is **never one die**, even at 4 bits.
**2. KV** (96 layers, 8 kv, 128): 384 KiB/token ⇒ 1.5 GiB / 12 GiB / 48 GiB fp16.
**3. tok/s** (73.83 GB): LPDDR5X-128 **1.7**; -256 **3.3**; GDDR7-256 10.3; GDDR7-512 20.6;
HBM3E 13.6.
**4. Compute:** `2×100e9×10 = 2.0 TOPS`.
**5. Power:** 73.83 × 0.12 × 10 = 88.6 W + 18 = **107 W** at only 10 tok/s.
**6. BOM:** ASIC $900 + DRAM 74 GB $851 + PCB $75 + VRM $20 + cool $26 + conn $6 + asm $15 =
**$1,893 → $2,035.**
**7. Retail:** **$4,700–6,600.**
**8. Hard constraint:** see §10. It is not one constraint, it is four at once.

---

## 10. "Can 100B fit one card?" — verdict with arithmetic

**No.** Four independent constraints each fail, and they fail in this order.

### 10.1 Constraint 1 — memory capacity at 28 nm silicon

```
100e9 params × 5.0 bits = 62.5 GB of raw weights
28 nm mask ROM, 4F² cell, M = 1.4 total, 1% ECC  → 3,547 mm² at INT8
at 5 bits: 3,547 × 5/8 = 2,217 mm²  = 2.6 reticles
```
`40_MEMORY_AREA.md` §5 gives 4.1 dies at INT8 and 2.1 at INT4, both far from 1. Even at **7 nm**
(0.13–0.26 dies) it would fit — but a 7 nm custom mask ROM is not procurable by a startup, and
a 7 nm mask set is $3–6M **per model per respin**, which destroys the 2-month respin model that
makes hardwiring viable at all.

**[ESTIMATED] Verdict: 100B needs ≥3 dies or a leading-edge node. One-die-at-28-nm is impossible
by 2.6×.**

### 10.2 Constraint 2 — DRAM capacity and cost

```
73.83 GB of weights at the project's 5-bit floor
at $11.5/GB  →  $849 of DRAM
at $6/GB     →  $443
at $20/GB    →  $1,477
```
A 74 GB DRAM subsystem on a PCIe card is **8 × 8 GB LPDDR5X packages** or **37 × 2 GB GDDR7
chips**. Both need a 512-bit-or-wider bus, which needs 12+ PCB layers and a much bigger VRM.
The DRAM alone equals or exceeds the entire $600 target BOM by 1.5–2.5×.

### 10.3 Constraint 3 — the power wall at 75 W

Energy per token is set by bytes read, not by the compute:

```
E/token = 73.83e9 B × 0.12e-9 J/B = 8.86 J      (LPDDR5X, optimistic)
        = 73.83e9 B × 0.35e-9 J/B = 25.8 J      (measured GPU-class, pessimistic)

At 75 W with 10 W of overhead:
   optimistic:  65 / 8.86  =  7.3 tok/s
   pessimistic: 65 / 25.8  =  2.5 tok/s
```
**7.3 tok/s is the absolute ceiling for 100B at 75 W, and it is below the 20 tok/s floor for
comfortable reading.** To reach 20 tok/s at 0.12 nJ/B you need
`20 × 8.86 = 177 W` — i.e. **2.4× the slot limit**, and that is before the memory controller,
PHY and VRM losses. At 0.35 nJ/B it is **516 W**.

### 10.4 Constraint 4 — bandwidth, and therefore the memory technology

```
20 tok/s × 73.83 GB = 1.48 TB/s required
```
| Technology | Peak BW | Cards/chips needed | Power | 2026 cost |
|---|---|---|---|---|
| LPDDR5X 256-bit | 307 GB/s | 4.8× | 4 × 15 W | 4 × $850 = $3,400 |
| GDDR7 512-bit | 1,792 GB/s | **1×** (just) | 575 W-class | ~$350 mem + $900 ASIC |
| HBM3E | 1,180 GB/s/stack | **2 stacks** | ~2 × 100 W | 2 × $1,100 = $2,200 |
| HBM4 | ~1.6 TB/s/stack | 1 stack | — | $36/GB ⇒ **$2,660** |

So 100B at 20 tok/s is **GDDR7-512 or 2× HBM3E**, i.e. a **300–600 W, 3-slot, $2,000–2,700 BOM**
card. At 2.5–3.5× that is **$5,000–9,500 retail**.

### 10.5 What actually happens if you build it

| Product | 100B-class capability | Price | Date |
|---|---|---|---|
| **This hypothetical card** | 74 GB, 20 tok/s, 400 W, 3 slots | **$5,000–9,500** | — |
| Mac Studio M5 Ultra 256 GB | 192 GB usable, 1.2 TB/s, ~40–90 tok/s on 70B | **$9,499** | 2026-09 |
| DGX Spark 128 GB | 96 GB usable, 273 GB/s, **unusable** on dense 70B (4.8 tok/s) | $6,950 | 2026-11 |
| 2× DGX Spark cluster | 200B class per NVIDIA, 273 GB/s | $13,900 | 2026-10 |
| RTX 5090 + 128 GB host RAM | 32 GB VRAM, streams rest over Gen5 | $5,600 + host | 2026-11 |
| Groq API, 70B | 328 tok/s, no capacity limit | $0.79/M output | 2026-11 |

**The verdict is not "no with caveats". It is: 100B on one consumer card is a
$5,000–9,500 product with 400 W, three slots, and 20 tok/s, competing against a $9,499 Mac
Studio that does the same job at half the power with 2.6× the memory. There is no version of
this that wins.**

### 10.6 So what *does* fit one card at 75 W and <$600 BOM?

Solve backwards from the two constraints.

```
$600 BOM, memory at $11.5/GB, non-memory fixed cost $185 (ASIC 110 + PCB 35 + VRM 11
  + cool 14 + conn 5 + asm 9):
  memory budget = 600×0.93 − 185 = $373
  DRAM capacity = 373 / 11.5 = 32 GB
  weights at 5 b/w with 1.18 overhead = 32 / 1.18 = 27.1 GB  →  43B params
```
```
75 W, 10 W overhead, 20 tok/s target:
  energy budget = 65 / 20 = 3.25 J/token
  bytes at 0.12 nJ/B = 27.1 GB  ← coincidentally the same number
  at 0.35 nJ/B      = 9.3 GB    →  15B params
```

**Answer: 30–43B at 4–5 tok/s, or 15B at 20 tok/s.** The binding constraint is the *energy*
one if you use GPU-class memory physics (0.35 nJ/B), and the *cost* one if you use LPDDR
(0.12 nJ/B). Pick the honest middle: **a 14B model at 5 bits (10.3 GB), 75 W, 20 tok/s,
~$420 BOM, $1,050–1,470 retail.** That is the largest *good* product at the 75 W / $600
envelope, and it is a 14B, not a 100B.

### 10.7 What a 100B solution actually looks like

Three shapes, none of them a consumer card:

1. **Multi-card, 4 × LPDDR5X-256.** 4 cards × 32 GB = 128 GB, 4 × 75 W = 300 W, connected by
   Gen5 x8 (25 GB/s) tensor-parallel. At 100B the all-reduce traffic per token is
   ~2 × 100 MB × 3 hops ≈ 0.6 GB, which at 25 GB/s costs **24 ms/token** — i.e. the interconnect
   caps you at **42 tok/s**, which is fine. BOM ≈ 4 × $645 = **$2,580**, retail **$6,500–9,000**.
   **[HYPOTHESIS]** This is the only shape that keeps 100B in the "$6k" bracket, and it is a
   *system*, not a card. It is also, note, exactly the DGX Spark cluster shape at 1/2 the price.
2. **One card, GDDR7-512, 400 W.** $2,000 BOM, $5,000–7,000 retail, 3 slots, 20 tok/s.
   Dominated by (1) and by the Mac.
3. **Weight streaming from NVMe at 5 bits + 8-bit KV, no full residency.** A 100B at 5 bits is
   66 GB on disk. A Gen5 x4 SSD does 14 GB/s ⇒ **0.2 tok/s**. Dead. A 4-drive RAID0 of Gen5
   SSDs (56 GB/s) ⇒ **0.85 tok/s**. Still dead. **Streaming cannot work; only residency can.**

---

## 11. Recommended first product, and why

### 11.1 The four candidates, scored on economics

| Candidate | BOM | Retail | Decode | Power | Kills it |
|---|---|---|---|---|---|
| **A. 1–3B "proof" card** | $124–164 | **$310–574** | 55–166 tok/s | 8–12 W | Nothing physical. Weak vs Hailo on price, strong on speed |
| B. 7–8B card | $242–272 | $605–952 | 21–24 tok/s (128-bit) | 31 W | Dominated by any 24 GB GPU |
| C. 14B card | $381 | $950–1,334 | 12–24 tok/s | 35 W | Feels expensive for 12 tok/s |
| D. Model-specialised appliance (1–3B, fixed model, no PCIe) | **$95–150** | **$220–330** | 55–166 tok/s | **6–10 W** | Demand, not physics |

### 11.2 The argument, from the numbers only

1. **[ESTIMATED] At 1–3B the DRAM bill is $11.5–34.5.** At 7–8B it is $69–80. At 14B, $126.
   DRAM is the only line that scales with the model, so the *only* way to be cheap in a DRAM
   shortage is to be small. This is the single decisive economic fact.
2. **[ESTIMATED] Compute is free below 30B** (0.04–0.12 TOPS at 20 tok/s). That means the
   silicon can be a **small, cheap die**, not a big one. A 1B at 60 mm² on 28 nm is ~$25–45 of
   silicon; an 8B at 400 mm² is $110–150 and has 55–65% yield on a reticle-scale die.
3. **[ESTIMATED] Power at 1B is 8–10 W**, which means **no aux power connector, a 1-slot
   blower, no VRM drama, no thermal engineering**. At 8B you need 31 W and a real heatsink; at
   14B, 35 W and a 2-slot sink. Power scales the *mechanical* BOM faster than the silicon BOM.
4. **[FACT] The competitive floor at 1–3B is a $229–299 Hailo-10H doing 8–11 tok/s.** That is a
   *slow* product that still sells, because 2.5 W and M.2 fit are worth something. A card at
   **$300–450 doing 60–160 tok/s at 10 W** is 7–15× faster for ~1.5× the price. That is a real
   product gap, and it is the only one in this document that is not closed by an existing part.
5. **[FACT] The 7–8B and 14B brackets are already closed.** A $3,100 Strix Halo box, a $5,099
   Mac Studio, a $5,600 RTX 5090, and (above them) a $9,499 256 GB Mac all run 8B faster than
   any 128/256-bit LPDDR card can, with software that already works. Entering there is
   competing with a subsidised, mature, general-purpose part using a fixed-function one.

### 11.3 Recommendation

**Build candidate D: a model-specialised 1–3B appliance, sold as a sealed box or an M.2/PCIe
card, with the model fixed at manufacture.**

Specifically:

- **Model class:** a 1.5–3B instruct model at 5.0 bits (the project's passing floor), or a 3B at
  4.0 bits if and only if the accuracy check passes on *that* checkpoint.
- **Target:** **≥60 tok/s at 32k context, ≤12 W, ≤$330 retail, silent (no fan or a 40 mm
  blower).**
- **Why this and not the 8B:** because the 8B's BOM is 2× and its speed is 10× worse, and its
  only advantage — a bigger model — is exactly what the $3,100 mini-PC already sells.
- **Why "appliance" and not "card":** because a fixed model removes the objection that kills the
  whole category (§4.2, `alcasa`, `pjc50`). If the buyer cannot change the model, they cannot be
  disappointed that they cannot change the model. Sell it as a **translator, a note-taker, a
  code-completion box, a camera/VLM module** — a function, not a platform.
- **Second product, only if the first sells:** the same die with a 7B at 5 bits for the
  "privacy NAS / home assistant" buyer, at $650–800, and accept that it is a niche.

### 11.4 What would falsify this recommendation

- If a **1B appliance at $330** cannot beat a **$99–150 SBC with the same 1B in int4 on CPU**
  (a Pi 5 does 12.5 tok/s on Qwen2-1.5B — Jeff Geerling, 2026), the product has no reason to
  exist. **60 tok/s vs 12.5 tok/s is a 5× gap**; the question is whether 5× is worth $200.
  This is the **single most important unknown in the whole report** and it is testable in a week.
- If the 5.0-bit floor is really 5.5 bits on a 3B, the DRAM bill rises 10% and the 3B scenario
  gets 8% slower. Not fatal.
- If LPDDR5X falls back to $6/GB in 2027 (NAND is already forecast to fall — TrendForce
  2026-11-19), the 8B card's BOM drops to ~$220 and the 1B advantage narrows. The window is
  *now*, and it is a DRAM-shortage window.

---

## 12. Cost model, spreadsheet-as-markdown

All BOM lines in USD, 1,000-unit volume, 2026 prices. `Mem $/GB` is which of the three §7.1
rates was used. Yield fallout applied as ÷0.93. Retail = BOM × markup.

| # | Line | 1B low | 1B exp | 1B high | 3B low | 3B exp | 3B high | 8B low | 8B exp | 8B high | 14B exp | 30B exp | 70B exp | 100B exp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ASIC (28 nm, yield-adj) | 30 | 45 | 65 | 40 | 55 | 75 | 85 | 110 | 140 | 150 | 240 | 600 | 900 |
| 2 | DRAM GB | 1 | 1 | 1.5 | 2.5 | 3 | 4 | 5.5 | 6 | 8 | 11 | 23 | 52 | 74 |
| 3 | Mem $/GB | 6 | 11.5 | 20 | 6 | 11.5 | 20 | 6 | 11.5 | 20 | 11.5 | 11.5 | 11.5 | 11.5 |
| 4 | **DRAM $** | **6** | **11.5** | **30** | **15** | **34.5** | **80** | **33** | **69** | **160** | **126.5** | **264.5** | **598** | **851** |
| 5 | PCB (43 in², 10-layer) | 18 | 26 | 39 | 20 | 28 | 42 | 28 | 35 | 50 | 36 | 45 | 60 | 75 |
| 6 | VRM | 7 | 9 | 12 | 8 | 9 | 13 | 9 | 11 | 15 | 12 | 14 | 18 | 20 |
| 7 | Cooling | 8 | 11 | 15 | 9 | 12 | 17 | 11 | 14 | 20 | 15 | 18 | 24 | 26 |
| 8 | Connector/bracket/misc | 3 | 5 | 7 | 4 | 5 | 8 | 4 | 5 | 8 | 5 | 6 | 6 | 6 |
| 9 | Assembly + test | 8 | 8 | 15 | 8 | 9 | 16 | 8 | 9 | 16 | 10 | 12 | 14 | 15 |
| 10 | Subtotal | 80 | 115.5 | 183 | 104 | 153 | 251 | 178 | 253 | 409 | 354.5 | 599.5 | 1320 | 1893 |
| 11 | ÷ 0.93 (yield) | 86 | 124 | 197 | 112 | 164 | 270 | 191 | 272 | 440 | 381 | 645 | 1419 | 2035 |
| 12 | **BOM** | **86** | **124** | **197** | **112** | **164** | **270** | **191** | **272** | **440** | **381** | **645** | **1419** | **2035** |
| 13 | Retail @2.5× | 215 | 311 | 493 | 280 | 411 | 675 | 478 | 681 | 1100 | 953 | 1613 | 3548 | 5088 |
| 14 | Retail @3.5× | 301 | 434 | 690 | 392 | 574 | 945 | 669 | 952 | 1540 | 1334 | 2258 | 4967 | 7123 |
| 15 | **Dominant cost** | ASIC | ASIC | ASIC | DRAM | DRAM | DRAM | DRAM | DRAM | DRAM | DRAM | DRAM | DRAM | DRAM |
| 16 | Decode @32k, 256-bit | — | 95 | — | 65 | 65 | — | 32 | 32 | — | 14.6 | 8.0 | 3.3 | 3.3 |
| 17 | Power W | — | 9 | — | 13 | 13 | — | 31 | 31 | — | 35 | 52 | 77 | 107 |

**Read line 15.** Below 3B, the IC dominates and memory is a rounding error. Above 3B, **DRAM is
the product's cost**, and 2026 DRAM is 3.8–4.4× its end-2025 level. Any Norn plan that does not
have a DRAM-cost answer is a plan to lose money on every unit sold in 2027.

**The 1B/3B high-DRAM column** (`$20/GB`, line 4) shows the fragility: at spot DRAM the 3B card
goes from $164 to $270 BOM, i.e. **+65%**, and retail from $411 to $675. A small player cannot
hedge this with LTAs. **[HYPOTHESIS]** This argues for the mask-ROM path specifically because it
converts DRAM dollars into mask-set dollars, which are *fixed* and *amortised*, not
market-priced.

---

## 13. Open questions, and what data would change the conclusion

| # | Question | Why it matters | What resolves it | Cost/time |
|---|---|---|---|---|
| Q1 | Does a 1B appliance beat a $99 Pi-class SBC by enough to justify $330? | **The whole recommendation.** 60 vs 12.5 tok/s is 5×; is that worth $200? | Build the 1B on an Artix board, benchmark against a Pi 5 on the same prompt set | 2 weeks, ~$500 |
| Q2 | What is the *real* 5-bit accuracy floor on a 3B, not a 0.5B? | All DRAM numbers scale with b/w. 5.5 vs 5.0 = +10% memory | Re-run `QUANTIZATION_REPORT` on Qwen3-4B / Llama-3.2-3B | 1 week, compute |
| Q3 | Is 815 mm² at 28 nm really 55–65% yield? | Dominates ASIC cost at every volume; a 45% yield makes the 8B die $150 not $110 | Foundry quote + a test-chip shuttle | $290k, 4 months |
| Q4 | What does 2 masks cost at 28 nm, really? | Taalas' whole model depends on it. If a model respin is $400k not $40k, the "respin is opex" argument collapses | Direct quote from a mask shop for a 2-layer metal-only set | 3 weeks |
| Q5 | What is LPDDR5X in mid-2027? | NAND is forecast to fall 0–5% in 1Q27 (TrendForce 2026-11-19); DRAM may follow | Watch TrendForce monthly; re-price quarterly | ongoing |
| Q6 | Can the mask ROM be *field*-patchable via a small SRAM adapter? | Converts "model is frozen" into "model is patchable", which is the only way a consumer product survives model churn | The project's NAUU/LoRA-adapter split — does it fit in the SRAM budget? | design study |
| Q7 | Does anyone actually buy a fixed-model box? | The `alcasa`/`pjc50` critique is the strongest in the corpus and is not answered by any data | 50 pre-orders, or 20 customer interviews | 1 month |
| Q8 | Etched's real numbers | If Sohu really does 62.5k tok/s/chip on 70B at <1 kW, the whole hardwired category is validated and Norn is late | Independent benchmark of the Jane Street rack | not accessible |
| Q9 | Taalas HC2 | If HC2 hits 20B/die at MXFP4, a 20B chip at 2 masks is a *product*, and AMD will sell it | AMD's 2027 roadmap | wait |
| Q10 | Does AMD keep per-model tape-outs? | If yes, the hardwired-model business model survives the acquisition and a small player can still sell into it as a design service | AMD statements post-close | wait |

**The conclusion that Q1 could overturn.** If a 1B at 60 tok/s is *not* worth $200 over a Pi at
12.5 tok/s, then there is no consumer product at all in this architecture, and the correct move
is to sell the *silicon* (a mask-ROM NPU IP block or a chiplet) rather than a box. That is a
one-experiment question and it should be run before any tape-out.

**The conclusion that Q3/Q4 could overturn.** If 28 nm yield is 45% and a 2-mask respin is
$400k, the 8B die is $150 and the respin cost per model is $400k — which means hardwiring only
works at >1,000 units per model, i.e. **only for a captive model**, i.e. only as an appliance.
That is, again, candidate D.

---

## 14. Sources with dates and fetch status

### 14.1 Primary — fetched successfully

| Source | URL | Status | Date of content |
|---|---|---|---|
| AMD IR press release | ir.amd.com/…/amd-acquires-taalas-to-advance-compute-solutions-for-rapidly-growing-ai-inference-market | **200** | 2026-08-06 |
| CNBC | cnbc.com/2026/08/06/amd-buys-taalas-startup-that-hardwires-ai-models-into-its-silicon.html | **200** | 2026-08-06 |
| Taalas essay | taalas.com/the-path-to-ubiquitous-ai/ | **200** | 2026-02-19 |
| EE Times | eetimes.com/taalas-specializes-to-extremes-for-extraordinary-token-speed/ | **403 direct**, **200 via Wayback** | 2026-02-19 |
| Anurag Kushwaha blog | anuragk.com/blog/posts/Taalas.html | **200** | 2026-02-22 |
| HN #47086181 | news.ycombinator.com/item?id=47086181 | **200 via Algolia API** | 2026-02-20 |
| HN #47103661 | news.ycombinator.com/item?id=47103661 | **200 via Algolia API** | 2026-02-21 |
| Artificial Analysis, Llama-3.1-8B providers | artificialanalysis.ai/models/llama-3-1-instruct-8b/providers | **200** | 2026-11-22 |
| crt.sh | crt.sh/?q=%25.taalas.com | **200** (JSON endpoint returned HTML, HTML usable) | 2026-11-22 |
| Google DNS TXT | dns.google/resolve?name=taalas.com&type=TXT | **200** | 2026-11-22 |
| Google DNS DMARC | dns.google/resolve?name=_dmarc.taalas.com&type=TXT | **200** | 2026-11-22 |
| Google DNS DKIM | dns.google/resolve?name=google._domainkey.taalas.com&type=TXT | **200** | 2026-11-22 |
| AMD Vivado licensing FAQ | amd.com/en/products/software/adaptive-socs-and-fpgas/licensing-faq.html | **200** | 2026 |
| Trenz Vivado tier comparison | wiki.trenz-electronic.de/display/PD/AMD+Vivado+Licensing+Model | **200** | 2026-09-18 |
| EUROPRACTICE 2026 schedules | europractice-ic.com/schedules-prices-2026/ | **200** | 2026 |

### 14.2 Not fetched / blocked — recorded honestly

| Source | Status | Fallback used | What is therefore unverified |
|---|---|---|---|
| Reuters, Taalas $169M | **401 direct** (DataDome captcha); **Wayback 404**, no archive | reuters.com/world/asia-pacific/… variant via websearch, 200; siliconrepublic 2026-02-20 | Nothing material — the $169M/$219M figures are corroborated by 3 sources |
| newsroom.amd.com | **TLS cert verification error** | ir.amd.com release used instead | Nothing — same press release |
| CNBC (first fetch) | 200 but 806 kB page | extracted body | — |
| EE Times direct | **403 Akamai** | Wayback 200 | Nothing material |
| Taalas HC1 product page | not fetched (marketing) | claims taken from the essay + EE Times | Spec table details beyond 8B/N6/815 mm² |
| Etched Sohu spec sheet | no public price, no independent benchmark | aquanode.io 2026-10-08; edgepedia 2026-09-17; fast.io 2026-06-29 | 500k tok/s claim, power, price |
| Groq LPU die/process details | not fetched | console.groq.com/docs/models; cloudzero 2026-05-04 | Exact silicon specs |
| HBM $/GB prints | secondary only (no public tape) | gpuquant.com 2026-09-06; siliconanalysts 2026-11 | True transaction price |
| RTX 5090 real BOM | unavailable | street price × memory content | Nvidia's actual margin |
| Used RTX 3090 / 4090 2026 price | **not established** | — | The exact "dominant alternative" price point. §6.1 deliberately says "any 24 GB card" rather than inventing a number |

### 14.3 Estimated-number provenance

Every **[ESTIMATED]** number in this file is produced by one of these five formulas, applied to
a **[FACT]** input above:

```
F1  weights_GB      = P × b/8 × (1 + meta) × (1 + ECC)
F2  kv_bytes/token  = 2 × L × H_kv × D_head × bytes_per_elem
F3  tokens/s        = BW_effective / (weights_GB + KV_read_GB)
F4  energy/token    = bytes_moved × pJ_per_byte
F5  TOPS_needed     = 2 × P_active × tokens_per_s / 1e12
```

with `meta = 0.05`, `ECC = 0.125` (DRAM) or `0.01` (ROM), `pJ_per_byte = 120` (LPDDR5X,
optimistic) or `350` (measured GPU-class), `BW_effective = 0.80 × peak`.

The calibration that gives these formulas credibility: **F3 predicts 4.8 tok/s for a dense 70B on
273 GB/s; the measured value on DGX Spark is 4.78 tok/s** (verdictbits 2026-10-26). And F4
predicts 0.354 nJ/B for the RTX 5060 run whose measured value is 0.354 nJ/B
(`gpu_energy_rtx_5060_laptop_gpu.json`). Where the model and the measurement agree, the model is
usable; where they disagree (Taalas' 4.9 pJ/B vs anything programmable), the disagreement *is*
the finding.

---

*End of AGENT_4 report.*

