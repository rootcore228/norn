# AGENT 1 — Taalas Inc.: Company, Product, Architecture, Software, API, Jobs, Infrastructure

**Research agent 1 of the Norn project. Compiled 2026-11-22. Passive GET only.**
**Method:** direct fetch of primary sources (taalas.com, api.taalas.com, chatjimmy.ai, status.taalas.com,
newsroom.amd.com) plus recorded secondary sources. Every material claim carries one of
**[FACT]** (URL + quote), **[ESTIMATED]** (reasoning shown), **[HYPOTHESIS]**, **[UNKNOWN]**.
"Taalas says" is kept separate from "independently confirmed" throughout. Failed fetches are
logged in §13 with their HTTP status.

> **Read this first.** This file is a company/product dossier, not an architecture proof.
> Where a number is described in prose but has no published methodology, it is marked
> *no methodology*. Where an internal Taalas metric corroborates a marketing claim, that is
> stated as **corroboration, not independent confirmation** — the numbers still come out of
> Taalas' own telemetry endpoint. The single genuinely independent measurement surface that
> exists is the public `/metrics` endpoint, which Taalas did not intend to publish but left open.
> That endpoint is used here heavily because it is the only way to test the marketing claims.

### 0.1 Corrections to the standing notes carried into this task

The task brief carried four "already established" observations. All four were re-checked; **three needed correction**.

| Brief said | Actually observed | Why it matters |
|---|---|---|
| `api.taalas.com/v1/models` returns 401 `{"detail":"Unauthorized"}` | **Confirmed.** But the same 401 is returned by `/queue`, which is *not* in `openapi.json` → the 401 is a catch-all auth middleware, **not** proof an endpoint exists | Invalidates a common inference style (§7.2) |
| `chatjimmy.ai/api/models` returns one model, `llama3.1-8B`, `owned_by "Taalas Inc."` | **Confirmed exactly**, plus `created: 1690000000` (a 2023-07-22 placeholder) | Stands |
| `taalas.com/robots.txt` points to `/wp-sitemap.xml` | **Confirmed** — but that sitemap is **empty** (`<urlset>` with zero URLs). The working index is `/sitemap.xml` | Site discovery must go via `/sitemap.xml` + WP REST, not the robots-declared sitemap |
| (not in brief) "the chip" / "the server" | **The service is ~12 replicas**, `jimmy-server-0..11`, each with its own counters and each reporting `hardware_name="talos003_llama3"` | Every capacity, cost and utilisation conclusion changes by ~12× (§7.5, §9.1) |

Two further numbers in the brief's framing needed revision: the current request rate is **~4.4 req/s per replica**, not the ~8 req/min implied by a lifetime average; and **prefill runs at only 1.6× the decode rate**, which is the single most important architectural fact and appears in no Taalas document.

---

## 1. Executive summary

- **[FACT]** Taalas is being acquired by AMD. `https://taalas.com/` carries a site-wide banner:
  `"<a href=\"https://newsroom.amd.com/news/amd-acquires-taalas-ai-inference/\">AMD announces it has reached a definitive agreement to acquire Taalas</a>"`.
  AMD's own release, dated **August 6, 2026**, says: *"AMD (NASDAQ: AMD) today announced it has reached a definitive agreement to acquire Taalas, a pioneer in specialized AI inference silicon."* Terms undisclosed. Expected close Q4 2026, subject to regulatory approval.

- **[FACT]** Founded **August 2023**, Toronto. AMD's release: *"Founded in 2023 and headquartered in Toronto, Canada."* Taalas' own blog (Feb 2026): *"Founded 2.5 years ago."* Founders: Ljubisa Bajic (CEO, Tenstorrent founder, ex-AMD/Nvidia architect), Lejla Bajic (COO, ex-ATI/AMD/Tenstorrent), Drago Ignjatovic (CTO, ex-AMD APU/GPU design, ex-Tenstorrent VP hardware).

- **[FACT]** Raised **$169M** in Feb 2026, total **~$219M**; only **$30M** spent to first silicon. Taalas: *"Our first product was brought to the world by a team of 24 team members, and a total of just $30M spent, of more than $200M raised."* Investors per Reuters/SiliconANGLE: Quiet Capital, Fidelity, Pierre Lamond.

- **[FACT]** The product is **HC1**, a *"Technology Demonstrator"* hard-wired with **Llama 3.1 8B** only. `taalas.com/products/` meta description: *"Taalas HC1 Technology Demonstrator Runs Llama 3.1 8B model TSMC 6nm | 815mm2 | 53B Transistor 2.5 kW Server"*.

- **[FACT]** Claimed speed is **17k tokens/sec per user**. `taalas.com/products/`: *"delivering 17k tokens per second per user on Llama 3.1 8B model."* Methodology line: *"Taalas Performance run by Taalas labs | Input sequence length 1k/1k"*. **No independent benchmark.**

- **[FACT — corroborated by Taalas' own telemetry]** The live service measures a mean decode rate of **16,023 tok/s** on `/generate` and 15,526 tok/s on `/v1/chat/completions`, over ~365,550 requests **per replica** (computed from `llm_decode_rate_tokens_per_second_sum` ÷ `_count` at `https://api.taalas.com/metrics`, 2026-11-21). This is **consistent with the 17k claim** (within 6%) and is the strongest single confirmation available — but it is Taalas' own instrumentation, not a third-party run.

- **[FACT — and fatal to one claim]** The blog says the service runs *"LLM inference … at sub-millisecond speed"*. Taalas' own metrics show mean **TTFT = 18.9 ms** and mean **hardware time = 46.4 ms** per request on `/generate`. Sub-millisecond is true only of a *single inter-token* step (~62 µs), not of anything a user experiences.

- **[FACT]** Architecture in Taalas' words: weights are etched into a **mask-ROM "recall fabric"**, paired with an **SRAM "recall fabric"** holding KV cache and LoRA adapters. Kharya (VP Product) to Next Platform: *"we are hard coding the models and the weights into our what we call the mask ROM recall fabric, which is paired with an SRAM recall fabric. Together, they are able to store both the model as well as do all the computations of KV cache."*

- **[FACT]** The unit cell is claimed to be one transistor per 4 bits *including the multiply*. Bajic: *"we can store four bits away and do the multiply related to it – everything – with a single transistor … The important thing is that we can put a weight and do the multiply associated with it all in one transistor."* This is unverified and is the single most extraordinary claim in the corpus.

- **[ESTIMATED — and this is where the claim breaks]** The die does not support the "one transistor" reading. 53e9 ÷ 8.03e9 Llama-3.1-8B parameters = **6.6 transistors per parameter**, matching an independent HN estimate of ~6.5 (thesz: *"8B coefficients are packed into 53B transistors, 6.5 transistors per coefficient"*). If one transistor truly held 4 bits *and* multiplied, the 8e9 weights at 3 bits would need only ~6e9 transistors, leaving 47e9 — 88% of the die — unaccounted for. **So the honest statement is: the "single transistor" describes the storage element in isolation, and the real cost of a weight-plus-multiply in shipped silicon is ~6.6 transistors.** Full argument in §10.3.

- **[FACT]** Precision: HC1 uses a **custom 3-bit base type**, mixed 3-bit/6-bit, and Taalas admits quality loss: *"The Silicon Llama is aggressively quantized, combining 3-bit and 6-bit parameters, which introduces some quality degradations relative to GPU benchmarks."* HC2 moves to *"standard 4-bit floating-point formats."*

- **[FACT]** Model change costs **two metal layers**, not a new design: *"To etch a new model on an HC inference engine involves changing a two layers of metal in the HC chip design"* (Next Platform), and Taalas claims **2 months** from model to deployable PCIe card.

- **[FACT]** The public API is a **FastAPI/Python service** on port 3000, not vLLM. `https://api.taalas.com/openapi.json` → `{"openapi":"3.1.0","info":{"title":"Taalas LLM API",…"version":"0.1.0"}}`. `/metrics` exposes `target_info{container="llm-server",pod="jimmy-server-5",service_name="taalas-llm-inference-server",service_version="0.1.0",telemetry_sdk_name="opentelemetry"}`.

- **[FACT — and the single most consequential operational finding]** The service is **not one chip**. `/metrics` is load-balanced across **at least 12 replicas**, `jimmy-server-0` through `jimmy-server-11`, each reporting its own independent counters (~364k–366k requests apiece) and each stamped with the **same** hardware name `talos003_llama3`. So `hardware_name` is a *model-type* label, not a serial number: at least 12 HC1 cards have served the public demo, i.e. roughly **one 2.5 kW server plus a fraction of a second**, and a fleet aggregate of ~190k tok/s. **This also means every "the chip" statement in the marketing material is really "a card in a 10-card server".**

- **[FACT]** `/health` is **unauthenticated** and names the machine: `{"hardware_name":"talos003_llama3","status":"healthy","queue_size":0}`. `chatjimmy.ai/api/health` proxies the *same* backend (`"backendDetails":{"hardware_name":"talos003_llama3",…}`) — the chatbot is a Next.js front-end over the identical single chip.

- **[FACT]** API access is **closed**. `taalas.com/api-request-form/` title is literally *"API Access Request – Closed"* and the body reads *"Due to overwhelming demand, we are no longer taking applications at this time."*

- **[FACT — the biggest gap between promise and delivery]** In Feb 2026 Taalas promised a mid-sized reasoning LLM on HC1 *"this spring"* and a frontier LLM on HC2 *"winter"*. As of **2026-11-22**, `chatjimmy.ai/api/models` still returns exactly one model: `{"id":"llama3.1-8B","object":"model","created":1690000000,"owned_by":"Taalas Inc."}`. Nine months on, nothing has shipped publicly.

---

## 2. Company timeline and funding

| Date | Event | Evidence |
|---|---|---|
| 2023-08 | Founded in Toronto by Ljubisa Bajic, Lejla Bajic, Drago Ignjatovic | [FACT] AMD: *"Founded in 2023 and headquartered in Toronto, Canada"*; DCD: *"founded in August 2023"* |
| 2024-03 | Emerges from stealth | [FACT] DCD: *"since it emerged from stealth in March 2024"* |
| 2026-02-19 | HC1 + Llama 3.1 8B unveiled; $169M round; blog "The path to ubiquitous AI"; chatbot + API beta | [FACT] `taalas.com/the-path-to-ubiquitous-ai/`, post id 251, `date: 2026-02-19T10:09:10` |
| 2026-02-19 | $169M round announced, total ~$219M | [FACT] SiliconANGLE: *"has raised $169 million in funding"*; DCD: *"around $219m"* |
| 2026-08-06 | AMD announces definitive agreement to acquire Taalas | [FACT] `newsroom.amd.com/news/amd-acquires-taalas-ai-inference/`, *"Published August 6, 2026"* |
| 2026-Q4 (expected) | Deal close, subject to regulatory approval | [FACT] AMD: *"The acquisition is subject to customary closing conditions and regulatory approvals."*; Register: *"expected to close in the fourth quarter"* |

**Funding detail.**
- [FACT] Total: *"more than $219 million"* (DCD, Tracxn), structured as a $50M Series C then a $169M Series D per Tracxn.
- [FACT] Investors: *"Quiet Capital, Fidelity and prominent semiconductor investor Pierre Lamond"* (SiliconANGLE citing Reuters).
- [FACT] Burn: *"only spent $30 million on research and development to get to the launch today, and has more than $170 million still in the bank"* (Next Platform, 2026-02-19).
- [ESTIMATED] $30M to first silicon for a 815 mm² N6 reticle-limit chip is unusually low but not impossible if mask cost is carried by a partner and the design reuses a structured-ASIC base. Taalas' own explanation: *"we only make changes to two of the layers"* (DCD). **Missing:** who paid for the N6 mask set (a 2-metal-layer change still needs a full mask set; N6 mask sets are commonly $5–15M). Not disclosed anywhere in the corpus.

**Headcount.** [FACT] *"24 team members"* (Taalas blog) / *"25 employees at the moment"* (Next Platform, same week). [FACT] The careers page lists **8 open roles**, all Toronto — 4 software/ML, 2 digital design, 1 lab tech, 1 IT. That ratio (2 RTL roles vs 4 software roles) is a useful signal: post-silicon and serving infrastructure are the current bottleneck, not RTL creation.

---

## 3. Product map

| Product | What it is | State | Evidence |
|---|---|---|---|
| **HC1** | 815 mm² TSMC N6 die, 53B transistors, hard-wired Llama 3.1 8B, PCIe card ~200 W, 10 cards per 2.5 kW 2-socket x86 server | Shipped as *"Technology Demonstrator"* | [FACT] `products/`: *"TSMC 6nm \| 815mm2 \| 53B Transistor 2.5 kW Server"*; Next Platform: *"two-socket X86 server with ten HC1 cards in it runs 2,500 watts"* |
| **HC1 + mid-size reasoning LLM** | *"a mid-sized reasoning LLM"* on the same HC1 platform | Promised *"this spring"* (2026); **not observable in Nov 2026** | [FACT] blog: *"Our second model, still based on Taalas' first-generation silicon platform (HC1), will be a mid-sized reasoning LLM. It is expected in our labs this spring"* |
| **HC2** | Second-gen silicon, *"standard 4-bit floating-point formats"*, *"up to 20 billion parameters in a chip"*, *"considerably higher density and even faster execution"* | Promised *"winter"*; not observable | [FACT] blog; Kharya: *"In our next generation, we would have the ability to go up to 20 billion parameters in a chip"* |
| **chatjimmy.ai** | Public chatbot, unauthenticated, Next.js front-end | Live | [FACT] `chatjimmy.ai/api/models` → `llama3.1-8B`; `/api/health` → `talos003_llama3` |
| **Taalas LLM API** | OpenAI-shaped API at `api.taalas.com`, key-gated | Live but **closed to new applicants** | [FACT] `api-request-form/`: *"API Access Request – Closed"* |
| **Hardcore Models** (brand) | The generic offering: *"transforming any AI model into custom silicon"*, 2-month turnaround | Marketing claim | [FACT] `taalas.com/`: *"We are creating a platform that makes it easy to turn any deep learning model into custom silicon quickly."* |

**Product-structure reading [ESTIMATED].** Taalas is not selling chips. It is selling a *compilation service plus hosted inference*: the customer hands over weights, Taalas returns a two-metal-layer mask change, and monetisation happens either as a per-token API or as a bespoke silicon order. AMD's stated plan — *"AMD plans to integrate the technology into its accelerator roadmap and develop system-level solutions with AMD Instinct GPUs"* — converts this into an IP/licensing play. That changes what Norn should learn from them: not the business model, but the **datapath and the memory organisation**.

---

## 4. Claimed performance table

Methodology column is strict: "none" means no benchmark procedure, no baseline configuration, no repetition count, no date, is published.

| # | Claim (exact wording) | Source | Methodology published? | Independent confirmation? |
|---|---|---|---|---|
| 1 | *"delivering 17k tokens per second per user on Llama 3.1 8B model"* | `taalas.com/products/` | Partial: *"Taalas Performance run by Taalas labs \| Input sequence length 1k/1k"*. No batch size, no GPU count, no repetition. | **No.** Corroborated at 16,023 tok/s by Taalas' own `/metrics`. |
| 2 | *"nearly 10X faster than the current state of the art"* | blog | None. "State of the art" unspecified; sources cited: Nvidia H200 datasheet, B200 *"measured by Taalas"*, Groq/SambaNova/Cerebras from Artificial Analysis. | No. And **contradicted by Taalas' own press coverage**: Register says *"48x faster than Nvidia's GPUs and 8.5x faster than Cerebras' accelerators"*, SiliconANGLE says *"73 times more than Nvidia Corp.'s H200"*. Three different multipliers from the same launch. |
| 3 | *"costing 20X less to build"* | blog | **None.** No BOM, no volume, no yield assumption, no comparison system defined. | No. This is the weakest number in the corpus — "to build" is never defined as capex, die cost, or $/token. |
| 4 | *"consuming 10X less power"* | blog | **None.** Per-token? Per-user? At what utilisation? The only hard number anywhere is 200 W/card. | No. |
| 5 | *"LLM inference runs at sub-millisecond speed"* | blog | None. | **No — falsified by Taalas' own metrics.** Mean TTFT 18.9 ms; mean hardware time 46.4 ms. |
| 6 | *"an order of magnitude faster, cheaper, and lower power than software-based implementations"* | blog | None. | No. |
| 7 | *"it can be realized in hardware in only two months"* | blog | None. No start/end definition (weights frozen? masks ordered? packaged?). | No. HN is openly sceptical: *"The thing that I'm really very skeptical of is the 2 month turnaround."* |
| 8 | *"TSMC 6nm \| 815mm2 \| 53B Transistor"* | `products/` (only source for the numbers) | N/A — physical facts, checkable in principle. | **Qualitatively only.** Register independently calls it *"the reticle-sized chip"*, which is consistent with 815 mm² at N6 (reticle ≈ 858 mm²). No independent die measurement or teardown. An HN comment says *"880mm^2 die"* — 880 mm² **exceeds** the N6 reticle limit, so that figure is wrong. |
| 9 | *"2.5 kW Server"* / *"~200 watts"* per card | `products/`, Next Platform | Derived: 10 × 200 W + host ≈ 2.5 kW. Consistent. | No independent measurement. |
| 10 | *"does not depend on … no HBM, advanced packaging, 3D stacking, liquid cooling, high speed IO"* | blog | None. | **Internally inconsistent** — the product is a PCIe card and the scale-out story is *"pipeline parallelism to spread work across the HC cards"* over PCIe. "No high speed IO" cannot be literally true of a 10-card server. [ESTIMATED] They mean "no HBM-class SerDes / no NVLink-class fabric". |
| 11 | *"The Silicon Llama is aggressively quantized … which introduces some quality degradations"* | blog | None. No PPL, no task evals, no baseline. | No. This is the one claim where Taalas volunteers a negative, which raises its credibility. |
| 12 | *"costs 100X as much to train a model then to get a customize HC chip in reasonable volumes"* | Kharya, Next Platform | None ("reasonable volumes" undefined). | No. |
| 13 | *"Even with trillions of parameters, we're talking about few tens of chips"* | Kharya, Next Platform | Arithmetic only: 20B/chip → 50 chips for 1T. | No. Register repeats it: *"you'd need just 50 accelerators to support a trillion-parameter model"*. |

### 4.1 The one number that survives scrutiny

[ESTIMATED] Mean decode rate from `/metrics`, computed 2026-11-21:

```
route="/generate",stream="1"     ~365,550 req   Σdecode_rate ÷ count → 16,023 tok/s
route="/v1/chat/completions",stream="1"   754    Σdecode_rate ÷ count → 15,526 tok/s
route="/v1/chat/completions",stream="0"    11    Σdecode_rate ÷ count → 15,602 tok/s
```
(Quotients are exact; the request counts drift between scrapes — see the reconciliation note in §7.5.)

Three independent request classes converge on **15.5k–16.0k tok/s**, and the decode-rate histogram puts **~354,200 of 365,400** requests in the 15,000–20,000 tok/s bucket. That is a *per-device* number, because the queue depth is 1 and there is no batching — see §5.6. Because ~12 replicas each show the same value, it is also a per-*chip* number and it **scales linearly with chip count**: the fleet aggregate is ~190k tok/s. **Conclusion: "17k tok/s per user" is, for practical purposes, true — and it is 17k tok/s *per card*, not per server and not per deployment.**

### 4.2 The number Taalas does not advertise

[ESTIMATED] From the same endpoint:
- mean **prefill** rate = **25,786 tok/s** (`llm_prefill_rate_tokens_per_second_sum / _count` on `/generate`)
- mean prefill length = **502 tokens**; mean decode length = **420 tokens**
- mean TTFT = **18.9 ms**; mean hardware time = **46.4 ms**

Cross-check: 502 tok ÷ 25,786 tok/s = 19.5 ms prefill; 420 tok ÷ 16,023 tok/s = 26.2 ms decode; sum = **45.7 ms** vs measured mean hardware time **46.4 ms**. The model closes to 1.5%. This is a strong indication that (a) the metrics are internally coherent, and (b) **prefill and decode are strictly sequential phases on the same datapath, with no chunked overlap and no batching**.

A second, independent check on the same conclusion: re-measured 2026-11-22, decode 16,033 tok/s and prefill 25,776 tok/s give a ratio of **1.61×** — stable to two digits across a day and across the fleet, which is what you expect from a fixed datapath and not from a scheduler.

The consequence is the most important architectural fact in this document and the one no marketing page states:

> **[ESTIMATED] Prefill runs at only 1.6× the decode rate.** A GPU does prefill 20–50× faster than decode, because prefill is a big matmul and decode is bandwidth-bound. On HC1 both phases run at essentially the same per-token cost, because the datapath has a *fixed* throughput and no way to widen it. A 32k-token prompt would therefore cost 32,768 ÷ 25,786 ≈ **1.27 seconds of pure prefill**, and a 128k context would cost ~5 s before the first token. That makes HC1 structurally unsuitable for long-context and RAG-style workloads, and it is exactly why the 17k number is quoted at *"Input sequence length 1k/1k"*.

---

## 5. Architecture as described

### 5.1 The two regions

[FACT] The only architectural description Taalas has given on the record is the two-region split, from Kharya (Next Platform, 2026-02-19):

> *"We basically have an architecture where we are embedding the models, and we are hard coding the models and the weights into our what we call the mask ROM recall fabric, which is paired with an SRAM recall fabric. Together, they are able to store both the model as well as do all the computations of KV cache. We have adapters and customizations – we support all of that."*

[FACT] Restated by Register (2026-08-06), i.e. Taalas' briefing was consistent across six months:

> *"its processors are comprised of two main regions: the mask-ROM recall fabric where model weights are etched, and the SRAM recall fabric where KV caches and fine-tuning adapters are stored."*

- **Region A — mask ROM "recall fabric":** immutable weights, programmed by mask during fabrication.
- **Region B — SRAM "recall fabric":** mutable state — KV cache, LoRA adapters, and (by implication) activations.
- **Absent:** DRAM, HBM, 3D stacking, interposer, liquid cooling. [FACT] blog: *"no HBM, advanced packaging, 3D stacking, liquid cooling, high speed IO."*

### 5.2 How parameters get into the hardware

This is the question Taalas answers least. What is public:

1. [FACT] **Mask programming, not write-once eFuse.** The term is *"mask ROM"* — the bits are defined by the photomask, i.e. at tape-out. Bajic: *"we can store four bits away and do the multiply related to it – everything – with a single transistor."*
2. [FACT] **Only two metal layers change per model.** Next Platform: *"To etch a new model on an HC inference engine involves changing a two layers of metal in the HC chip design, not a complete scrapping of it."* SiliconANGLE is more specific about the *structure*: *"its engineers lower costs by only customizing only two of the more than 100 layers that make up its chips"* and *"The custom layers in Taalas' chips feature what it describes as a mask ROM recall fabric."*
3. [FACT] **The base die is generic.** HN contributor Anurag: *"Taalas designed a base chip with a massive, generic grid of logic gates and transistors. To map a specific model onto the chip, they only need to customize the top two layers/masks."* — this is a **secondary inference, not a Taalas statement**, and Taalas has never confirmed a gate-array/structured-ASIC base.
4. [ESTIMATED] A "change two metal layers" flow on a fixed base array is precisely the **structured ASIC** model (mask-programmed vias between pre-placed transistors). This is corroborated independently by an HN commenter with domain background: *"you can create a sea of generalized standard cells and it makes for a gate array at the manufacturing layer. This was also done 20 or so years ago, it was called a 'structured ASIC'."* It also explains the economics: a structured ASIC needs only via/metal masks, which is why $30M buys a first chip and 2 months buys a new model.
5. [HYPOTHESIS] If the base is a structured ASIC, then "815 mm² of 53B transistors" is mostly *pre-placed, uncommitted* transistor area, and the model occupies it at ~6.6 transistors/weight. That is a wasteful-looking ratio for a ROM (a pure ROM bit is ~0.1–0.15 tr at N6) — which is only explicable if the array also carries the multiply and the interconnect. See §10.3.

**What is missing and would settle it:** no published bit-cell schematic, no array organisation, no wordline/bitline pitch, no statement of whether weights are stored as 4-bit codes with a shared codebook (which the patents suggest — see the sibling file `AGENT_2_TAALAS_PATENTS.md`, which analyses US20260023566A1 *"Hardware implemented codebook pointers"* and US12712039B2 *"Multibit high density read only memory"*).

### 5.3 Physical chip architecture

| Parameter | Value | Tag |
|---|---|---|
| Process | TSMC **N6** (6 nm) | [FACT] `products/` |
| Die area | **815 mm²** (reticle limit for N6 is ~858 mm²) | [FACT] `products/`; [ESTIMATED] reticle comparison |
| Transistors | **53 × 10⁹** | [FACT] `products/` |
| Parameters on die | **8 × 10⁹** (Llama 3.1 8B) | [FACT] Kharya: *"our density is 8 billion parameters on the hard wired part of the chip"* |
| Tr. per parameter | **6.6** | [ESTIMATED] 53e9 / 8.03e9 |
| Form factor | PCIe card | [FACT] Next Platform: *"model weights to deployable PCI-Express cards"* |
| Card power | **~200 W** | [FACT] *"The HC1 card burns about 200 watts, says Bajic"* |
| System | 2-socket x86, **10 cards**, **2,500 W**, air-cooled | [FACT] Next Platform |
| External memory | **None** (no HBM/DRAM) | [FACT] blog; confirmed by Kharya's two-region description |
| Interconnect | PCIe; pipeline parallelism across cards | [FACT] *"the PCI-Express bus is fine if you want to gang cards up to run a larger model … using pipeline parallelism"* |
| Package | Not described | [UNKNOWN] |

[ESTIMATED] Sanity check on area. 53e9 ÷ 815 mm² = **65 MTr/mm²** blended. For reference, N6 dense *logic* is roughly 40–90 MTr/mm², while a 6T SRAM bitcell at ~0.021 µm² works out to ~285 MTr/mm². A blended 65 MTr/mm² therefore sits *below* pure SRAM density and inside the logic range — i.e. the die is a mix of dense regular arrays and ordinary logic, not a uniform memory plane. That is consistent with Next Platform's *"most of it very likely for ROM and SRAM memory"* **plus** a substantial control/datapath region. It is **not** consistent with a claim that 47e9 of the 53e9 transistors are pure storage, which is what the "one transistor per 4-bit weight" reading would require (see §10.3).

### 5.4 How one token is computed

Taalas has never published a layer-by-layer account. The following is reconstructed from (a) the two-region statement, (b) the single-transistor multiply claim, (c) the observed timing, and is labelled accordingly.

1. **[FACT]** Tokenisation and detokenisation happen **on the host CPU**, in the Python service. Evidence: `/metrics` exposes `llm_prefill_tokens` and `llm_decode_tokens` as *server-side* counters, and `http_server_duration_milliseconds` is instrumented at the FastAPI layer with `otel_scope_name="opentelemetry.instrumentation.fastapi"`. The accelerator is not described as doing tokenisation anywhere.
2. **[ESTIMATED]** The token embedding lookup is done from the mask ROM (it is a weight table), or on the host. Not determinable.
3. **[ESTIMATED]** For each of the 32 transformer layers, the activation vector (residual stream) is presented to the layer's weight array; the array performs the matrix-vector product *in place* — the "compute on storage" claim: *"we can do compute on that storage incredibly fast"* (Kharya). The result is added to the residual and passed to the next layer.
4. **[ESTIMATED]** Attention requires the KV cache, which lives in SRAM. Q/K/V projections are weight-bound (ROM); the QKᵀ and softmax·V steps are state-bound (SRAM). This is the one part of the datapath that *is* a conventional memory-bound computation, and it is why the SRAM region exists.
5. **[FACT]** Only the final layer's logits need to reach the host for sampling — but sampling is *probably* on the host, since `topk` is capped at 8 in `/generate` (`"topk": {"maximum": 8, "minimum": 1, "default": 1}`) and temperature is a float. A top-k of ≤8 is small enough that either side could do it. [UNKNOWN].
6. **[FACT]** Token-by-token streaming to the client: `/generate` supports `"stream": true`, and the metrics are split by `stream="0"` and `stream="1"`, proving the server distinguishes them.

**Timing decomposition [ESTIMATED].** 16,023 tok/s → **62.4 µs per token**. For 32 layers that is **1.95 µs per layer** for the full 8B-model forward pass. At a ~1 GHz clock, that is ~1,950 cycles per layer to move a 4096-wide activation through a 4096×4096 weight block. A systolic/pipelined array with, say, 32 stages of 128 MACs would need ~128 cycles per matrix-vector if fully pipelined — so ~1,950 cycles is a *very loose* budget, consistent with a design that is **not** cycle-limited but **latency-and-serialisation-limited**: the chip is a long pipeline that emits one token every ~62 µs and the depth of that pipeline is the product of 32 layers. This matches the "data flows through the silicon" description.

### 5.5 Hardware operations vs software operations

| Operation | Where it runs | Evidence |
|---|---|---|
| Matrix-vector multiply for all weights | **Hardware**, in the ROM array | [FACT] *"we can put a weight and do the multiply associated with it all in one transistor"*; *"doing compute on that storage"* |
| Weight storage | **Hardware**, mask ROM | [FACT] |
| KV cache read/write | **Hardware**, SRAM region | [FACT] *"SRAM … do all the computations of KV cache"* |
| LoRA adapter application | **Hardware**, SRAM region | [FACT] *"We have adapters and customizations – we support all of that"* |
| Attention (QKᵀ, softmax, AV) | [UNKNOWN] — presumably SRAM region + some fixed-function units | No public statement. Softmax needs an exp; exp in a mask-ROM datapath is a real design question. |
| RMSNorm / RoPE | [UNKNOWN] | No public statement. |
| Tokenisation / detokenisation | **Host CPU (Python)** | [ESTIMATED] from FastAPI instrumentation |
| Sampling (top-k, temperature) | [UNKNOWN], probably host | [FACT] `topk` cap of 8 is exposed at the API |
| Chat templating, system prompt injection | **Host** | [FACT] `/generate` has `"pre_templated": … "bypassing all chat templating, system-prompt injection, and special-token wrapping the backend normally applies"` — proves the backend does templating in software |
| Model compilation → masks | **Software, Taalas-internal** | [FACT] *"a platform for transforming any AI model into custom silicon"*; 2 months |
| Quantisation | **Software** | [FACT] job ad: *"Develop state-of-the-art quantization methods"*; [FACT] 3/6-bit mix |

**Key inference [ESTIMATED].** Because templating, tokenisation and (probably) sampling are host-side Python, the "model is the computer" framing is aspirational: the chip is a **fixed-function accelerator with a fairly conventional host contract**. The radical part is only the weight storage + multiply fusion, not the system architecture.

### 5.6 Memory organisation

```
┌──────────────────────────── HC1 die (815 mm², N6, 53e9 tr) ────────────────────────────┐
│                                                                                        │
│   MASK ROM "recall fabric"                        SRAM "recall fabric"                 │
│   ────────────────────────                        ────────────────────                 │
│   • Llama 3.1 8B weights                          • KV cache (grows with context)      │
│   • 3-bit base type, mixed 3/6-bit                • LoRA adapter weights               │
│   • immutable; changed only by 2 metal masks      • activations / residual stream?     │
│   • ~4 bits per cell-module, 1 tr per             • volatile; capacity NOT disclosed    │
│     weight+multiply (claimed)                                                          │
│                                                                                        │
│   NO DRAM. NO HBM. NO 3D stack. NO interposer.                                         │
└────────────────────────────────────────────────────────────────────────────────────────┘
             │ PCIe
             ▼
   Host x86 (2 sockets), Linux, Python FastAPI service, 10 cards/server
```

- [FACT] **No external memory of any kind.** This is the whole thesis: *"Taalas eliminates this boundary. By unifying storage and compute on a single chip, at DRAM-level density"* (blog).
- [FACT] **SRAM is the only mutable store.** *"they do use a small amount of on-chip SRAM … Taalas uses this on-chip SRAM for the KV Cache … and to hold LoRA adapters"* (Anurag, secondary — but consistent with Kharya's primary statement).
- [UNKNOWN] **SRAM capacity.** Never published. This is the single most consequential missing number, because it sets the maximum context length. It can be *bounded* — see next point.
- [ESTIMATED] **Context ceiling, bounded from telemetry.** The `llm_prefill_tokens` histogram on `/generate` has buckets at 8192, 16384 and 32768, and the `le="8192"` bucket already equals the total count (365,115 of 365,115). So **no observed request ever exceeded 8192 prefill tokens**, and in fact the distribution shows ~308,900 of 365,100 (~84.6%) under 512 tokens. This is consistent with a hard context limit somewhere ≥8k and <16k, but it is **not proof of one** — it may simply be that nobody sends longer prompts. The bucket boundaries themselves (8192/16384/32768) suggest the server was instrumented for contexts up to 32k.
- [ESTIMATED] If the SRAM budget is, say, 64 MB (a plausible ~8% of an 815 mm² N6 die), Llama-3.1-8B KV cache at 32 layers × 8 KV heads × 128 dim × 2 (K,V) × 2 bytes = 131 KB/token → **~490 tokens**. At 16-bit that is far too small; at 3-bit KV it would be ~2,600 tokens. **Either the SRAM is much larger than 64 MB, or the context limit is in the low thousands, or KV is quantised hard.** The published "configurable context window size" and the HN note *"limited KV cache"* both point to the third. **This is the number Norn most needs and Taalas will not publish it.**

### 5.7 Request processing path

Reconstructed from the OpenAPI schema, the metric names and the `/health` payload. Every step below is anchored in an observable name.

```
client ──HTTPS──▶ FastAPI (uvicorn, port 3000, pod jimmy-server-5)
                    │  auth dependency → 401 {"detail":"Unauthorized"} if no key
                    │  pydantic validation → 422 HTTPValidationError
                    ▼
                 llm_server_pre_enqueue_wait_seconds      (queue admission)
                    ▼
                 llm_hardware_queue_size / _queue_wait_seconds
                    │  single hardware worker process
                    │  "Aggregates samples across the API process and the dedicated
                    │   hardware worker process when multiprocess mode is enabled
                    │   (PROMETHEUS_MULTIPROC_DIR)"   ← from openapi.json /metrics description
                    ▼
                 llm_hardware_dispatch_overhead_seconds    (host → device)
                    ▼
                 ┌──── HC1 device (talos003_llama3) ────┐
                 │  prefill  → llm_prefill_tokens        │
                 │  decode   → llm_decode_tokens         │
                 └───────────────────────────────────────┘
                    ▼
                 llm_hardware_emit_overhead_seconds        (device → host)
                    ▼
                 llm_hardware_output_queue_size → _populate_output_queue() coroutine
                    ▼
                 llm_server_egress_transit_seconds
                    ▼
                 llm_server_finalize_seconds → SSE chunks / JSON
```

Evidence for each named stage: [FACT] the metric names are all present in `/metrics`; [FACT] the `/metrics` description in `/openapi.json` says *"Aggregates samples across the API process and the dedicated hardware worker process when multiprocess mode is enabled (`PROMETHEUS_MULTIPROC_DIR`)"* — i.e. **there is exactly one hardware worker process**; [FACT] `asyncio_process_duration_seconds_count{name="_populate_output_queue"}` = 368,687 calls, confirming an async output-queue fan-out; [FACT] `/health` returns `queue_size`.

### 5.8 Context / KV cache

- [FACT] *"the Llama retains flexibility through configurable context window size and support for fine-tuning via low-rank adapters (LoRAs)."*
- [FACT] KV cache lives in the SRAM region: *"SRAM … do all the computations of KV cache"*.
- [FACT] The API exposes **no** `max_tokens`-vs-context negotiation, no `context_length` field, and no documented limit. `ModelCard` has only `id`, `object`, `created`, `owned_by` — **no `context_length`, no `max_output_tokens`**, which is a notable omission versus vLLM/OpenRouter-style model cards.
- [FACT] HN's summary of the launch: *"limited KV cache"* and *"max context size: flexible"* — two statements in tension.
- [ESTIMATED] **No paged attention.** PagedAttention (vLLM) exists to avoid fragmentation when many sequences share a KV pool. With a single serial worker and one sequence in flight, a contiguous KV buffer is sufficient and paging is pointless. The absence of `Punica`/`vLLM` in the *shipped* server (it is only in the job ad) is consistent with this.
- [ESTIMATED] **No prefix caching observable.** There is no metric for cache hit rate. A durable prompt cache would be the single highest-value feature for this architecture (it would fix the slow-prefill problem for repeated system prompts), and its absence is conspicuous.

### 5.9 CPU ↔ accelerator interaction

- [FACT] A **Linux device driver** is the interface: job ad — *"Write and maintain Linux device drivers"*, *"Collaborate with hardware architects to define the host communication and memory models for Taalas devices"*, *"Define and implement low level APIs for interfacing with Taalas devices"*.
- [FACT] **DMA** is named as a required skill: *"Good knowledge of computer architecture and low-level programming: Linux virtual memory and page table management, direct memory access, CUDA"*.
- [FACT] Transport is **PCIe**: *"from model weights to deployable PCI-Express cards"*.
- [FACT] **"memory models"** is explicitly a design activity, not a given — meaning the host/device memory contract was still being designed while the product shipped. This implies the current interface is bespoke and probably not cache-coherent.
- [ESTIMATED] The host↔device traffic is **tiny** by accelerator standards: per token, only the activation vector (≈4096 × 2 B = 8 KB) crosses PCIe, plus a token id back. At 62 µs/token that is ~130 MB/s — three orders of magnitude below PCIe Gen4 x16. This is exactly why Taalas can say *"the PCI-Express bus is fine"* and why they can claim "no high speed IO". **The architectural trade is explicit: they moved the bandwidth problem from the bus into the die.**

### 5.10 Interfaces

| Interface | Detail | Tag |
|---|---|---|
| Host bus | PCIe (generation/lane count not stated) | [FACT] *"deployable PCI-Express cards"*; [UNKNOWN] gen/lanes |
| Cards per server | 10 | [FACT] Next Platform |
| Card-to-card | PCIe, pipeline parallelism | [FACT] |
| Scale-out | Not described. No NVLink-class fabric. | [UNKNOWN] |
| Network | Standard Ethernet (K8s cluster per job ad) | [ESTIMATED] |
| Client API | HTTPS, JSON, SSE streaming | [FACT] `/openapi.json` |
| Auth | Bearer key; 401 `{"detail":"Unauthorized"}` | [FACT] |
| Out-of-band | `/health`, `/metrics` — **unauthenticated** | [FACT] |

### 5.11 Scale-out model

[FACT] *"the PCI-Express bus is fine if you want to gang cards up to run a larger model, which Taalas will allow customers to do later this year using pipeline parallelism to spread work across the HC cards."*

[ESTIMATED] Pipeline parallelism (not tensor parallelism) is the only option here, and it is forced by the architecture: each card holds a *complete set of layers for a slice of the model*, and activations stream card→card. That means:
- latency grows **linearly** with card count (each card adds its own ~62 µs × layers-on-that-card), so a 50-chip 1T model would have ~3 ms/token → still ~330 tok/s, respectable;
- but **a 50-chip pipeline has exactly one sequence in flight**, so aggregate throughput = per-user throughput. There is no batching to amortise. **This is the economic Achilles heel** (see §10.5).

---

## 6. Software stack

### 6.1 What is actually running (observed, not claimed)

| Layer | Observation | Evidence |
|---|---|---|
| HTTP framework | **FastAPI** (uvicorn on port 3000) | [FACT] `otel_scope_name="opentelemetry.instrumentation.fastapi"` in every `http_server_duration_milliseconds` sample |
| Language | **Python 3.12.15 (CPython)** | [FACT] `python_info{implementation="CPython",major="3",minor="12",patchlevel="15",version="3.12.15"} 1.0` |
| Schema layer | **Pydantic** | [FACT] `HTTPValidationError` / `422 Validation Error` — the canonical FastAPI/pydantic shape |
| ASGI concurrency | asyncio, with a **single hardware worker process** | [FACT] `asyncio_process_duration_seconds_count{name="_populate_output_queue"} 368687`; `/metrics` description: *"the dedicated hardware worker process when multiprocess mode is enabled (`PROMETHEUS_MULTIPROC_DIR`)"* |
| Metrics | **Prometheus client**, multiprocess mode | [FACT] the entire metric surface; `python_gc_*` counters are the `prometheus_client` defaults |
| Tracing | **OpenTelemetry SDK 1.45.1**, Python | [FACT] `target_info{telemetry_sdk_name="opentelemetry",telemetry_sdk_version="1.45.1"}` |
| ASGI instrumentation | `opentelemetry-instrumentation-asyncio` 0.66b1 | [FACT] `otel_scope_version="0.66b1"`, `otel_scope_schema_url="https://opentelemetry.io/schemas/1.11.0"` |
| Orchestration | **Kubernetes** | [FACT] `target_info{pod="jimmy-server-5",container="llm-server"}`, pod IP `10.233.67.104` (a Calico/Flannel pod CIDR range) |
| Service identity | `taalas-llm-inference-server` v0.1.0 | [FACT] `service_name="taalas-llm-inference-server",service_version="0.1.0"` |
| Front-end | **Next.js** (App Router), build id `BCS4rrJXBs_vIkhan91dv` | [FACT] `chatjimmy.ai/` serves `_next/static/chunks/...`, `self.__next_f` |
| Front-end proxy | Next.js API routes (`/api/health`, `/api/models`) proxying the FastAPI backend | [FACT] `chatjimmy.ai/api/health` returns the backend's `hardwareDetails` verbatim |
| Status page | **Uptime Kuma** | [ESTIMATED] `/api/status-page/external` and `/api/status-page/heartbeat/external` are Uptime Kuma's undocumented public API paths; response shape (`heartbeatList`, `publicGroupList`, `monitorList`) matches exactly |

[ESTIMATED] The stack is a **three-person-scale MVP**, not a platform: one FastAPI app, one worker process, one chip, one model, one pod, no cache tier, no DB, no auth service (the 401 is a static check), no rate limiter visible in the metric names. `service_version="0.1.0"` is honest.

### 6.2 What Taalas says it is building (software)

- [FACT] *"a platform for transforming any AI model into custom silicon"* — the compiler is the core IP, and it is entirely internal. No SDK, no CLI, no docs, no published file format.
- [FACT] The compiler's job, per the job ads, includes **quantisation** (*"Develop state-of-the-art quantization methods"*), **model fine-tuning/validation** (*"Fine-tune and validate machine learning models"*), and **operator kernels** (*"Write CUDA kernels for new operators and quantization methods"*). The CUDA part is for the *training/quantisation* side, not for the product — HC1 has no CUDA.
- [FACT] *"Participate in the architecture of next generation Taalas chips"* is listed under the ML engineer — meaning the compiler and the architecture are co-designed, which is the only way a fixed datapath can absorb arbitrary model graphs.
- [UNKNOWN] Nothing is published about: IR, graph partitioning, how unsupported ops are handled, whether the compiler emits RTL, or whether it emits a placed-and-routed GDS directly.

### 6.3 The gap between the job ad and the shipped server

This is one of the most useful findings in the dossier.

[FACT] The Inference Serving ad says:

> *"Adapt open-source inference servers like vLLM and Punica to interface with Taalas' hardcore AI models"*
> *"Implement a highly efficient LoRA swapping solution for multi-{tenant,LoRA} environments"*
> *"Build and test a scalable inference serving cluster using K8 and Traefik or similar"*

[FACT] The shipped server is **not vLLM**: it has bespoke routes (`/generate`, `/report`), a bespoke `GenerateRequest` with `topk ≤ 8`, `pre_templated`, `thinking_limit`, and a `BugReportRequest` schema that no inference server has. vLLM exposes `/v1/models`, `/v1/completions`, `/v1/chat/completions`, `/health`, `/metrics` — it does **not** have `/generate` or `/report`.

**But** [FACT] the `V1ChatCompletionsRequest` schema contains `StreamOptions.include_obfuscation` and a `ReasoningEffort` enum of `["none","minimal","low","medium","high","xhigh","max"]`. `include_obfuscation` is a vLLM-specific stream option; `xhigh` is not in OpenAI's enum (which stops at `high`). This is strong evidence the OpenAI-compatible surface was **lifted from a vLLM-derived schema** even though the serving loop is custom.

**Conclusion [ESTIMATED]:** the ad describes *intent*; what shipped is a custom FastAPI server with a vLLM-shaped schema grafted on. Jobs are evidence of direction, **not** of shipping. Anyone inferring "Taalas runs vLLM" from the job ad would be wrong today.

### 6.4 LoRA and multi-tenancy

- [FACT] LoRA support is claimed as a *product* feature: *"support for fine-tuning via low-rank adapters (LoRAs)"*, and Kharya: *"We have adapters and customizations – we support all of that."*
- [FACT] Adapters live in **SRAM**, i.e. they are loaded at runtime, not etched.
- [FACT] *"Implement a highly efficient LoRA swapping solution for multi-{tenant,LoRA} environments"* — the curly-brace notation is literally in the ad, i.e. the author wrote `multi-{tenant,LoRA}` as a shorthand. It means: many tenants, each with their own adapter, swapped on the same silicon.
- [ESTIMATED] This is the **only** multi-tenancy mechanism the architecture can support. Because weights are frozen, the only per-customer differentiation is the adapter. A customer cannot bring their own base model to a shared chip.
- [UNKNOWN] No public evidence that LoRA swapping ships. `/v1/models` returns one model with no adapter list; `GenerateRequest` has no `adapter`/`lora` field. **The API has no way to select an adapter.** That is a concrete, checkable absence.

---

## 7. API analysis

### 7.1 Endpoint table

All requests were unauthenticated GETs from a single client on 2026-11-21/22.

| Endpoint | Method | Status observed | Body / behaviour | In OpenAPI? |
|---|---|---|---|---|
| `https://api.taalas.com/` | GET | **200** | HTML landing page, `<title>Taalas LLM API</title>`, styled like Redoc, links to `/docs` | n/a |
| `/docs` | GET | **200** | HTML, `class="redoc-page"` — Redoc rendering of the OpenAPI doc | n/a |
| `/openapi.json` | GET | **200** | `application/json`, OpenAPI **3.1.0**, title *"Taalas LLM API"*, description *"Taalas API interface for running inference against the LLM models on hardware."*, version `0.1.0` | n/a |
| `/health` | GET | **200** | `{"hardware_name":"talos003_llama3","status":"healthy","queue_size":0}` — **no auth** | yes |
| `/metrics` | GET | **200** | `text/plain; charset=utf-8`, **542,848 bytes**, full Prometheus exposition — **no auth** | yes |
| `/models` | GET | **401** | `{"detail":"Unauthorized"}` | yes |
| `/v1/models` | GET | **401** | `{"detail":"Unauthorized"}` | yes |
| `/v1/completions` | GET | **401** | (GET not allowed; auth fires first) | yes (POST) |
| `/v1/chat/completions` | POST | not attempted | — | yes |
| `/generate` | POST | not attempted | — | yes |
| `/report` | POST | not attempted | — | yes |
| `/queue` | GET | **401** | `{"detail":"Unauthorized"}` — **not in OpenAPI** | **no** |

### 7.2 A methodological trap worth recording

[FACT] `/queue` returns **401**, identical to `/v1/models`, but `/queue` does **not exist** in `/openapi.json`. Therefore the auth dependency is a **catch-all middleware that runs before routing**, and **a 401 is not evidence that an endpoint exists**.

This matters because the standing note in the brief was *"api.taalas.com/v1/models returns 401 → the endpoint exists but is gated"*. That inference happens to be correct (`/v1/models` is in the schema) but it was reached by invalid reasoning. Every 401 in this dossier is recorded as "auth wall", never as "endpoint confirmed", unless the path also appears in `openapi.json`.

[FACT] Only 15 requests in the whole history hit `http_server_duration_milliseconds` with `http_status_code="401"` — i.e. the auth wall is rarely hit, because almost nobody has a key and the demo traffic goes to `chatjimmy.ai` instead.

### 7.3 OpenAPI summary

```json
{"openapi":"3.1.0",
 "info":{"title":"Taalas LLM API",
         "description":"Taalas API interface for running inference against the LLM models on hardware.",
         "version":"0.1.0"},
 "paths":{"/v1/chat/completions":{"post":{"tags":["Inference"]}},
          "/health":{"get":{"tags":["Monitoring"]}},
          "/models":{"get":{"tags":["Models"]}},
          "/v1/models":{"get":{"tags":["Models"]}},
          "/report":{"post":{"tags":["Feedback"]}},
          "/metrics":{"get":{"tags":["Monitoring"]}},
          "/generate":{"post":{"tags":["Inference"]}},
          "/v1/completions":{"post":{"tags":["Inference"]}}}}
```

**Six tags' worth of surface in eight paths.** The `Inference` tag has three entry points: the OpenAI-compatible pair, plus a **native** `/generate` that is clearly the "real" one (all 365,554 observed requests go to `/generate`; `/v1/chat/completions` has 765).

**`/generate`'s request schema is the most informative artefact in the entire corpus:**

| Field | Type / constraint | What it reveals |
|---|---|---|
| `prompt` | array of objects | Not a string — the caller must pre-tokenise or supply structured prompt parts. **The API does not accept text.** This is the native, non-OpenAI path. |
| `min_output_tokens` / `max_output_tokens` | int ≥ 0, default 0 | 0 means "no limit" — a fixed-output mode exists for benchmarking |
| `topk` | int, **1 ≤ topk ≤ 8**, default 1 | Sampling is capped at 8. Either the hardware returns only 8 logits, or the host only receives a shortlist. **Strong hint that the device emits a truncated distribution**, which is a hardware-cost decision. |
| `temperature` | 0–2, nullable, default 1 | |
| `stream` | bool, default false | SSE |
| `ignore_eos` | bool | *"Ignore end of sequence (stop_id) and continue generation until output limit is hit."* — note **`stop_id` singular**: a single EOS id, i.e. Llama's `<|eot_id|>` family, not a set. |
| `reasoning` | bool, default false | **The 8B Llama has no reasoning mode.** This field exists for the *next* model. |
| `thinking_limit` | int ≥ 0, default 0 | *"Hard cap on the number of thinking/reasoning tokens the model may emit before it is forced out of its thinking block."* |
| `thinking_limit_message` | str, default `"\n"` | Text injected to force exit from the thinking block — i.e. **the server splices a string into the token stream mid-generation** |
| `pre_templated` | bool | *"the prompt content is treated as a raw, fully formatted string and passed directly to the model, bypassing all chat templating, system-prompt injection, and special-token wrapping the backend normally applies. **Required for speculative decoding.**"* |

[ESTIMATED] Three conclusions follow directly from this schema and none of them are on the marketing site:

1. **A reasoning model was already in the code path in Feb–Nov 2026.** `reasoning`, `thinking_limit`, `thinking_limit_message`, and `ReasoningEffort{none…max}` are all present. The schema was built for the promised "mid-sized reasoning LLM". It never became reachable on the public model.
2. **Speculative decoding is planned.** The phrase *"Required for speculative decoding"* is explicit. [HYPOTHESIS] The intended use is exactly what an HN commenter proposed: a small hardwired draft model proposing N tokens, a big model verifying. On a chip with 62 µs/token, draft-model speculation is the only way to beat the per-token latency floor.
3. **`thinking_limit` proves the server mutates the token stream.** It is not a pure passthrough. The Python layer injects `"\n"` when a counter trips. That means the "model" is a *cooperating software/hardware system*, not a chip alone.

### 7.4 Chat-completions schema oddities

- [FACT] `Message.content` is `string | array of (TextContent | ImageContent | object)`. **`ImageContent` with `image_url` is in the schema** — but Llama 3.1 8B is text-only. This is dead schema inherited from an OpenAI-compatible codebase, or forward-looking for a multimodal model.
- [FACT] `tool_calls`, `tool_call_id`, `Tool`, `FunctionDefinition`, `ParametersDefinition` are all present — i.e. **function calling is modelled**.
- [FACT] `StreamOptions.include_usage` and `include_obfuscation` (vLLM-specific).
- [FACT] `ReasoningEffort` enum includes `"xhigh"` and `"max"` — a superset of OpenAI's.
- [FACT] `BugReportRequest` requires `description`, `expectedResult`, `actualResult`, `stepsToReproduce`, `environment{userAgent,platform,language,url,viewport}`, plus optional `chat[]` and `stats{}`. `BugReportStats` carries `prefill_rate`, `decode_rate`, `ttft`, `total_time`, `roundtrip_time`, `topk`, `done_reason`. **This is a first-class performance-telemetry feedback channel wired into the API** — Taalas is harvesting user-side latency data through the bug-report path.

### 7.5 Observed behaviour: what the metrics say about real usage

> **Two corrections to the earlier read of these numbers, both load-bearing.**
> **(1) `/metrics` is load-balanced across ~12 replicas, and each replica reports its own counters.**
> Successive scrapes of `https://api.taalas.com/metrics` return different `target_info` pods —
> `jimmy-server-0` … `jimmy-server-11` were all observed within 40 scrapes. Each replica carries
> an essentially identical counter value (~364,000–366,000 requests on `/generate`), so the
> numbers below are **per replica, not fleet-wide**, and the fleet total is ~12× larger.
> **(2) Traffic is not 8 req/min.** Two matched 300 s scrapes show the counter advancing at
> **~15,700–18,000 req/hour (≈4.4–5 req/s)** per replica, i.e. **~40× the lifetime average**.
> The lifetime average is dragged down by 31 days of near-idle beta; the service has been
> markedly busier in the last weeks. Do not quote the lifetime average as current load.

[FACT] From one instance of `/metrics` on 2026-11-21 (process uptime 31.2 days, `process_start_time_seconds` = 1792602220.97). **Per replica:**

| Metric | `/generate` | `/v1/chat/completions` |
|---|---|---|
| Requests | 365,554 (stream=1) + 4 (stream=0) | 754 (stream=1) + 11 (stream=0) |
| Σ prefill tokens | 183,811,409 | 838,122 |
| Σ decode tokens | 153,502,109 | 265,416 |
| mean prefill tokens | 502 | 1,094 (stream) / 2,091 (non-stream) |
| mean decode tokens | 420 | 345 / 224 |
| mean prefill rate | 25,786 tok/s | 26,971 / 25,396 tok/s |
| mean decode rate | **16,023 tok/s** | 15,526 / 15,602 tok/s |
| mean TTFT | **18.9 ms** | 40.6 / 79.3 ms |
| mean hardware time | **46.4 ms** | 63.7 / 94.4 ms |

**Counter reconciliation [FACT].** Three things move the request totals: (a) the totals differ slightly *between counters* (365,637 for `llm_prefill_tokens_count`, 364,375 for `llm_hardware_total_time_seconds_count`, 365,554 for `llm_decode_rate…_count`), because each is incremented at a different point in the request lifecycle; (b) the totals differ *between replicas* by up to ~1,500 requests (364,383 on `jimmy-server-3` vs 365,915 on `jimmy-server-11`), i.e. the replicas were started/reset at slightly different times; (c) the totals *advance between scrapes* at ~4.4 req/s per replica. **All counts here are accurate to ~±0.5% per replica and must not be summed across replicas without the 12× multiplier.**

Derived [ESTIMATED] — **per replica**:
- **Lifetime average ~11,700 requests/day (~8 req/min)**, but **current rate ~4.4–5 req/s (~16k–18k req/hour)**. The lifetime figure is dominated by a long near-idle beta period; the service is ~40× busier now than its lifetime average. **Quote the current rate, not the average.**
- **Lifetime hardware occupancy: ~365,550 × 46.4 ms ≈ 4.7 hours out of 748 hours = 0.63% duty cycle** (per replica, averaged over 31 days). The chip is idle ~99.4% of its life and is nonetheless that replica's entire serving capacity.
- **Fleet-wide, at the observed current rate:** 12 replicas × ~4.4 req/s × 46.4 ms ≈ **2.4 chips busy at any instant**, i.e. ~20% fleet utilisation. So the deployment is **over-provisioned ~5×** for the traffic it serves — consistent with a beta that must survive a demo spike, or with replicas being staged for something larger.
- `llm_hardware_idle_seconds_total = 0.0` and `llm_hardware_downtime_seconds_total = 0.0` **despite** 99.4% measured idleness. Therefore [FACT] **the idle/downtime counters are not wired up.** So are `llm_hardware_queue_wait_seconds`, `llm_hardware_dispatch_overhead_seconds`, `llm_hardware_emit_overhead_seconds`, `llm_hardware_inter_token_gap_seconds`, `llm_hardware_producer_wall_seconds`, `llm_hardware_worker_active_seconds`, `llm_server_pre_enqueue_wait_seconds`, `llm_server_drain_seconds`, `llm_server_egress_transit_seconds`, `llm_server_finalize_seconds` — **all have `_count 0`**. They are declared but never observed. Anyone citing them is citing zeros, not data.
- `llm_hardware_queue_size = 1.0` at sample time, `llm_hardware_inflight_requests = 0.0`, `llm_hardware_output_queue_size = 0.0`, `llm_hardware_device_resets_total = 0.0` (no device resets in 31 days — a genuinely good reliability datum).
- The decode-rate histogram for `/generate` places **353,374 / 364,376** requests in the 15,000–20,000 tok/s bucket and only 13,735 in 10,000–15,000 — and puts 365,023 / 365,379 by 30,000 tok/s — i.e. **the rate is essentially constant per request**, which is the signature of a fixed-throughput datapath with no contention. A separately-graded 3% of requests land between 25k and 50k tok/s, presumably short outputs where the timing denominator is small.
- `http_server_duration_milliseconds_count` shows `/health` polled **808,185 + 104,140 + 90,104** times — roughly 1 poll/second continuously (a K8s liveness probe plus an external monitor). `/metrics` scraped 179,596 times.

### 7.6 Authentication and exposure

- [FACT] Bearer-token auth, static, returning `{"detail":"Unauthorized"}`.
- [FACT] **`/health` and `/metrics` are unauthenticated on a public hostname.** `/metrics` leaks: **the full replica roster (`jimmy-server-0` … `-11`)**, container name, service version, exact Python version, the hardware device name (`talos003_llama3`), per-route traffic counts, token counts, latency histograms, and the internal pod IP `10.233.67.104:3000`. Because the endpoint is load-balanced, repeated scrapes enumerate the whole fleet — an attacker needs no scanning to map it.
- [ESTIMATED] This is the security finding of the dossier: a startup four months from an AMD close is publishing its production telemetry, including a hardware serial-number-shaped identifier, to the open internet. It also happens to be the only reason an outsider can independently check the performance claims.

### 7.7 `chatjimmy.ai`

- [FACT] `GET /api/health` → `{"status":"ok","nextjs":"healthy","backend":"healthy","backendStatus":200,"backendDetails":{"hardware_name":"talos003_llama3","status":"healthy","queue_size":0},"timestamp":"2026-11-21T21:24:50.380Z"}` — **the same backend as `api.taalas.com`**.
- [FACT] `GET /api/models` → `{"object":"list","data":[{"id":"llama3.1-8B","object":"model","created":1690000000,"owned_by":"Taalas Inc."}]}` — unauthenticated, **one model**, `created` = 2023-07-22 (the Llama 2 release date, i.e. a placeholder timestamp, not a real creation date).
- [ESTIMATED] The chatbot is a **public, key-less front door to the same fleet** (one of ~12 replicas, each stamped `talos003_llama3`). So the "API is closed" signal is misleading: capacity is being given away through the demo while paid access is refused. That is a deliberate beta posture, but it means the hardware *is* reachable — only the OpenAI-shaped surface is gated.
- [FACT] The demo also carries the bug-report path (`/report`), and `BugReportStats` measures `roundtrip_time` — so the demo is an instrumented benchmark harness, not a product.

---

## 8. Job-posting analysis

All eight roles at `https://taalas.com/position/` are **Toronto, Canada**, all returned HTTP 200, all posted with the same boilerplate opener:

> *"At Taalas we believe that fundamental progress is achieved by those who are willing to understand and assail a problem end-to-end, without regard for commonly accepted abstractions and boundaries. We are building a team of hands-on technologists who dislike overspecialization and seek to excel in both depth and breadth."*

That opener is itself evidence: it describes a **generalist, small-team, full-stack-of-the-chip culture**, consistent with 24 people and a $30M first chip. It also predicts the failure mode — no deep bench in any one discipline.

> **Standing caveat for this whole section.** A technology named in a job ad is evidence of **intent and of a hiring gap**, never of shipping. Three of the technologies below (vLLM, Punica, Traefik) are demonstrably *not* in the shipped server (§6.3). One (LoRA swapping) has no API surface (§6.4). Treat every row's "confidence" column as confidence *that Taalas wants this*, not that it exists.

### 8.1 Technology extraction table

| Technology named | Verbatim requirement | Role | Implication | Confidence it ships |
|---|---|---|---|---|
| **vLLM** | *"Adapt open-source inference servers like vLLM and Punica to interface with Taalas' hardcore AI models"* | Inference Serving | They intend to reuse a mature scheduler rather than write one. **Not in the shipped server** (bespoke `/generate`; no vLLM routes). | **Low** — intent only |
| **Punica** | same sentence | Inference Serving | Punica is the **multi-LoRA serving** system (SGMV kernels, one base model + many adapters). Its presence proves the multi-tenant story is LoRA-based, not multi-model. | **Low** — intent only |
| **LoRA swapping** | *"Implement a highly efficient LoRA swapping solution for multi-{tenant,LoRA} environments"* | Inference Serving | The only per-customer differentiation the frozen-weight architecture permits. Curly-brace notation shows the author thinking in terms of a set of tenants × a set of adapters. | **Medium** — adapters are claimed present in SRAM, but **no API field selects one** |
| **Kubernetes** | *"Build and test a scalable inference serving cluster using K8 and Traefik or similar"*; *"Experience with K8, HTTP load balancers, web-servers"* | Inference Serving | Confirmed running (pod `jimmy-server-5`). Note they write **"K8"**, not "Kubernetes" — shorthand of someone who lives in it. | **High** — confirmed by `/metrics` |
| **Traefik** | same sentence, *"or similar"* | Inference Serving | Ingress/load-balancing layer. The "or similar" weakens it to "some L7 proxy". | **Low** — no header evidence either way |
| **Linux device drivers** | *"Write and maintain Linux device drivers"*; *"Experience writing Linux device drivers"*; *"Experience with kernel level programming and debug"* | System software | The host interface is a **kernel driver**, not a user-space library over VFIO. | **High** — the product is a PCIe card; something must drive it |
| **Host communication & memory models** | *"Collaborate with hardware architects to define the host communication and memory models for Taalas devices"* | System software | Written in the **present tense of an unfinished task**: the memory model was still being defined while HC1 shipped. Implies bespoke, non-coherent, probably pinned-DMA semantics. | **High** that it is bespoke; **UNKNOWN** what it is |
| **Low-level APIs** | *"Define and implement low level APIs for interfacing with Taalas devices"* | System software | There is an internal device API below the Python layer. Not published. | High |
| **Chip bring-up** | *"Participate in chip bring up, functional, and performance testing"*; *"Excellent knowledge of computer architecture"* | System software | Bring-up is a **software** responsibility here, not just hardware. | High |
| **PCIe** | *"Familiarity with industry-standard protocols and interfaces, such as PCIe, USB, and DDR, is desirable"* | Digital Design **and** Digital Design Verification | Confirms PCIe as the host bus. **"Desirable", not "required"** — so PCIe IP is likely licensed, not designed in-house. Note USB and DDR in the same list: boilerplate, or evidence of a generic SoC skillset. | **High** (PCIe), Low (USB/DDR on HC1 — the die has no DRAM) |
| **DMA** | *"Good knowledge of computer architecture and low-level programming: Linux virtual memory and page table management, direct memory access, CUDA"* | Inference Serving | DMA + page-table management + CUDA in one list is the profile of someone who has written a GPU driver. They are hiring a **GPU-driver-calibre** person for a non-GPU device. | High |
| **CUDA** | same sentence; also *"Write CUDA kernels for new operators and quantization methods"* | Inference Serving, ML | CUDA is for the **quantisation/training toolchain**, not the product. HC1 executes no CUDA. | High (toolchain only) |
| **Verilog / VHDL** | *"Proficiency in Verilog and/or VHDL"* | Digital Design, DV | **"SystemVerilog" is never named** — notable. Either they write plain Verilog-2001 RTL, or the ad is loose. For DV this is odd, since UVM requires SystemVerilog. | High |
| **UVM** | *"Create UVM, C and python testbenches and verification infrastructure"*; *"Knowledge of Verification flows and methodologies (i.e UVM)"* | DV | Full UVM environment, plus **C and Python testbenches** — i.e. a co-simulation/DPI flow. | High |
| **Formal verification** | *"Potentially work with Formal verification and emulation"* | DV | **"Potentially"** — formal is aspirational, not core. Emulation is named, which is the only sane way to validate an 815 mm² design. | Medium |
| **Synthesis** | *"Synthesize and optimize your design, perform timing analysis"* | Digital Design | In-house synthesis ownership, not purely handed to a back-end team. | High |
| **STA** | *"Experience with ASIC design tools and methodologies, such as synthesis, static timing analysis, area/power analysis, linting, formal verification"* | Digital Design | Standard ASIC flow. | High |
| **DFT** | *"Work with DFT engineers to define test requirements"*; *"ranging from chip or block architecture, programming models, through RTL and DV implementation, physical design and DFT"* | Digital Design | **"Work with DFT engineers"** implies DFT is a separate team/contractor. On an 815 mm² die with 53e9 transistors, DFT and yield are existential. | High |
| **Physical design** | *"Collaborate with PD engineers to help with layout and routing of your design"* | Digital Design | PD also externalised ("PD engineers", not "you will do PD"). Consistent with *"we rely on external partners"* (blog). | High |
| **Board design** | *"Participate in defining board design requirements"* | Digital Design | The PCIe card is in-house. | High |
| **Bring-up / product validation** | *"Provide technical support to cross-functional teams during chip bring up /product validation"* | Digital Design, DV | Same phrase in both ads — copy-paste, but confirms bring-up is a shared phase. | High |
| **Prometheus** | *"Familiarity with monitoring and visualization tools such as Prometheus and Grafana"* | Automation | Confirmed live at `/metrics`. | **High** — confirmed |
| **Grafana** | same | Automation | Not observable externally. | Medium |
| **Oscilloscopes / logic analysers / DAQs** | *"Experience with using oscilloscopes, logic analyzers, DAQs and basic lab equipment"*; *"automate measurements and data acquisition with lab equipment such as oscilloscopes, DAQs"* | Automation | Silicon characterisation is manual and being automated *now* — i.e. they are still bringing up and binning parts. | High |
| **Perl** | *"Strong programming and scripting skills (e.g., C/C++, Python, Perl)"* | Digital Design, DV | Legacy ASIC-flow scripting. Suggests an experienced, older-school back-end flow. | High |
| **Azure / Office365 / Google Workspace** | *"Maintenance and administration of Google Workspace, Office365, Azure, Development cloud, etc"* | IT | Corporate IT, not product. Notable only as a sign the company is small enough that one person does all of it. | High |
| **Server farm / data centre** | *"Server farm/Data center setup and maintenance, including rack and stack, automated OS deployment and remote management"* | IT | **They operate their own rack.** This is consistent with a 2.5 kW, 10-card server and with `talos003` being a lab machine. | High |

### 8.2 The Linux device-driver ad, in full (technical content verbatim)

> **Responsibilities:** *"Collaborate with hardware architects to define the host communication and memory models for Taalas devices"* · *"Define and implement low level APIs for interfacing with Taalas devices"* · *"Write and maintain Linux device drivers"* · *"Participate in chip bring up, functional, and performance testing"* · *"Conduct regression testing of the low-level software stack across different hardware/OS configurations"*
>
> **Qualifications:** *"Bachelor's or higher degree in Computer Science, or Electrical/Computer engineering"* · *"Experience writing Linux device drivers"* · *"Experience with kernel level programming and debug"* · *"Excellent knowledge of computer architecture"* · *"Familiarity with ML, Python and Pytorch is a bonus"*

**Reading [ESTIMATED].** Five responsibilities, three of which are *define* rather than *maintain*. In November 2026, ten months after HC1 shipped, the low-level stack is still being specified. That is the strongest evidence in the corpus that HC1 is a **bring-up vehicle with a hand-rolled host interface**, not a productised platform. It also means the interface is likely to change — a risk for anyone building on it.

### 8.3 The Digital Design ad, in full (technical content verbatim)

> **Responsibilities:** *"Write specifications, RTL, testbenches, stimulus"* · *"Synthesize and optimize your design, perform timing analysis"* · *"Collaborate with PD engineers to help with layout and routing of your design"* · *"Work with DFT engineers to define test requirements"* · *"Help to create tools/scripts to verify chip functionality in pre/post-silicon environments"* · *"Participate in defining board design requirements"* · *"Provide technical support to cross-functional teams during chip bring up /product validation"*
>
> **Qualifications:** *"Proficiency in Verilog and/or VHDL"* · *"Strong understanding of digital design concepts, including synchronous/asynchronous design, finite state machines, and clock domain crossing"* · *"Experience with ASIC design tools and methodologies, such as synthesis, static timing analysis, area/power analysis, linting, formal verification"* · *"Strong programming and scripting skills (e.g., C/C++, Python, Perl)"* · *"Familiarity with industry-standard protocols and interfaces, such as PCIe, USB, and DDR, is desirable"*

**Reading [ESTIMATED].** The scope line — *"ranging from chip or block architecture, programming models, through RTL and DV implementation, physical design and DFT"* — is a **single engineer owning architecture→RTL→PD→DFT**. On an 815 mm² die that is not a real staffing plan; it is the ad of a company that outsources back-end and keeps a thin architecture layer. Consistent with blog: *"we rely on external partners who bring equal skill and decades of shared experience."*

**Notable absence:** no mention of **HBM/PHY**, **SerDes**, **clocking/PLL**, **power delivery**, **thermal**, **EM/IR**, **ESD**, or **packaging**. Also no **SystemVerilog assertions (SVA)** and no **low-power (UPF)**. For a 200 W, 815 mm² chip these are all first-order. Their absence supports the external-partner reading.

### 8.4 The verification ad's distinguishing line

> *"The right candidate will not be afraid to attack complex problems including designing and implementing novel DV architectures, as well as stimulus, checker and coverage implementation and closure."*

> *"Create UVM, C and python testbenches and verification infrastructure"* · *"Potentially work with Formal verification and emulation"*

[ESTIMATED] *"Novel DV architectures"* for a design whose datapath is a regular array is the giveaway: they are verifying **a generated structure**, where a conventional block-level UVM env does not fit. This is the verification problem of a compiler that emits hardware — you verify the *generator* and a small set of *parameterised instances*, not 32 hand-written layers. It is also why *"C and python testbenches"* appear: the reference model is the **PyTorch model running on CPU**, co-simulated.

### 8.5 Role-mix signal

| Discipline | Roles | Reading |
|---|---|---|
| Software / ML / serving | 4 (Inference Serving, Device Driver, ML, Automation) | Investment is shifting from silicon to *serving and characterisation* |
| Digital design / DV | 2 | Maintaining, not expanding, the RTL team |
| Lab / IT | 2 | The company is running its own rack and its own bench |

[ESTIMATED] A company that had just taped out successfully and was scaling a product would weight RTL higher. A company **preparing for acquisition integration** and **still characterising its first parts** looks exactly like this: 4 software roles (make it servable), 2 RTL (keep the lights on), 2 bench/IT (bring up and host).

---

## 9. Infrastructure and monitoring evidence

### 9.1 Deployment topology, reconstructed

```
                       ┌──────────── status.taalas.com (Uptime Kuma) ────────────┐
                       │ monitors: taalas.com, api.taalas.com, chatjimmy.ai,     │
                       │           "llama 3.1 8b API"   — 60 s interval          │
                       └─────────────────────────────────────────────────────────┘
                                              │ probes /health
                                              ▼
   browser ──▶ chatjimmy.ai (Next.js, /api/* proxy) ──┐
   API key ──▶ api.taalas.com (Traefik? → K8s ingress)─┤
                                                       ▼
                                    ┌──────────────────────────────────┐
                                    │ K8s StatefulSet: jimmy-server-0..11 │
                                    │ container: llm-server            │
                                    │ pod IP 10.233.67.104:3000        │
                                    │ FastAPI + uvicorn (Python 3.12)  │
                                    │ service: taalas-llm-inference-   │
                                    │          server v0.1.0           │
                                    │ 1 hardware worker process (each) │
                                    └───────────────┬──────────────────┘
                                                    │ PCIe + Linux driver + DMA
                                                    ▼
                                    ┌──────────────────────────────────┐
                                    │ HC1 card — hardware_name=        │
                                    │           "talos003_llama3"      │
                                    │ 815 mm² N6, Llama 3.1 8B etched  │
                                    └──────────────────────────────────┘
```

- [FACT] **Pod names encode a replica ordinal:** `jimmy-server-0` … `jimmy-server-11`, all observed. A 12-replica, 0-indexed StatefulSet-style naming.
- [FACT] **Every replica reports the same `hardware_name`:** `talos003_llama3`. `talos003` therefore names a *machine/build type*, not a serial — Talos is the bronze automaton of Greek myth and also the name of a Kubernetes OS, i.e. plausibly a pun on their own cluster. **The `_llama3` suffix shows the hardware is identified by the model baked into it**, but the number does *not* distinguish individual cards.
- [ESTIMATED] **12 replicas ≈ 1.2 of their 10-card servers.** [HYPOTHESIS] The replicas may map 1:1 onto cards within a single 10-card box plus a couple of spares, but no scrape exposes card identity, PCIe address, or host name, so this cannot be confirmed from outside. What *is* confirmed is that at least 12 distinct processes, each with its own independent hardware-facing counter, served public traffic.
- [FACT] Pod IP `10.233.67.104` is in the `10.233.0.0/16` range — **the default Calico/kubeadm pod CIDR**. So this is a stock kubeadm/Calico cluster, not a managed cloud service.
- [FACT] The backend is reachable on **plain HTTP port 3000** internally (`http_scheme="http"`, `http_host="10.233.67.104:3000"`) and on **HTTPS 8444** externally (`http_server_name="10.13.10.150:8444"`). [ESTIMATED] 8444 is the ingress/NodePort; TLS terminates there.
- [FACT] `/metrics` timestamps: `llm_prefill_tokens_created{route="/generate",stream="1"} = 1.792602230e9` equals `process_start_time_seconds` — the counters were initialised at process start 31.2 days ago and have never been reset, i.e. **no redeploy in a month**.
- [FACT] `llm_hardware_device_resets_total = 0.0` over 31 days. For a first-silicon bring-up card running 365k requests, zero resets is a strong (if self-reported) reliability signal.
- [FACT] Uptime Kuma heartbeat pings: `~56–73 ms` with periodic spikes to `~570–720 ms` roughly every 11–12 minutes (e.g. 19:48 → 721 ms, 19:57 → 638 ms, 20:06 → 652 ms, 20:15 → 567 ms, 20:24 → 590 ms). [ESTIMATED] A ~11.5-minute periodic 10× latency spike is characteristic of a **cron-driven job** — most plausibly the Prometheus scrape/compaction cycle, or a certificate/health-check burst. Not a hardware event (the device has zero resets).
- [FACT] Status page has **zero incidents** (`"incidents":[]`) and **zero maintenance windows** (`"maintenanceList":[]`). Since Feb 2026, no published outage.
- [FACT] `showCertificateExpiry: false`, `showPoweredBy: false`, `analyticsId: null` — the status page is deliberately unbranded, custom-CSS'd with a `Panchang-Semibold.woff2` font.

### 9.2 Monitoring stack, as actually instrumented

| Layer | Instrument | Evidence |
|---|---|---|
| HTTP | `http_server_duration_milliseconds`, `http_server_active_requests`, `http_server_request_size_bytes`, `http_server_response_size_bytes`, labelled by `http_target`, `http_status_code`, `http_method`, `http_host`, `http_scheme` | [FACT] present |
| Server stage | `llm_server_inflight_requests`, `llm_server_pre_enqueue_wait_seconds`, `llm_server_drain_seconds`, `llm_server_egress_transit_seconds`, `llm_server_finalize_seconds` | [FACT] declared; **all `_count 0`** except `inflight` |
| Hardware stage | `llm_hardware_total_time_seconds`, `llm_hardware_dispatch_overhead_seconds`, `llm_hardware_emit_overhead_seconds`, `llm_hardware_inter_token_gap_seconds`, `llm_hardware_producer_wall_seconds`, `llm_hardware_worker_active_seconds`, `llm_hardware_idle_time_seconds`, `llm_hardware_downtime_seconds_total`, `llm_hardware_queue_size`, `llm_hardware_queue_wait_seconds`, `llm_hardware_output_queue_size`, `llm_hardware_inflight_requests`, `llm_hardware_device_resets_total` | [FACT] declared; only `total_time`, `queue_size`, `inflight`, `output_queue_size`, `device_resets` are populated |
| Quality | `llm_ttft_seconds`, `llm_prefill_rate_tokens_per_second`, `llm_decode_rate_tokens_per_second`, `llm_prefill_tokens`, `llm_decode_tokens` | [FACT] fully populated, split by `route` and `stream` |
| Process | `python_gc_*`, `process_virtual_memory_bytes` (**10.18 GB**), `process_resident_memory_bytes` (**2.48 GB**), `process_cpu_seconds_total` (**31,951 s**), `process_open_fds` (25), `process_max_fds` (65,535) | [FACT] |
| OTel | `target_info{service_name,service_version,pod,container,telemetry_sdk_*}` | [FACT] |

[ESTIMATED] **2.48 GB RSS and 10.18 GB virtual memory for a process that forwards tokens** is a very large footprint for a Python gateway. Explanations, in order of likelihood: (a) the Python process maps the device BAR / a large pinned DMA buffer; (b) it holds the tokeniser + a full precision copy of the model for reference/debug; (c) `PROMETHEUS_MULTIPROC_DIR` mmap plus a long-lived heap with 365k request objects leaked into histograms. **31,951 s of CPU over 2,694,095 s wall = 1.2% CPU** — the process is almost entirely idle, so (c) is unlikely to be CPU-bound; the memory is *mapped*, not *used*. This is consistent with a large device/PCIe mapping. [UNKNOWN] which.

[ESTIMATED] **25 open FDs** is a strikingly low number for a FastAPI app on a K8s pod — it implies a minimal single-worker process with few sockets, confirming no batching fan-out and no connection pool.

### 9.3 What the monitoring stack tells you about maturity

- [FACT] The **naming** is unusually good: `llm_hardware_dispatch_overhead_seconds`, `llm_hardware_emit_overhead_seconds`, `llm_server_egress_transit_seconds` show someone thought carefully about **where latency goes** in a host↔device pipeline. This is the instrumentation of a team that has debugged a PCIe device.
- [FACT] The **half of it is dead**. Ten metrics are declared and never observed. [ESTIMATED] This is the signature of a design written up-front (the plan) with only the first tranche implemented — i.e. the observability spec anticipates a much more complex multiprocess/multi-device deployment than the one that exists.
- [ESTIMATED] That gap is itself intelligence: **the metrics describe the system Taalas intends to build** (queueing, dispatch, drain, per-device resets, pre-enqueue admission) — a real serving cluster with admission control and device lifecycle management. The system that exists is one process, one device, one queue.

### 9.4 Infrastructure requirements inferable from the jobs

| Requirement | Source | Inference |
|---|---|---|
| Multi-node K8s cluster with L7 ingress | Inference Serving ad (*"scalable inference serving cluster using K8 and Traefik"*) | They intend horizontal scale-out, which the single-device metrics do not yet reflect |
| HTTP load balancers, web servers | same | Sticky routing to a device-owning pod will be the hard part; a device is a *stateful* resource, so plain round-robin LB is wrong |
| Server farm / rack & stack / automated OS deploy / remote management (BMC) | IT ad | They own metal; no cloud-only posture |
| Prometheus + Grafana | Automation ad | Standard |
| Lab automation: scopes, DAQs, logic analysers, large test-data volumes, retrieval/processing/visualisation | Automation ad | Silicon characterisation is a **data engineering** problem for them, and they are behind on it |
| Firewall, ISP, LAN, WiFi, endpoint security, vulnerability management | IT ad | One person; a 24-person company's entire security posture |
| Google Workspace + Office365 + Azure | IT ad | Mixed estates — a company assembled from ex-AMD/Nvidia/Google people |

[ESTIMATED] **The unit of deployment is a server, not a chip and not a pod.** Ten cards per 2.5 kW 2-socket box means the customer-facing SKU is *a server that serves one model at ~160k tok/s aggregate*. Everything in the jobs about K8s/Traefik/LB is about **routing many users onto many such servers**, which only makes sense once there are multiple models and multiple customers — neither of which exists yet.

---

## 10. Weaknesses and inconsistencies

Ordered by how much they matter to someone evaluating the technology.

### 10.1 "Sub-millisecond" is false at the level a user experiences

[FACT] Blog: *"to let developers explore what becomes possible when LLM inference runs at sub-millisecond speed and near-zero cost."*
[FACT] Telemetry: mean TTFT **18.9 ms**, mean hardware time **46.4 ms** on `/generate`; 40.6 / 63.7 ms on streaming chat.

A single decode step is ~62 µs, so the phrase is *defensible* only in the sense of "one token's marginal cost". But every request has a 19 ms floor from prefill. **Verdict: an honest but carefully-scoped claim that reads as dishonest.** For an agentic loop doing many small calls this matters enormously — 19 ms × 100 tool calls is 1.9 s of pure overhead.

### 10.2 The multiplier is quoted three different ways in one week

| Source | Claim |
|---|---|
| Taalas blog | *"nearly 10X faster than the current state of the art"* |
| Register (2026-08-06) | *"48x faster than Nvidia's GPUs and 8.5x faster than Cerebras' accelerators"* |
| SiliconANGLE (2026-02-19) | *"73 times more than Nvidia Corp.'s H200"* |

[ESTIMATED] All three are arithmetically possible because the *baseline* differs: 17,000 / 10 ≈ 1,700 tok/s (H200, **batched**, per-GPU aggregate); 17,000 / 48 ≈ 354 tok/s (H200, **per-user**, low batch); 17,000 / 73 ≈ 233 tok/s (H200, per-user, long context). Taalas never states which baseline the headline "10×" uses. **This is the single most misleading thing in the corpus**, because "10× faster" and "73× faster" lead to completely different conclusions about whether this is a niche product or a generational one.

### 10.3 The "one transistor per 4-bit multiply" claim does not survive the die arithmetic

[FACT] Bajic: *"we can store four bits away and do the multiply related to it – everything – with a single transistor."*
[FACT] Die: 53e9 transistors, 8.03e9 parameters.

[ESTIMATED] 53/8.03 = **6.6 transistors per parameter**. If one transistor really did store 4 bits *and* multiply, 8e9 params × 3 bits / 4 bits-per-cell = **6e9 transistors** would hold all weights, leaving 47e9 — 88% of the die — for control, routing, SRAM and I/O. On a design whose whole selling point is a dense regular array, an 88/12 logic-to-storage split is not credible: it is the ratio of a general-purpose chip, which is exactly what Taalas says they did *not* build.

The resolution that fits all the numbers, and which Taalas' own wording supports (*"store four bits away **and do the multiply related to it**"*): the quoted transistor is the **storage-plus-multiply cell for one group of bits**, not for one 4-bit nibble of one weight, and the array carries replication/pipelining on top. [HYPOTHESIS] — Taalas has not published the cell. The independent HN analysis arrives at the same place from the other direction: *"8B coefficients are packed into 53B transistors, 6.5 transistors per coefficient. Two-inputs NAND gate takes 4 transistors and register takes about the same. One coefficient gets processed (multiplied by and result added to a sum) with less than two two-inputs NAND gates."* And: *"250K transistors per block * 330 blocks / 16M transistors = about 5 transistors per coefficient."*

**Verdict: the "one transistor" claim is a description of the *storage element in isolation*, not of the cost of a weight in the array.** It is not a lie, but it is not the number an engineer would want, and Taalas knows it — hence *"It is just a clever trick that we don't want to broadcast."*

### 10.4 "No high speed IO" contradicts the product

[FACT] Blog: *"a system that does not depend on difficult or exotic technologies, no HBM, advanced packaging, 3D stacking, liquid cooling, high speed IO."*
[FACT] The product is a *"deployable PCI-Express card"* and scale-out is *"pipeline parallelism to spread work across the HC cards"* over PCIe.

[ESTIMATED] PCIe Gen4/5 is high-speed IO by any normal definition. What they mean is *"no custom SerDes, no NVLink-class fabric, no HBM PHY"* — the expensive, schedule-killing parts. But the sentence as written is false, and it matters because **pipeline parallelism over PCIe is a latency multiplier**: 50 cards chained means 50 hops of PCIe latency per token. At ~1 µs/hop that is 50 µs added to a 62 µs-per-chip budget — i.e. the 1T-parameter configuration would be **dominated by interconnect, not compute**.

### 10.5 There is no batching, so throughput per chip equals throughput per user

[FACT] `llm_hardware_queue_size = 1`, single hardware worker process, no batch dimension in any metric, and Taalas states the reason explicitly: *"because the HC1 card is so fast, to get low latency inference does not requiring batching up queries, and that means the bandwidth pressure on the Taalas devices is low."*

[ESTIMATED] This is the deepest structural weakness and Taalas frames it as a strength. Consequences:
- A GPU serving 16k tok/s in aggregate does so for **hundreds of concurrent users** at ~50 tok/s each. HC1 gives **one user** 16k tok/s.
- Therefore HC1's cost per *concurrent user* is ~50–100× worse than a GPU's, and its cost per *token* is only better if the workload genuinely needs >1k tok/s per user — which almost nothing does.
- The economic case only closes for (a) latency-critical single-stream workloads (voice, agents, speculative decoding), or (b) *aggregate* throughput at high duty cycle. The 31-day average duty cycle is 0.63% per replica, and even the current burst rate leaves the 12-replica fleet ~20% utilised — so (b) is asserted, not demonstrated.
- **A 2.5 kW server with 10 cards yields ~160k tok/s aggregate** (10 × 16k) — and the observed 12-replica fleet implies **~190k tok/s** of installed public capacity, i.e. about **1.2 servers**. For scale, an HN commenter cites TensorRT-LLM's own H200 launch figures as *"H200 doing 12k tokens/second on llama 2 12b fp8"* at high batch — i.e. a 2.5 kW Taalas server is roughly **13× a single H200's aggregate throughput at ~3.5× the power**, or ~3.7× better tokens/joule *if* both numbers hold. **[ESTIMATED; the two figures are different models (Llama 3.1 8B 3-bit vs Llama 2 12B FP8), so this is indicative only. The "10× less power" claim itself has no published methodology.]**

**And here is the tension that matters.** On *aggregate* throughput-per-watt HC1 looks like a solid ~3.7× win. On *cost per concurrent user* it looks like a 50–100× loss. Both are true simultaneously, because HC1 spends its efficiency on serving **one** stream very fast rather than **many** streams adequately. Which of those is "the" number depends entirely on the workload — and Taalas quotes the aggregate-flavoured claim ("10× less power") while selling into per-user latency. That conflation, not any single figure, is the real weakness.

**This is the claim Norn should treat as unproven above all others.**

### 10.6 Product promises have slipped by ~9 months with no announcement

[FACT] Feb 2026: *"Our second model … will be a mid-sized reasoning LLM. It is expected in our labs this spring"*; HC2 *"Deployment is planned for winter."*
[FACT] 2026-11-21: `chatjimmy.ai/api/models` returns exactly `llama3.1-8B`. No reasoning model, no 20B model, no HC2, no announcement of delay.
[FACT] The `/generate` schema already contains `reasoning`, `thinking_limit`, `thinking_limit_message`, `ReasoningEffort` — the *code* is ready for a reasoning model that was never enabled.

[ESTIMATED] Two readings, both supported:
- **(a)** The reasoning model exists internally and is being held for the AMD integration, so as not to compete with AMD's roadmap announcements.
- **(b)** It slipped, and the public silence is because a company in an acquisition quiet period does not publish bad news.
The acquisition announcement (Aug 6) sits almost exactly where the "spring" delivery should have been. **(b) is more likely**, and the evidence is that the *only* thing that changed between Feb and Nov on the public surface is a banner about AMD.

### 10.7 Quality is admittedly degraded and never quantified

[FACT] *"aggressively quantized, combining 3-bit and 6-bit parameters, which introduces some quality degradations relative to GPU benchmarks."*
[UNKNOWN] No perplexity, no MMLU, no HumanEval, no comparison to an FP16 baseline, no statement of *which* layers get 6-bit.

[ESTIMATED] For Norn this is directly relevant: Norn's own Gate 1 measured INT4 at PPL-ratio 1.52 and INT5 at 1.03 on Qwen2.5-0.5B (see `03_REPORTS/`). A 3-bit base type on an 8B model would be expected to be **worse than Norn's worst measured 4-bit format**, which Taalas concedes. **Taalas shipping 3-bit and admitting degradation is weak evidence that 3-bit is commercially acceptable; it is strong evidence that 4-bit was not available to them at N6 in 2024–25.**

### 10.8 Dataset and licensing exposure

[FACT] The terms of use cover *"our hardware model offering whereby we host large language models embodied on silicon chips"* and disclaim: *"The Services are still under development by us, are not fully tested, may contain bugs or errors, and may have limited functionality."*
[FACT] Privacy policy: *"Taalas and its third-party providers do not use your prompts and outputs for any purpose, including to create, train, fine tune, or otherwise improve an AI model."*
[UNKNOWN] No statement anywhere about the Llama 3.1 licence obligations. Etching Meta's weights into silicon and selling access is a *distribution* question under the Llama Community Licence, and the 700M-MAU clause is irrelevant here but the attribution/redistribution terms are not. **Not addressed in any public document.** For a company about to be acquired by AMD this is a diligence item, not a technical one.

### 10.9 The chip has no published context limit, and that is probably deliberate

See §5.6. [ESTIMATED] A mask-ROM+SRAM design with ~8B parameters on 815 mm² has very little area left for SRAM; the plausible context ceiling is in the **low thousands of tokens**, not 128k. Taalas publishes *"configurable context window size"* — a phrase that specifies nothing. HN's summary of the launch said *"limited KV cache"*. The API publishes no `context_length` field, which every serious inference provider does.

**A hardwired 8B model with a ~4k context is a 2023-class product**, and that — not the token rate — is what limits its addressable market.

### 10.10 Smaller inconsistencies worth logging

| # | Observation | Why it matters |
|---|---|---|
| 1 | HN summary says *"880mm^2 die"*; Taalas says **815 mm²** | 880 > the N6 reticle limit (~858 mm²), so the HN figure is wrong — but it propagated |
| 2 | `/generate` `topk` is capped at **8** | Suggests the device returns a truncated logit vector; if so, temperature/top-p sampling is happening on a **lossy** distribution. [HYPOTHESIS] |
| 3 | `ImageContent`/`image_url` in the chat schema | Dead code from an OpenAI-compatible base, or a vision model is planned |
| 4 | `created: 1690000000` on the model card | 2023-07-22, the Llama 2 launch date — a placeholder, not the model's creation |
| 5 | `llm_hardware_idle_seconds_total = 0` while 31-day average duty cycle is 0.63% | Counter not implemented; do not cite |
| 6 | Metrics label a route as `stream="0"` / `"1"` but `GenerateRequest.stream` is `bool \| null` | A `null` stream is coerced somewhere; three states collapse to two |
| 7 | `BugReportStats.roundtrip_time` is `integer` while `ttft` is `number` | Milliseconds vs seconds in the same struct — a real unit-confusion hazard for anyone consuming reports |
| 8 | Status page monitors *"llama 3.1 8b API"* but not `hc1`, `talos003`, or any hardware metric | They monitor the HTTP surface, not the device |
| 9 | API access closed *while* the demo gives the same chip away free | Capacity is not the constraint; **support** is |
| 10 | `service_version="0.1.0"` ten months after launch | Honest, and telling |

---

## 11. What an outsider can reproduce

Being explicit about this, because it bounds what any competitor (or Norn) can learn.

### 11.1 Reproducible today, with the URLs in this file

1. **The whole API surface.** `GET https://api.taalas.com/openapi.json` — full schema, no auth. Anyone can generate a client, and can see the reasoning/speculative-decoding fields that are not documented on the site.
2. **Live performance measurement, unattributed to Taalas' marketing.** `GET https://api.taalas.com/metrics` — per-route decode/prefill rates, TTFT, token counts. This is the only way to check the 17k claim, and it is open.
3. **A free, unauthenticated 16k tok/s endpoint.** `https://chatjimmy.ai/api/*`. [ESTIMATED] A latency benchmark against the demo would give a *first-party* measurement of TTFT and inter-token time on the real chip, with no key. **This is the single most valuable reproducible experiment available**, and it can be done with `curl` and a stopwatch.
4. **Deployment fingerprinting.** Pod name, container name, service name/version, Python version, pod IP, ingress IP:port, OTel SDK version — all from `/metrics`.
5. **Uptime history.** `status.taalas.com/api/status-page/heartbeat/external` returns per-minute pings for every monitor. Scrapeable, so a 30-day availability and latency series is obtainable.
6. **The full text of every claim, with its methodology footnote** — the blog is a WordPress post at `/wp-json/wp/v2/posts?per_page=100`, so the claims are diffable over time via `?modified_after=`.

### 11.2 Not reproducible, and why it matters

| Not reproducible | Why |
|---|---|
| Die photos / floorplan | No teardown published. [UNKNOWN] whether anyone has decapped an HC1. A teardown would settle the structured-ASIC question and the ROM cell size in an afternoon. |
| Bit-cell schematic | Only patent applications (see `AGENT_2_TAALAS_PATENTS.md`). Patents describe *claim scope*, not the shipped implementation. |
| SRAM capacity / context limit | Never published; only boundable from the prefill histogram. |
| Compiler behaviour | Entirely internal. No IR, no supported-op list, no failure modes. |
| Quality (perplexity, benchmarks) | Never published. Taalas concedes degradation without measuring it. |
| Power at the wall | Only the 200 W/card and 2.5 kW/server figures, from Bajic, not measured. |
| $/token | Never stated. "20× less to build" is not a price. |
| 2-month turnaround | No published start/end definition, no second model to observe it on. |

### 11.3 The one experiment that would settle the most

[ESTIMATED] **Drive the public demo with a controlled prompt-length sweep and record TTFT and inter-token interval.** `chatjimmy.ai` is unauthenticated and its backend is the real chip. A sweep from 100 → 8,000 tokens would:
- confirm or refute the 25.8k tok/s prefill rate (§4.2);
- locate the **context ceiling** empirically (TTFT should jump or the request should fail at the limit);
- measure the true inter-token interval at the client, which is the number that governs agentic usability;
- test whether long prompts degrade the decode rate (they should not, if the datapath is fixed).

That is a few hundred requests and a spreadsheet. It is the highest-value follow-up to this dossier and it needs no cooperation from Taalas.

---

## 12. Ideas for Norn

Constraints taken as given from `01_ONE_PAGE.md`: analog CIM, weights in non-volatile memory, batch=1, Gate 1 = PPL-ratio ≤ 1.05, Gate 2 = ≥10 tok/s on 7B, Gate 3 = ≥1.5× better energy than a digital NVM accelerator. Taalas is the closest thing to a *shipped* comparator, and it fails or passes in specific, informative ways.

Each idea: **evidence → cost → risk → first test**. Ideas are ordered by value per unit of effort. Nothing here proposes copying Taalas' business model.

### 12.0 A correction that changes the product reading (read this before 12.1)

[FACT] The service runs ~12 replicas, each on its own HC1, each doing ~4.4 req/s, each ~20% utilised. That means Taalas built **12 cards and ~1.2 servers to serve a public beta**, and the observed aggregate is ~190k tok/s.

[ESTIMATED] This resolves the earlier "0.63% duty cycle" puzzle: it is *not* that one chip is idle — it is that **a dozen chips are each moderately loaded, because there is no batching to share one chip between users.** Twelve chips for ~4.4 req/s is the batching penalty made visible. A single H200 would serve that load on a fraction of one die.

[ESTIMATED] It also tells Norn what the customer-facing unit really is. If a single chip can hold ~4 concurrent users at good latency (4.4 req/s × 0.046 s ≈ 0.2 concurrent, so even that is generous), then **the cost of serving N users is roughly N chips**. Any architecture — Taalas, Norn, or a GPU — that serves one sequence per die pays this. **Norn's analog design should be evaluated on whether it changes that ratio**, not only on energy per token.

### 12.1 Use Taalas as Gate 3's external calibration constant (highest value, lowest cost)

- **Evidence.** HC1 exists and its numbers are now measurable through `/metrics`: 16.0k tok/s decode, 25.8k tok/s prefill, 200 W/card, 8B params, 815 mm². That yields a hard, sourced **energy-per-token for a real hardwired digital chip**: 200 W ÷ 16,023 tok/s = **12.5 mJ/token** [ESTIMATED]. Norn's analog CIM claim is that it beats a *digital NVM* accelerator by ≥1.5×; it currently has no absolute anchor. Taalas supplies one.
- **Cost.** A paragraph in `03_REPORTS/95_TAALAS_EXTERNAL_CALIBRATION.md` already exists — extend it with the 12.5 mJ/token figure and the duty-cycle caveat. Zero new experiments.
- **Risk.** The 200 W is Bajic's number, not a wall measurement, and includes the card but presumably not the host. If the true figure is 250 W the anchor moves 25%. Still useful as a bracket, not a point.
- **First test.** Compute Norn's modelled mJ/token at 7B and compare to 12.5 mJ/token. If Norn is not already <8.3 mJ/token (1.5× better) in the model, Gate 3 fails before any silicon and the report should say so.

### 12.2 Adopt Taalas' metric decomposition as Norn's latency budget template

- **Evidence.** Their metric names are a complete, correct decomposition of host↔device inference latency: `pre_enqueue_wait → queue_wait → dispatch_overhead → hardware_total_time → emit_overhead → egress_transit → finalize`, plus `ttft` and split prefill/decode rates. This is better than anything Norn has specified, and it was written by people who have debugged a real PCIe accelerator (§9.2).
- **Cost.** One table in the Norn architecture doc. Copy the *decomposition*, not the names.
- **Risk.** Their metrics are half-unimplemented (§9.2) — do not inherit the illusion that measuring is free.
- **First test.** Fill the table with Norn's *predicted* values and identify which stage dominates. Prediction: for analog CIM at batch=1, `hardware_total_time` dominates and ADC/DAC conversion sits inside it; interconnect is negligible. If that is not what the table shows, the architecture model is wrong.

### 12.3 Treat "prefill ≈ decode rate" as the discriminator between hardwired and general-purpose

- **Evidence.** §4.2: Taalas' prefill is 25.8k tok/s vs decode 16.0k tok/s — a ratio of **1.6×**. A GPU's ratio is 20–50×. This ratio is a *fingerprint* of a fixed-throughput datapath, and it is measurable from a public endpoint.
- **Cost.** Nothing to build.
- **Risk.** If Norn's analog CIM also has a fixed datapath (it does — the crossbar is fixed), **Norn will inherit exactly this weakness**: long prompts become linear-time. This is the most important architectural risk in the whole comparison and Norn's documents do not appear to address it.
- **First test.** Add "prefill:decode ratio" as an explicit row in Norn's Gate 2 evaluation. If Norn cannot beat ~4× (i.e. prefill at ≥4× decode), then Norn is in Taalas' category — great for agents, useless for RAG — and the product framing must say so.

### 12.4 Do not compete on concurrency; compete on the thing Taalas cannot do

- **Evidence.** §10.5: HC1 has no batching, so 16k tok/s/chip = 16k tok/s *per concurrent user*. A GPU serves hundreds of users at ~50 tok/s each. Taalas' cost per concurrent user is 50–100× a GPU's. Their own justification is *"to get low latency inference does not requiring batching"* — which is true and which also means **aggregate throughput per watt is unproven**.
- **Cost.** A positioning decision, no engineering.
- **Risk.** Norn's Gate 2 is "≥10 tok/s on 7B at batch=1" — the *same* single-user framing. If Norn ships a batch-1-only device, it lands in the same narrow market: agents, voice, speculative decoding. That may be correct, but it should be a stated choice, not an accident.
- **First test.** Write down, in one sentence, what Norn's cost per *concurrent user* is versus an H200 at 32 concurrent users. If that number is worse, the entire pitch must be latency, and the report should stop claiming cost leadership.

### 12.5 The "4 bits per cell in one transistor" claim is the number to beat, and 6.6 is the real bar

- **Evidence.** §10.3: 53e9 / 8.03e9 = **6.6 transistors per parameter** on a shipped 3-bit ROM design. That is the *actual* achieved cost of a weight+multiply in commercial hardwired silicon.
- **Cost.** None — it is arithmetic on published numbers.
- **Risk.** Analog CIM's cell is 1T1R (or 2T1R). Norn's own area model must be compared **per weight-plus-multiply**, not per bit, or the comparison is meaningless.
- **First test.** Restate Norn's area/energy model in "transistor-equivalents per weight+multiply" and compare to 6.6. If Norn's analog cell is worse than ~6.6 at equivalent precision, the analog advantage is not in density and must be argued purely on energy — which is the harder argument.

### 12.6 Taalas' 3-bit admission is evidence for Norn's Gate 1 result

- **Evidence.** Taalas, with a $30M budget and total freedom over the datapath, chose **3-bit** and conceded *"some quality degradations"*. Norn's Gate 1 measured INT4 at PPL-ratio 1.522 (FAIL) and found 5.5 bits needed for ≤1.05. **An independent, well-funded team also could not make 4-bit work in 2024–25** — and their fix was to move to *"standard 4-bit floating-point formats"* (MXFP4) on HC2, which is a *format* change, not a bit-width increase.
- **Cost.** None.
- **Risk.** This cuts both ways: it also means a competitor with more resources concluded 4-bit MXFP4 *is* acceptable, which weakens Norn's "5.5 bits minimum" conclusion. [ESTIMATED] The reconciliation is that MXFP4 with per-block scaling (E2M1 + shared exponent) is materially better than the INT4-per-channel Norn tested, which is consistent with Norn's own finding that *scale granularity, not bit width, dominates*.
- **First test.** Add MXFP4-style block scaling to Norn's quantisation sweep. It is the single format most likely to move INT4 from 1.52 to under 1.05, and Norn has not measured it. This is a concrete, cheap, high-value experiment.

### 12.7 Do not copy the mask-ROM model; copy the honesty about what is fixed

- **Evidence.** Taalas' respin story (2 metal layers, 2 months) is a *compilation* claim they have never demonstrated twice — the mid-size model slipped 9 months (§10.6). Norn's NVM approach has the opposite property: weights are **rewritable**, so no respin, but also no ROM-density advantage.
- **Cost.** None.
- **Risk.** Norn's differentiator (rewritable weights) is also its weakness (NVM cell is larger and slower than mask ROM). Stating this explicitly is better than letting a reader discover it.
- **First test.** One sentence in the architecture doc: *"Taalas pays 6.6 tr/param for immutability; Norn pays X tr/param for rewritability, and buys back model agility."* Quantify X or delete the claim.

### 12.8 Note the acquisition risk to the entire comparator

- **Evidence.** [FACT] AMD announced the acquisition 2026-08-06, closing Q4 2026 subject to regulatory approval. [ESTIMATED] Post-close, HC1/HC2 as standalone products will very likely be folded into Instinct ("*AMD plans to integrate the technology into its accelerator roadmap and develop system-level solutions with AMD Instinct GPUs*"), and the public demo/API may be withdrawn.
- **Cost.** None.
- **Risk.** Every Taalas number in Norn's documents becomes unverifiable if `api.taalas.com/metrics` and `chatjimmy.ai` go dark. **They should be snapshotted now**, with timestamps and hashes, into `04_EVIDENCE/`.
- **First test.** Archive `/metrics`, `/openapi.json`, `/health`, `/api/models`, the blog post, and the AMD release, today. This is a 10-minute action with a hard deadline attached.

### 12.9 Summary table

| # | Idea | Evidence | Cost | Risk | First test |
|---|---|---|---|---|---|
| 1 | Anchor Gate 3 to 12.5 mJ/token | 200 W ÷ 16,023 tok/s | 1 paragraph | 200 W unmeasured | Compare Norn model to 12.5 mJ/tok |
| 0 | Treat "chips ∝ concurrent users" as a design constraint | 12 replicas for 4.4 req/s | none | invalidates cost claims | State Norn's users-per-die at 50 tok/s each |
| 2 | Adopt their latency decomposition | metric names | 1 table | half-unimplemented | Fill predicted values, find dominant stage |
| 3 | Add prefill:decode ratio to Gate 2 | 1.6× measured | none | Norn inherits it | Require ≥4× or reframe product |
| 4 | Compete on latency, not cost/user | no batching, §10.5 | positioning | Gate 2 is batch-1 too | Compute $/concurrent user |
| 5 | Restate area as tr per weight+multiply | 6.6 tr/param | none | 1T1R vs ROM apples | Compare to 6.6 |
| 6 | Measure MXFP4 in the quant sweep | Taalas moved to MXFP4 | 1 sweep | may weaken 5.5-bit result | Add to 18-format matrix |
| 7 | State rewritability trade explicitly | mask ROM vs NVM | 1 sentence | exposes density gap | Quantify X tr/param |
| 8 | Snapshot the Taalas evidence now | AMD close Q4 2026 | 10 min | data loss | Archive 6 URLs + hashes |

---

## 13. Source list with HTTP status

All fetches 2026-11-21/22, single client, unauthenticated, GET only. Where a source required a browser User-Agent the note says so.

### 13.1 Primary — taalas.com (all HTTP 200)

| URL | Status | Used for |
|---|---|---|
| `https://taalas.com/` | 200 | AMD banner; *"turn any deep learning model into custom silicon quickly"* |
| `https://taalas.com/products/` | 200 | HC1 spec line: *"TSMC 6nm \| 815mm2 \| 53B Transistor 2.5 kW Server"*; 17k tok/s; methodology footnote |
| `https://taalas.com/mission-log/` | 200 | Confirms exactly **one** post exists (id 251) |
| `https://taalas.com/the-path-to-ubiquitous-ai/` | 200 | The full essay; 3/6-bit; sub-millisecond; 10×/20×; HC2; $30M/$200M; 24 people |
| `https://taalas.com/position/` | 200 | 8 roles, all Toronto |
| `https://taalas.com/position/software-engineer-inference-serving/` | 200 | vLLM, Punica, LoRA swapping, K8, Traefik |
| `https://taalas.com/position/software-engineer-system-software-linux-device-driver/` | 200 | Linux drivers, host comms/memory models, bring-up |
| `https://taalas.com/position/ml-model-developer/` | 200 | Note: slug is `ml-model-developer` but the **page title is "Machine Learning Engineer"** |
| `https://taalas.com/position/machine-learning-engineer/` | **404** | Confirms the slug is `ml-model-developer` |
| `https://taalas.com/position/digital-design-engineer/` | 200 | Verilog, synthesis, STA, DFT, PD, PCIe/USB/DDR |
| `https://taalas.com/position/digital-design-verification-engineer/` | 200 | UVM, formal, emulation, C/Python testbenches |
| `https://taalas.com/position/software-engineer-automation/` | 200 | Prometheus, Grafana, scopes, DAQs |
| `https://taalas.com/position/electronics-lab-technician/` | 200 | SMT rework, board bring-up |
| `https://taalas.com/position/it-system-administrator/` | 200 | Rack & stack, firewall, Azure/O365/GWS |
| `https://taalas.com/api-request-form/` | 200 | **"API Access Request – Closed"** |
| `https://taalas.com/privacy-policy/` | 200 | "do not use your prompts and outputs" |
| `https://taalas.com/terms-conditions/` | 200 | "Hardware Embodied Models"; "not fully tested" |
| `https://taalas.com/robots.txt` | 200 | `Disallow: /wp-admin/`; sitemaps at `/wp-sitemap.xml`, `/sitemap.xml` |
| `https://taalas.com/wp-sitemap.xml` | 200 | **Empty `<urlset>`** — generator produced zero URLs |
| `https://taalas.com/sitemap.xml` | 200 | Sitemapindex: `/sitemap-misc.xml` + page/post sitemaps |
| `https://taalas.com/sitemap-misc.xml` | 200 | Contains only `https://taalas.com/` |
| `https://taalas.com/sitemap.html` | 200 | Links to misc/post/page sitemaps |
| `https://taalas.com/wp-json/` | 200 | WP REST root; `rel=https://api.w.org/` |
| `https://taalas.com/wp-json/wp/v2/posts?per_page=100` | 200 | **One post only**, `id:251`, `date:2026-02-19T10:09:10` |
| `https://taalas.com/wp-json/wp/v2/pages?per_page=100` | 200 | 6 pages: home, products, mission-log, api-request-form, privacy, terms |
| `https://taalas.com/readme.html` | 200 | **Unremoved WordPress `readme.html`** — a stock-WP hygiene miss (no version leaked beyond the generic file) |

### 13.2 Primary — API (api.taalas.com)

| URL | Status | Used for |
|---|---|---|
| `https://api.taalas.com/` | 200 | *"Taalas LLM API"* landing |
| `https://api.taalas.com/docs` | 200 | Redoc page |
| `https://api.taalas.com/openapi.json` | 200 | **Full schema** — 8 paths, all request/response models |
| `https://api.taalas.com/health` | 200 | `{"hardware_name":"talos003_llama3","status":"healthy","queue_size":0}` |
| `https://api.taalas.com/metrics` | 200 | **542,848 bytes** of Prometheus exposition; the analytical backbone of this file |
| `https://api.taalas.com/v1/models` | **401** | `{"detail":"Unauthorized"}` |
| `https://api.taalas.com/models` | **401** | Same |
| `https://api.taalas.com/v1/completions` (GET) | **401** | Auth fires before method check |
| `https://api.taalas.com/queue` | **401** | **Not in OpenAPI** → proves the auth wall is a catch-all (§7.2) |

**Method note on `/metrics` (added after re-probing).** The endpoint is served through a load balancer, so **each GET returns a different replica's counters**. 40 consecutive scrapes yielded `jimmy-server-0` … `jimmy-server-11`, all with `service_name="taalas-llm-inference-server"`, `service_version="0.1.0"` and `hardware_name="talos003_llama3"`. Any single scrape therefore describes **one-twelfth of the deployment**. Two matched 300-second scrapes (2026-11-22) gave +1,580 and +1,317 requests, i.e. **4.4–5.3 req/s per replica**. This is recorded here because it invalidates any single-snapshot reading of the fleet, including the first version of this document.

### 13.3 Primary — demo and status

| URL | Status | Used for |
|---|---|---|
| `https://chatjimmy.ai/` | 200 | Next.js app, build `BCS4rrJXBs_vIkhan91dv` |
| `https://chatjimmy.ai/api/health` | 200 | Proxies the same `talos003_llama3` backend |
| `https://chatjimmy.ai/api/models` | 200 | One model: `llama3.1-8B`, `owned_by: "Taalas Inc."` |
| `https://status.taalas.com/` | 200 | SPA shell only (JS-gated) |
| `https://status.taalas.com/api/status-page/external` | 200 | Config + 4 monitors in 2 groups; zero incidents |
| `https://status.taalas.com/api/status-page/heartbeat/external` | 200 | Per-minute pings, ~56–73 ms with ~11.5-min spikes |

### 13.4 Primary — AMD

| URL | Status | Used for |
|---|---|---|
| `https://newsroom.amd.com/news/amd-acquires-taalas-ai-inference/` | 200 | **Acquisition announcement, 2026-08-06**; quotes from Boppana and Bajic; "Founded in 2023 … Toronto" |

### 13.5 Secondary (browser UA required for several)

| URL | Status | Used for |
|---|---|---|
| `https://nextplatform.com/compute/2026/02/19/taalas-etches-ai-models-onto-transistors-to-rocket-boost-inference/4092140` | 200 | **The best technical source.** Kharya and Bajic on mask ROM + SRAM recall fabric; one-transistor multiply; 2 metal layers; 200 W/card; 2.5 kW server; 10 cards; PCIe pipeline parallelism; 20B HC2; 14 patents; founders' bios |
| `https://www.nextplatform.com/2026/02/19/taalas-etches-ai-models-into-silicon/` | **404** | Wrong slug guess; real slug is the `/compute/...` path above |
| `https://theregister.com/systems/2026/08/06/amd-acquires-ai-chip-startup-taalas-to-boost-inference-performance-by-etching-models-into-silicon/5284344` | 200 | "48x faster than Nvidia's GPUs and 8.5x faster than Cerebras"; two-region description; 50 chips for 1T; deal expected Q4 |
| `https://www.theregister.com/2026/02/19/taalas_ai_chip/` | **404** | Guessed slug |
| `https://siliconangle.com/2026/02/19/taalas-raises-169m-funding-develop-model-specific-ai-chips/` | 200 | "$169 million"; "73 times more than H200"; "only customizing two of the more than 100 layers"; **"mask ROM recall fabric module can store four bits"**; "single transistor" |
| `https://www.datacenterdynamics.com/en/news/ai-chip-startup-taalas-raises-169m-unveils-hc1-processor-optimized-for-llama-31-8b/` | 200 | "$219m"; "founded in August 2023"; Kharya quote in full; "second chip, HC2, … 20 billion parameters" |
| `https://www.eetimes.com/taalas-specializes-to-extremes-for-extraordinary-token-speed/` | **403** | **Access Denied (Akamai).** Content not retrieved. Cited secondhand only via `95_TAALAS_EXTERNAL_CALIBRATION.md` (which reports EE Times observed 15,000+ tok/s via the chatbot and a ~858 mm² reticle note). **Treat all EE Times-derived figures as unverified in this file.** |
| `https://www.anuragk.com/blog/posts/Taalas.html` | 200 | Best independent explainer; the "generic grid of logic gates / top two masks" hypothesis; SRAM for KV + LoRA; "magic multiplier" framing. **Author is a software engineer, not a silicon engineer — label accordingly.** |
| `https://news.ycombinator.com/item?id=47086181` | 200 | 847 points, 455 comments. Launch thread. Top comment (dust42) gives the 880 mm² / 200 W / 15k tok/s summary; vessenes on speculative decoding and Pareto curves; scepticism on the 2-month claim |
| `https://news.ycombinator.com/item?id=47103661` | 200 | 429 points, 256 comments, on the Anurag blog. **Best technical comment** (thesz): transistor-budget arithmetic, 6.5 tr/coefficient, block-quantisation hypothesis; kop316 (PhD on gate arrays): structured-ASIC reading; fho: sub-threshold operation hypothesis for the "single-transistor 4-bit multiply" |

### 13.6 Search-derived context (not fetched directly)

| Claim | Source of the claim |
|---|---|
| $169M round, total $219M, Quiet Capital + Fidelity + Pierre Lamond | Reuters headline + SiliconANGLE + DCD + Tracxn (via search results); SiliconANGLE fetched and quoted |
| "founded 2023, Toronto" | AMD release (fetched) |
| Deal expected to close Q4 2026 | Register (fetched) |
| HC2 = 20B params | DCD, Next Platform, Register (all fetched) |

### 13.7 Failed / unavailable, logged

| URL | Status | Consequence |
|---|---|---|
| `https://www.eetimes.com/taalas-specializes-to-extremes-for-extraordinary-token-speed/` | **403** | EE Times' independent observation (15k+ tok/s through the chatbot, reticle-fit analysis) could not be verified first-hand. Everything attributed to EE Times in this file is secondhand. |
| `https://www.nextplatform.com/2026/02/19/taalas-etches-ai-models-into-silicon/` | **404** | Slug guess; superseded by the working `/compute/` URL |
| `https://www.theregister.com/2026/02/19/taalas_ai_chip/` | **404** | Slug guess; the August AMD piece was used instead |
| `https://taalas.com/position/machine-learning-engineer/` | **404** | Real slug is `ml-model-developer` |
| `https://taalas.com/wp-sitemap.xml` | 200 but **empty** | The sitemap plugin generated an empty urlset; site discovery had to go through `/sitemap.xml` and the WP REST API |
| `https://taalas.com/readme.html` | 200 | Not a failure — but it is an **unremoved WordPress installer readme** on a production site, worth flagging |
| `https://api.taalas.com/v1/models`, `/models`, `/v1/completions`, `/queue` | **401** | Auth wall. `/queue` is not in the schema → 401 is not evidence of existence |
| `https://status.taalas.com/status/external` | not fetched | The working path is `/api/status-page/external`; `/status/external` is a UI route behind the SPA |

---

## Appendix A — Answers to the 20 questions, in one place

| # | Question | Answer | Where |
|---|---|---|---|
| 1 | Product structure | HC1 demonstrator (Llama 3.1 8B only) → HC1 + mid-size reasoning LLM (promised, absent) → HC2 20B FP4 (promised, absent). Sold as hosted API + chatbot + bespoke silicon service. | §3 |
| 2 | How parameters are placed in hardware | Mask ROM, programmed at tape-out, via a **two-metal-layer** change on a fixed base die. ~6.6 tr/param. | §5.2 |
| 3 | Physical chip architecture | 815 mm² TSMC N6, 53e9 tr, reticle-limit, two regions (mask ROM + SRAM), PCIe card ~200 W, 10/server, air-cooled, no DRAM/HBM. | §5.3 |
| 4 | How one token is computed | Activation streams through 32 fixed weight arrays; matvec in the ROM array; attention against SRAM KV; ~62 µs/token. | §5.4 |
| 5 | Hardware ops | matvec (ROM), KV read/write (SRAM), LoRA application (SRAM). Norm/RoPE/softmax placement undisclosed. | §5.5 |
| 6 | Software ops | Quantisation (3/6-bit), model→hardware compilation, mask generation, PD; then host-side tokenise/template/sample. | §5.5, §6 |
| 7 | Memory organisation | Immutable mask ROM (weights) + volatile SRAM (KV, adapters, activations). **No external memory at all.** SRAM size undisclosed. | §5.6 |
| 8 | Request processing | FastAPI → auth → pre-enqueue → single hardware queue → worker process → device → output queue → SSE. | §5.7 |
| 9 | Context / KV cache | KV in SRAM; "configurable context window"; **no published limit**; no metric ever exceeded 8,192 prefill tokens; no paged attention, no prefix cache. | §5.8 |
| 10 | CPU↔accelerator | PCIe + Linux kernel driver + DMA + a host "memory model" still being defined. ~130 MB/s of actual traffic. | §5.9 |
| 11 | Interfaces | PCIe (gen unknown), 10 cards/server, PCIe pipeline parallelism for scale-out, Ethernet for cluster, HTTPS/JSON/SSE to clients. | §5.10 |
| 12 | Software stack | Python 3.12 / FastAPI / uvicorn / pydantic / Prometheus / OpenTelemetry 1.45.1 / K8s / Next.js / Uptime Kuma. vLLM+Punica+Traefik are **intent only**. | §6 |
| 13 | Driver technologies | Linux char driver, kernel-level debug, DMA, IOMMU/page tables implied, bespoke device API. CUDA only for the toolchain. | §5.9, §8.1 |
| 14 | Multi-user management | **None shipped.** Single queue, batch 1, one model, no adapter selector in the API. LoRA swapping is a hiring goal. | §6.4 |
| 15 | API mechanics | 8 paths, bearer auth, catch-all 401, pydantic 422, three inference entry points (`/generate`, `/v1/completions`, `/v1/chat/completions`). | §7 |
| 16 | Public API capabilities | Chat + completions + native generate (topk≤8, streaming, ignore_eos), reasoning fields (non-functional), tool-calling schema, vision schema (dead), bug report, health, metrics. Access **closed**. | §7.3–7.4 |
| 17 | Monitoring | Prometheus + OTel + Uptime Kuma; per-stage latency decomposition; **half the metrics are dead**; `/metrics` and `/health` unauthenticated. | §9 |
| 18 | Infra from jobs | Multi-node K8s + L7 LB, own rack/DC, automated OS deploy + BMC, Prometheus/Grafana, lab automation, one-person IT/security. Unit of deployment = server. | §9.4 |
| 19 | RTL/DV/synth/STA/DFT/PD/bring-up | Verilog/VHDL, UVM + C/Python benches, formal ("potentially") + emulation, synthesis, STA, area/power, lint, DFT (via "DFT engineers"), PD (via "PD engineers"), board design, bring-up, PCIe/USB/DDR "desirable". All **intent/hiring**, no shipping evidence. | §8 |
| 20 | Limits of public info | No die photo, no bit cell, no SRAM size, no context limit, no quality benchmarks, no power measurement, no $/token, no compiler docs, no second model. | §10, §11.2 |

## Appendix B — How to re-verify this file in 10 minutes

```bash
# 1. Claims (all public, no auth)
curl -s https://api.taalas.com/health
curl -s https://api.taalas.com/openapi.json | jq '.info, (.paths|keys)'
curl -s https://api.taalas.com/metrics | grep -E '^llm_(decode|prefill)_rate_tokens_per_second_(sum|count)'
curl -s https://chatjimmy.ai/api/models
curl -s https://chatjimmy.ai/api/health

# 2. Mean decode rate (the 16k number)
curl -s https://api.taalas.com/metrics \
 | awk '/^llm_decode_rate_tokens_per_second_sum\{route="\/generate",stream="1"\}/{s=$2}
        /^llm_decode_rate_tokens_per_second_count\{route="\/generate",stream="1"\}/{c=$2}
        END{printf "%.0f tok/s over %.0f requests\n", s/c, c}'

# 3. Prove the auth wall is a catch-all (any nonsense path → 401)
curl -s -o /dev/null -w '%{http_code}\n' https://api.taalas.com/this-path-does-not-exist

# 4. Enumerate replicas (each GET hits a different one)
for i in $(seq 1 20); do curl -s https://api.taalas.com/metrics \
  | grep -m1 '^target_info' | grep -o 'pod="[^"]*"'; done | sort -u

# 5. Deal status
curl -s https://taalas.com/ | grep -o 'AMD announces[^<]*'
curl -s https://taalas.com/api-request-form/ | grep -o 'API Access Request[^<]*'
```

If step 3 returns **401** for a nonsense path, then every 401 in this dossier means "auth wall", not "endpoint exists" — which is the methodological point of §7.2.

---

*End of AGENT_1_TAALAS_COMPANY.md. Companion files: `AGENT_2_TAALAS_PATENTS.md` (patent-level mechanism, bit-cell and area analysis), `AGENT_3_GITHUB_RTL.md` (open RTL/tooling landscape), `AGENT_4_INDUSTRY_MARKET.md` (competitors, component economics).*
