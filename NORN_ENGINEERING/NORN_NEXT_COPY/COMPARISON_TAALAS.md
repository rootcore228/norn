# Norn vs Taalas

A comparison that is useful, which means it must state where Taalas is far ahead
and where its design does not fit a consumer product. Sourced from
`../NORN_RESEARCH/AGENT_1_TAALAS_COMPANY.md` (company, product, API),
`AGENT_2_TAALAS_PATENTS.md` (mechanism), `AGENT_3_GITHUB_RTL.md` (open
reimplementations) and `AGENT_4_INDUSTRY_MARKET.md` (economics).

---

## 1. What Taalas actually built

| | HC1 | source |
|---|---|---|
| process / die | TSMC N6, **815 mm²**, 53e9 transistors | `[FACT]` taalas.com/products |
| model | **Llama-3.1-8B only**, hardwired | `[FACT]` |
| precision | custom **3-bit base, 3/6-bit mix**, quality loss admitted | `[FACT]` |
| memory | mask-ROM "recall fabric" + SRAM "recall fabric"; **no DRAM, no HBM** | `[FACT]` |
| card | PCIe, **~200–250 W** | `[FACT]`, two sources disagree 20% |
| decode | **~16–17k tok/s single user** | `[FACT]` claim; **corroborated at 16,041 by their own `/metrics`** |
| prefill | **25,728 tok/s** → ratio **1.60×** | `[MEASURED]` by me, 2026-11-22 |
| batching | **none** (queue depth 1, one worker) | `[FACT]` from metrics |
| context | "configurable", **no published limit**; no request in 365k exceeded 8k prefill | `[ESTIMATED]` from histogram |
| model change | **2 metal masks, ~2 months** | `[FACT]` claim, never demonstrated twice |
| multi-tenancy | LoRA adapters in SRAM, but **no API field selects one** | `[FACT]` |
| status | acquired by AMD (announced 2026-08-06, ~$2.9 B per AMD's 10-Q) | `[FACT]` |

**The one number I verified myself rather than trusting the agent:** decoding
16,041 tok/s and prefill 25,728 tok/s, computed from
`llm_*_rate_tokens_per_second_sum ÷ _count` on the public `/metrics` endpoint,
scraped three times. The 1.60× ratio is the most architecturally informative fact
in the whole corpus and it is not stated anywhere by Taalas.

## 2. Side-by-side

| dimension | Taalas HC1 | Norn 0.1 | who is ahead |
|---|---|---|---|
| model support | **one model, frozen at fab** | any model that fits | **Norn** |
| precision | 3-bit base + 6-bit outliers, quality loss admitted | **5-bit codebook**, measured to pass PPL 1.05 | **Norn** (measured) |
| energy/byte of weights | ~**4.9 pJ/B** | 120–350 pJ/B (LPDDR5X) | **Taalas, 24–71×** |
| decode tok/s | ~16,000 | ~126 (1.5B), ~47 (8B) | **Taalas: 127× on 1.5B, 341× on 8B** |
| power | 200–250 W/card | 6.6–21 W | **Norn, ~10–30×** |
| silicon | 815 mm² N6, shipped | **none** | **Taalas, everything** |
| context | unpublished, likely low thousands | 32k specified, int8 KV costed | **Norn** (on paper) |
| deployment | 2.5 kW server, 10 cards | a $350 PCIe card | **Norn** (target) |
| multi-user | none shipped; chips ∝ users | same structural issue | tie |
| prefill | 1.6× decode | same, unless wide mode built | tie |
| verification evidence | none public | **bit-exact + formal + mutation, all reproducible** | **Norn** |
| claimed vs measured | three different multipliers (10×/48×/73×) for one launch | every number has a formula or a script | **Norn** |

## 3. Where Taalas is decisively better, and it matters

**Energy per byte, by 24–71×.** This is not a detail; it is the whole reason
hardwiring exists. Taalas' weights never move, so a token costs ~14.7 mJ for an
8B model at 16k tok/s. Norn's must cross a DRAM bus, so the same model costs
0.63 J/token at 47 tok/s. **Taalas is ~43× more energy-efficient per token, and no
amount of clever datapath closes that gap** — it is a property of the memory
technology, not the arithmetic.

`[HYPOTHESIS]` This is why a consumer card cannot beat Taalas on efficiency and
should not try. Norn competes on price, power at a *fixed modest speed*, and model
agility — not on tokens per joule.

## 4. Where Taalas' design does not fit a consumer card

**1. A model change costs a mask set.** `[FACT]` two metal layers, ~2 months,
est. $0.3–2 M. For a B2C product shipping to users who install a card in their own
PC, that is not a support process — it is a new product. Taalas' own CEO concedes
the assumption: *"the customer is willing to commit to this for a year."*

**2. No batching means chips ∝ concurrent users.** `[FACT]` queue depth 1, one
hardware worker. `[ESTIMATED]` Taalas ran ~12 replicas for ~4.4 req/s, i.e.
roughly one chip per concurrent user. A consumer card serving one household is
fine with that; a service is not.

**3. 200–250 W and a 2.5 kW server** is the opposite of a consumer PCIe slot.
Norn's 1.5B target is 6.6 W.

**4. 815 mm² at N6** is a reticle-limit die with reticle-limit yield economics.
Fine at $10k+ server pricing; impossible at $350 retail.

## 5. Where the open reimplementations stand (and why it matters to Norn)

`../NORN_RESEARCH/AGENT_3_GITHUB_RTL.md` audited all of them. The conclusion that
shaped Norn's design:

| repo | is it real? | what Norn took |
|---|---|---|
| `TraftG/msa-simulator` (MIT) | **yes** — 22/22 tests pass, independently reimplemented to ≤2e-06 | the *idea*, and the confirmation that the math is simple |
| `manageryzy/OpenTaalas` (WTFPL) | **partly** — 2,977 lines of real HLS, but **no softmax** (`grep -c exp` = 0), RoPE is a stub, placeholder GDS, no CI | nothing (reimplemented instead) |
| `docluka77/taalas-hc1-hc2-asic` (MIT) | **RTL yes, numbers no** — the 16,850 tok/s figure comes from a retro-fitted constant `1298.245614`; "200/200 mutants killed" is a 121-line script with **zero subprocess calls**; the "Llama-8B ROM" is `torch.randn` | nothing, but its M02 MAC array is a good reference |
| `liuyaohao1030/taalas` (no licence) | **yes, and honest** — measured on real Vivado PnR: shared-LUT saves **−29.4% LUT / −13.9% power**, not 14× | **the number that set expectations** |

**The single most important external finding** `[FACT]`: the measured gap between
"14× fewer multipliers" and "1.16× less power" is the select network, which no MSA
simulator models. That is why `RISKS.md` R1 (index bandwidth) is ranked
existential, and why this project measures multiplier counts from synthesis
instead of quoting the formula.

## 6. What Norn took from the patents (and what it did not)

| mechanism | patent | taken? | why |
|---|---|---|---|
| multiply-select-add via `2^B` shared products | F1/F2 | **yes, the principle** | it is the only way to remove the multiply from the weight path |
| connectivity mesh / metal-programmed values | F1 | **no** | mask-time; incompatible with a rewritable card; also the highest patent risk |
| address-stored indices + mux | F2 | **yes, this shape** | works with ordinary memory; **but F2's method claim is the main legal exposure** (`RISKS.md` R13) |
| via-programmed 1T ROM | F4 | no | mask-programmed |
| multibit analog ROM + denoiser | F3/F7 | no | analog path rejected (`ARCHITECTURE.md` §7) |
| hardwired core + fine-tuning portion | F6 | no | Norn has one rewritable store (`RISKS.md` R12) |
| codebook pointers in registers | F9 | **partly** — codebook is per-tile registers | cheap re-quantisation (`RISKS.md` R14) |
| per-group scales | **not in any patent** | **yes — Norn's own** | measured +7 dB vs single-scale at the same bit rate |

**The last row is the only genuinely novel element in Norn**, and it is labelled
`[HYPOTHESIS]` as an architecture choice until PPL confirmation on a 3B model.

## 7. The honest summary

Taalas proved the hard thing: that a hardwired model can run at 16k tok/s at
reticle scale, and their own telemetry corroborates it. They proved it so well
that AMD is buying the company.

They did **not** prove it is a consumer product. The energy win requires
immutability; immutability requires a mask respin per model; and model churn makes
that uneconomic at retail volume — a point three independent engineers made
publicly and their CEO conceded.

**Norn is the same datapath principle applied where immutability is not
available.** That costs 24–71× in energy per byte and yields a card that changes
models. Whether anyone wants that is `OPEN_QUESTIONS.md` Q1, and it is the only
question that matters.
