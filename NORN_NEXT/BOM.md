# Norn — BOM and Cost Model

**All prices are 2026, sourced and dated, and every one is a range.** Component
prices moved violently in 2026 (DRAM +93–98% QoQ in 1Q26), so a single number
would be misleading. Sources are in `../NORN_RESEARCH/AGENT_4_INDUSTRY_MARKET.md`
§7 and §14, where each has a URL and a date.

**Nothing here is a quote.** No supplier has been contacted. Treat this as a
model for deciding what to build, not for pricing a product.

---

## 1. Recommended first product — 1.5–3B card, 32k context, ≤12 W

| # | line | low | expected | high | basis |
|---|---|---|---|---|---|
| 1 | main ASIC (28 nm, ~60 mm², incl. yield) | $30 | **$45** | $65 | `[ESTIMATED]` §3 |
| 2 | LPDDR5X, 2 GB (128-bit) | $12 | **$23** | $40 | `[FACT]` $6–20/GB |
| 3 | PCB, 10-layer, ~43 in² | $18 | **$26** | $39 | `[FACT]` $0.35–0.50/in² @1k |
| 4 | VRM (75 W class) | $7 | **$9** | $12 | `[ESTIMATED]` |
| 5 | cooling (passive or 40 mm blower) | $8 | **$11** | $15 | `[ESTIMATED]`, 6.6 W |
| 6 | bracket, connector, passives | $3 | **$5** | $7 | `[ESTIMATED]` |
| 7 | assembly + test | $8 | **$8** | $15 | `[ESTIMATED]` @1k |
| | **subtotal** | $86 | **$127** | $188 | |
| | ÷ 0.93 (yield fallout) | $92 | **$137** | $202 | |
| | **BOM** | **$92** | **$137** | **$202** | |
| | retail @2.5× | $230 | **$342** | $505 | channel + support + warranty |
| | retail @3.5× | $322 | **$479** | $707 | |

**Dominant cost: the ASIC at 1.5B, DRAM at 3B.** Below ~3B the silicon dominates
and memory is a rounding error — which is the entire economic argument for
starting small (see `RESEARCH_DECISIONS.md` D6).

## 2. Alternative scenarios (expected column only)

| product | ASIC | DRAM | PCB+VRM+cool | BOM | retail 2.5–3.5× | tok/s | W |
|---|---|---|---|---|---|---|---|
| **1.5B, 128-bit** | $45 | $23 | $59 | **$137** | **$342–479** | 126 | 6.6 |
| 3B, 128-bit | $55 | $35 | $62 | **$163** | $408–571 | 63 | 9.9 |
| 3B, 256-bit | $55 | $70 | $68 | **$208** | $520–728 | 126 | 9.9 |
| 8B, 256-bit | $110 | $69 | $74 | **$272** | $680–952 | 47 | 21 |
| 14B, 256-bit | $150 | $127 | $79 | **$381** | $953–1,334 | 27 | 34 |
| 30B, 2×256-bit | $240 | $265 | $84 | **$645** | $1,613–2,258 | 25 | 67 |
| 70B, GDDR7-256 | $600 | $598 | $102 | **$1,419** | $3,548–4,967 | 13 | 77+ |
| 100B (multi-die) | $900 | $851 | $121 | **$2,035** | $5,088–7,123 | 20 | 107+ |

Cross-check against `PERFORMANCE_MODEL.md` §5: the 70B row at 13 tok/s and the
30B row at 25 tok/s are consistent with the bandwidth model, and the 8B row at
47 tok/s matches the 256-bit LPDDR5X ceiling.

## 3. Where the ASIC numbers come from

`[ESTIMATED]` from `../NORN_RESEARCH/AGENT_4_INDUSTRY_MARKET.md` §7.3:

```
28 nm wafer            $2,550–3,450       (Silicon Analysts, 2026-08)
28 nm mask set         $0.8–1.5 M         (semiconhub: $1.365 M / 45 masks)
dies per 300 mm wafer  π·150² / die_mm² × yield
   for 60 mm²:         1178 × 0.93 ≈ 1096 good die
   cost/die            3,000 / 1096 ≈ $2.7   silicon only
   + package + test    ≈ $8–15
   + mask amortisation $1.2 M / 100k units ≈ $12
   => $23–30 at 100k units
   => +$108 at 10k units (mask dominates: $122/die)
```

**The mask amortisation is the swing factor, not the silicon.** Silicon is $2.7
per die at 60 mm². The mask set is $1.2 M, which is **$12/die at 100k units and
$120/die at 10k units** — a 10× difference in BOM for the same design. That is why
the first product must sell in five figures, and why a *smaller* die matters more
than a cheaper process: a 30 mm² die halves the silicon cost that is already
negligible, while volume divides the mask cost that actually dominates.

`[ESTIMATED]` A 1.5B at 5 bits needs 0.98 GB of weights, which does **not** need
to be on-die: the die only holds the MSA tiles, the vector unit, the LPDDR PHY and
PCIe. ~60 mm² at 28 nm is a plausible estimate for that, and it is a *guess*, not
a synthesis result — no synthesis at a PDK has been run (`RISKS.md` R6).

## 4. Prototype cost (before any ASIC)

This is the money actually required next, and it is small.

| item | cost | purpose |
|---|---|---|
| ALINX AX7A200B (XC7A200T, PCIe Gen2 x4) | **$389** | main prototype board |
| USB-JTAG cable | $25 | programming |
| 12 V PSU + ATX breakout | $40 | power |
| shunt resistor + INA219 or similar | $15 | **energy measurement** |
| Digilent Genesys 2 (only if Artix saturates) | $1,244 | larger fabric |
| **minimum to start** | **$469** | |
| **with fallback board** | **$1,713** | |

Vivado: free "Basic" tier covers all 7-series as of 2026.1
(`[FACT]` AMD licensing FAQ). **Do not plan on Alveo or Versal** — both left the
free tier (`RISKS.md`, `FPGA_ROADMAP.md` §0).

## 5. What is deliberately absent

- **No 100B single-card BOM**, because that product fails four constraints
  (`RESEARCH_DECISIONS.md` D7). The row above is multi-die and included only to
  show the number.
- **No mask ROM option.** If D3 flipped to mask ROM, the weight store leaves the
  DRAM line and joins the mask-set line: better at volume, catastrophic at low
  volume, and impossible to change after tape-out.
- **No NRE estimate for the compiler.** The model→schedule compiler is the
  largest unbuilt software component and is not costed anywhere.
- **No certification costs** (EMC, safety, PCI-SIG). These are real and are
  $20–100k for a shipping card; they are excluded because no card exists.

## 6. The one number to remember

**$137 BOM, $342–479 retail, 126 tok/s, 6.6 W, for a 1.5B model at 32k.**

If that product cannot be sold, the correct conclusion is not "build a bigger
card" — it is that this architecture has no consumer market, and the silicon
should be sold as IP instead. `OPEN_QUESTIONS.md` Q1 is the experiment that
decides it, and it costs $500.
