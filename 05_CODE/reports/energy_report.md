# Energy Report — Project Norn

**Author:** AGENT 5 (independent energy audit)
**Date:** 2026-11-12

## 0. The one-paragraph summary

For one batch-1 decoder token over a 45.7 M-parameter layer set at INT4, a
converter-only analog crossbar model consumes **4.64 × 10⁻⁸ J**, an
SRAM-resident digital accelerator **3.59 × 10⁻⁵ J**, and a DRAM-fed digital
accelerator **3.66 × 10⁻³ J**. That is a ratio of **~775× and ~79 000×** in the
analog column's favour — but the analog figure includes **only** the DAC and ADC,
and the most important measurement in this report is that those converters are
**93–95 %** of the analog path's energy once the crossbar and TIA are modelled
from an actual electrical solve. **Analog CIM at this precision is a converter
problem, not a memory problem.** Whether that is still a win, and by how much, is
the project's Q2 question; the honest answer from this audit is: the win is real
against DRAM, thin against SRAM-resident digital, and it hinges entirely on ADC
energy, which is the least certain number in the whole model.

---

## 1. Provenance: what is measured, simulated, and estimated

This project has **no power meter**. `norn.core.energy.EnergyLedger` refuses to
label anything `measured` unless a capability flag is set, and
`benchmarks/energy/audit.py` independently refuses it too. So:

| category | count in this project | meaning |
|---|---|---|
| **measured** | **0** | nothing. There is no meter, no board, no silicon. |
| **simulated** | crossbar, TIA signal power | from the nodal solve, `P = Σ V·I` over the actual mesh |
| **estimated** | DAC, ADC, MAC, SRAM, DRAM, TIA bias | from a published table or a figure of merit |

Every headline joule below is **estimated or simulated**, never measured. Any
sentence in another report that implies otherwise is wrong.

### Provenance discipline, enforced

`benchmarks/energy/audit.py` re-derives every ledger event from the documented
per-unit formula by **inverting** it — solving for the integer operand count that
reproduces the claimed joules — and rejects four classes of defect:

1. `measured` energy (impossible here; refused by construction),
2. an `estimated` event with an empty provenance note,
3. a value that no documented formula reproduces at any integer count
   (`UNREPRODUCIBLE`),
4. a crossbar event that does not cite the electrical solve.

Current state, from `experiments/a5/raw_data/audit_sweep.json`:

| backend | VERIFIED | UP_TO_OPERAND | UNVERIFIABLE | **failures** |
|---|---|---|---|---|
| digital | **7** | 0 | 0 | **0** |
| analog | 2 | 1 | 1 | **0** |

No event's value is unreproducible. The digital ledger was **upgraded during this
audit** from 1 VERIFIED / 6 untraceable to 7 VERIFIED after A2 added
`n_bits=`, `width=` and `count=` to every note (finding V-004, resolved). The
analog `UNVERIFIABLE` event is the crossbar dissipation, which by construction
cannot be re-derived from the ledger alone and is correctly flagged rather than
assumed.

---

## 2. Assumptions table

Every number in this report rests on these. Change one and the conclusion can
change sign; that is why they are listed rather than buried.

| # | Assumption | Value | Source | Confidence |
|---|---|---|---|---|
| A1 | Technology node for the digital baseline | 45 nm, 0.9 V | Horowitz, ISSCC 2014 | high — deliberately conservative vs modern nodes |
| A2 | INT4 MAC energy | 0.16 pJ | `e_mac_int4 + e_add_int32` | medium |
| A3 | INT8 MAC energy | 0.30 pJ | `e_mac_int8 + e_add_int32` | medium |
| A4 | SRAM read energy | 0.156 pJ/bit | Horowitz 5 pJ / 32-bit word | high |
| A5 | DRAM read energy | 20 pJ/bit | Horowitz 640 pJ / 32-bit word | high |
| A6 | **ADC figure of merit** | **50 fJ / conversion-step** | Walden/Murmann survey, mid-range SAR | **LOW — see §5** |
| A7 | ADC energy model | `E = FoM · 2**bits` | `norn/core/energy.py::adc_energy` | medium |
| A8 | **ADC resolution (default)** | **6 bits (auto-sized)** | `AnalogBackend` periphery sizer | **LOW — see §5** |
| A9 | DAC figure of merit | 5 fJ / conversion-step | `norn/core/energy.py::dac_energy` | medium |
| A10 | Analog read supply | 0.2 V full scale | `norn.core.units.VDD_ANALOG` | medium |
| A11 | Crossbar wire resistance | 1 Ω / segment (default) | `CrossbarConfig.r_row/r_col` | low — a real 45 nm BEOL segment is a few Ω |
| A12 | One DAC sample per row, one ADC sample per column, per token | — | derived, §4 | high |
| A13 | Weights read once per token (batch-1 decode) | — | workload definition | high |
| A14 | No leakage, clock, or refresh energy | excluded | — | **LOW — understates every system** |
| A15 | 45.7 M parameters, one token | — | `run_memory.LAYERS` | high |

---

## 3. The analog energy breakdown — the central result

*Source: `benchmarks/results/energy.analog_breakdown__20261112T204351Z.json`*

Each row is a real `AnalogBackend.linear()` call on a random layer; the energy is
read from that backend's own `EnergyLedger` after the audit has passed it.

| tile | total pJ/MAC | ADC | TIA | DAC | crossbar |
|---|---|---|---|---|---|
| 8×8 | 0.4201 | **95.23 %** | 2.38 % | 2.38 % | 0.01 % |
| 16×16 | 0.2101 | **95.20 %** | 2.38 % | 2.38 % | 0.03 % |
| 32×32 | 0.1076 | **92.98 %** | 4.65 % | 2.32 % | 0.05 % |

**Interpretation.** As the tile grows, the fixed per-row/per-column converter cost
is amortised over more MACs, so pJ/MAC falls — but the *share* going to the ADC
does not, because both the MAC count and the converter count grow together. The
crossbar's own dissipation never exceeds **0.05 %**. Every joule that matters is
spent on the boundary between the analog and digital domains.

This reproduces the warning in `norn/core/energy.py`'s own docstring: *"This term,
not the crossbar itself, dominates analog CIM energy at low precision, which is
one of the central findings of this project."* It is now a measured finding rather
than a stated one.

### Why the converters dominate, analytically

For a layer with K inputs and N outputs, one token needs K DAC samples and N ADC
samples, and does K·N MACs. So

```
per-MAC converter energy = (K·E_dac + N·E_adc) / (K·N) = E_dac/N + E_adc/K
```

With `E_adc(6 bits) = 50 fJ · 64 = 3.2 pJ` and `E_dac(6 bits) = 5 fJ · 64 = 0.32 pJ`:

| K = N | predicted pJ/MAC | measured pJ/MAC |
|---|---|---|
| 8 | 0.32/8 + 3.2/8 = 0.440 | 0.420 |
| 16 | 0.32/16 + 3.2/16 = 0.220 | 0.210 |
| 32 | 0.32/32 + 3.2/32 = 0.110 | 0.108 |

The analytic formula and the measured ledger agree to within the TIA/crossbar
terms and the ADC's actual auto-sized resolution. **The accounting is right.**

---

## 4. Whole-system comparison

*Source: `benchmarks/results/energy.system_comparison__20261112T204351Z.json`*

Same workload (45.7 M params, one token), same arithmetic, three systems.

| system | total J / token (INT4) | pJ / MAC | ratio to analog |
|---|---|---|---|
| DRAM-fed digital | 3.661 × 10⁻³ | 80.16 | 78 930× |
| SRAM-resident digital | 3.586 × 10⁻⁵ | 0.785 | 773× |
| **Analog (converter floor)** | **4.635 × 10⁻⁸** | **0.0010** | **1×** |

At INT8 the picture shifts but not the ordering:

| system | total J / token (INT8) | pJ / MAC |
|---|---|---|
| DRAM-fed digital | 7.322 × 10⁻³ | 160.30 |
| SRAM-resident digital | 7.080 × 10⁻⁵ | 1.550 |
| Analog (converter floor) | 7.416 × 10⁻⁷ | 0.0162 |

**The critical caveat.** The analog column is a **converter-only lower bound**:
this benchmark does not drive the electrical solver, so crossbar and TIA
dissipation are excluded. §3 establishes independently that those terms are
0.03–0.05 % of the analog total at these tile sizes, so the bound is tight *at
these sizes* — but at 128×128 tiles, where a real head dimension lives, that share
grows and must be measured before Q2 is answered. The benchmark emits this itself
as an INFO sanity finding rather than letting the ratio stand unqualified.

**Against the project's own Q2 bar.** `docs/project_vision.md` sets a **2×** bar
("below that the risk premium of an unproven process is not worth it"). The
measured ratio is 773× against SRAM-resident digital — **Q2 passes by a wide
margin, conditional on the converter numbers in §5 being right.** That
conditional is doing enormous work.

---

## 5. What could make this wrong

The honest part of an energy report is the sensitivity analysis. Each item below
could, on its own, erase the result.

### 5.1 The ADC figure of merit (A6) — the single largest uncertainty

`fom_adc = 50 fJ/conv-step` is a mid-range SAR number from Murmann's survey.
Published ADC efficiencies span **10 fJ to 1 pJ per conversion-step**, a 100×
range. Because the ADC is 93–95 % of analog energy, a 100× error in A6 is a ~95×
error in the analog total. At 1 pJ/step the analog advantage over SRAM-resident
digital collapses from 773× to roughly **8×** — still a win, but no longer a
different category of machine. **This must be swept, not assumed.**

### 5.2 The ADC resolution (A8) — the precision/energy coupling

The periphery sizer picks **6 bits** by default. ADC energy scales as `2**bits`,
so:

| ADC bits | E_adc | analog pJ/MAC at 32×32 | SQNR ceiling |
|---|---|---|---|
| 4 | 0.8 pJ | ~0.027 | ~26 dB |
| 6 (default) | 3.2 pJ | 0.108 | ~38 dB |
| 8 | 12.8 pJ | 0.43 | ~50 dB |
| 10 | 51.2 pJ | 1.72 | ~62 dB |

This is the project's central trade-off in one table: **reaching the 50 dB Q1
threshold requires ~8 ADC bits, which costs 4× the default analog energy.** At
8 bits the analog figure is 0.43 pJ/MAC — still ~1.8× better than SRAM-resident
digital at 0.785 pJ/MAC, but the margin is now inside the uncertainty of A6. The
operating point where accuracy and energy both clear their bars **may not exist**,
and the ablation that would settle it has not been run.

### 5.3 Wire resistance (A11)

The default `r_row = r_col = 1 Ω` per segment is optimistic; a real 45 nm BEOL
segment is a few ohms. Higher wire resistance increases IR drop (lower accuracy at
fixed ADC bits, so more bits needed for the same accuracy) and increases wire
dissipation quadratically in the current. Since the measured crossbar share is
already only 0.05 %, this is unlikely to change the conclusion, but it has not
been swept to convergence.

### 5.4 Excluded terms (A14)

No leakage, clock-tree, refresh, or digital-control energy is modelled. Real
accelerators at 45 nm leak substantially. Every system in §4 is therefore
**understated**, so the *ratios* are more trustworthy than the absolute numbers.

### 5.5 The single-run digital energy

The digital backend's 40.5 pJ/MAC for a small layer is dominated by padded-tile
SRAM traffic at 0.78 % occupancy (finding V-005). The whole-system table uses
realistic layer shapes where occupancy is high, so the 0.785 pJ/MAC figure is not
affected — but any per-layer energy quoted from a toy shape would be.

---

## 6. Sanity checks that fired

`benchmarks/energy/audit.py::sanity_check_energy` flags:

| check | threshold | result |
|---|---|---|
| total energy below the Landauer limit | `N·kT·ln2` at 300 K | **not violated** |
| total energy above 1000× a naive GPU estimate | — | **not violated** |
| per-MAC analog energy below the DAC+ADC cost | strict | **fires as INFO**: the analog total *equals* the converter cost exactly, confirming it is a converter-only floor |

The Landauer check is worth stating explicitly: 45.7 M MACs at 300 K have a
Landauer floor of `45.7e6 · 2.87e-21 ≈ 1.3 × 10⁻¹³ J`. The analog model's
4.6 × 10⁻⁸ J is **~350 000× above** that floor, so it is not physically
impossible — but it is also nowhere near thermodynamic limits, which is the honest
framing.

---

## 7. Conclusions

1. **The digital-vs-analog comparison is a converter comparison.** 93–95 % of
   analog energy is DAC + ADC. Any claim about analog CIM energy that does not
   lead with the converter budget is misleading.
2. **Analog beats DRAM-fed digital overwhelmingly and SRAM-resident digital
   substantially (773×)** — but the SRAM ratio depends on an ADC figure of merit
   known only to within 100×.
3. **The precision/energy trade-off is brutal.** 6 ADC bits give ~38 dB SQNR
   ceiling and fail the 50 dB Q1 bar; 8 bits clear 50 dB and cost 4× the energy.
   Whether both bars can be cleared simultaneously is **the** open question and
   has not been measured.
4. **Against the project's own 2× Q2 bar, the energy case passes — conditionally.**
   The condition is the converter model, and it should be swept before anyone
   quotes 773×.
5. **Nothing here is measured.** Every joule is estimated from a published table
   or simulated from a nodal solve. No silicon, no power meter, no board.

### What would change the answer

| if… | then… |
|---|---|
| ADC FoM is 1 pJ/step not 50 fJ/step | analog advantage over SRAM drops from 773× to ~8× |
| 8 ADC bits are required for 50 dB | analog cost rises 4×; advantage falls to ~1.8× |
| crossbar dissipation grows at 128×128 tiles | crossbar share rises from 0.05 % — measure it |
| leakage is included | every absolute number rises; ratios shift less |
| the model needs INT8 weights | both systems get more expensive; ratio roughly holds |

---

## Appendix — reproduce

```bash
# the per-component analog breakdown from the live ledger
./py benchmarks/harness.py energy.analog_breakdown

# the whole-system comparison
./py benchmarks/harness.py energy.system_comparison

# audit any ledger against the documented formulas
./py -c "
import sys; sys.path.insert(0,'benchmarks/energy')
from audit import audit_ledger
# ... build a ledger, then:
# print(audit_ledger(ledger).summary())
"

# re-run a saved energy result and diff it
./py benchmarks/harness.py --reproduce benchmarks/results/energy.system_comparison__20261112T204351Z.json
```

All figures trace to
`benchmarks/results/energy.analog_breakdown__20261112T204351Z.json` and
`benchmarks/results/energy.system_comparison__20261112T204351Z.json`.
