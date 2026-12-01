# Literature Review — Norn's claims against the record

What this document is for: every architectural claim in Norn traces to a paper, a
datasheet, or a derivation. This is the audit of which is which.

**A warning about the "verified" column.** `verified numerically here` means a
number in `experiments/a1/raw_data/roofline.json` was *computed from the paper's
formula as implemented in this repo*. It does **not** mean the paper's experimental
result was reproduced. No paper's measurement has been reproduced here. Nothing in
this project has touched silicon.

**A warning about citations.** All references below are to papers I am confident
exist, with author, year and venue. Where I am not certain of a bibliographic detail
(volume, pages, exact title wording) I write **detail unverified** rather than invent
it. No page numbers are given where I could not check them.

---

## 1. The memory wall and the roofline model

### Williams, Waterman & Patterson (2009), "Roofline: An Insightful Visual
Performance Model for Multicore Architectures", *Communications of the ACM* 52(4).
**detail unverified** (I am confident of authors, year, venue and title; I have not
checked the issue number or pages).

**What Norn takes from it.** The roofline as the organising frame: a kernel's
attainable performance is `min(peak_compute, bandwidth × arithmetic_intensity)`, and
the *knee* at `peak_compute / bandwidth` separates memory-bound from compute-bound
regimes. Norn's entire experimental design is a roofline evaluation — that is why
`run_roofline.py` reports arithmetic intensity in FLOP/byte for every point and
classifies each against a knee.

**What Norn doubts.** Nothing. This is the most solid ground in the literature.

**Verified numerically here.** Yes, in the restricted sense that the knee is computed
from the stated reference machine and applied to each row. For the reference
accelerator (100 TFLOP/s, 1 TB/s) the knee is **100 FLOP/byte**
(`roofline.json` → `config.roofline_knee.knee_flop_per_byte`).

Every decode point in this study lands at **AI = 4.0 to 161.3 FLOP/byte**. The
batch-1 points cluster at AI ≈ 4.0, i.e. **25x below the knee** — deeply
memory-bound, exactly as the memory-wall argument predicts. The highest AI in the
study (161.3, 7B at batch 128 on the DRAM machine) is the only point above the knee.

---

### Gholami, Yao, He, Li, Kothari, Kim & Mahoney (2024), "AI and Memory Wall",
*IEEE Micro* (also arXiv:2403.14123). **detail unverified** for the IEEE Micro volume.

**What Norn takes from it.** The quantitative statement that LLM decode is
bandwidth-bound by 100-1000x once arithmetic intensity falls below the knee, and that
this gap is *widening* with each model generation rather than closing. Norn's framing
of the problem — "the machine is idle waiting for weights" — is theirs.

**What Norn doubts.** Their framing implies weight residency is the whole answer. Norn's
control experiment (`nvm-resident-digital`) shows that residency alone captures most
of the available win, and the analog MATVEC adds only 2.5-17.6x on top — not the
orders of magnitude the memory-wall narrative can suggest. The paper is about the
problem, not about which fix works.

**Verified numerically here.** Partly. The AI range 4.0-161.3 and the 25x gap at
batch 1 are computed. The paper's own figures were not reproduced.

---

## 2. Analog compute-in-memory

### Shafiee, Nag, Muralimanohar, Balasubramonian, Strachan, Hu, Williams & Srikumar
(2016), "ISAAC: A Convolutional Neural Network Accelerator with In-Situ
Analog Arithmetic in Crossbars", *ISCA 2016*.

**What Norn takes from it.** The canonical architecture: ReRAM crossbars hold weights,
DACs drive rows, ADCs read columns, and the pipeline is organised in hierarchical
tiles. Norn's `TileGeometry` is structurally an ISAAC processing element, and the
finding that **the ADC bank dominates area and energy** is ISAAC's own headline. Norn's
independent cost model reproduces that conclusion: at the reference configuration the
ADC bank is 3276.8 mm² of 3373.4 mm² total die area, i.e. **97%**.

**What Norn doubts.** ISAAC's energy numbers assume a favourable ADC and do not
report a system-level comparison against a well-provisioned digital baseline. Norn's
`nvm-resident-digital` control is precisely the comparison ISAAC does not make, and
under it the analog advantage shrinks to 2.5-17.6x rather than orders of magnitude.
ISAAC also assumes batch-1 inference, sidestepping the batch-scaling problem that
dominates Norn's results.

**Verified numerically here.** The ADC-dominance claim is verified *in Norn's own cost
model*, not against ISAAC's published numbers:
- ADC share of 7B/batch-1 hybrid energy: 5.9% of total, but 59% of the *analog* term
  (3.523e-05 J of 5.933e-05 J analog).
- ADC share of die area: 3276.8 / 3373.4 = 97.1%.
See `docs/limitations.md` L3 for why the area figure is the one that matters.

---

### Chi, Li, Xu, Wang, Zhang, Liu & Xie (2016), "PRIME: A Novel Processing-in-Memory
Architecture for Neural Network Computation in ReRAM-Based Main Memory", *ISCA 2016*.

**What Norn takes from it.** The idea that the crossbar can serve as *memory* and
*accelerator* simultaneously, and the concrete demonstration that a ReRAM main-memory
array can be repurposed for MATVEC without a separate accelerator die. This is the
origin of Norn's "weights never leave the NVM" premise (H4).

**What Norn doubts.** PRIME's advantage depends on the array being idle enough to
lend cycles to computation; in a decode loop the array is read every token, so the
sharing assumption does not hold the same way. Norn models the array as fully
dedicated, which is more favourable to the crossbar than PRIME's own premise.

**Verified numerically here.** No. Norn's H4 is marked UNTESTED precisely because the
NVM read energy (A10) is unmeasured. The model's H4 result is *conditional* on that
constant and is reported as such in `research/hypotheses.md`.

---

## 3. Device physics and crossbar nonidealities

### Xia & Yang (2019), "Memristive crossbar arrays for brain-inspired computing",
*Nature Materials* 18. **detail unverified** for the exact volume/pages.

**What Norn takes from it.** The device-level constraints that make analog CIM hard:
IR drop along column lines, sneak paths in selectorless arrays, conductance drift,
and the finite on/off ratio. Norn encodes these as: per-segment wire resistance (A1),
per-junction capacitance (A2), a 100:1 conductance range (A3), and a 0.2 V read
voltage (A4). The IR-drop mechanism is why `TileGeometry` documents its conduction
term as an *ideal lower bound* and defers to the nodal solve.

**What Norn doubts.** The review is written from a device-physics perspective where
100 µS on/off is normal; from an architecture perspective that current is
unmanageable in a 512-row column (1.02 mA at `g_max`, computed in `architecture.py`).
Norn therefore chooses a decade 10x lower and records the resulting
conductance/SNR tradeoff as an open problem (A3).

**Verified numerically here.** Only the *consequence*, not the physics. The RC
settling time at 512 rows with the assumed R and C is **5.767 ns**, versus 0.360 ns at
128 rows — a 16x penalty for 4x the rows, which is the `rows²` scaling the model
predicts. The actual IR-drop magnitude requires the A3 nodal solve and has not been
computed by A1.

---

### Sebastian, Le Gallo, Khaddam-Aljameh & Eleftheriou (2020), "Memory devices and
applications for deep learning acceleration", *Nature Nanotechnology* 15.
**detail unverified**.

**What Norn takes from it.** The system-level framing of which memory technology suits
which access pattern, and the argument that NVM's non-volatility is only a win if the
write frequency is low. That directly supports Norn's NAUU design (H5): keep the base
array frozen, put the frequently-changing part in a small separate memory.

**What Norn doubts.** The paper is optimistic about write endurance for
training-adjacent workloads. Norn's H5 threshold explicitly includes reprogramming
energy *and* endurance cost, because a design that is energy-cheap but wears out the
array in a week is not deployable.

**Verified numerically here.** No. A1 has no write-energy or endurance model at all;
H5 is UNTESTED.

---

## 4. The ADC energy wall

### Walden (1999), "Analog-to-Digital Converter Survey and Analysis", *IEEE Journal on
Selected Areas in Communications* 17(4). **detail unverified** for pages.

**What Norn takes from it.** The figure of merit
`FoM = P / (2^ENOB × fs)` and the empirical finding that ADC energy doubles per bit of
resolution. That is the exact form used by `norn.core.energy.adc_energy`:
`E = FoM_W × 2^bits`. It is the reason the ADC, not the crossbar, is expected to
dominate — and the reason the tile-size tradeoff exists at all, since ADC count
scales with columns while MAC count scales with rows × columns.

**What Norn doubts.** Walden's survey is 1999 data; the 50 fJ/conv-step default in
`energy.py` is a modern good-SAR figure projected onto that scaling law. The law's
*slope* (2x per bit) is well supported; the *constant* is not, and it spans two
decades across published converters.

**Verified numerically here.** Yes, the scaling law and its architectural consequence:
- `adc_energy(9) == 2 × adc_energy(8)` is asserted in
  `tests/unit/test_architecture.py::test_energy_increases_with_adc_resolution`.
- The per-MAC ADC cost falls exactly as `1/rows` at fixed columns — asserted to
  machine precision in `test_tile_size_tradeoff`.
- Sweeping ADC bits 3→8 for 7B/batch 1 moves Norn's total from **3.227e-04 J to
  3.441e-04 J** (`roofline.json` → `sensitivity.rows`, sweep `adc_bits`), i.e. only
  **6.6%** across five bits of resolution.
  **That is a genuinely surprising result and it matters:** it says the analog energy
  is *not* ADC-limited at this operating point. It is limited by everything else
  (digital SRAM traffic, 50.6% of the 7B total). The ADC wall that ISAAC and Walden
  predict is real *per-MATVEC* but is not the binding constraint on the hybrid's total
  energy, because the hybrid's non-analog work dominates it.

---

### Murmann, "ADC Performance Survey 1997-2023" (online dataset, Stanford).
**detail unverified** for the exact version/date accessed; the survey is continuously
updated and I did not fetch it for this review.

**What Norn takes from it.** The 10-100 fJ/conv-step range for good SAR converters at
6-8 bits, quoted in `norn/core/energy.py` as the justification for the 50 fJ default.
Norn defaults to the middle of the range rather than the best published figure, since
the best figure is typically a single-channel laboratory converter without the
reference and bias distribution a real array needs.

**What Norn doubts.** Survey FoMs are measured on isolated converters at nominal
supply and temperature. In an array with 200,000 converters on one die, supply noise,
substrate coupling and thermal gradients will degrade both the FoM and the effective
resolution. Norn has no model for this and says so (`docs/limitations.md` L2).

**Verified numerically here.** No. This is taken on trust as a range, and the
sensitivity sweep shows the conclusion does not hinge on it.

---

## 5. IR drop in crossbars

**Citation status: I could not verify a specific paper's bibliographic details, so I
am not going to cite one.** The IR-drop problem in crossbar arrays is treated
extensively in the device-physics literature (it is a central topic in Xia & Yang
2019 above) and in essentially every CIM architecture paper's nonideality section. The
specific quantitative claim Norn relies on — that a lumped `2.2RC` approximation of a
distributed column line is conservative — is a standard circuit-theory result, not a
paper claim.

**What Norn takes from it.** Wire resistance is not negligible: a column line is a
distributed RC network, and devices far from the driver see a lower voltage than
devices near it, which distorts the dot product before the ADC ever sees it. This is
modelled structurally by `simulator/analog/solver.py` (nodal analysis with a residual
check), not by a paper's formula.

**What Norn doubts.** The architecture literature frequently quotes IR-drop as a
few-percent effect at "practical" tile sizes. Norn's own geometry suggests the
*latency* effect is much larger than a few percent (5.767 ns vs 0.360 ns for 512 vs
128 rows), and it is not obvious that the accuracy effect is small at these currents.
This is exactly what A3's nodal solve is for.

**Verified numerically here.** No. **This is a documented gap.** A1's conduction term
is explicitly labelled an ideal lower bound in the `TileGeometry` docstring; the real
number requires the electrical solve that A3 owns.

---

## 6. Quantisation

### Jacob, Kligys, Chen, Zhu, Tang, Howard, Adam & Kalenichenko (2018), "Quantization
and Training of Neural Networks for Integer-Arithmetic-Only Inference", *CVPR 2018*.

**What Norn takes from it.** The affine symmetric quantisation scheme
`w ≈ scale × code` with integer codes, per-output-channel scales for weights and
per-tensor for activations, and exact int32 accumulation with a single requantisation
at the end. That is verbatim the contract in `docs/COMPONENT_CONTRACT.md` §3 and
`norn/core/contracts.py::QuantSpec`.

**What Norn doubts.** The paper's scheme assumes the accumulation is exact and the
requantisation is a cheap shift. In an analog crossbar the accumulation happens in the
current domain and is quantised by a real ADC with INL, DNL, aperture jitter and
thermal noise — none of which is in Jacob et al. Norn's ADC model is therefore a
strictly harder problem than the paper addresses, and 4-bit integer accuracy on the
*weights* does not imply 4-bit accuracy at the *ADC output*.

**Verified numerically here.** No. This is taken on trust as a scheme, and A2 owns
the implementation. What A1 verifies is only the *cost* of the resulting format: the
4-bit payload is 3.62 GB for the 7B preset (`estimate_weight_bytes`), which is the
number the DRAM comparison is built on.

---

## 7. Parameter-efficient adaptation

### Hu, Shen, Wallis, Allen-Zhu, Li, Wang & Chen (2021), "LoRA: Low-Rank Adaptation of
Large Language Models", *ICLR 2022* (arXiv 2021). **detail unverified** for the
arXiv-vs-conference year.

**What Norn takes from it.** The low-rank delta `ΔW = B·A` with rank r ≪ min(N,K),
applied as a residual so the base weights are untouched. Norn's NAUU (H5) is LoRA
with the base weights in an array that must not be reprogrammed, and the residual
add performed digitally.

**What Norn doubts.** LoRA's own economics assume the base model is *read* cheaply
(usually from HBM). Norn's version puts the base in a crossbar, so the adapter's
residual add has to happen at the ADC output, in the digital domain, which means the
adapter's cost is not the adapter's bytes but the adapter's *MACs* — a rank-8 adapter
is a small matrix multiply per layer, and it runs on every token. Norn's model has no
accounting for that yet.

**Verified numerically here.** Only the size precondition: a rank-8 adapter on all
linear layers of the 7B preset is ~0.02% of the base weight bytes at 4 bits, so the
byte half of H5's threshold passes trivially. The energy half is UNTESTED (A4 owns
it).

---

## 8. Scaling laws

### Hoffmann, Borgeaud, Mensch, Buchatskaya, Cai, Rutherford, de Las Casas, Hendricks,
Welbl, Clark, Hennigan, Noland, Kaplan & Sifre (2022), "Training Compute-Optimal Large
Language Models" (Chinchilla), arXiv:2203.15556 / *NeurIPS 2022*. **detail
unverified** for the NeurIPS track.

**What Norn takes from it.** The compute-optimal ratio of parameters to training
tokens (~20 tokens per parameter) and, more importantly for an *inference* paper, the
framing that parameter count is not the right axis — inference cost per token scales
with parameters, so a larger model is strictly more expensive to serve at fixed
quality unless it is also better. Norn's four presets (20M, 125M, 1.3B, 7B) span two
orders of magnitude so that the scaling of the energy verdict is visible rather than
asserted at one point.

**What Norn doubts.** Chinchilla is about training. It says nothing about inference
energy, arithmetic intensity, or batch size, and it has been widely misread as
licensing "bigger is always better". The relevant inference question — whether the
energy per token grows linearly in parameters — is what Norn measures, and the answer
from `roofline.json` is **yes for the DRAM-fed machine** (energy scales with weight
bytes, i.e. linearly) but **sublinearly for the hybrid**, because the digital
non-analog work (KV cache, attention scores, fp32 ops) does not scale with FFN
parameters.

**Verified numerically here.** The scaling is measured, the law is not:
DRAM-fed energy per token at batch 1 goes 2.124e-03 → 1.293e-02 → 1.255e-01 →
5.913e-01 J for 20M → 125M → 1.3B → 7B. That is a 278x energy increase for a 359x
parameter increase — close to linear, as the weight-bandwidth argument predicts.

---

## Summary table

| source | used for | verified in this repo? |
|---|---|---|
| Williams 2009 CACM | roofline frame, knee at 100 FLOP/byte | knee computed and applied; paper not reproduced |
| Gholami 2024 IEEE Micro | problem framing, AI gap | AI range 4.0-161.3 computed |
| Shafiee 2016 ISCA (ISAAC) | tile structure, ADC dominance | ADC = 97.1% of die area in Norn's own model |
| Chi 2016 ISCA (PRIME) | NVM residency premise (H4) | no — H4 UNTESTED, depends on A10 |
| Xia & Yang 2019 Nature Materials | IR drop, drift, on/off ratio | RC consequence only (5.767 ns at 512 rows) |
| Sebastian 2020 Nature Nanotech | NVM write economics (H5) | no — no write model exists |
| Walden 1999 JSAC | ADC FoM, 2x per bit | yes — asserted in tests, swept 3-8 bits |
| Murmann ADC survey | 50 fJ/conv-step default | no — taken as a range |
| *(IR-drop: no specific citation)* | wire R, distributed RC | **gap — A3 owns it** |
| Jacob 2018 CVPR | symmetric affine quantisation | no — scheme only; cost of format verified |
| Hu 2021 ICLR (LoRA) | NAUU residual adapter (H5) | adapter size only; energy UNTESTED |
| Hoffmann 2022 Chinchilla | preset scaling across 2 decades | scaling measured, law not reproduced |

**The two things this review cannot give you:** a measured energy for any component,
and a validated IR-drop model. Both are structural gaps of a project with no silicon
and no power meter, and both are recorded in `docs/limitations.md`.
