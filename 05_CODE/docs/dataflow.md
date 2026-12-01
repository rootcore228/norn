# Norn Dataflow — one full decode step, hop by hop

**Target row.** `experiments/a1/raw_data/roofline.json` →
`model = "llama-1.3b"`, `batch = 1`, `arch = "norn-hybrid"`, `seq_len = 2048`.

**Model.** 24 decoder layers, d_model 2048, d_ff 5632, 16 heads × 128, 16 KV heads
(MHA, not GQA), vocab 32,000, **1,364,197,376 parameters = 682.1 MB at 4-bit**.

**Machine.** `DEFAULT_SYSTEM`, 14 chips' worth for this model (the reference is 16;
the script computes `chips_needed = ceil(682.1 MB / 52.4 MB) = 14`).

**Totals for this row, from the JSON:**

- energy per token **3.2753e-04 J** (all **estimated**)
- modelled latency per token **5.80 µs** — a roofline *lower bound*, not a prediction
- arithmetic intensity **15.62 FLOP/byte** against a 100 FLOP/byte knee
- bytes moved per token **783.2 MB**
- analog MATVECs **3,168** (132 per layer × 24)

Every hop below is a component of that 3.2753e-04 J. Nothing is added that is not in
the ledger.

---

## Hop 0 — Token in, embedding lookup (digital)

The previous step's sampled token id indexes the embedding matrix. One row of
`(32000, 2048)` at 4 bits = **1,024 B** read from NVM.

Energy is inside `digital_sram` (0.156 pJ/bit). It is not separately broken out in the
ledger, which is a known granularity limit: a 1 KiB read is ~1.3e-10 J and would be
invisible next to a 2.29e-04 J component anyway.

Latency: one SRAM access.

---

## Hops 1-4 — one decoder layer, analog path (FFN)

Each of the 24 layers repeats this exactly. Per-layer analog energy is
**3.5455e-07 J**; it is 2.6% of the per-layer total of 1.3647e-05 J.

### Hop 1 — input vector to the row DACs

The input `x : (1, 2048)` for the 1.3B preset's `gate_proj` has K = 2048 rows. Tiles
are 512 rows tall, so K splits into **4 row-chunks**. The output width is 5632, so
N splits into `ceil(5632/512) = 11` column-chunks. That is **44 tiles per projection**,
**132 tiles for gate+up+down** — matching the JSON's `analog_matvecs = 3168` for
24 layers.

Per tile, 512 row DACs each take a 4-bit code:

| quantity | value |
|---|---|
| DAC updates per MATVEC | 512 (one per row) |
| DAC energy per MATVEC | 4.096e-11 J (`dac_energy(4) × 512`) |
| DAC energy per layer (132 MATVECs) | 5.4067e-09 J |
| DAC share of layer | 0.04% |

**The DAC is nearly free.** That is expected: a 4-bit capacitive DAC switching 5 fJ per
step is the cheapest thing in the analog chain.

### Hop 2 — the crossbar does the multiply (no weights move)

Row `k` is at `V_read = 0.2 V`; device `(k,n)` has conductance `G[k,n]`; the column
line sums the currents by KCL:

```
I[n] = Σ_k V_read · G[k,n]      (this IS the dot product)
```

| quantity | value |
|---|---|
| devices per MATVEC (differential) | 524,288 |
| Σ(G+ + G−) per tile | 262,144 × (0.1 µS + 10 µS) = 2.65 S |
| conduction energy per MATVEC | `V² · ΣG · t_read` = 0.04 × 2.65 × 6.407 ns = **6.786e-10 J** |
| conduction energy per layer | 8.957e-08 J |
| share of layer | 0.66% |

**Two things to note.** First, this is the term the whole project exists to make small,
and it is: 6.786e-10 J per 262,144 MACs = **0.0026 fJ/MAC** for the conduction alone.
Second, the formula assumes every device sits at exactly 0.2 V. In a real array, IR
drop along the column means devices far from the driver see less. **The real number
comes from the nodal solve in `simulator/analog/solver.py` and has not been computed
by A1.** This hop is an ideal lower bound.

### Hop 3 — TIA converts current to voltage

One transimpedance amplifier per column, 100 µW each, over the read window:

| quantity | value |
|---|---|
| TIAs per MATVEC | 512 |
| TIA energy per MATVEC | 512 × 100 µW × 6.407 ns = 3.281e-10 J |
| per layer | 4.330e-08 J |
| share of layer | 0.32% |

### Hop 4 — 6-bit ADC bank digitises

| quantity | value |
|---|---|
| conversions per MATVEC | 512 (one per column) |
| ADC energy per conversion | 50 fJ/step × 2⁶ = 3.2e-12 J |
| ADC energy per MATVEC | 512 × 3.2 pJ = 1.638e-09 J |
| per layer | 2.1627e-07 J |
| share of layer | 1.58% |
| **share of the analog subsystem** | **61.0%** |

The ADC is the dominant *analog* cost — exactly as ISAAC and Walden predict. But in a
hybrid it is only 1.6% of the layer, because the digital work is so much larger. The
sensitivity sweep (`roofline.json` → `sensitivity.rows`, sweep `adc_bits`) shows that
going from 6 to 8 bits costs only **6.6%** of total system energy. **The ADC wall is
real per-MATVEC and irrelevant at the system level in this partition.** That is a
genuine and slightly counter-intuitive result.

---

## Hop 5 — requantise (digital, one rounding point)

The ADC's 6-bit codes are scaled by the per-output-channel scale to int8 and then to
the model's activation format. This is the **only** rounding point in the linear path
(contract §3, ADR-004). Its arithmetic cost is inside `controller` (fp32 path) and its
data movement is inside `digital_sram`.

---

## Hop 6 — non-linear ops (digital, fp32)

Per layer: SiLU on the gate branch (d_ff = 5632 elements), LayerNorm ×2 (d_model =
2048 each), residual adds ×2, RoPE (16 heads × 128).

| quantity | value |
|---|---|
| fp32 ops per layer (A14 count) | 16·2048 + 4·16·2048 + 9·5632 + 2·2048 + 12·16·128 = 196,864 |
| over 24 layers + final norm | 4,740,352 |
| energy | **1.3462e-05 J** |
| share of token | 4.1% |

This is the floor under any analog CIM design: 4.1% of the energy is work the crossbar
cannot do.

---

## Hop 7 — attention projections, read out digitally

The endorsed partition keeps `q_proj`, `k_proj`, `v_proj`, `o_proj` and the LM head
digital. Their weights still live in NVM, so they are read out through sense amps at
the A10 assumed cost of 0.313 pJ/bit.

| quantity | value |
|---|---|
| digital weight bytes per layer | 8.4 MB (attention) |
| plus LM head, once | 32.8 MB |
| bytes read per token | 8.4 MB × 24 + 32.8 MB = **234.4 MB** |
| energy | inside `digital_sram` |
| MACs | 16,777,216 × 24 + 65,536,000 = **468.2M** |
| energy (INT4 MAC at 0.16 pJ) | **4.5382e-05 J** |
| share of token | 13.9% |

**This hop is the largest single argument in favour of moving attention analog**
(ADR-006 option 2). It is the reason the `norn-hybrid-full-analog` sensitivity row is
0.42-0.71x cheaper than the endorsed configuration.

---

## Hop 8 — KV cache append and read (SRAM)

| quantity | value |
|---|---|
| new KV bytes this token | 49,152 B (2 × 24 × 2048 × 4 bits / 8) |
| cache size at seq=2048 | **100.7 MB** |
| read per token (all layers) | 100.7 MB |
| energy at 0.156 pJ/bit | **1.258e-04 J** |
| share of token | ~38% of the `digital_sram` component |

The KV read is a real, irreducible cost of decode at long context, and it is the reason
`digital_sram` (69.8%) dominates the hybrid's energy. Note it grows linearly in
`seq_len` while all the weight terms are constant: **at seq=8192 the KV read alone
would be 4x this figure and the hybrid's advantage would shrink further.** This is
quantified as a limitation (L6) because the study fixes seq=2048.

---

## Hop 9 — activation broadcast across the mesh (SerDes)

The model charges one per-layer activation broadcast over the 200 Gb/s/link mesh:

| quantity | value |
|---|---|
| bytes per layer | 16,384 B (d_model × 8 × 2) |
| per token | 393,216 B |
| energy at 5 pJ/bit | **3.1457e-05 J** |
| share of token | 9.6% |

At batch 1 there is only one token's activations to move, so nothing amortises the
link cost. **This is H6's failure mode:** the 5% multi-chip efficiency bar is missed
(9.6% > 5%) precisely because the batch is small.

---

## Hop 10 — LM head and sampling (digital)

The LM head is `(32000, 2048)`, 65.5M MACs per token, already counted in hop 7. The
argmax/top-p sampling is fp32 in `controller`. The output token id closes the loop back
to hop 0.

---

## Where the joules actually go

Per layer (1.3647e-05 J), 24 layers plus a one-off:

| hop | J per layer | share |
|---|---|---|
| 1 DAC | 5.4067e-09 | 0.04% |
| 2 crossbar | 8.9570e-08 | 0.66% |
| 3 TIA | 4.3302e-08 | 0.32% |
| 4 ADC | 2.1627e-07 | 1.58% |
| 5 requant | in `controller` | — |
| 6 non-linear fp32 | 5.6093e-07 | 4.11% |
| 7 attention readout + MACs | 9.5300e-06 (`digital_sram`) + 1.8909e-06 (`digital_mac`) | 69.83% + 13.86% |
| 8 KV read | in `digital_sram` | — |
| 9 SerDes | 1.3107e-06 | 9.60% |
| **layer total** | **1.3647e-05** | 100% |

**The analog path — hops 1-4 — is 2.60% of the energy.** Everything else is digital
work that Norn does not claim to improve on. Any claim that Norn is "100x more
efficient" must therefore be a claim about *weight residency*, not about the crossbar:
the crossbar contributes 0.0026 fJ/MAC of conduction energy against a 160 fJ/MAC INT4
digital MAC, but that saving is 2.6% of the total because the surrounding digital work
dominates.

That is the honest headline of the dataflow analysis, and it is the number the report
must lead with.
