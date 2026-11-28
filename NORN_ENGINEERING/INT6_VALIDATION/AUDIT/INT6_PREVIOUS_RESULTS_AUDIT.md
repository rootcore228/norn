# E0 — Independent Audit of the Previous Phase

**Date:** 2026-11-29. Branch `int6-validation`.
Read-only audit: nothing from `architecture-selection` was modified.

---

## 1. What exists (verified by reading the code, not the prose)

| artefact | path | state |
|---|---|---|
| architecture decision | `ARCHITECTURE_SELECTION/DECISION/FINAL_ARCHITECTURE_DECISION.md` | present |
| INT5 g32 result | `ARCHITECTURE_SELECTION/RESULTS/e3_int5g32.json` | present, 20×2 windows |
| INT5 g64 + INT6 g64 | `.../RESULTS/e3_int5g64_int6.json` | present, 20×2 windows |
| INT4 results | `.../RESULTS/e3_formats_0.5b.json` | present (2 windows) |
| 1.5B attempt | `.../RESULTS/e3_1.5b_BLOCKED.md` | **BLOCKED**, no result |
| quantisation code | `.../EXPERIMENTS/E3/format_sweep.py` | read in full below |
| MAC RTL | `ARCHITECTURE_SELECTION/RTL/INT5_MAC/int5_mac_tile.sv` | present, **never simulated** |
| MSA RTL | `ARCHITECTURE_SELECTION/RTL/MSA/*.sv` | present, simulated |

## 2. How INT6 quantisation is actually implemented

Read directly from `format_sweep.py::quant_weights(W, bits=6, group=64, asym=False)`:

| property | actual value |
|---|---|
| signedness | **signed** two's complement |
| level count | `2^6 = 64` |
| code range | `-(qmax+1) .. qmax` where `qmax = 2^(bits-1)-1 = 31`, i.e. **−32..+31** |
| effective integer levels | 64 |
| scale | **per group along the reduction axis**, `s = max\|w_group\| / 31` |
| group size | **64** |
| zero-point | **none** (symmetric) |
| rounding | `np.rint` = **round-half-to-even** in numpy, not round-half-away |
| clipping | `np.clip` to [−32, +31] |
| scale format | **fp64 in simulation**; 16 bits assumed in the bit cost |
| partial groups | **zero-padded** to a whole group, then trimmed |
| metadata cost | `bits + 16/group` = 6 + 0.25 = **6.25 b/w** |
| quantised layers | every `nn.Linear` **except `lm_head`** |
| layers kept fp32 | `lm_head`, embeddings (outside `nn.Linear`), all norms, attention softmax, RoPE |
| KV cache | **fp32** — int8 KV is NOT used in this evaluation |

## 3. The finding that matters: the "integer pipeline" is a dequantised simulation

The previous phase describes the path as integer. Reading
`int_path()`:

```python
def int_path(x, wrec):
    xq, s = q_act_per_token(x)                      # int8 activations, correct
    y = xq.astype(np.float64) @ wrec.T.astype(np.float64)   # <-- wrec is FLOAT
    return (y * s[:, None]).astype(np.float32)
```

`wrec` is the **dequantised** weight (`levels[code] * scale` as float64), not the
integer code. So the matmul is `int8 × float64`, not `int8 × int6`.

**Does it change the numbers?** No. Measured directly:

```
true integer path  : sum(code*act) as int, then × scale per group
simulated path     : sum(act * (code*scale)) in float64
max relative difference: 5.21e-16
```

That is fp64 epsilon. Because the weight is `code × s` and `s` is constant
within a group, the two are algebraically identical. **The results are valid;
the description was wrong.**

`[REPRODUCED]` This is recorded as a **documentation defect**, not a numerical
one. It must not be repeated for the RTL comparison, where the distinction is
real.

## 4. How PPL and the CI are computed

| item | actual |
|---|---|
| dataset | WikiText-2 test, `/home/meth/norn_chip/phase4/data/wikitext2_test.txt` |
| segments | A = tokens 0..10752; B = tokens 149539..160291 (disjoint slices) |
| window | 512 tokens, teacher-forced, no stride overlap |
| windows | 20 per segment |
| PPL | `exp(mean(window NLL))` |
| bootstrap | 1000 resamples **over the 20 windows of segment A only**, paired with baseline |
| CI | 2.5 / 97.5 percentile of `PPL_q/PPL_base` |
| gate | `point ≤ 1.05 AND ci_hi ≤ 1.05` |
| baseline | fp32 (or bf16 if the model was loaded bf16), unquantised |

**Weakness noted:** the CI resamples segment A only. Segment B is reported but
does not enter the interval. That is a real limitation of the previous result
and is inherited, not fixed, here.

## 5. Verification status of each previous claim

### Verified (re-read from code/artefacts and confirmed)

| claim | status |
|---|---|
| INT5 g32 = 1.0669, CI [1.0575, 1.0764] | **VERIFIED** — matches the JSON exactly |
| INT5 g64 = 1.0889, CI [1.0783, 1.0989] | **VERIFIED** |
| INT6 g64 = 1.0372, CI [1.0297, 1.0444] | **VERIFIED** |
| gate rule applied as stated | **VERIFIED** |
| group=64, per-group scale, symmetric | **VERIFIED** |
| lm_head excluded | **VERIFIED** |
| KV cache is fp32 | **VERIFIED** |

### Reproduced

| claim | how |
|---|---|
| the two paths differ by 5e-16 | direct computation, this audit |

### Not reproduced

| claim | reason |
|---|---|
| **INT6 on 1.5B** | never produced; previous phase left it BLOCKED |
| anything at 3B+ | never attempted |
| any energy or area figure | no hardware |

### Incorrect (in description, not in numbers)

| statement | correction |
|---|---|
| "all results measured on a real integer pipeline" | the weight side is a **dequantised float64 simulation**; numerically identical to 5e-16, but not the same artefact |
| "no FP32 in the matmul" | operands are cast to float64 for the matmul; the *values* are integer-derived |

### Unknown

| item | why |
|---|---|
| INT8 with a CI | not measured at 20×2 in the previous phase (2 windows only) |
| int8 KV PPL cost | never measured |
| whether INT6 holds at 1.5B | the question this phase exists to answer |

## 6. Consequences for this phase

1. **The format spec must be written from the code, not the prose** — done in
   `AUDIT/INT6_FORMAT_SPEC.md`.
2. **The RTL comparison must use true integer arithmetic**, because that is
   where the dequantised shortcut is no longer valid.
3. **The 1.5B gate must be run with a bf16 reference verified against fp32**,
   since fp32 does not fit in RAM.
4. **The CI weakness (segment A only) must be either fixed or disclosed.**

## 7. Original state preserved

- `NORN_NEXT/`: 35 files, 0 sha256 failures, no `build/`.
- `architecture-selection` branch: untouched, all commits intact.
- `/tmp/opencode/ankh2`: not cleaned.
