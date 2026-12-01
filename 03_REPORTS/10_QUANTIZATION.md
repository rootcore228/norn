# Phase 5 §2 — Quantisation: can any format hold 1.05× at ≤ 4.5 bits/weight?

**Verdict: NO. Nothing reaches a PPL ratio of 1.05 at 4.5 effective bits per
weight. The best in-budget format is 1.0835 (region1) / 1.0911 (region2), and the
cheapest format that does reach 1.05 needs 5.5 bits per weight.**

**Status: SIMULATED measurement on a REAL model.** Every perplexity below comes
from the real `Qwen/Qwen2.5-0.5B` checkpoint (494,032,768 parameters) on real
WikiText-2 text, with the FFN weight tensors **physically overwritten** by the
exact values a 4-bit array would hold, followed by an **unmodified** PyTorch
forward pass. No forward hook, no `forward()` override, no simulated matmul. This
is the strongest validation available without hardware and it is still **not a
chip measurement**.

---

## 1. The verdict table

20 windows per region, 512 tokens each, 10,220 scored tokens per region, paired
bootstrap over windows (2,000 resamples, seed 20261113). Ratio = format PPL ÷ fp32
PPL on the same windows.

<!-- BEGIN VERDICT -->
| format | real b/w | region1 ratio | region1 95% CI | region2 ratio | within 4.5 b/w? | reaches 1.05? | both (the brief) |
|---|---|---|---|---|---|---|---|
| `A_uniform_g128` | 4.1253 | 1.2255 | [1.2065, 1.2438] | 1.2247 | yes | no | no |
| `B_uniform_g64` | 4.2502 | 1.1505 | [1.1383, 1.1619] | 1.1535 | yes | no | no |
| `C_uniform_g32` | 4.5003 | 1.1251 | [1.1149, 1.1358] | 1.1309 | no | no | no |
| `D_asym_g32` | 4.6253 | 1.0697 | [1.0606, 1.0793] | 1.0719 | no | no | no |
| `E_superblock` | 4.4497 | 1.0835 | [1.0713, 1.0969] | 1.0911 | yes | no | no |
| `E2_superblock_fp16scale` | 4.6938 | 1.0746 | [1.0630, 1.0880] | 1.0857 | no | no | no |
| `F_mixed_block` | 8.5316 | 1.0011 | [1.0004, 1.0018] | 1.0000 | no | **yes** | no |
| `F_mixed_int46` | 6.5316 | 1.0068 | [1.0041, 1.0096] | 1.0108 | no | **yes** | no |
| `G_outlier_k1` | 4.5281 | 1.1204 | [1.1107, 1.1304] | 1.1243 | no | no | no |
| `G_outlier_k2` | 4.5429 | 1.1186 | [1.1090, 1.1287] | 1.1199 | no | no | no |
| `G_outlier_k4` | 4.5726 | 1.1174 | [1.1068, 1.1279] | 1.1215 | no | no | no |
| `G_outlier_k8` | 4.6319 | 1.1049 | [1.0946, 1.1154] | 1.1090 | no | no | no |
| `P_lloyd_g32` | 4.5003 | 1.0843 | [1.0719, 1.0956] | 1.0813 | no | no | no |
| `P_uniform_g32_i5` | 5.5003 | 1.0324 | [1.0260, 1.0389] | 1.0269 | no | **yes** | no |
| `P_uniform_g32_i6` | 6.5003 | 1.0068 | [1.0041, 1.0096] | 1.0108 | no | **yes** | no |
| `P_uniform_g16` | 5.0003 | 1.0751 | [1.0659, 1.0843] | 1.0836 | no | no | no |
| `P_uniform_g8` | 6.0002 | 1.0575 | [1.0494, 1.0659] | 1.0572 | no | no | no |
| `P_int8_g32` | 8.5002 | 1.0011 | [1.0004, 1.0018] | 1.0000 | no | **yes** | no |

Best format that respects the budget: `E_superblock` at **1.0835×** — still 0.0335 above 1.05.
<!-- END VERDICT -->

The budget column is the brief's: **≤ 1.05 PPL ratio at ≤ 4.5 effective bits per
weight**. No row satisfies both. Only three formats are inside the bit budget at
all — `A_uniform_g128`, `B_uniform_g64`, `E_superblock` — and all three miss 1.05
by 0.03–0.18 of ratio. Note that `C_uniform_g32` is 4.5003, not 4.5000: its
payload is exactly 4.5 b/w and the 0.0003 is per-tensor frame headers. It is
therefore out of budget by a rounding error, which is worth saying rather than
quietly rounding down.

The last three columns are deliberately separate. Five formats — `F_mixed_block`,
`F_mixed_int46`, `P_uniform_g32_i5`, `P_uniform_g32_i6`, `P_int8_g32` — **do**
clear 1.05; the column "reaches 1.05?" says so. They fail the brief only on cost:
the cheapest of them needs **5.5003** b/w. Collapsing the two conditions into one
"PASS" column would have hidden the single most useful fact in this table, namely
that the accuracy gate is reachable and it is the bit budget that is not. (Of the
five, two are degenerate: `F_mixed_block` and `F_mixed_int46` clear 1.05 only
because 100% of their blocks were promoted to 8 and 6 bits respectively — see
§7.1. The two genuine rate-axis points are `P_uniform_g32_i5` and
`P_uniform_g32_i6`.)

### The one number that matters

`E_superblock` — the best format I could design inside the budget — reaches
**1.0835** at **4.4497** b/w. To get from there to 1.05 needs a further ~40%
reduction of the remaining perplexity excess, which the rate axis says costs
about one more bit per weight (see §6): the measured crossing sits between 4.63
and 5.50 b/w. **That is a 5-bit answer, not a 4.5-bit one.**

Read the other way: the ask was 1.05 at ≤ 4.5, and the answer is not merely "not
yet". The best 4-bit-payload design is short by 0.0335 of ratio, and §10 shows
that no rearrangement of grouping, scale scheme or codebook closes a gap of that
size — the geometric decay of the grouping lever caps it at ≈0.013 of additional
ratio, and the rate–distortion gap says the loss is a power law in bits, not a
constant overhead a cleverer format could absorb. Four bits is not 0.7 bits short;
it is one full bit short.

---

## 2. Every format, with real bits per weight

Real bits/weight is computed from the **packed byte length**, not from the format
description: `bits = 8 × packed_bytes / n_weights`, with
`n_weights = 313,786,368` (gate_proj, up_proj, down_proj × 24 layers). Metadata
is inside that number — fp16 scales, zero points, sub-scales, sub-minima, outlier
indices, flags, and the JSON frame header.

**Scope:** these are FFN weights only — 313.8 M of the model's 494.0 M parameters
(63.5%). Embeddings and attention stay fp32, as the brief specifies. So the
"× INT8" and "× fp32" columns are ratios *within the FFN*. At whole-model scale
`E_superblock` gives **854 MiB** against 1,885 MiB all-fp32 (0.45×) and 987 MiB
for the same model with an INT8 FFN (0.87×): the untouched 180 M parameters
dominate, so the FFN savings are diluted. Anyone quoting "4× smaller model" from
this table would be wrong twice — once for the metadata and once for the scope.
The metadata error depends on the reference: nominal 4-bit is 4× smaller than
fp16, and `E`'s real 4.45 b/w delivers **3.60×**, not 4×; against fp32 the same
format delivers **7.19×**, not the nominal 8×. And an FFN-only 7.19× becomes
0.45× of the whole model's fp32 size, because two thirds of the parameters are
untouched.

<!-- BEGIN MAIN -->
| format | real b/w | packed MiB | × INT8 | × fp32 | SQNR dB | NRMSE | saturate % | r1 ratio | r1 95% CI | r2 ratio | r2 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `A_uniform_g128` | **4.1253** | 154.3 | 0.516× | 0.1289× | 17.82 | 0.1285 | 0.0000 | 1.2255 | [1.2065, 1.2438] | 1.2247 | [1.2056, 1.2448] |
| `B_uniform_g64` | **4.2502** | 159.0 | 0.531× | 0.1328× | 18.75 | 0.1155 | 0.0000 | 1.1505 | [1.1383, 1.1619] | 1.1535 | [1.1345, 1.1710] |
| `C_uniform_g32` | **4.5003** | 168.3 | 0.563× | 0.1406× | 19.80 | 0.1023 | 0.0000 | 1.1251 | [1.1149, 1.1358] | 1.1309 | [1.1140, 1.1484] |
| `D_asym_g32` | **4.6253** | 173.0 | 0.578× | 0.1445× | 21.58 | 0.0833 | 0.0001 | 1.0697 | [1.0606, 1.0793] | 1.0719 | [1.0635, 1.0805] |
| `E_superblock` | **4.4497** | 166.4 | 0.556× | 0.1391× | 21.78 | 0.0814 | 0.0305 | 1.0835 | [1.0713, 1.0969] | 1.0911 | [1.0823, 1.1008] |
| `E2_superblock_fp16scale` | **4.6938** | 175.6 | 0.587× | 0.1467× | 21.79 | 0.0813 | 0.0294 | 1.0746 | [1.0630, 1.0880] | 1.0857 | [1.0768, 1.0951] |
| `F_mixed_block` | **8.5316** | 319.1 | 1.066× | 0.2666× | 44.96 | 0.0056 | 0.0000 | 1.0011 | [1.0004, 1.0018] | 1.0000 | [0.9993, 1.0008] |
| `F_mixed_int46` | **6.5316** | 244.3 | 0.816× | 0.2041× | 32.72 | 0.0231 | 0.0000 | 1.0068 | [1.0041, 1.0096] | 1.0108 | [1.0085, 1.0131] |
| `G_outlier_k1` | **4.5281** | 169.4 | 0.566× | 0.1415× | 20.00 | 0.1000 | 0.0000 | 1.1204 | [1.1107, 1.1304] | 1.1243 | [1.1079, 1.1414] |
| `G_outlier_k2` | **4.5429** | 169.9 | 0.568× | 0.1420× | 20.14 | 0.0983 | 0.0000 | 1.1186 | [1.1090, 1.1287] | 1.1199 | [1.1035, 1.1368] |
| `G_outlier_k4` | **4.5726** | 171.0 | 0.572× | 0.1429× | 20.37 | 0.0959 | 0.0000 | 1.1174 | [1.1068, 1.1279] | 1.1215 | [1.1041, 1.1403] |
| `G_outlier_k8` | **4.6319** | 173.3 | 0.579× | 0.1447× | 20.70 | 0.0923 | 0.0000 | 1.1049 | [1.0946, 1.1154] | 1.1090 | [1.0934, 1.1252] |
| `P_lloyd_g32` | **4.5003** | 168.3 | 0.563× | 0.1406× | 21.42 | 0.0850 | 0.0000 | 1.0843 | [1.0719, 1.0956] | 1.0813 | [1.0704, 1.0926] |
| `P_uniform_g32_i5` | **5.5003** | 205.7 | 0.688× | 0.1719× | 26.41 | 0.0478 | 0.0000 | 1.0324 | [1.0260, 1.0389] | 1.0269 | [1.0212, 1.0320] |
| `P_uniform_g32_i6` | **6.5003** | 243.2 | 0.813× | 0.2031× | 32.72 | 0.0231 | 0.0000 | 1.0068 | [1.0041, 1.0096] | 1.0108 | [1.0085, 1.0131] |
| `P_uniform_g16` | **5.0003** | 187.0 | 0.625× | 0.1563× | 21.07 | 0.0884 | 0.0000 | 1.0751 | [1.0659, 1.0843] | 1.0836 | [1.0726, 1.0954] |
| `P_uniform_g8` | **6.0002** | 224.4 | 0.750× | 0.1875× | 22.67 | 0.0735 | 0.0000 | 1.0575 | [1.0494, 1.0659] | 1.0572 | [1.0487, 1.0652] |
| `P_int8_g32` | **8.5002** | 318.0 | 1.063× | 0.2656× | 44.96 | 0.0056 | 0.0000 | 1.0011 | [1.0004, 1.0018] | 1.0000 | [0.9993, 1.0008] |
<!-- END MAIN -->

`packed_bytes` for reference: INT8 = 299.2 MiB, fp32 = 1197.0 MiB. The eleven
formats between 4.1 and 4.7 b/w store **0.52–0.59× of INT8** and **13–15% of
fp32**; the rate probes at the bottom of the table deliberately spend more, up to
1.06× of INT8 for `P_int8_g32`, which is the format they are calibrated against.

The measured figure is cross-checked against the hand-computed metadata bill. For
`C_uniform_g32` the payload is *exactly* 4.5 bits/weight and the 0.0003 excess is
the frame header (137 bytes × 72 tensors = 9,864 bytes, amortised over 313.8 M
weights). For `E_superblock` the arithmetic is more interesting, and the naive
bill is wrong:

* The *nominal* bill is `(16+16)/256 + (6+4)/32 = 0.4375` b/w, giving 4.4375.
* The measured 4.4497 is **0.0122 higher**, and that is not headers. A superblock
  is 256 weights = 8 sub-blocks of 32. `gate_proj`/`up_proj` are 896 columns wide
  = **28 sub-blocks**, which is not a multiple of 8, so each row pads to 32 slots
  and **4 of those 32 slots are empty**. The `d`/`dmin` pair is stored per
  superblock, so that padding costs 4 unused 32-bit pairs per row:
  `(16+16)/224 = 0.1429` b/w instead of 0.125 on gate/up — those two projections
  land at 4.45536 — while `down_proj` (4864 cols = 152 sub-blocks, exactly 19
  superblocks) pays the nominal 0.125 and lands at 4.43750. Weighted over the FFN
  that is **4.44940 b/w**, and the remaining 0.0003 is the 174-byte frame header
  per tensor. The measured 4.4497 closes the bill.
* **So the honest statement is "E costs 4.45 b/w because 896 is not divisible by
  256."** Choosing a superblock size that divides the column count would recover
  0.0057 b/w on two thirds of the FFN, and that is invisible in the nominal
  metadata bill — which is exactly why this report computes bits/weight from
  packed bytes rather than from the format description.

### 2.1 The formats, defined

Every row below is generated from the codec's own `spec_for(name)` string, so the
description cannot drift away from the implementation that produced the numbers.
All codecs round with **round-half-to-even** on the value the decoder will
actually reconstruct (see §4), and all are signed two's-complement or
affine-with-minimum as stated.

<!-- BEGIN SPEC -->
| format | design | signed semantics | reconstruction | representable range | rounding | metadata (nominal) | measured b/w |
|---|---|---|---|---|---|---|---|
| `A_uniform_g128` | uniform symmetric INT4, one fp16 scale per 128 weights along the input dim | 4-bit two's complement, q in [-7,+7] | w_hat = s_g * q, with s_g stored as fp16 | [-7*s_g, +7*s_g]: within one fp16 ulp of [-amax_g, +amax_g] | RNE | 16-bit fp16 scale / 128 weights = 0.125 b/w | **4.1253** |
| `B_uniform_g64` | uniform symmetric INT4, one fp16 scale per 64 weights | 4-bit two's complement, q in [-7,+7] | w_hat = s_g * q, with s_g stored as fp16 | [-7*s_g, +7*s_g]: within one fp16 ulp of [-amax_g, +amax_g] | RNE | 16-bit fp16 scale / 64 weights = 0.25 b/w | **4.2502** |
| `C_uniform_g32` | uniform symmetric INT4, one fp16 scale per 32 weights | 4-bit two's complement, q in [-7,+7] | w_hat = s_g * q, with s_g stored as fp16 | [-7*s_g, +7*s_g]: within one fp16 ulp of [-amax_g, +amax_g] | RNE | 16-bit fp16 scale / 32 weights = 0.5 b/w | **4.5003** |
| `D_asym_g32` | asymmetric INT4 with zero point, one fp16 scale + 4-bit zp per 32 weights | unsigned q in [0,15], zp in [0,15] | w_hat = s_g * (q - z_g) | [min_g, max_g], step (max_g-min_g)/15 rounded to fp16 | RNE against the stored fp16 scale; group min/max pinned to codes 0/15 | 16-bit scale + 4-bit zp per 32 weights = 0.625 b/w | **4.6253** |
| `E_superblock` | 256-weight superblock; 32-weight sub-blocks; 6-bit sub-scale, 4-bit sub-minimum, both relative to per-superblock fp16 d/dmin; 4-bit codes | unsigned q in [0,15] with per-sub-block affine min; min stored as an unsigned magnitude (a sub-block min is always <= 0, so a sign bit is dead) | w_hat = (d*s6_j)*q - dmin*m6_j | per sub-block: [-dmin*m6_j, -dmin*m6_j + 15*d*s6_j] | RNE | (16+16)/256 + (6+4)/32 = 0.4375 b/w (+ byte padding) | **4.4497** |
| `E2_superblock_fp16scale` | ablation of E with the 6-bit sub-scale replaced by fp16 (isolates the cost of quantising the sub-scale) | unsigned q in [0,15] with per-sub-block affine minimum | w_hat = shat_j*q + minhat_j, with shat_j stored as fp16 and minhat_j = -dmin*m6_j | per sub-block: [minhat_j, minhat_j + 15*shat_j] | RNE against the stored fp16 sub-scale and the reconstructed minimum | 16/256 (dmin) + 16/32 (fp16 sub-scale) + 4/32 (m6) = 0.6875 b/w | **4.6938** |
| `F_mixed_block` | per 32-weight block, INT4 if the block's INT4 relative RMS error <= tau, else INT8; one fp16 scale per block; 1 flag bit per block | 4-bit or 8-bit two's complement per block | w_hat = s_b * q | [-amax_b, +amax_b] with 7 or 127 levels | RNE | 16-bit scale + 1-bit flag per 32 weights = 0.53125 b/w (plus INT8 blocks) | **8.5316** |
| `F_mixed_int46` | ablation, not in the brief: F_mixed_block with a 6-bit INT4 escape instead of 8-bit, so a promoted block costs 2 extra bits/weight rather than 4 and the 4.5 b/w budget can admit some blocks | 4-bit or 6-bit two's complement per block | w_hat = s_b * q | [-amax_b, +amax_b] with 7 or 31 levels | RNE | 16-bit scale + 1-bit flag per 32 weights = 0.53125 b/w (plus 6-bit blocks) | **6.5316** |
| `G_outlier_k1` | INT4 body, group 32, symmetric; the k largest-|w| weights per output row are removed from the body, stored as int8 with a per-row fp16 scale and an explicit index | 4-bit two's complement body, signed int8 outliers | w_hat = s_g*q for body positions; s8_row*q8 at the k stored indices | body [-7*s_g, +7*s_g]; outliers [-127*s8_row, +127*s8_row], where s8_row = (largest stored outlier in that row)/127 | RNE | 0.5 b/w body scale + 16/row (outlier scale) + k*(index_bits+8)/row (index + int8 value) | **4.5281** |
| `G_outlier_k2` | INT4 body, group 32, symmetric; the k largest-|w| weights per output row are removed from the body, stored as int8 with a per-row fp16 scale and an explicit index | 4-bit two's complement body, signed int8 outliers | w_hat = s_g*q for body positions; s8_row*q8 at the k stored indices | body [-7*s_g, +7*s_g]; outliers [-127*s8_row, +127*s8_row], where s8_row = (largest stored outlier in that row)/127 | RNE | 0.5 b/w body scale + 16/row (outlier scale) + k*(index_bits+8)/row (index + int8 value) | **4.5429** |
| `G_outlier_k4` | INT4 body, group 32, symmetric; the k largest-|w| weights per output row are removed from the body, stored as int8 with a per-row fp16 scale and an explicit index | 4-bit two's complement body, signed int8 outliers | w_hat = s_g*q for body positions; s8_row*q8 at the k stored indices | body [-7*s_g, +7*s_g]; outliers [-127*s8_row, +127*s8_row], where s8_row = (largest stored outlier in that row)/127 | RNE | 0.5 b/w body scale + 16/row (outlier scale) + k*(index_bits+8)/row (index + int8 value) | **4.5726** |
| `G_outlier_k8` | INT4 body, group 32, symmetric; the k largest-|w| weights per output row are removed from the body, stored as int8 with a per-row fp16 scale and an explicit index | 4-bit two's complement body, signed int8 outliers | w_hat = s_g*q for body positions; s8_row*q8 at the k stored indices | body [-7*s_g, +7*s_g]; outliers [-127*s8_row, +127*s8_row], where s8_row = (largest stored outlier in that row)/127 | RNE | 0.5 b/w body scale + 16/row (outlier scale) + k*(index_bits+8)/row (index + int8 value) | **4.6319** |
| `P_lloyd_g32` | probe: 16-level non-uniform Lloyd-Max codebook (global, shared), fp16 scale per 32 weights | 4-bit code into a signed codebook | w_hat = centroid[q] * s_g, s_g = amax_g / max(centroid) | [-amax_g, +amax_g]: the outermost centroid is 2.738, so the per-group scale is amax_g/2.738 rather than amax_g/4 | nearest centroid | 16/32 b/w + 32 bytes codebook per tensor | **4.5003** |
| `P_uniform_g32_i5` | probe: uniform symmetric INT5, group 32 (walks the rate axis to locate the 1.05 crossing; not a candidate format) | 5-bit two's complement, q in [-15,+15] | w_hat = s_g * q | [-15*s_g, +15*s_g] | RNE | 16-bit scale / 32 weights = 0.5 b/w | **5.5003** |
| `P_uniform_g32_i6` | probe: uniform symmetric INT6, group 32 (walks the rate axis to locate the 1.05 crossing; not a candidate format) | 6-bit two's complement, q in [-31,+31] | w_hat = s_g * q | [-31*s_g, +31*s_g] | RNE | 16-bit scale / 32 weights = 0.5 b/w | **6.5003** |
| `P_uniform_g16` | probe: uniform symmetric INT4, group 16 (changes grouping at fixed 4-bit codes; locates the 1.05 crossing along the grouping axis) | 4-bit two's complement, q in [-7,+7] | w_hat = s_g * q, with s_g stored as fp16 | [-7*s_g, +7*s_g]: within one fp16 ulp of [-amax_g, +amax_g] | RNE | 16-bit fp16 scale / 16 weights = 1.0 b/w | **5.0003** |
| `P_uniform_g8` | probe: uniform symmetric INT4, group 8 (changes grouping at fixed 4-bit codes; locates the 1.05 crossing along the grouping axis) | 4-bit two's complement, q in [-7,+7] | w_hat = s_g * q, with s_g stored as fp16 | [-7*s_g, +7*s_g]: within one fp16 ulp of [-amax_g, +amax_g] | RNE | 16-bit fp16 scale / 8 weights = 2.0 b/w | **6.0002** |
| `P_int8_g32` | probe: uniform symmetric INT8, group 32 (reference point; isolates code width at the finest grouping that stays near the 4-bit budget) | 8-bit two's complement, q in [-127,+127] | w_hat = s_g * q, with s_g stored as fp16 | [-127*s_g, +127*s_g]: within one fp16 ulp of [-amax_g, +amax_g] | RNE | 16-bit fp16 scale / 32 weights = 0.5 b/w | **8.5002** |
<!-- END SPEC -->

Two notes on reading the table. First, `representable_range` is stated against the
*stored* scale, which is fp16, so it is within one fp16 ulp of `[-amax_g, +amax_g]`
rather than exactly equal to it; the difference is what makes saturation possible
at all in principle (§8). Second, the metadata column is the **nominal** bill
computed from the format description. The `measured b/w` column is computed from
packed bytes and is the only figure used anywhere else in this report — the two
differ by byte padding and frame headers, and for `E_superblock` they differ by
more than that for the reason given above.

---

## 3. Would calling each format "4-bit" be honest?

<!-- BEGIN HONESTY -->
| format | how it would be labelled | real b/w | overhead vs label | honest? |
|---|---|---|---|---|
| `A_uniform_g128` | "INT4" | **4.1253** | +3.1% | borderline — understates storage |
| `B_uniform_g64` | "INT4" | **4.2502** | +6.3% | borderline — understates storage |
| `C_uniform_g32` | "INT4" | **4.5003** | +12.5% | **no** — 13% more storage than the label implies |
| `D_asym_g32` | "INT4" | **4.6253** | +15.6% | **no** — 16% more storage than the label implies |
| `E_superblock` | "4-bit" | **4.4497** | +11.2% | **no** — 11% more storage than the label implies |
| `E2_superblock_fp16scale` | "4-bit" | **4.6938** | +17.3% | **no** — 17% more storage than the label implies |
| `F_mixed_block` | "4-bit, few 8-bit blocks" | **8.5316** | +113.3% | **no, badly** — 113% over: an 8.5-bit format |
| `F_mixed_int46` | "4/6-bit mixed" | **6.5316** | +63.3% | **no, badly** — 63% over: a 6.5-bit format |
| `G_outlier_k1` | "4-bit + 1 outlier/row" | **4.5281** | +13.2% | **no** — 13% more storage than the label implies |
| `G_outlier_k2` | "4-bit + 2 outliers/row" | **4.5429** | +13.6% | **no** — 14% more storage than the label implies |
| `G_outlier_k4` | "4-bit + 4 outliers/row" | **4.5726** | +14.3% | **no** — 14% more storage than the label implies |
| `G_outlier_k8` | "4-bit + 8 outliers/row" | **4.6319** | +15.8% | **no** — 16% more storage than the label implies |
| `P_lloyd_g32` | "4-bit non-uniform" | **4.5003** | +12.5% | **no** — 13% more storage than the label implies |
| `P_uniform_g32_i5` | "INT5" | **5.5003** | +10.0% | **no** — 10% more storage than the label implies |
| `P_uniform_g32_i6` | "INT6" | **6.5003** | +8.3% | **no** — 8% more storage than the label implies |
| `P_uniform_g16` | "INT4, g16" | **5.0003** | +25.0% | **no** — 25% more storage than the label implies |
| `P_uniform_g8` | "INT4, g8" | **6.0002** | +50.0% | **no, badly** — 50% over: a 6.0-bit format |
| `P_int8_g32` | "INT8" | **8.5002** | +6.3% | borderline — understates storage |
<!-- END HONESTY -->

Short version: **only the two coarsest-grouped uniform formats come close to
their label** — `A_uniform_g128` at +3.1% and `B_uniform_g64` at +6.3%, both
borderline rather than honest. The genuine 4-bit-code formats are a 4-bit
*payload* wrapped in 0.13–0.69 bits of metadata per weight: 0.13 for `A`, 0.25
for `B`, 0.45 for `E`, 0.50 for `C` and `P_lloyd_g32`, 0.53–0.63 for the `G`
family, 0.63 for `D`, 0.69 for `E2`. Calling `E2_superblock_fp16scale` "4-bit"
while it stores 4.69 bits per weight understates the memory by 17%. At 100 B
parameters that is 8 GB of silicon.

The grouping probes are worse still, because they buy granularity rather than
codes: `P_uniform_g16` stores 5.00 b/w and `P_uniform_g8` stores 6.00 b/w while
both are "4-bit" by code width. Neither is a format anyone would ship under that
label, and both are in the table only to show that grouping is the weaker lever
(§6).

The honest phrasing is "4-bit codes, 4.45 bits per weight" — which is what this
report uses.

---

## 4. Correctness: how these numbers were made trustworthy

A quantisation study fails quietly when the code has a bug, so the codecs are
tested harder than the results need. `tests/phase5/test_agent_a_quant.py` — **54
tests**.

**Round-trip exactness.** `pack_fixed`/`unpack_fixed` are proven exact for every
width used (1,2,3,4,5,6,7,8,9,10,12,16,32), exhaustively where `2**width ≤ 4096`
and on corners plus 4,096 random codes otherwise. Every codec's
`decode(encode(x))` is re-encoded and compared, on synthetic tensors (zeros, all
negative, all positive, ±max, one-hot, 1e-30, 1e4, alternating) and on real FFN
tensors.

**NaN/Inf are rejected, not propagated.** `_require_finite` raises
`ValueError("weight tensor contains N non-finite values; refusing")`. A scale too
large for binary16 raises `ValueError("fp16 scale overflow: max |value| = … >
65504")` instead of silently becoming `+inf`.

**Metadata is counted, not estimated.** One test reconstructs each codec's
metadata bill from first principles and asserts it equals the measured body bits
to within 32 bits of padding; a second asserts the frame header is under 0.1% of
payload on a realistic tensor, so it provably amortises.

**The error is measured on the quantised tensor.** A dedicated test asserts
`decode(payload) != input`, that the error is positive, and that the published
NRMSE recomputes from the decoded array. This is the guard against the classic
bug of computing error on a tensor that was never quantised.

Against the brief's checklist, point by point:

| the brief requires | where it is tested |
|---|---|
| round-trip exact for all representable values | `test_pack_unpack_roundtrip_all_widths` (13 widths), `test_roundtrip_exhaustive_small_tensor` |
| negatives, zeros, ±qmax | `test_roundtrip_extreme_values` (8 adversarial tensors incl. `±max`, all-zero, all-negative) |
| NaN/Inf rejected | `test_nonfinite_rejected[nan/inf/-inf]`, `test_fp16_scale_overflow_is_rejected_not_silently_infinite` |
| random tensors | `test_roundtrip_exhaustive_small_tensor`, `test_quantiser_is_lossy_at_advertised_rate` |
| real weight tensors | `test_roundtrip_real_weights` (3 real FFN tensors incl. the last layer) |
| scale/zero-point reproduce the dequantised tensor | `test_scale_reproduces_dequantised_tensor` (asserts `array_equal`, not approximate) |
| metadata overhead matches packed size exactly | `test_metadata_overhead_matches_packed_size`, `test_bits_per_weight_is_not_understated` |
| error never measured on an unquantised tensor | `test_error_is_measured_on_the_quantised_tensor` |
| no baseline with a different tokenizer/dataset/window set | in-run guard (below) + `test_consolidate_refuses_mismatched_*` (3 tests) |
| Gate-1: physical overwrite, unmodified forward, restore in `finally` | `test_weight_overwrite_restores_originals` (also on exception), `test_forward_is_unmodified` |

**The Gate-1 method is itself tested, not just asserted.** `test_forward_is_unmodified`
quantises with a deliberately coarse 2-bit format, checks the logits actually
change (so the overwrite is real and reaches the forward pass), then restores and
requires the logits to reproduce **exactly**. A no-op or a hook-based shim would
pass the first half and fail the second.

**Guards against comparing incomparable baselines.** The run reads Phase-4's
`a2_baseline.json`, compares per-window NLL window-for-window, and **refuses to
continue** if any window differs by more than 1e-4 — this is what caught the fact
that the fp32 denominator reproduces to 5.7e-5 (§5). Consolidating per-format
files refuses to merge sources whose window set, seed, or fp32 denominator
disagree. A ratio is only meaningful against the denominator it was divided by.

**Four real defects were found this way**, all fixed:

1. **Quantising against a float64 grid that the decoder never uses.** Every codec
   computed its scale in float64 and then stored it as fp16. fp16 rounds the
   step by up to 0.05%, so a group's extremes no longer landed on the end codes,
   the grid shrank on re-encode, and the measured error *understated* the truth.
   Worse, `saturated_frac` became structurally zero, so clipping was never
   actually measured. Fixed by rounding the scale to fp16 **first** and choosing
   codes against that value, then pinning the extremes to codes 0/15.
   Found by `D_asym_g32` failing to re-encode on real weights: 6,925 of 4,358,144
   elements moved, max relative 6.7%.
2. **A wasted sign bit.** `E_superblock` stored its 4-bit sub-minimum as a
   *signed* value with bias 8. A sub-block minimum is always ≤ 0, so the sign bit
   was dead and only 8 of 16 magnitudes were usable. Storing the magnitude
   unsigned halved the minimum's quantisation error; E then beat `C_uniform_g32`
   on **both** axes (4.4497 vs 4.5003 b/w, NRMSE 0.0814 vs 0.1023).
3. **A dead 16-bit field** in `E2_superblock_fp16scale`: the superblock `d` was
   packed but the decoder used only the fp16 sub-scale. 0.125 b/w of pure
   overhead, removed.
4. **A strawman probe.** `P_lloyd_g32` scaled by `amax/4` when the outermost
   Lloyd–Max centroid is 2.738, wasting 30% of the range and making the
   non-uniform probe score *worse* than uniform. Fixed to `amax/max(centroid)`.

Two independent audits also flagged defects, now fixed and regression-tested:
`pack_fixed`'s 16/32-bit paths emitted little-endian bytes while the docstring
promised MSB-first (harmless today — no shipped codec exceeds 13-bit indices —
but it would corrupt the first 16-bit index format), and the SQNR contract's
`"undefined_0_0"` and `"-inf"` sentinels were unimplemented.

---

## 5. The fp32 baseline, and the two window sets

**Measured fp32 baseline: region1 PPL 19.31884134083508, region2 PPL
16.780255232413055**, 10,220 tokens each.

Phase 4 published 19.319852919607456 for the same 20 windows. The difference is
**max |ΔNLL| = 5.68e-05** — a uniform offset from float non-determinism when the
thread count differs from Phase 4's run. That is **19× smaller than the smallest
effect reported here** (`P_int8_g32`, Δln PPL 1.07e-03) and **552× smaller than
the 0.0314 NLL gap that separates `E_superblock` from 1.05**, so it cannot move
any verdict. It is stated rather than hidden, and the 19× figure is the honest
one — a first draft said 300×, which was wrong by an order of magnitude.

**Two independent cross-checks against Phase 4's own quantised rows**, neither of
which was constructed to agree:

| Phase-4 artefact | Phase-4 ratio | my ratio | Δ |
|---|---|---|---|
| `a2_digital.json` `digital_int4w` (INT4 g128, exact activations) | 1.2254703805 | `A_uniform_g128` 1.2254724387 | **2.1e-06** |
| `a2_digital.json` `digital_int8w` (INT8 per-channel) | 1.0015933622 | `P_int8_g32` 1.0010750 | 5.2e-04 |

The first is a near-exact reproduction from a different code path, different
process, and a different quantiser implementation — the strongest evidence
available that my group-128 codec, Gate-1 overwrite and forward pass are correct.
The second differs by 5e-4 (inside both CIs) because Phase 4's INT8 is
*per-channel* (one scale per output row) while mine is group-32, and 96 extra
scales per row is a real, if tiny, accuracy difference rather than a discrepancy.

<!-- BEGIN REGION -->
| format | region1 ratio | region2 ratio | Δ (r2 − r1) | CIs overlap |
|---|---|---|---|---|
| `A_uniform_g128` | 1.2255 [1.2065, 1.2438] | 1.2247 [1.2056, 1.2448] | -0.0007 | yes |
| `B_uniform_g64` | 1.1505 [1.1383, 1.1619] | 1.1535 [1.1345, 1.1710] | +0.0030 | yes |
| `C_uniform_g32` | 1.1251 [1.1149, 1.1358] | 1.1309 [1.1140, 1.1484] | +0.0058 | yes |
| `D_asym_g32` | 1.0697 [1.0606, 1.0793] | 1.0719 [1.0635, 1.0805] | +0.0021 | yes |
| `E_superblock` | 1.0835 [1.0713, 1.0969] | 1.0911 [1.0823, 1.1008] | +0.0077 | yes |
| `E2_superblock_fp16scale` | 1.0746 [1.0630, 1.0880] | 1.0857 [1.0768, 1.0951] | +0.0111 | yes |
| `F_mixed_block` | 1.0011 [1.0004, 1.0018] | 1.0000 [0.9993, 1.0008] | -0.0010 | yes |
| `F_mixed_int46` | 1.0068 [1.0041, 1.0096] | 1.0108 [1.0085, 1.0131] | +0.0039 | yes |
| `G_outlier_k1` | 1.1204 [1.1107, 1.1304] | 1.1243 [1.1079, 1.1414] | +0.0038 | yes |
| `G_outlier_k2` | 1.1186 [1.1090, 1.1287] | 1.1199 [1.1035, 1.1368] | +0.0014 | yes |
| `G_outlier_k4` | 1.1174 [1.1068, 1.1279] | 1.1215 [1.1041, 1.1403] | +0.0041 | yes |
| `G_outlier_k8` | 1.1049 [1.0946, 1.1154] | 1.1090 [1.0934, 1.1252] | +0.0040 | yes |
| `P_lloyd_g32` | 1.0843 [1.0719, 1.0956] | 1.0813 [1.0704, 1.0926] | -0.0031 | yes |
| `P_uniform_g32_i5` | 1.0324 [1.0260, 1.0389] | 1.0269 [1.0212, 1.0320] | -0.0055 | yes |
| `P_uniform_g32_i6` | 1.0068 [1.0041, 1.0096] | 1.0108 [1.0085, 1.0131] | +0.0039 | yes |
| `P_uniform_g16` | 1.0751 [1.0659, 1.0843] | 1.0836 [1.0726, 1.0954] | +0.0085 | yes |
| `P_uniform_g8` | 1.0575 [1.0494, 1.0659] | 1.0572 [1.0487, 1.0652] | -0.0003 | yes |
| `P_int8_g32` | 1.0011 [1.0004, 1.0018] | 1.0000 [0.9993, 1.0008] | -0.0010 | yes |
<!-- END REGION -->

Every format scored on both sets agrees: **all CIs overlap**. Region2 ratios run
−0.53% to +1.03% of region1 (mean +0.24% of the ratio, +0.0027 absolute), and 12
of 18 are higher there, consistent with its lower baseline (16.78 vs 19.32)
turning the same absolute NLL penalty into a larger relative change. The six
formats that come out lower in region2 are `P_uniform_g32_i5` (−0.53%),
`P_lloyd_g32` (−0.28%), `F_mixed_block` (−0.10%), `P_int8_g32` (−0.10%),
`A_uniform_g128` (−0.06%) and `P_uniform_g8` (−0.02%) — a mixture of signs
weighted toward formats whose error is small, which is what a partly ratio-scale
effect predicts rather than a systematic region bias.

**These are not 20 independent observations, and neither set is.** Windows inside
a region are adjacent 512-token slices of one article stream: they share topic,
register and vocabulary, so the per-window NLLs are correlated and the bootstrap
CI is a CI over *windows*, not over text. The second region is a different part
of the same test split — evidence that the effect is not an artefact of one
passage, **not** evidence that it generalises to another corpus or to 7B
parameters.

---

## 6. Where 1.05 actually is: the rate axis

The brief asks not only whether 4.5 bits works but where the boundary is. The
table below sorts every scored format by real bits/weight, so the rate axis can
be read directly. Two of them (`P_uniform_g32_i5`, `P_uniform_g32_i6`) are
deliberate probes in one family — uniform symmetric, one fp16 scale per 32
weights — that differ from the 4-bit `C_uniform_g32` only in code width, so the
crossing they bracket is attributable to bits alone. The other rows come from
different designs and are included to show that no design reaches the same
accuracy at fewer bits; `P_uniform_g16` and `P_uniform_g8` in particular change
*grouping* at fixed 4-bit codes, and they are what show grouping to be the weaker
lever.

<!-- BEGIN RATE -->
| bits/weight | format | NRMSE | r1 ratio | r1 95% CI | verdict vs 1.05 |
|---|---|---|---|---|---|
| **4.1253** | `A_uniform_g128` | 0.1285 | 1.2255 | [1.2065, 1.2438] | fails by +0.1755 |
| **4.2502** | `B_uniform_g64` | 0.1155 | 1.1505 | [1.1383, 1.1619] | fails by +0.1005 |
| **4.4497** | `E_superblock` | 0.0814 | 1.0835 | [1.0713, 1.0969] | fails by +0.0335 |
| **4.5003** | `C_uniform_g32` | 0.1023 | 1.1251 | [1.1149, 1.1358] | fails by +0.0751 |
| **4.5003** | `P_lloyd_g32` | 0.0850 | 1.0843 | [1.0719, 1.0956] | fails by +0.0343 |
| **4.5281** | `G_outlier_k1` | 0.1000 | 1.1204 | [1.1107, 1.1304] | fails by +0.0704 |
| **4.5429** | `G_outlier_k2` | 0.0983 | 1.1186 | [1.1090, 1.1287] | fails by +0.0686 |
| **4.5726** | `G_outlier_k4` | 0.0959 | 1.1174 | [1.1068, 1.1279] | fails by +0.0674 |
| **4.6253** | `D_asym_g32` | 0.0833 | 1.0697 | [1.0606, 1.0793] | fails by +0.0197 |
| **4.6319** | `G_outlier_k8` | 0.0923 | 1.1049 | [1.0946, 1.1154] | fails by +0.0549 |
| **4.6938** | `E2_superblock_fp16scale` | 0.0813 | 1.0746 | [1.0630, 1.0880] | fails by +0.0246 |
| **5.0003** | `P_uniform_g16` | 0.0884 | 1.0751 | [1.0659, 1.0843] | fails by +0.0251 |
| **5.5003** | `P_uniform_g32_i5` | 0.0478 | 1.0324 | [1.0260, 1.0389] | passes (5.50 b/w) |
| **6.0002** | `P_uniform_g8` | 0.0735 | 1.0575 | [1.0494, 1.0659] | fails by +0.0075 |
| **6.5003** | `P_uniform_g32_i6` | 0.0231 | 1.0068 | [1.0041, 1.0096] | passes (6.50 b/w) |
| **6.5316** | `F_mixed_int46` | 0.0231 | 1.0068 | [1.0041, 1.0096] | passes (6.53 b/w) |
| **8.5002** | `P_int8_g32` | 0.0056 | 1.0011 | [1.0004, 1.0018] | passes (8.50 b/w) |
| **8.5316** | `F_mixed_block` | 0.0056 | 1.0011 | [1.0004, 1.0018] | passes (8.53 b/w) |
<!-- END RATE -->

This is the load-bearing result for anyone who wants to act on it:

* 4.6253 b/w (`D_asym_g32`, the best 4-bit payload measured) → **1.0697**
* 5.5003 b/w (`P_uniform_g32_i5`) → **1.0324**
* 6.5003 b/w (`P_uniform_g32_i6`) → **1.0068**

So the crossing is **bracketed from both sides**: 4.6253 b/w fails and 5.5003 b/w
passes, with nothing measured in between. **The answer to "how many bits" is
between 4.6 and 5.5, and the cheapest format that passes is 5.5 b/w** — with
5.5003 being 5 code bits plus 0.5003 of scale metadata, i.e. a nominal INT5.
Nobody should design a 4-bit weight array on the strength of this study, but a
5-bit one is defensible: 5.5003 b/w buys 1.0324 [1.0260, 1.0389], and the miss at
4.5 b/w (0.0335 of ratio) costs about one extra bit per weight to clear.

Two rows in that table are worth more than the curve they sit on, because they
show *which* knob does the work:

* `P_uniform_g8` (6.0002 b/w, group 8, **four** bits per weight) reaches only
  **1.0575** — it fails, at *more* storage than `P_uniform_g32_i5` (5.5003 b/w,
  group 32, **five** bits) which reaches 1.0324. Shrinking the group from 32
  weights to 8 spends half a bit and buys less accuracy than adding one code bit
  costs. Grouping is the weaker lever — the same conclusion Phase 4 reached
  from the other direction (its g128 → g32 buys 0.126 of ratio for +0.375 b/w)
  and the one the brief's initial diagnosis anticipated.
* `P_uniform_g16` (5.0003 b/w) reaches 1.0751 — better than `E_superblock`
  (1.0835 at 4.4497 b/w) but by only 0.0084 of ratio, for 0.55 more bits. So
  neither grouping nor level count alone predicts the ranking; the *metadata
  tax* does. g16 pays 1.0 b/w of scale metadata for 4 payload bits (25%
  overhead) and E pays 0.4375 (11%), which is why E reaches nearly the same
  accuracy on 0.55 fewer bits.

### Why 4 bits fails: the rate–distortion gap

The Shannon memoryless-Gaussian bound `D = σ²·2^(−2R)` says the NRMSE needed
(determined empirically, see below) is reachable at **R ≈ 3.94 b/w**. The bound is
therefore *not* the obstacle: 4 bits should be enough, and it is not. Every format
here spends more than the bound requires — 0.83 bits at best (`E_superblock`),
1.0–1.2 for most, and 2.2 for `P_uniform_g8`, whose 32-weight groups pay a full
1.0 b/w of scale metadata:

<!-- BEGIN GAP -->
| format | R (b/w) | achieved NRMSE | Gaussian bound √(2^−2R) | gap (bits) |
|---|---|---|---|---|
| `A_uniform_g128` | 4.1253 | 0.1285 | 0.0573 | 1.166 |
| `B_uniform_g64` | 4.2502 | 0.1155 | 0.0525 | 1.137 |
| `E_superblock` | 4.4497 | 0.0814 | 0.0458 | **0.832** ← most efficient |
| `C_uniform_g32` | 4.5003 | 0.1023 | 0.0442 | 1.211 |
| `P_lloyd_g32` | 4.5003 | 0.0850 | 0.0442 | 0.943 |
| `G_outlier_k1` | 4.5281 | 0.1000 | 0.0433 | 1.206 |
| `G_outlier_k2` | 4.5429 | 0.0983 | 0.0429 | 1.197 |
| `G_outlier_k4` | 4.5726 | 0.0959 | 0.0420 | 1.190 |
| `D_asym_g32` | 4.6253 | 0.0833 | 0.0405 | 1.040 |
| `G_outlier_k8` | 4.6319 | 0.0923 | 0.0403 | 1.194 |
| `E2_superblock_fp16scale` | 4.6938 | 0.0813 | 0.0386 | 1.074 |
| `P_uniform_g16` | 5.0003 | 0.0884 | 0.0312 | 1.501 |
| `P_uniform_g32_i5` | 5.5003 | 0.0478 | 0.0221 | 1.113 |
| `P_uniform_g8` | 6.0002 | 0.0735 | 0.0156 | 2.234 |
| `P_uniform_g32_i6` | 6.5003 | 0.0231 | 0.0110 | 1.066 |
| `F_mixed_int46` | 6.5316 | 0.0231 | 0.0108 | 1.097 |
| `P_int8_g32` | 8.5002 | 0.0056 | 0.0028 | 1.032 |
| `F_mixed_block` | 8.5316 | 0.0056 | 0.0027 | 1.064 |
<!-- END GAP -->

`E_superblock` is the most efficient format measured (0.83 bits of waste) and
still needs R ≈ 4.8 b/w to reach the target NRMSE. The waste is the price of
*scalar* coding. `D = σ²·2^(−2R)` is the rate–distortion function of a memoryless
Gaussian source: it is a lower bound over **all** codes, and it is approached only
by vector quantisation over long blocks, which can spend bits on the *direction*
of a weight vector as well as its magnitude. Every format here spends its bits one
weight at a time against a shared scale, so it can only encode magnitude within a
group, and the 0.83–2.2 bits of gap is what that restriction costs. Closing the
gap would require vector or lattice quantisation with a codebook indexed jointly
across a block — a much larger metadata and decode-time problem than anything in
this report, and not something a per-weight bit width can buy.

Note the gap does **not** shrink as the rate rises (`P_uniform_g32_i6` still
wastes 1.07 bits at 6.5 b/w), which is the signature of a *power-law* loss rather
than a constant overhead: doubling the levels keeps buying the same fractional
reduction, so precision has to be bought linearly in bits. That is why the fix
for 1.05 is "spend 5–6 bits", not "design a cleverer 4-bit code".

### Why the model is hard: the weight distribution

Measured over all 72 FFN matrices:

* Crest factor (max |w| ÷ row RMS), median: gate 3.58, up 3.57, down 4.42.
* Kurtosis: 4.94 / 4.82 / 4.80 (Gaussian = 3.0) — mildly heavy-tailed.
* Fraction beyond 5σ: gate 4.3e-04, up 2.0e-04, down 2.8e-04.

The brief states "zero weights beyond 5σ". That is **slightly too strong**: there
are 0.02–0.04% of weights beyond 5σ, i.e. roughly 2–4 per 10,000 — 44,821 in
`gate_proj`, 20,597 in `up_proj`, 29,057 in `down_proj` out of 104,595,456 each.
The conclusion it supports still holds — almost nothing lives in a tail that a
finer group could isolate — but the precise claim is "essentially nothing beyond
5σ".

This is also the measurement that kills `G_outlier_aware` in advance: a format
that pays 0.04–0.18 b/w to store per-row outliers is buying insurance against a
population that is 0.02–0.04% of the tensor, and §7.2 shows it does not pay.

---

## 7. Two formats the brief asked for that do not survive contact with the data

### 7.1 `F_mixed_block` is not mixed

`F_mixed_block` promotes a 32-weight block from INT4 to INT8 when the block's
relative RMS error exceeds τ. The threshold was fixed **before any Phase-5
perplexity existed**, from two independent rules:

* **Distortion rule**: fit `ratio ≈ 1 + c·NRMSE²` to Phase-4's measured INT4
  g64/g32 anchors → `c = 11.7`, NRMSE for 1.05 = 0.0653, so τ = 0.0326.
* **Rate rule**: the all-INT4 group-32 base already costs 4.5003 b/w and one INT8
  block costs +4 b/w, so a 4.5 b/w budget affords **0.0%** promotion.

The two rules contradict each other, and the data explains why. Measured over all
**9,805,824** blocks: min error 0.0428, p5 0.0745, p25 0.0866, p50 0.0969,
p75 0.1095, p95 0.1338, max 0.2667. The minimum block error is **0.0428** — above
τ = 0.0326 — so τ promotes **100% of blocks**. Every block becomes INT8.

Therefore `F_mixed_block` is **8.5316 b/w** (INT8 plus a 1-bit flag that is dead
weight) and `F_mixed_int46` is **6.5316 b/w**. Neither is a mixed-precision
format, and neither is a 4-bit format. Both are excluded from every conclusion
about *mixed-precision* designs; they appear in the tables because a format that
degrades to a constant is itself the finding. This was a genuine bug in the
harness: `derive_tau` originally reported τ and the
affordable fraction without ever measuring what τ promoted. It now computes the
promotion fraction and prints the contradiction explicitly.

That diagnosis makes a **falsifiable prediction, and the measurement confirms
it**: with 100% of blocks promoted, `F_mixed_int46` must be numerically identical
to plain uniform INT6 group-32 — and it is. Its region1 ratio is 1.0068
[1.0041, 1.0096] and region2 1.0108 [1.0085, 1.0131], matching `P_uniform_g32_i6`
(6.5003 b/w) to four decimal places; the only difference between the two formats
is the 0.0313 b/w of dead flag bits (6.5316 vs 6.5003). This is the strongest
available check that the Gate-1 overwrite path, the codecs and the forward pass
are all doing what the report claims: two independently parameterised formats
that must coincide, do.

Promotion sweep, for completeness — no threshold both promotes usefully and
respects 4.5 b/w, because block errors are **homogeneous** (p5 to p95 spans only
1.8×):

<!-- BEGIN SWEEP -->
| τ (block NRMSE threshold) | blocks promoted to INT8 | b/w with an INT8 escape | b/w with a 6-bit escape |
|---|---|---|---|
| 0.030 | 100.00% | 8.500 | 6.500 |
| 0.050 | 100.00% | 8.500 | 6.500 |
| 0.065 | 99.47% | 8.479 | 6.489 |
| 0.080 | 88.07% | 8.023 | 6.261 |
| 0.100 | 42.90% | 6.216 | 5.358 |
| 0.120 | 12.71% | 5.008 | 4.754 |
| 0.150 | 1.78% | 4.571 | 4.536 |

Block NRMSE over 9,805,824 blocks: min 0.042856, p5 0.0745, p25 0.0866, p50 0.0969, p75 0.1095, p95 0.1338, max 0.2666.
<!-- END SWEEP -->

### 7.2 `G_outlier_aware` pays for a problem this model does not have

Storing the k largest-magnitude weights per row at INT8 with explicit indices
removes all body saturation (measured clipping is exactly 0 for every k). But it
does not buy enough accuracy to matter: `G_outlier_k4` reaches 20.37 dB / 1.1174
at 4.5726 b/w, worse than both `D_asym_g32` (21.58 dB / 1.0697 at 4.6253) and
`E_superblock` (21.78 dB / 1.0835 at 4.4497). The side channel costs 0.008–0.18
b/w per weight *depending on the projection* and rescues less error than simply
widening the code. This is consistent with §6: there is no outlier population to
remove — measured beyond-5σ mass is 2–4 weights per 10,000.

The index width is projection-dependent, and this is the format's real weakness:
`ceil(log2(columns))` is 10 bits for the 896-wide gate/up and 13 bits for the
4864-wide `down_proj`, so the *same* k costs 5× more per weight in gate/up than
in down (a 4864-wide row amortises one index over 5.4× more weights). Analytic
costs, which reproduce the measured bits/weight to four decimals:

| k | gate/up index cost | gate/up total b/w | down index cost | down total b/w |
|---|---|---|---|---|
| 1 | 0.0379 | 4.5379 | 0.0076 | 4.5076 |
| 2 | 0.0580 | 4.5580 | 0.0119 | 4.5119 |
| 4 | 0.0982 | 4.5982 | 0.0206 | 4.5206 |
| 8 | 0.1786 | 4.6786 | 0.0378 | 4.5378 |

The averaged figure is the 4.5281 / 4.5429 / 4.5726 / 4.6319 in the main table.
Note the direction of causation: `G_outlier_k8` is the best of the family
(1.1049) but pays 0.18 b/w in gate/up, which is more than the whole 4.5 budget
had left. Outlier storage is cheap where rows are wide and expensive where they
are narrow, and the projection that needs it least (`down_proj`, already the
lowest-error one) is the one that gets it cheapest.

---

## 8. Clipping and saturation, stated separately

Two different quantities that are easy to confuse:

* **saturated** — a weight fell outside the representable interval and was
  clamped. This is a real error the codec hides.
* **at top code** — a weight landed exactly on the maximum code. This is the
  *intended* encoding of the group maximum, not saturation.

<!-- BEGIN CLIP -->
| format | saturated (clamped) | at top code | at bottom code |
|---|---|---|---|
| `A_uniform_g128` | 0.0000% | 0.6109% | 0.6086% |
| `B_uniform_g64` | 0.0000% | 1.1394% | 1.1348% |
| `C_uniform_g32` | 0.0000% | 2.1230% | 2.1162% |
| `D_asym_g32` | 0.0001% | 4.0272% | 4.0268% |
| `E_superblock` | 0.0305% | 3.9953% | 4.0103% |
| `E2_superblock_fp16scale` | 0.0294% | 3.9919% | 4.0105% |
| `F_mixed_block` | 0.0000% | 1.5858% | 1.5806% |
| `F_mixed_int46` | 0.0000% | 1.6788% | 1.6731% |
| `G_outlier_k1` | 0.0000% | 2.1365% | 2.1302% |
| `G_outlier_k2` | 0.0000% | 2.1492% | 2.1437% |
| `G_outlier_k4` | 0.0000% | 2.1746% | 2.1683% |
| `G_outlier_k8` | 0.0000% | 2.2210% | 2.2146% |
| `P_lloyd_g32` | 0.0000% | 2.5986% | 2.5908% |
| `P_uniform_g32_i5` | 0.0000% | 1.8047% | 1.7988% |
| `P_uniform_g32_i6` | 0.0000% | 1.6788% | 1.6731% |
| `P_uniform_g16` | 0.0000% | 3.9554% | 3.9454% |
| `P_uniform_g8` | 0.0000% | 7.3830% | 7.3673% |
| `P_int8_g32` | 0.0000% | 1.5858% | 1.5806% |
<!-- END CLIP -->

For `A`–`C` and the `G` family, saturation is **exactly zero**, and that is
structural rather than a measurement gap: the scale is stored as fp16, whose
0.05% relative error cannot push a weight past the 7.5-code saturation boundary
when the scale was chosen from that same tensor's maximum. `D_asym_g32` is the
one exception at 0.0001%: an affine grid with a quantised zero point has two
rounded parameters rather than one, so a handful of weights in 313.8 M do fall
outside.

The top-code fractions have a simple reading, and it is worth stating because the
obvious version of it is wrong. A symmetric codec puts the group's largest-|w|
element on **either** +7 **or** −7 depending on its sign, so the expected fraction
on the top code is about `1/(2g)`, not `1/g`: `C_uniform_g32` measures 2.12%
against `1/(2·32)` = 1.56%, and the gap is because the element that lands on +7 is
the largest *positive* weight, which need not be very much smaller than the
largest weight overall. The affine codecs (`D`, `E`, `E2`) place the group maximum
on 15 **and** the minimum on 0 by construction, so both ends fill and their
top-code fractions exceed `1/g` — measured 4.0% against 3.1%. Group size is
visible in the numbers either way: 0.61% at g128, 1.14% at g64, 2.12% at g32,
7.38% at g8.

Only one format genuinely saturates in any material amount, and by design:
`E_superblock` (0.03%, because its sub-scale is quantised to 6 bits and the
4-bit sub-minimum is rounded, so the reconstructed interval no longer contains
every weight). `P_lloyd_g32` shows 0% saturation, which is correct for a codebook
codec: a nearest-centroid index cannot fall outside the codebook, it only fails
to reach the group maximum. Its 2.60% at-top-code figure is the honest measure of
that failure. (An earlier draft of this report listed 5.19% for `P_lloyd_g32`;
that was the at-top **plus** at-bottom histogram sum, i.e. the very conflation
this section is about. The metadata split fixed it.)

The two `F` rows changed in the last revision, and the reason is the same
conflation in a subtler form. `MixedBlock` quantises every block at both widths
to decide which to keep, so at the moment `encode` returns, the *discarded*
coding is still in memory. The first version counted its top-code fraction. At
the a-priori τ that promotes 100% of blocks, the discarded coding was therefore
the only one being described, and `F_mixed_block` published exactly
`C_uniform_g32`'s 4-bit histogram while storing 8-bit codes. It now counts only
the codes actually written, so `F_mixed_block` reads 1.5858% — identical to
`P_int8_g32`, as it must be when every block is 8-bit — and `F_mixed_int46`
reads 1.6788%, identical to `P_uniform_g32_i6`. A test pins both equalities plus
the opposite case (τ large enough to promote nothing must reproduce
`C_uniform_g32`), because "the histogram matches the format you claim to be" is
checkable and was not being checked.

---

## 9. Per-projection behaviour — the "works on one layer but not others" check

SQNR is uniform to within 0.81 dB across gate/up/down for every format, with
`down_proj` consistently a few tenths of a dB worse. Examples: `C_uniform_g32`
19.83 / 19.86 / 19.70 dB (spread 0.16); `E_superblock` 21.80 / 21.81 / 21.72 dB
(spread 0.09); `G_outlier_k4` 20.52 / 20.54 / 19.98 dB (spread 0.56). The widest
spread of any format is `G_outlier_k8` at 0.81 dB, and it is still `down_proj` on
the weak side — for outlier-aware formats the 4864-wide `down_proj` rows give the
outlier selector more rows to work with but also need 13-bit indices instead of
10, so the per-projection effect is largest there.

**No format works on one projection and fails on another**, so there is no
partial-quantisation escape: quantising only gate/up or only down does not
rescue the format. `down_proj` is slightly harder because it is 5.4× wider per
row, so its crest factor is higher (4.42 vs 3.58).

---

## 10. What this means for Phase 5

1. **INT8 remains the only validated weight precision**, as Phase 4 found. Scored
   here by this harness at **8.5002 b/w → 1.0011 [1.0004, 1.0018]** (region1) and
   1.0000 [0.9993, 1.0008] (region2), which agrees with Phase 4's independent
   6-window figure of 1.002. An earlier draft of this report quoted 1.0011 from a
   Gate-3 energy artefact rather than a measurement; that number turned out to be
   right, but it is now backed by a forward pass instead of a citation.
2. **No re-encoding rescues 4 bits.** Eleven formats spanning uniform, asymmetric,
   superblocked, Lloyd–Max and outlier-aware land between **1.0697 and 1.2255** at
   or below 5.0 b/w. The failure is the level count, not the scale scheme.
   Grouping is the weak lever, and it decays fast: g128 → g64 → g32 buys 0.0750
   then 0.0254 of ratio, for 0.125 and 0.250 b/w. Phase 4 saw 0.405 of ratio for
   the much coarser g896 → g32 step (≈0.48 b/w) — so each successive halving of
   the group returns roughly a third of the previous one. Summing that geometric
   series from g32 down to group 1 adds only ≈0.013 of ratio, which cannot close
   even the 0.0335 that `E_superblock` is short by, let alone C's 0.0751. The
   direct evidence agrees: `P_uniform_g8` (group 8, 6.0002 b/w)
   still fails at 1.0575.
3. **The useful positive result** is that the superblock design (256-weight
   superblock, 32-weight sub-blocks, 6-bit sub-scale, 4-bit sub-minimum) is
   *strictly better than uniform group-32*: 20% less weight error at 0.05 fewer
   bits per weight. That is a real design win, worth 0.0417 of PPL ratio
   (1.1251 → 1.0835). It is just not worth the remaining 0.0335. Two
   implementation details are worth carrying forward, because both were found by
   computing bits/weight from packed bytes rather than from the format
   description: the sub-minimum must be stored as an **unsigned magnitude** (a
   sign bit is dead, since a sub-block minimum is always ≤ 0), and a superblock
   size that divides the column count avoids the padding tax §2 documents
   (0.0057 b/w here, because 896 = 3.5 × 256).
4. **If the programme needs 1.05, it must budget 5–6 bits per weight** (the
   cheapest passing format measured is 5.5003 b/w). Relative to fp16 that is a
   **2.91×** FFN reduction, against 3.60× for the best in-budget design (4.4497)
   and 4.00× for a nominal 4-bit payload with no metadata at all; relative to
   fp32 it is 5.82×, 7.19× and 8.00×. At whole-model scale the untouched 180 M
   parameters dilute all three: 893 MiB / 0.474× of fp32 at 5.5003 b/w versus
   854 MiB / 0.453× at 4.4497 and 987 MiB / 0.523× with an INT8 FFN. Budgeting "4 bits" and clearing 1.05 simultaneously is not on the
   table; the programme has to pick one.

### Which design knob pays, quantified

Each row removes one variable, so the deltas are attributable:

| change | bits/weight | NRMSE | ratio (r1) | what it bought |
|---|---|---|---|---|
| `C_uniform_g32` (4-bit, g32) | 4.5003 | 0.1023 | 1.1251 | *baseline* |
| → E: add 6-bit sub-scale + 4-bit sub-minimum | 4.4497 | 0.0814 | 1.0835 | −0.0417 ratio, −0.05 b/w |
| → E2: sub-scale as fp16 instead of 6-bit | 4.6938 | 0.0813 | 1.0746 | −0.0089 ratio, **+0.24 b/w** |
| → D: add zero-point, no superblock | 4.6253 | 0.0833 | 1.0697 | −0.0554 ratio, +0.125 b/w |
| → P_lloyd: non-uniform codebook, g32 | 4.5003 | 0.0850 | 1.0843 | −0.0408 ratio, 0 b/w |

Read it as a price list. The superblock's 6-bit sub-scale is the only change that
buys accuracy **and** saves bits, because it buys range headroom that the 256-wide
step was wasting. Giving the sub-scale 16 bits instead of 6 (E2) buys 0.0001 of
NRMSE and 0.009 of ratio for 0.24 b/w — i.e. the sub-scale quantisation is
essentially free, and E is the efficient version of its own ablation. The
asymmetric zero-point (D) buys the most ratio per bit of any single change
(−0.0554 for +0.125 b/w), which is the same insight llama.cpp's k-quants encode.
Lloyd–Max (P_lloyd) shows that matching the codebook to the weight distribution
is worth about as much as the superblock without costing anything — but the two
are not additive in the measurements, and neither reaches 1.05.

---

## 11. What remains uncertain

* **One model, one dataset.** Gate 1 rests on a 494 M-parameter model and
  WikiText-2. Larger models are typically *more* robust to weight quantisation at
  a fixed bit-width, so 4 bits might fare better at 7B — but that is untested
  here and must not be assumed in either direction.
* **Weight-only.** Activations stay fp32 in every row, which isolates the format
  comparison. Real deployment pays activation quantisation too, and Phase 4
  measured that as far more damaging: `phase4/raw_data/a2_analog.json` row
  `dac_quantised` gives PPL ratios 26,603× at 4 bits, 173.8× at 6, 7.77× at 8 and
  **2.811× at 10** — against 1.267× for INT4 weights with INT8 activations
  (`a2_digital.json`). A weight format that passes 1.05 would still be swamped by
  an analog activation path, so this table bounds only half the error budget.
* **The exact crossing point** is bracketed between 4.6253 b/w (fails, 1.0697)
  and 5.5003 b/w (passes, 1.0324), with nothing measured in between. The 6-bit
  point (1.0068) shows the curve is still descending, so the crossing is
  somewhere in that 0.875-bit interval; I did not narrow it further because the
  answer to the brief's question does not depend on where inside it the line
  falls.
* **The distortion model is a 2-point fit** of one parameter, so it has no
  residual degrees of freedom and is unfalsifiable as a model. It is used only to
  fix τ *a priori*, and its prediction (τ below every block) is reported as a
  contradiction rather than as a result.
* **No packed-kernel or speed measurement.** The PPL is the PPL of the
  *dequantised* model, so it measures quantisation error only.
* **`F` and `G` are boundary-sensitive** under re-encode. Measured over all 72
  FFN tensors (9,805,824 blocks of 32) by encoding, decoding and re-encoding: `E`
  and `E2` are exact fixed points (0 blocks move, so their quantised outputs are
  true projections); `F_mixed_block` moves 12 blocks (0.00012% of blocks) and
  `F_mixed_int46` 55 (0.00056%), i.e. the handful whose block error sits within an
  ulp of τ and flips INT4↔INT8 once the input has already been quantised. The `G`
  family is a different case and worth naming: 0.070% of blocks move at k=1 and
  0.398% at k=8, because `encode` zeroes the outlier positions before quantising
  the body, so re-encoding a decoded row selects the *next*-largest weights as
  outliers. Harmless in production — encoding happens once, on real weights — but
  it does mean `G` is not a projection and must not be iterated.

---

## 12. Reproducing this

```bash
cd /home/meth/norn_chip/phase5

# 1. correctness: 54 tests, ~6 min (four of them load the model)
/home/meth/norn/py -m pytest tests/phase5/test_agent_a_quant.py -q

# 2. packed sizes, SQNR, NRMSE, clipping for every format (no forward pass)
/home/meth/norn/py scripts/phase5/agent_a_quant.py --stage stats --formats all

# 3. perplexity, one format per process, both window regions
/home/meth/norn/py scripts/phase5/agent_a_quant.py --stage ppl --formats E_superblock \
    --windows 20 --seed 20261113 --resume \
    --out raw_data/phase5/a_per_format/E_superblock/formats.json \
    --jsonl raw_data/phase5/a_per_format/E_superblock/windows.jsonl

# 4. merge the per-format files into the published artefacts
/home/meth/norn/py scripts/phase5/agent_a_quant.py \
    --consolidate "raw_data/phase5/a_per_format/*/formats.json" \
    --out raw_data/phase5/a_formats.json --jsonl raw_data/phase5/a_formats.jsonl

# 5. weight-distribution statistics, straight from the checkpoint (no model load)
/home/meth/norn/py scripts/phase5/agent_a_quant.py --dist-stats raw_data/phase5/a_dist_stats.json
```

One 20-window PPL evaluation takes 150–300 s on this shared box, and peak RSS for
a model-loading process is ~4.5 GB, so the sweep runs **one format per process**
into `raw_data/phase5/a_per_format/<FORMAT>/` and is merged by `--consolidate`,
which refuses to merge sources whose windows, seed or fp32 denominator disagree.
`--resume` makes each process idempotent, so a run killed by the OOM killer costs
at most one evaluation.

Every ratio in §1 is recomputable from `raw_data/phase5/a_formats.jsonl` alone:
it carries one record per (format, region, window) with `mean_nll`,
`baseline_mean_nll`, `n_tokens` and `bits_per_weight`. I re-derived all 36 ratios
and all bootstrap CIs from that file with an independent script and they matched
the published rows exactly; that check exists because hand-transcribing numbers
into a table is the cheapest way to publish a wrong one.

Artefacts: `raw_data/phase5/a_formats.json` (one row per format × region with
every field above), `raw_data/phase5/a_formats.jsonl` (per-window detail, so the
CIs are recomputable), `raw_data/phase5/a_fp32_baseline.json` (keyed by
`region:window_fingerprint`, so a run with different windows adds an entry
instead of overwriting the denominator).

**Provenance: SIMULATED.** Real checkpoint, real text, real perplexity, physical
weight overwrite, unmodified forward pass. No hardware was involved and no number
here is a chip measurement.
