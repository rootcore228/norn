# INT6 Format Specification

**Date:** 2026-11-29. Derived from `format_sweep.py::quant_weights` (read line
by line) plus the worst-case arithmetic computed below.

---

## 1. Weight representation

| property | value |
|---|---|
| precision | **6-bit signed**, two's complement concept |
| integer code range | **−32 … +31** (64 levels) |
| symmetry | symmetric around zero, `qmax = 2^(6−1) − 1 = 31` |
| zero-point | **none** |
| scale | one **fp32/16-bit** value per group |
| scale formula | `s = max(\|w_group\|) / 31` |
| group size | **64** (along the reduction axis K) |
| partial groups | zero-padded to a whole group, then trimmed on reconstruction |
| rounding | schoolbook round-half-to-even (`np.rint`) — **must be stated** because it differs from the RTL's round-half-away-from-zero; the RTL gap is covered below |
| clipping | hard clip to [−32, +31]; saturating, not wrapping |
| storage packing | 6 bits/weight packed; `ceil(6·n/8)` bytes per tensor |
| metadata | 16 bits per group → `6 + 16/64 = 6.25` bits/weight |

### Rounding mismatch — a real decision to make

`quant_weights` uses `np.rint` (banker's rounding) while `msa_tile.sv` /
`int5_mac_tile.sv` use round-half-**away**-from-zero for the scale stage.

**These are different operations at different places:**

- weight quantisation rounding: happens **offline at compile time**, in Python.
  It does not need to match any hardware.
- output/scale rounding: happens **in hardware**, and there it must be
  round-half-away to match the reference model.

So the mismatch is not a defect — but the RTL spec must say which one applies
where. It is stated explicitly in §4.

## 2. Activation representation

Unchanged from the validated design:

| property | value |
|---|---|
| precision | **INT8 signed** |
| range | −128 … +127 |
| scale | **per token** (one scale per row of the batch×seq matrix) |
| zero-point | none |
| rounding | round-half-to-even (offline) |
| clipping | saturating |
| why per-token and not per-channel | proved in CRITICAL_VALIDATION: a per-channel scale varies along K and cannot be factored out of a weight-stationary integer accumulation. Per-token is constant along K and factors exactly. |

## 3. Accumulator — worst-case arithmetic

This is the part the previous phases asserted and never computed.

### Inputs

```
ACT_W  = 8   → act  ∈ [−128, +127]
W_W    = 6   → code ∈ [−32,  +31]
K      = 8   per tile
```

### Per-product bound

```
|act · code| ≤ max(128·32, 127·31) = max(4096, 3937) = 4096 = 2^12
```

### Dot-product bound over K=8

```
|acc| ≤ 8 · 4096 = 32768 = 2^15
```

**A 16-bit accumulator is sufficient for one K=8 tile with 1 bit to spare.**

### But a real layer has K = 151936 (Qwen 1.5B FFN) — tiles are chained

```
K_total up to 151936 → |acc| ≤ 151936 · 4096 = 6.22e8 = 2^29.2
```

| K_total | max \|acc\| | bits needed | fits INT32? |
|---|---|---|---|
| 8 | 32,768 | 16 | yes, 16 spare |
| 512 | 2,097,152 | 22 | yes |
| 4,096 | 16,777,216 | 25 | yes |
| 18,432 | 75,497,472 | 27 | yes |
| **151,936** | **622,329,856** | **30** | **yes, 1 bit spare** |

**Conclusion: a 32-bit accumulator is sufficient for every K in Qwen2.5 up to
151,936, with exactly 1 bit of headroom at the largest layer.**

### The off-by-one that matters

The bound uses `127·31` for the positive max but `128·32` for the negative
extreme, because the asymmetric two's complement range reaches −32. Using
`2^5 = 32` symmetrically (which the previous spec implied) **understates the
worst case by 4%**. At K=151936:

```
assumed (31·127):  151936 · 3937 = 598,172,032  (< 2^29.2)
actual  (32·128):  151936 · 4096 = 622,329,856  (2^29.2)
```

Both fit in INT32, so the conclusion is unchanged — but the spec must state the
correct bound so a future K=262144 (2^(31−12−1) = 2^18 = 262144 is the exact
INT32 limit) is not silently overflowed.

**Exact INT32 limit for this format: `K ≤ 2^(31−13) = 262,144`.**
At K = 262,144 the product is exactly 2^31 and overflows.

## 4. Output path

```
acc (int32, exact)
  → multiply by group scale  → one fp32 multiply per output element
  → (recommended) keep fp32 for the next block's quantiser
```

**Not** `(acc · s_q12) >> 12`. The previous phase proved that shift zeroes every
accumulator below `2048/s_q12`, which with real scales (0.0019–0.0054) is most
of them. Widening to Q1.15 does not fix it either, because the truncation comes
from the shift, not the scale width.

**If a shift is required for area reasons**, the only correct formulation is:

```
out = (acc · s_int + round) >> FRAC   with s_int > acc_max, i.e.
      the scale integer must have more magnitude than the accumulator's
      significant bits — which for sub-unity scales means a *left* shift first.
```

This is a hardware decision, not taken here. The reference model uses the exact
multiply.

## 5. Saturation behaviour

| condition | behaviour |
|---|---|
| \|acc\| > 2^31−1 | **cannot occur** for K ≤ 262,144; the parameter check must reject larger K |
| output outside the fp32 range | impossible in practice; clamp to ±3.4e38 |
| code outside [−32, 31] | impossible by construction — clip applied at quantisation |

The RTL must expose parameter checks that reject `K · 4096 > 2^31 − 1`.

## 6. Bit-width budget

```
index              6 bits
scale (16-bit)/64  0.25 bits
-----------------------------
total              6.25 bits/weight
```

For reference: INT5 g32 = 5.50, INT5 g64 = 5.25, INT8 g64 = 8.25.

## 7. What this spec does NOT claim

- It does not claim the offline rounding must match hardware.
- It does not specify the packing byte order — that is a container decision.
- It does not specify int8 KV; KV is fp32 in every evaluation so far.
- It has not been validated against a real RTL implementation yet. That is E4/E5.
