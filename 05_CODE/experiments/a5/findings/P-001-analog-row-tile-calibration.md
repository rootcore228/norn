# Finding P-001 — Analog backend: row-tile accumulation breaks read calibration

**Severity: CRITICAL** (invalidates every analog accuracy number above a 16-row tile)
**Component:** `simulator/analog/backend.py`, `_fit_periphery` + `linear`
**Found by:** coordinator, while independently verifying `tests/integration/test_audit_backends.py`
**Status:** OPEN — reported to A3, not patched by the coordinator (the owning agent must fix it and prove the fix)

---

## Summary

The analog backend splits a `K x N` layer into `ceil(K/16) x ceil(N/16)` physical
tiles. Each tile bank is calibrated **independently**, producing its own per-column
affine correction `(gain, offset)`. The tile outputs are then **summed** in the
digital domain to form the layer result.

A per-tile affine correction cannot be applied to a sum of tiles. If tile `t` has
true gain `a_t` and the correction divides by `â_t`, the summed result is

```
y = Σ_t (a_t/â_t) · y_t^ideal
```

which is only the correct sum when every `a_t/â_t` is equal. When the per-tile
gains differ — and they do, because each tile is characterised with its own
reference sweep over its own conductance map — the sum acquires a per-tile weight
error that no downstream operation can undo. The error is not small: measured gain
spread across tiles is 0.04–0.30 (4–30%), which produces the observed collapse.

## Reproduction

```bash
cd /home/meth/norn
./py - <<'EOF'
import numpy as np
from simulator.analog.backend import AnalogBackend
from simulator.mathematical import ReferenceBackend
from norn.core.contracts import LayerShape, MatVecRequest

rng = np.random.default_rng(0)
for K, N in [(16, 16), (32, 16), (64, 32), (128, 64)]:
    W = rng.normal(size=(N, K)) / np.sqrt(K)
    x = rng.normal(size=(1, K))
    ref = ReferenceBackend(); ref.prepare(LayerShape("l", N, K), W)
    ana = AnalogBackend();  ana.prepare(LayerShape("l", N, K), W)
    yr = ref.linear(MatVecRequest("l", x=x))
    ya = ana.linear(MatVecRequest("l", x=x))
    cos = float(np.sum(yr * ya) / (np.linalg.norm(yr) * np.linalg.norm(ya)))
    print(f"K={K:4d} N={N:3d}  cos={cos:8.4f}  "
          f"sqnr={ana.stats().extra['layer_sqnr_db']:8.2f} dB  "
          f"row_tiles={ana.stats().extra['l_n_row_tiles']:.0f}  "
          f"gain_std={ana.stats().extra['l_cal_gain_std']:.3f}")
EOF
```

## Observed

| K | N | row tiles | cosine vs oracle | SQNR | calibration gain std |
|---|---|---|---|---|---|
| 16 | 16 | 1 | 0.9458 | 10.89 dB | 0.041 |
| 32 | 16 | 2 | 0.3405 | **−111.68 dB** | 0.215 |
| 64 | 32 | 4 | 0.2331 | **−109.45 dB** | 0.259 |
| 128 | 64 | 8 | 0.0541 | **−103.28 dB** | 0.295 |

Negative SQNR means the error energy exceeds the signal energy — the output is
numerically meaningless, not merely imprecise.

## Expected

For a 16-row tile at 6-bit ADC and 3% device variation, a correctly composed
readout should reach roughly 25–30 dB SQNR and cosine > 0.99 against the oracle.
The single-tile case (0.9458 / 10.89 dB) is itself below that, which suggests a
second, independent accuracy problem in the ADC full-scale and activation-scaling
chain that must be diagnosed after the composition bug is fixed.

## Root cause

`_fit_periphery()` runs once per `(layer, row-tile-band)` and stores
`tile.calibration_gain` per tile. `linear()` then reads each tile, applies
`(y − offset)/gain` **per tile**, and sums. The composition of per-tile affine maps
followed by a sum is not the affine map of the sum. Two candidate fixes:

1. **Characterise the composite.** After fitting each tile, compute the *composite*
   gain by summing the per-tile responses to the same reference vector, and apply a
   single correction to the layer output. Cheap, correct for the linear case, and
   it keeps the per-tile characterisation for diagnostics.
2. **Do not calibrate gain at read time at all.** Fold the gain correction into the
   ADC full-scale selection (`i_fs`), which is what production macros do: the ADC
   range is chosen per column so that the *expected* current lands at a known
   fraction of full scale, and no per-read division happens. This removes a
   digital multiply per column per token and is the cheaper hardware design.

Fix 2 is architecturally preferable and should be the default; fix 1 is the
straightforward patch. Either way the per-tile `(gain, offset)` must not be applied
to a *partial sum*.

## Why the existing tests did not catch it

Every analog accuracy test used a layer with `K <= 16`, which fits in one row-tile
band, so the composition bug could not fire. The test matrix needs at least
`K = 16, 17, 32, 64` and `N = 16, 32` so that the 1-band and multi-band paths are
both exercised. This is a test-coverage defect, not only a code defect: a
single-tile-only test suite cannot detect a tiling bug by construction.

## Consequence for the project

Every analog SQNR claim above a 16-row tile is void until this is fixed. The
nodal solver itself is unaffected and independently verified (IR drop is
monotonic and residuals are ~1e-16); the defect is in the calibration/composition
glue, which is the part most likely to be wrong in a real design too. A1's
roofline numbers use the analytic tile cost model, not this backend, so the
energy study is unaffected.
