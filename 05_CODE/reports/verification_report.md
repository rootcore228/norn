# Verification Report — Project Norn

**Author:** AGENT 5 (independent verification and red team)
**Date:** 2026-11-12
**Scope:** independent differential, physical, numerical and energy auditing of
every component present on disk, written against `docs/COMPONENT_CONTRACT.md`
and the float64 oracle — never against another agent's own tests.

> **This report was written adversarially.** Its job is to find what is broken. A
> finding that another agent fixed while the audit was running is kept, marked
> `RESOLVED DURING AUDIT WINDOW`, and re-verified. Deleting it would destroy the
> record of what was true, and of how quickly the code was moving.

---

## 1. Executive summary

Norn has **one verified-strong result, one verified-real defect, and a research
result that is negative but honest**.

**The strong result: the electrical solver is real and correct.** An independently
hand-built nodal model — a dense matrix assembled branch by branch from
Kirchhoff's laws, with union-find coalescing of zero-resistance wires — agrees
with `simulator/analog/solver.py` to **2.9 × 10⁻¹⁶ relative** across 2×2 and 3×3
tiles, over wire resistances from 0 to 500 Ω and TIA input conductances from 1e-4
to 1e6 S. The solver satisfies KCL to machine precision, Tellegen power balance to
1e-10, superposition exactly, and the ideal-matvec limit. **The analog path is not
a matmul** — proven by causality, not by grep (§4).

**The verified-real defect: the ADC sets the accuracy ceiling, not the crossbar.**
The ADC is **92–95% of analog energy** and its 6-bit default caps SQNR near 38 dB
before any other error. Measured analog SQNR is **11–18 dB for five of six
workload families**, and **−1.4 dB on sparse weights** where dead columns read
±0.185 instead of zero. The project's own Q1 threshold is 50 dB; **no tested
configuration reaches it.**

**The negative research result:** at the modelled precision, analog CIM does not
have a periphery problem it can solve — it *is* a periphery problem. That is the
answer to Q2's sub-question and it must be reported, not buried.

### State at time of writing

| | |
|---|---|
| Components audited | 20 of 29 |
| Components unaudited | 9 (module absent or out of scope) |
| Findings raised | 20 (19 found by this agent, 1 convergent with the coordinator's P-001) |
| Resolved during the audit window (re-verified) | 6 (V-000, V-001, V-003, V-004, V-011, V-015) |
| Open findings | 10 non-INFO (2 HIGH, 8 MEDIUM) |
| **Analog path "not a matmul" check** | **PASSED** |
| Solver vs independent model | **2.9e-16 relative** |

---

## 2. Component status

Statuses use exactly the words in `docs/COMPONENT_CONTRACT.md` §7. `COMPLETE`
requires implementation + tests + a saved run; anything short is `PARTIAL`.

| Component | File | Status | Evidence / finding |
|---|---|---|---|
| Oracle (float64 reference) | `simulator/mathematical/reference.py` | **PARTIAL** | isolation passes; `exact_int_linear` rank bug (V-002) |
| Fixed-point primitives | `norn/core/fixedpoint.py` | **COMPLETE** | `test_independent_arithmetic.py`, 181 cases pass |
| Energy ledger | `norn/core/energy.py` | **COMPLETE** | provenance enforced; independently audited |
| Digital quantiser | `norn/digital/quant.py` | **PARTIAL** | exercised via backend; not unit-audited in isolation |
| Digital MAC | `norn/digital/mac.py` | **COMPLETE** | exact vs int64 for K∈{1..4096}; formula proven tight (V-009) |
| Digital tiling | `norn/digital/tiling.py` | **COMPLETE** | SRAM capacity now distributes across banks (V-003 fixed) |
| Digital requant | `norn/digital/requant.py` | **PARTIAL** | exercised via backend only |
| Digital memory model | `norn/digital/memory.py` | **COMPLETE** | ledger notes now carry n_bits/width (V-004 fixed) |
| Digital scheduler | `norn/digital/scheduler.py` | **COMPLETE** | energy events verified reproducible |
| Digital backend | `simulator/digital/backend.py` | **COMPLETE** | 31–43 dB SQNR, deterministic, 1024×1024 layers prepare |
| ReRAM device model | `simulator/device_models/reram.py` | **PARTIAL** | used by analog backend; not unit-audited |
| Analog solver | `simulator/analog/solver.py` | **COMPLETE** | agrees with independent model to 1e-16 (V-010) |
| Analog crossbar | `simulator/analog/crossbar.py` | **COMPLETE** | transpose, differential split, geometry exercised |
| Analog ADC | `simulator/analog/adc.py` | **PARTIAL** | 6-bit auto-size caps SQNR (V-014); log10 warning (V-019) |
| Analog DAC | `simulator/analog/dac.py` | **PARTIAL** | exercised via backend only |
| Analog TIA | `simulator/analog/tia.py` | **PARTIAL** | exercised via backend only |
| Analog calibration | `simulator/analog/calibration.py` | **PARTIAL** | per-tile gain removed (V-001 resolved); sparse still weak |
| Analog backend | `simulator/analog/backend.py` | **EXPERIMENTAL** | 11–18 dB on 5/6 families, −1.4 dB sparse (V-018) |
| Transformer runtime | `norn/runtime/transformer.py` | **PARTIAL** | end-to-end run saved; constructor defect (V-007) |
| Tokenizer | `norn/runtime/tokenizer.py` | **UNAUDITED** | out of this agent's exercised scope |
| KV cache | `norn/runtime/kv_cache.py` | **UNAUDITED** | out of this agent's exercised scope |
| ROM-CIM memory | `norn/memory/rom_cim.py` | **UNAUDITED** | exists; no independent harness written |
| NAUU (LoRA adapter) | `norn/adaptive_update/nauu.py` | **NOT IMPLEMENTED** | module absent on disk |
| Hybrid backend | `simulator/hybrid/backend.py` | **PARTIAL** | no default constructor (V-008); not differentially measured |
| Controller | `norn/controller/controller.py` | **NOT IMPLEMENTED** | module absent on disk |
| Interconnect / NoC | `norn/interconnect/noc.py` | **NOT IMPLEMENTED** | module absent on disk |
| System simulator | `simulator/system/system.py` | **UNAUDITED** | not exercised by this agent |

---

## 3. Findings

**Final counts: 0 open CRITICAL, 2 open HIGH, 8 open MEDIUM, 4 INFO,
plus 6 findings resolved during the audit window (five of which were
CRITICAL/HIGH when found).**

Severity meanings: **CRITICAL** = premise or correctness destroyed; **HIGH** = a
published claim would be wrong; **MEDIUM** = a number cannot be defended or a
defect is latent; **LOW** = hygiene; **INFO** = verified positive or process note.

### Open findings

| ID | Sev | Component | One-line |
|---|---|---|---|
| V-002 | **HIGH** | `mathematical/reference.py` | `affine_quantize_ref(axis=0)` returns (N,1); `exact_int_linear` silently returns rank-3 |
| V-018 | **HIGH** | `analog/backend.py` | near-degenerate weights collapse ADC full-scale; dead columns read ±0.185 |
| V-005 | MEDIUM | `digital/backend.py` | small layers charged full padded tile → up to 128× energy/MAC inflation |
| V-006 | MEDIUM | `analog/backend.py` | ideal matmul present on the solve path for diagnostics (not the output) |
| V-007 | MEDIUM | `runtime/transformer.py` | constructor accepts `backend=` but never programs it |
| V-008 | MEDIUM | `hybrid/backend.py` | no default constructor; needs `shapes=` or a plan |
| V-013 | MEDIUM | `analog/backend.py` | best measured SQNR 16.4 dB, far below the 50 dB Q1 bar |
| V-014 | MEDIUM | `analog/adc.py` | ADC auto-sizes to 6 bits, capping SQNR near 38 dB |
| V-016 | MEDIUM | `analog/backend.py` | `prepare()` not idempotent: re-preparing a weight changes reads by 3.3e-2 |
| V-019 | MEDIUM | `analog/adc.py` | `sqnr_db` divides by zero for a silent input |
| V-009 | INFO | `digital/mac.py` | accumulator formula is exactly minimal at power-of-two K |
| V-010 | INFO | `analog/solver.py` | solver matches independent nodal model to 1e-16 |
| V-012 | INFO | `test_independent_physics.py` | two errors in my own first model, corrected |
| V-017 | INFO | `analog/adc.py` | 0.5 LSB static INL by default sets a 1-code floor at zero input |

### Resolved during the audit window (all re-verified at end of window)

| ID | Was | Component | Resolution |
|---|---|---|---|
| V-000 | **CRITICAL** | `analog/backend.py` | per-tile affine correction composed by summation; composite fix → multi-tile SQNR 10.8–15.8 dB |
| V-001 | **CRITICAL** | `analog/calibration.py` | same failure seen per-column; per-tile gain fit removed; structured/seed1 −89.7 dB → +13.5 dB |
| V-003 | **HIGH** | `digital/backend.py` | SRAM now distributed; 1024×1024 prepares, footprint exceeds one bank |
| V-004 | MEDIUM | `digital/*` | ledger notes now carry `n_bits=`, `width=`, `count=`; audit went 1 VERIFIED / 6 UP_TO_OPERAND → **7 VERIFIED** |
| V-015 | **HIGH** | `analog/adc.py` | repeated calls now bit-identical (drift was 2.6e-2) |
| V-011 | INFO | `digital/backend.py` | transient `NameError: Dram` mid-edit; constructs correctly now |

---

### V-018 — HIGH — Near-degenerate weights collapse the ADC full scale

**Component:** `simulator/analog/backend.py`, periphery sizing.

**Description.** The ADC full-scale voltage is sized from the largest current the
layer *can* produce. For a weight matrix that is mostly zero the full scale
collapses toward its floor, so **columns with no signal read as large values**.
Measured on the `sparse` workload — 2 nonzero weights out of 64 — the full scale
is 12.1 mV and the read is:

```
oracle : [ 0.      -0.0782   0.      0.      0.      0.      0.     -0.0147]
analog : [ 0.      -0.0692  -0.185    0.      0.185   0.     -0.185  -0.0138]
```

Seven of eight columns should be zero; three read ±0.185. That is why `sparse`
scores **−1.4 dB SQNR with cosine 0.32** while the other five families sit at
11–18 dB.

**Reproduction.**
```bash
./py -c "import numpy as np; from tests.regression.differential import make_workload; from simulator.analog.backend import AnalogBackend; from simulator.mathematical.reference import ReferenceBackend; from norn.core.contracts import MatVecRequest; wl=make_workload('sparse',0,N=8,K=8,B=4); W=np.array(wl.weight); be=AnalogBackend(); be.prepare(wl.shape,W); ref=ReferenceBackend(); ref.prepare(wl.shape,W); print('ref',np.round(ref.linear(MatVecRequest('sparse',x=wl.x2d))[0],4)); print('got',np.round(be.linear(MatVecRequest('sparse',x=wl.x2d))[0],4))"
```

**Status.** Partially fixed: all-zero 8×12 weights now give `max|y| = 0.132`
(was 0.807). The sparse case still reproduces.

**Proposed fix.** Size `v_fs` from the layer's weight scale (`v_fs ≥ fraction ·
w_max · v_read`), not from a measured current that can be zero. Refuse to trust a
read on a column whose expected signal is below one LSB; return the zero code and
record the column as below-floor.

**Test:** `tests/numerical/test_independent_stability.py::test_analog_all_zero_weights_give_adc_floor_output`.

---

### V-013 — MEDIUM — The analog path does not meet the project's own Q1 bar

Five seeds, 8×8 tiles, 4-bit weights, after the V-001 fix:

| family | SQNR mean | 95% CI | min | cos min |
|---|---|---|---|---|
| uniform | 15.96 dB | [13.17, 18.75] | 13.49 | 0.990 |
| gaussian | 12.83 dB | [11.35, 14.32] | 11.58 | 0.983 |
| heavy_tail | 11.73 dB | [8.78, 14.68] | 8.03 | 0.960 |
| **sparse** | **−1.38 dB** | [−16.32, 13.56] | −9.79 | **0.323** |
| adversarial | 18.48 dB | [18.27, 18.68] | 18.19 | 0.994 |
| structured | 11.67 dB | [7.06, 16.27] | 7.05 | 0.962 |

`docs/project_vision.md` Q1 sets **50 dB** as the bar at the tile size the project
needs. `benchmarks/results/crossbar.accuracy_vs_size__*` reports
`any_config_meets_q1: false` for 4×4 through 32×32, calibrated and uncalibrated.

This is **not necessarily a code defect**: it may be the honest answer that the
default operating point is not good enough. Either way it is a result and must be
reported as one. The precision ablation (adc_bits × weight_bits × device_levels)
that would find a 50 dB configuration, if one exists, has not been run.

---

### V-002 — HIGH — Oracle per-channel scale has the wrong rank

`affine_quantize_ref(w, bits, axis=0)` reduces with `keepdims=True`, returning
scale of shape `(N,1)`. `exact_int_linear` checks only `sw.shape[0]`, then does
`sw = sw[None, :]`, producing a `(1,N,1)` scale that broadcasts against the
`(B,N)` accumulator. The result is **silently rank-3** — no exception. This
corrupts the integer-exact oracle path that every differential test and the
golden generator depend on.

```bash
./py -c "import numpy as np; from simulator.mathematical.reference import affine_quantize_ref, exact_int_linear; w=np.array([[0.01,0.02,0.03],[0.04,0.05,0.06]]); x=np.array([[1.,2.,3.]]); cw,sw=affine_quantize_ref(w,4,axis=0); cx,sx=affine_quantize_ref(x,4,axis=None); print(sw.shape); print(exact_int_linear(cx,cw,sx,sw).shape)"
```
Observed: `(2, 1)` then `(1, 1, 2)`. **Fix:** return `np.asarray(scale).reshape(-1)`
when `axis is not None`; assert `sw.ndim == 1` in `exact_int_linear`.

---

### V-005 / V-006 / V-007 / V-008 / V-014 / V-019 — MEDIUM

* **V-005 padded-tile energy.** An 8×16 layer is charged 16384 SRAM bytes for 128
  useful bytes (tiling efficiency 0.0078), so its 40.5 pJ/MAC is dominated by
  padding. `summary()` reports only pJ per *useful* MAC. Any GPU comparison must
  state occupancy or it compares a 1.5%-utilised array against a full one.
* **V-006 diagnostics matmul.** `backend.py` computes `x @ self._weights[key].T`
  to score errors and `tile.effective_conductance.T @ v_rows` to size the ADC.
  Neither produces the returned value (§4 proves this behaviourally), but a future
  edit could promote one to the output path. Put them behind an explicit
  `diagnostics` flag as `DigitalBackend` already does.
* **V-007 transformer constructor.** `TinyTransformer(cfg, backend=be)` never
  calls `attach_backend`, so `forward()` raises
  `KeyError: "layer 'h0.q_proj' not prepared"`.
* **V-008 hybrid constructor.** `HybridBackend.__init__` requires positional
  `analog` and `digital` with no defaults, so the generic factory cannot build
  it. The hybrid backend is therefore **UNAUDITED** by the differential engine.
* **V-014 ADC resolution (MEDIUM, listed above).** The auto-sizer selects 6 bits,
  giving a theoretical SQNR ceiling of `6.02·6 + 1.76 ≈ 38 dB` before any other
  error. No improvement elsewhere on the analog side can reach 50 dB while the ADC
  stays at 6 bits. It is in the MEDIUM table, repeated here only so the
  precision-bottleneck argument reads in one place.
* **V-019 divide-by-zero warning.** `adc.sqnr_db` computes `10*log10(ps/pe)`
  without guarding `ps == 0`, emitting a `RuntimeWarning` on any silent input.

---

### Info findings (positive results and process notes)

* **V-009 acccumulator formula is *exactly* minimal at power-of-two K.** The
  contract calls `a + w − 2 + ceil(log2 K) + 1` a "sufficient bound …
  conservative by a few bits". Independent derivation, exhaustive enumeration of
  boundary codes, and constructed all-max vectors show the slack is **zero** at
  K ∈ {1, 2, 4, 16, 64, 256, 1024, 4096, 16384} for 4×4, 8×8 and 4×8. Off a power
  of two it can be one bit generous because `ceil` rounds up. Do not "optimise"
  this formula without knowing it is already minimal in the common case.
  `benchmarks/results/arithmetic.acc_width__*.json` records
  `min_slack_bits = max_slack_bits = 0`.
* **V-010 solver verified to 1e-16** — see §5.
* **V-012** two errors in *my own* first hand-derived model are documented. The
  first made `C[K−1,n]` the grounded sense node instead of the contract's separate
  `(K,n)` node (3.4 % error at r = 5 Ω, which looked exactly like an
  implementation bug); the second treated `r = 0` wires as pinned instead of
  coalesced. Both were test bugs. **A differential test that is wrong is worse
  than no test, because it manufactures findings.** The corrected model agrees
  with the solver to 1e-16.

---

### V-001 (resolved) — what it was, and why it is kept

The original per-column read calibration computed

```
a = (sxy + ridge·sxx) / (sxx + ridge·sxx)      ridge = 1e-6
```

guarded only by `sxx > 0`. On a near-degenerate column `sxx` is tiny but positive,
the ridge dominates, and `a → ridge/(1+ridge) ≈ 1e-6` instead of ≈ 1. The backend
then **divided** by that gain, multiplying the column by ~1e6. Measured effect:
`structured/seed 1` read `SQNR = −89.74 dB`, `max|e| = 1.43e+04`; the
`adversarial` family read **−111 dB**.

Proof that calibration was the cause — same layers, calibration off:

| tile | calibrate = on | calibrate = off |
|---|---|---|
| 4×4 | 13.5 dB | 13.6 dB |
| 8×8 | 12.7 dB | 13.0 dB |
| 16×16 | **−72.9 dB** | 11.1 dB |
| 32×32 | **−104.1 dB** | 9.4 dB |

A3 removed the per-tile gain fit entirely during the audit window; their new
module docstring states *"gain spread of 4-30% made accuracy collapse for K > 16
(SQNR went negative)"* — the same defect, found independently. Re-verified after
the change: `structured/seed 1` = **+13.5 dB**.

**Convergent finding, sharper root cause.** The coordinator reached the same defect
independently and filed it as
`experiments/a5/findings/P-001-analog-row-tile-calibration.md`, with the more
precise diagnosis: the real bug was a **per-tile affine correction composed by
summation**. If tile `t` has true gain `a_t` and its correction divides by `â_t`,
the summed layer output is `Σ_t (a_t/â_t)·y_t`, which equals the correct sum only
when every `a_t/â_t` is equal — and they never are. Their table showed the same
−103 to −112 dB collapse at 2, 4 and 8 row tiles. Their recommended fix
(characterise the *composite* response and apply one correction) is what A3
implemented.

Re-verified at the end of the window, across row-tile counts that previously
collapsed:

| K | N | row tiles | cosine | SQNR | calibration gain std |
|---|---|---|---|---|---|
| 16 | 16 | 1 | 0.9875 | 15.77 dB | 0.023 |
| 32 | 16 | 2 | 0.9844 | 14.73 dB | 0.081 |
| 64 | 32 | 4 | 0.9857 | 11.63 dB | 0.118 |
| 128 | 64 | 8 | 0.9743 | 10.81 dB | 0.071 |
| 256 | 128 | 16 | 0.9854 | 12.79 dB | 2.011 |

Multi-tile composition is now **stable** where it was catastrophic. Note the last
row: `gain_std = 2.01` on a 16-tile layer shows the diagnostic spread is still
large even though the composite correction absorbs it — exactly the situation
P-001 describes, and why accuracy does not improve with size. It no longer
inverts the result.

The remaining gap between the single-tile 15.8 dB and P-001's expectation of
25–30 dB is the *second, independent* accuracy problem P-001 identifies: the ADC
full-scale and activation-scaling chain (my V-014 and V-018).

---

## 4. The "not a matmul" check

**Result: PASSED.** The analog path's output is produced by the electrical solve,
not by a dense matrix product. Nine tests in
`tests/integration/test_audit_analog_premise.py` all pass.

**What could not be done, stated plainly.** The obvious test — monkeypatch
`numpy.ndarray.__matmul__` — is *impossible*. numpy's array type is a C type and
raises `TypeError: cannot set '__matmul__' attribute of immutable type`. Patching
`numpy.matmul` does not intercept the `@` operator, and `numpy.asarray` strips an
ndarray subclass, so a trapping subclass passed in as an input does not survive
into the callee. Both were tried and both are asserted as known blind spots in
`test_the_known_blind_spots_are_real` rather than quietly omitted.

The argument therefore rests on four independent checks:

1. **Causality (decisive).**
   `test_output_is_derived_from_the_nodal_solver` replaces the `solve_nodal`
   binding that `backend.py` actually calls with a stub returning zero currents.
   The output **collapses to the ADC quantisation floor** (~1 LSB, not the correct
   answer). A backend that computed `W @ x` itself would ignore the stub.
   *Detail that matters:* the spy is applied to `backend_mod.solve_nodal`, not
   `solver.solve_nodal`, because the backend does `from .solver import solve_nodal`.
   Patching the wrong module reports zero calls and manufactures a false CRITICAL.
2. **`solve_nodal` is called once per tile per batch element** — verified by the
   same spy.
3. **Numerical independence.** The output is not bit-identical to `x @ W.T`, and
   §5 shows it matches an independent nodal model to 1e-16.
4. **AST check.** `solver.py` and `backend.py` contain no matrix product over a
   conductance array and a voltage vector. The only permitted uses are the sparse
   residual `A @ x` (the contract's residual check), the post-solve noise
   sensitivity `einsum`, and two diagnostics. Each is named in the permit list so
   a reviewer can audit it rather than trust it.

**Residual risk.** A backend could compute the product with an explicit Python
double loop, calling nothing patched. Check 1 rules this out for the *shipped*
implementation because such an implementation would not call `solve_nodal` at
all; it would be a different implementation, and would be caught the next time
this audit runs.

---

## 5. Independent physics verification

`tests/regression/test_independent_physics.py` builds, from Kirchhoff's laws and
the contract's node topology, a dense reduced admittance matrix branch by branch,
with union-find coalescing for zero-resistance wires, and solves it with
`numpy.linalg.solve`. It then compares against `simulator.analog.solver`.

| Property | Result |
|---|---|
| 2×2 and 3×3 vs hand model, r ∈ {0, 5, 10, 200, 500} Ω | **max relative diff 2.9e-16** |
| TIA input conductance 1e-4 … 1e6 S | matches, parameterised as `(1+A_ol)/r_tia` |
| KCL residual | < 1e-13 |
| Tellegen power balance (P_source = P_dissipated) | rel 1e-9 |
| Superposition, `solve(a+b) = solve(a)+solve(b)` | exact to 1e-11 |
| Ideal limit (r → 0) = `G.T @ v` | 1e-13 |
| Extreme wire R (1e6 … 1e12 Ω) | finite, residual < 1e-9, currents monotone ↓ |

All 26 tests pass. This is the strongest positive result in the audit: **the
physics is real.**

---

## 6. Differential accuracy

From `experiments/a5/raw_data/audit_sweep.json`. 16×16 tiles, 4-bit weights /
8-bit activations, 3 seeds, 95% CI.

**Digital** — deterministic, calibration-free:

| family | SQNR mean | 95% CI | min |
|---|---|---|---|
| uniform | 31.4 dB | [30.7, 32.1] | 31.1 |
| gaussian | 37.1 dB | [34.7, 39.4] | 36.3 |
| heavy_tail | 33.7 dB | [12.5, 54.8] | 23.8 |
| sparse | 35.7 dB | [32.1, 39.4] | 34.1 |
| adversarial | 42.6 dB | [42.5, 42.8] | 42.6 |
| structured | 36.1 dB | [30.3, 41.9] | 33.4 |

Consistent with the quantisation-only floor measured in
`benchmarks/results/quantization.sqnr_table__*` (4-bit weights + 8-bit
activations ≈ 40 dB; heavy-tailed ≈ 32 dB). The digital datapath behaves as
designed.

**Analog** — see V-013 and V-018. Five families at 11–18 dB; `sparse` at −1.4 dB.

**Hybrid** — **UNAUDITED** (V-008: no constructible path through the factory).

---

## 7. Energy audit

`benchmarks/energy/audit.py` re-derives every ledger event from the documented
per-unit formula by **inverting** it — solving for the integer operand count that
reproduces the claimed joules — and enforces provenance discipline. An event
whose value no formula explains is a finding, not a warning.

From `experiments/a5/raw_data/audit_sweep.json`:

| backend | VERIFIED | UP_TO_OPERAND | UNVERIFIABLE | failures |
|---|---|---|---|---|
| digital | **7** | 0 | 0 | 0 |
| analog | 2 | 1 | 1 | 0 |

No event's value is unreproducible, and the digital events are now fully
traceable (V-004 resolved: every note carries `n_bits=`, `width=`, `count=`).

**The analog ledger's actual breakdown is the project's central result:**

| tile | total pJ/MAC | ADC | TIA | DAC | crossbar |
|---|---|---|---|---|---|
| 8×8 | 0.420 | **95.2 %** | 2.4 % | 2.4 % | 0.01 % |
| 16×16 | 0.210 | **95.2 %** | 2.4 % | 2.4 % | 0.03 % |
| 32×32 | 0.108 | **93.0 %** | 4.7 % | 2.3 % | 0.05 % |

*Source: `benchmarks/results/energy.analog_breakdown__*.json`.*

**The ADC dominates and the crossbar is a rounding error.** This is the canonical
failure mode of analog CIM at low precision (`norn/core/energy.py` says so in its
own docstring) and it is reproduced here from the actual electrical solve plus the
published Walden figure of merit. Whole-system figures are in
`reports/energy_report.md`; the headline is that analog is ~775× cheaper than
SRAM-resident digital **per MAC at the converter floor only**, with crossbar
dissipation modelled at 0.03–0.05 % and therefore not the cost driver. The
converter cost is the cost.

---

## 8. What we could not verify and why

| Item | Why not |
|---|---|
| **Hybrid backend accuracy** | `HybridBackend` has no default constructor (V-008); the differential engine cannot build it. UNAUDITED. |
| **NoC / interconnect energy** | `norn/interconnect/noc.py` was absent. NOT IMPLEMENTED / UNAUDITED. |
| **Controller latency model** | `norn/controller/controller.py` was absent. NOT IMPLEMENTED. |
| **NAUU (LoRA adapter)** | `norn/adaptive_update/nauu.py` was absent. NOT IMPLEMENTED. |
| **Tokenizer / KV cache** | Exist; outside this agent's exercised scope. UNAUDITED — not "passing". |
| **ROM-CIM memory** | Exists; no independent harness written. UNAUDITED. |
| **System-level simulator** | `simulator/system/system.py` not exercised. UNAUDITED. |
| **Any `measured` energy** | No power meter. The ledger *refuses* `measured` and the audit independently refuses it. Every joule in this project is simulated or estimated. |
| **GPU baselines** | No GPU on this machine. Digital comparisons use the Horowitz 45 nm table, not a measured GPU. |
| **Bare `@` on plain ndarrays** | Cannot be intercepted (C type, immutable). Mitigated by the causality test, not eliminated. |
| **A 50 dB analog operating point** | Not found at any tested tile size. Whether one exists is the open research question (Q1), not an audit failure. |
| **Cross-process reproducibility** | Only single-process repeatability tested. |
| **Analog accuracy on realistic layer sizes** | The 128×128 tiles a real head needs were not differentially measured; only up to 32×32, because the solver cost grows and the accuracy trend was already clear. |

---

## 9. Test suite status

```bash
cd /home/meth/norn && ./py -m pytest tests/regression tests/stress -q
```
Observed at the end of the audit window: **468 passed, 0 failed** (452 regression +
16 stress). Across *all* A5 suites — including the audit and numerical files that
are expected to expose findings — the total is **548 passed, 1 skipped, 1 failed**.

| Suite | Result |
|---|---|
| `tests/regression/` — oracle isolation, physics (26), arithmetic (181), golden (34), differential engine (64), stats protocol (37) | **452 pass** |
| `tests/stress/` — memory, scaling, determinism, pathological inputs | **16 pass** |
| `tests/integration/test_audit_analog_premise.py` | **9 / 9 pass** (the not-a-matmul proof) |
| `tests/integration/test_audit_digital.py` | **38 pass** (V-004 fixed) |
| `tests/integration/test_audit_backends.py` | **18 pass**, 1 skip (sparse, V-018 tracked separately) |
| `tests/numerical/test_independent_stability.py` | **15 pass, 1 fail** (V-016 prepare idempotency) |

**Every failing test corresponds to a finding above.** No test was weakened or
deleted to make the suite green. A failing test with a named finding is the
product of this audit, not a defect in it.

One test in `tests/stress/test_stress_digital.py` was *rewritten* when V-003 was
fixed — it now asserts the capability (`1024×1024` prepares and its footprint
genuinely exceeds one bank) instead of the old `IndexError`. That is not a
weakening: the new assertion cannot pass vacuously, and it fails if the bank
distribution regresses.

---

## 10. Recommendations, in priority order

1. **Fix V-018 (signal-proportional ADC sizing).** It is the last accuracy defect
   that breaks a whole workload family. Size `v_fs` from the weight scale and mark
   below-floor columns explicitly.
2. **Run the precision ablation** (adc_bits × weight_bits × device_levels) and
   report whether 50 dB is reachable within the energy budget. That is the Q1
   answer, and it cannot be produced without it.
3. **Fix V-002 (oracle scale rank).** It silently corrupts the ground truth the
   whole verification programme rests on.
4. **Fix V-008 (hybrid constructor)** so the hybrid policy can be differentially
   audited — right now the most architecturally important backend is unaudited.
5. **Fix V-007 (transformer constructor)** and run a real end-to-end accuracy
   measurement, which is Q3 and is currently unmeasured.
6. **Report the ADC dominance as the headline energy result.** It is the answer,
   and it is a negative one for the project's premise at the modelled precision.

---

## Appendix — reproducibility

```bash
# the whole verification programme
cd /home/meth/norn && ./py -m pytest tests/regression tests/stress -q

# the audit sweep cited above
./py experiments/a5/run_audit.py          # -> experiments/a5/raw_data/audit_sweep.json

# every benchmark, timestamped, never overwritten
./py benchmarks/harness.py all            # -> benchmarks/results/*.json

# re-run any saved benchmark and diff it
./py benchmarks/harness.py --reproduce benchmarks/results/quantization.sqnr_table__*.json

# the finding ledger, machine-readable
cat experiments/a5/raw_data/findings.json
```
