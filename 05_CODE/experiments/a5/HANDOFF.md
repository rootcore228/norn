# A5 HANDOFF

## For the next person

You are inheriting an independent verification harness and an audit that found
real problems. Read this before you change anything.

## 1. What is solid

**The electrical solver is correct.** `simulator/analog/solver.py` agrees with a
hand-built nodal model to **2.9e-16 relative** across 2×2 and 3×3 tiles, wire
resistances 0–500 Ω, and TIA conductances 1e-4…1e6 S. It satisfies KCL to machine
precision and Tellegen power balance to 1e-10. Do not "improve" it without
re-running `tests/regression/test_independent_physics.py`; that test is the
independent check, and it is the reason we can believe any analog result at all.

**The digital datapath is correct.** 31–43 dB SQNR, deterministic, consistent with
the quantisation-only floor. The accumulator formula is *exactly* minimal at
power-of-two K (stronger than the contract claims).

**The analog path is not a matmul.** Proven by causality in
`tests/integration/test_audit_analog_premise.py`: stubbing `solve_nodal` to zero
currents collapses the backend output to the ADC floor. Read the docstring of that
file before editing it — the obvious test (`monkeypatch ndarray.__matmul__`) is
impossible, and the file explains why rather than pretending.

## 2. What is broken right now

**V-018 (HIGH, open).** Near-degenerate weight matrices collapse the ADC full
scale toward its floor, so dead columns read as large values. On the `sparse`
workload (2 nonzero weights of 64) the oracle says zero and the analog backend
says ±0.185. This is why sparse SQNR is −1.4 dB while every other family is
11–18 dB. Fix: size `v_fs` from the weight scale, not from a measured current that
can be zero, and mark below-floor columns explicitly.

**V-002 (MEDIUM, open).** `affine_quantize_ref(axis=0)` returns scale shaped
`(N,1)` but `exact_int_linear` expects `(N,)`; the mismatch silently produces a
rank-3 result. **Fix this before trusting anything about the oracle's integer
path.** The golden generator already works around it and says so inline.

**V-013 (MEDIUM, open, and it is the research answer).** Best measured analog
SQNR is 15.3 dB against the project's own 50 dB Q1 bar. Do not write "Q1 passes"
anywhere. The precision ablation (adc_bits × weight_bits × device_levels) that
would find a 50 dB operating point, if one exists, has **not been run**.

**V-008 (MEDIUM, open).** `HybridBackend` has no default constructor, so the
differential engine cannot build it and the hybrid policy is **unaudited**. This
is the most architecturally important backend in the project and nothing
independent has measured it.

**V-007 (MEDIUM, open).** `TinyTransformer(cfg, backend=be)` does not program the
backend it is given. Call `attach_backend(be)` yourself.

## 3. Findings that were fixed while the audit ran

**V-001 (was CRITICAL).** The per-column read calibration collapsed to its ridge
floor (~1e-6) on near-degenerate columns and the backend *divided* by it,
amplifying those columns by 1e6. SQNR reached −111 dB. A3 removed the per-tile
gain fit; structured/seed 1 went from −89.7 dB to +13.5 dB. If you reintroduce any
per-column or per-tile gain, re-run
`test_analog_calibration_gain_stays_physical` and keep the guard relative to the
signal power.

**V-003 (was HIGH).** Only SRAM bank 0 was programmed, so any layer over 512×512
raised `IndexError`. Fixed; 1024×1024 now prepares.

**V-004 (was MEDIUM).** Energy events did not state their bit count, so six
different interpretations reproduced the same joule. A2 added `n_bits=`,
`width=`, `count=` to every note; the audit went from 1 VERIFIED / 6 untraceable
to 7 VERIFIED.

**V-015 (was HIGH).** The ADC applied kT/C noise unconditionally (ignoring
`enable_noise`), so repeated identical calls differed by 2.6e-2. Fixed; repeated
calls are now bit-identical. **If you touch `ADC.sample`, keep the noise gated on
`enable_noise`** — reproducibility is a hard project requirement.

## 4. Conventions you must not break

* **Never weaken a test to make it pass.** Every failing audit test corresponds to
  a numbered finding. If a finding is fixed, the test turns green. If a finding is
  wrong, fix the *finding* with a note, and say why.
* **Never fabricate a number.** If a component is missing, write
  `UNAVAILABLE`/`UNAUDITED`. The harness records missing benchmarks as
  `UNAVAILABLE`, not as a pass.
* **Every benchmark writes a new timestamped file.** Never overwrite. Use
  `--reproduce <file>` to check a saved result rather than editing the JSON.
* **The oracle must stay isolated.** `tests/regression/test_oracle_isolation.py`
  walks the transitive import graph, not just the direct imports. Do not import a
  hardware module into `simulator/mathematical/`, even indirectly.
* **`./py`, never `.venv/bin/python`.** NixOS loader path.

## 5. What to do next, in order

1. **Fix V-018** (signal-proportional ADC sizing). It is the last defect that
   breaks a whole workload family.
2. **Fix V-002** (oracle scale rank). It corrupts the ground truth.
3. **Run the precision ablation.** Sweep `adc_bits` × `weight_bits` ×
   `device_levels`, measure SQNR and joules, and answer Q1 and Q2 together. The
   energy report's §5.2 shows the trade-off analytically: 8 ADC bits are needed
   for 50 dB and cost 4× the energy.
4. **Fix V-008 and audit the hybrid backend.** It is the architectural centrepiece
   and it has no independent measurement.
5. **Measure Q3.** Run the same tiny model through the analog backend and compare
   perplexity against the float64 baseline. Nothing in this audit measures whether
   analog accuracy breaks the model — only whether it is accurate layer by layer.
6. **Sweep the ADC figure of merit.** 50 fJ/conv-step is one number from one
   survey; published values span 100×. Since the ADC is 93–95 % of analog energy,
   this single constant carries most of the project's uncertainty.

## 6. Traps that cost me time

* **`ndarray.__matmul__` cannot be patched** (C type, immutable), and
  `np.asarray` strips subclasses. The premise test uses *causality* for this
  reason; do not "simplify" it back to a grep or a patch that does not work.
* **`backend.py` does `from .solver import solve_nodal`**, so patching
  `solver.solve_nodal` does not affect the backend. Patch
  `backend_mod.solve_nodal`. Getting this wrong reports zero calls and manufactures
  a false CRITICAL.
* **`np.asarray(y, dtype=float64)` hides a float32 return.** The engine checks
  `y_raw.dtype` *before* converting. Do not move that check after the conversion.
* **The analog backend alternates between two output states** if you disable noise
  and forget kT/C — they are different mechanisms.
* **A hand-built nodal model must coalesce zero-resistance wires** (union-find),
  not pin them. Pinning is wrong whenever the wire also touches a floating node,
  and it produced a 3.4 % "bug" that was mine, not the solver's.

## 7. Where the raw data is

| file | what |
|---|---|
| `experiments/a5/raw_data/findings.json` | the finding ledger (machine-readable, with status) |
| `experiments/a5/raw_data/audit_sweep.json` | last full sweep: isolation, accuracy, energy, determinism, stats |
| `benchmarks/results/*.json` | every benchmark run, timestamped |
| `reports/verification_report.md` | the audit writeup |
| `reports/benchmark_report.md` | all benchmark numbers with their source file |
| `reports/energy_report.md` | energy comparison, assumptions, provenance |

Re-run everything with:

```bash
./py -m pytest tests/regression tests/stress -q
./py experiments/a5/run_audit.py
./py benchmarks/harness.py all
```
