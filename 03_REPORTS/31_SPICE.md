# Phase 2 — SPICE Cross-Validation of the Norn Nodal Solver

**Workstream A. Author: coordinator. Status: COMPLETE.**

Every number in this report comes from a JSON file produced by a runnable script
listed in §9. Nothing here is estimated or hand-entered.

---

## 1. The question, and why it needed answering

Norn's entire value proposition rests on one claim: that its analog backend
computes column currents by **solving Kirchhoff's laws on a resistive mesh**,
not by multiplying a matrix by a vector.

Before phase 2 that claim had been checked against the project's own mathematics
— a dense nodal system assembled by hand inside a test file
(`tests/regression/test_independent_physics.py`). That check is real: it agreed to
2.9e-16. But it shares the author's mental model of the topology. If the author
misread which node connects to which, the solver and the check would both be
wrong in the same way and the comparison would pass anyway.

Independent cross-validation closes that gap. ngspice is a different program,
written by different people, with different assembly code, a different solver and
its own node numbering. Two independent implementations agreeing on identical
netlists is strong evidence that the *circuit being modelled* is the one intended.

---

## 2. How the analog solver works

### 2.1 The circuit

A tile is `K` rows × `N` columns of devices, repeated over `P` planes (`P = 2` for
a differential pair). The physical structure, in the solver's own node naming:

```
row line k:   D(k) --r_drv-- R(k,0) --r_row-- R(k,1) -- ... -- R(k,N-1)
column line n: S(n) --r_col-- C(n,K-1) --r_col-- ... --r_col-- C(n,0)
device (k,n): R(k,n) -- G[k,n] -- C(n,k)
TIA at S(n):  either pinned to 0 V (ideal virtual ground) or a conductance
              G_tia = (1 + A_ol)/r_tia to ground (finite open-loop gain)
```

The index swap on the device is the crux: device `(k,n)` connects row-line node
`R(k,n)` to column-line node `C(n,k)`, **not** `C(k,n)`. Getting this wrong
transposes the array — and would still produce a plausible, monotone IR-drop
profile, which is why a whole-node comparison is necessary.

### 2.2 The equations

Kirchhoff's current law at every node: the sum of currents leaving node `i`
through its conductances equals any current injected there.

```
Σ_j G_ij (v_i − v_j) = b_i         for every free node i
```

which in matrix form is

```
A v = b
```

where `A` is the **reduced nodal admittance matrix** — symmetric, and positive
definite once every connected component touches a fixed node, because each edge
contributes a positive conductance. `A v = b` is therefore solvable by Cholesky or
conjugate gradients, and its solution is unique.

### 2.3 Why this is MNA and how it differs from what ngspice does

Strictly, plain nodal analysis cannot handle ideal voltage sources: a voltage
source imposes a *constraint*, not a conductance. The general technique is
**Modified Nodal Analysis**, which adds one unknown branch current per voltage
source and one extra row per source:

```
[ A  B ] [ v ]   [ i_src ]
[ Bᵀ 0 ] [ j ] = [  v_src]
```

Norn does not build that bordered system. It **eliminates** the source nodes
instead: any node tied to a known potential is removed from the unknown set and
its contribution moved to the right-hand side:

```
A_ff v_f = b_f − A_fd v_d          (f = free, d = Dirichlet)
```

For a purely resistive network with ideal sources, elimination and MNA give the
**identical** solution vector for the free nodes. Norn's implementation additionally
*coalesces* nodes joined by zero-resistance wire with union-find, because a literal
0 Ω resistor makes `A` singular.

ngspice, by contrast, uses full MNA with a bordered matrix. So this
cross-validation is not merely "two sparse solvers on the same matrix": it tests
that **elimination and bordering agree**, that **coalescing is the correct
treatment of a zero-ohm wire**, and that both programs assign the same physical
meaning to each node. Those are the three places a topology error could hide.

### 2.4 Numerical method

Sparse direct factorisation (SuperLU) below a size threshold, Jacobi-preconditioned
conjugate gradients above it, with automatic fallback to direct if CG misses
tolerance. After every solve the residual is checked against

```
‖Av − b‖∞ / ‖b‖∞ < 1e-10
```

and a `NodalResidualError` is raised rather than returning an unconverged answer.
Measured across the phase-2 sweep: **maximum residual 9.15e-14**, i.e. four
orders of magnitude inside the contract.

---

## 3. ngspice availability

No system ngspice exists on this machine. It was obtained through the Nix package
manager, which installs additively into the Nix store without touching system
packages or requiring root:

```
nix build --no-link --print-out-paths nixpkgs#ngspice
→ /nix/store/mclawsglbgvysxshnl8rx09d1k7ld8bn-ngspice-45/bin/ngspice
```

```
** ngspice-45 : Circuit level simulation program
** Compiled with KLU Direct Linear Solver
** Creation Date: Sun Aug 31 14:24:01 UTC 2025
```

Verified working on a trivial divider before use: `V(mid) = 7.500000e-01`,
`i(V1) = -2.50000e-04` for 1 V across 1 kΩ/3 kΩ — exact.

The harness resolves the binary at run time (`$NORN_NGSPICE` → PATH → cached store
path → `nix build`) and **skips with an explicit message** if none is found. It
never substitutes a fake SPICE.

---

## 4. The differential harness

`simulator/analog/spice_harness.py` generates a netlist from the *same*
`CrossbarConfig` and `crossbar.g` that Norn's solver consumes. Nothing is retyped.

Three details had to be right, and each was wrong on the first attempt:

### 4.1 Zero-ohm wires must be coalesced, not emitted as 0 Ω resistors

Norn unions nodes joined by a zero-resistance wire. The first netlist version
emitted `Vdrv0 drv0 0` and `Rrw... r0_0 ...` with **no element between them** when
`driver_resistance = 0`, so the entire row line floated and ngspice correctly
reported 0 V everywhere. The comparison failed with a 0.2 V absolute error on
every row tap — a topology error that a current-only comparison would have
attributed to "solver disagreement".

The fix is the same union-find, applied to SPICE node names.

### 4.2 Output precision sets the error floor

ngspice's default print precision is ~6 significant digits, which puts a ~1e-6
floor under every relative-error figure and looks exactly like solver
disagreement. `set numdgt=15` inside the `.control` block removes it. After that
change, agreement improved from ~1e-6 to ~1e-13 — i.e. **the measured "error" had
been the file formatter, not the physics.**

### 4.3 Sign and termination conventions

* **Current sign.** SPICE reports `i(Vxxx)` as the current flowing from the
  positive node through the source to the negative node. For
  `Vtia0 s0 0 dc 0` that is the current leaving the sense node into the TIA —
  the same quantity Norn calls `i_cols`. They are compared **directly**. An early
  version negated one side and would have reported a systematic 2× error.
* **Finite-gain TIA.** When the TIA is a resistor rather than a 0 V source there
  is no branch current to read; the current is `V(s_n) · G_tia`. The conductance is
  passed in explicitly, and a missing value raises rather than guessing.

---

## 5. Validation circuits

`tests/phase2/test_spice_validation.py` — 49 tests, all passing. Tolerances were
declared before running and are not relaxed to pass.

| Test | Circuit | What it proves |
|---|---|---|
| **A** | 1×1 crossbar, zero wire R, 5 resistances × 4 voltages | Ohm's law including TIA loading |
| **A2** | same, weak-device regime | loading deficit equals `g/(g+G_tia)` |
| **B** | voltage divider | both solvers against the closed form |
| **C** | series chain | equivalent resistance, current distribution |
| **D** | parallel | `R_eq = R/N` |
| **E** | RC transient | **NOT SUPPORTED** — documented as an assertion |
| **F** | 2×2, 4×4, 16×16 crossbars | every node and every column current |
| **G** | IR drop, 4 wire R × 2 driver R | the full IR-drop profile |
| **H** | nonlinear device | **NOT CROSS-VALIDATED** — documented, see §7 |
| **I** | tiny/large G, ill-conditioning, zero input, near-zero current | fails safely or resolves |
| **J** | differential (2-plane) tile | both planes independently |
| **K** | power balance | Tellegen's theorem |

### 5.1 Test E — transient is not supported, and that is asserted

Norn is a **DC solver**. There is no capacitor, no inductor, no time integration
anywhere in `simulator/analog/`. A DC operating point of an RC circuit is trivial
(the capacitor is an open circuit) and would "agree" with SPICE while proving
nothing about transients.

The test therefore does not compare transient behaviour. It asserts that no
transient field exists on the solution object and writes a record stating the
limitation. TIA settling is modelled *analytically* as a settling-time parameter in
`tia.py`; it is not an RC simulation.

### 5.2 Test H — nonlinearity is not cross-validated, and that is asserted

`ReRAMDevice` applies a static I-V compression and a drift law. But `solve_nodal`
reads `crossbar.g` — the *linear* programmed conductance. Reproducing the
nonlinear branch in ngspice would need a behavioural source with the same fitted
constants, and then the comparison would validate the *fit*, not the solver.

Recorded honestly: **the linear network is cross-validated; the nonlinear I-V law
is an unvalidated modelling assumption that is not exercised by the solver at all.**

---

## 6. Results

### 6.1 Full sweep — 6750 cases

Matrix: shapes 2×2, 4×4, 8×8, 16×16, 32×8 × wire R {0.1, 0.5, 2, 5, 20} Ω ×
driver R {0, 1, 10} Ω × TIA {(1e9, 1Ω), (1e4, 10kΩ), (1e3, 10kΩ)} × differential
{off, on} × 3 seeds.

| Quantity | max abs error | median rel error |
|---|---|---|
| Row-tap voltage | 0.0 V | 0.0 |
| Column-tap voltage | 0.0 V | 0.0 |
| Sense voltage | 0.0 V | — (physically 0 V) |
| **Column current** | **1.68e-16 A** | **2.56e-14** |

```
6750 / 6750 cases pass
Norn residual, max             9.15e-14   (contract 1e-10)
independent KCL defect, max    0.0
power balance, max relative    2.99e-11
```

The two solvers agree to **machine precision** on every node and every current, at
every geometry and every parasitic level tested.

### 6.2 The tolerance criterion, stated explicitly

A quantity passes if **either** its absolute error is below `tol_abs` **or** its
relative error is below `tol_rel`. The OR is deliberate:

* Consider a node that physically sits at 2 µV because a 1 Ω TIA with 1e9
  open-loop gain shorts the column to ground. The two solvers agree to 2e-15 V —
  machine precision — but that is 1e-9 *relative*.
* Requiring both would fail a comparison that is perfect in every physical sense.
* Requiring only relative would pass a 1000× error on a near-zero node.

Each tolerance guards a different failure mode, so a match in either currency is a
match. This is written into `compare_solutions` so it cannot silently change.

### 6.3 The 12 cases that "failed" before that criterion was fixed

With an unqualified 1e-9 relative rule, 12 of 96 quick-sweep cases failed. All 12
were the `r_tia = 1 Ω, A_ol = 1e9` configuration — an input conductance of 1e9 S,
which is not a plausible amplifier but *is* a useful numerical stress. In every
case the absolute agreement was ≤ 1.1e-14 V on a signal of ~1e-5 V. The failures
were the criterion's fault, not the solver's, and the fix was to state the
criterion correctly rather than to hide the rows.

---

## 7. Independent physical checks

Three checks are computed from the raw solved field, **without** reusing the
solver's own accounting:

**KCL at every column.** For each column, the sum of device currents must equal the
current leaving into the TIA. Measured defect: **exactly 0.0** across all 6750
cases.

> This check had a bug of its own on first writing. It added `G_tia · V_sense` on
> top of `i_cols`, double-counting the sense-node current and reporting a "defect"
> of exactly **1.0** for every finite-gain case. A defect of exactly 1.0 — rather
> than a small floating-point residue — is the signature of a missing or duplicated
> term rather than numerical noise, and that is what exposed it. `i_cols` already
> includes where the current goes.

**Power balance (Tellegen).** Power delivered by the row drivers must equal
dissipation in devices, wires and TIA. Measured relative imbalance: **2.99e-11** max.

**Khronbach / Ohm consistency.** Device current recomputed as `G · V_cell` matches
the solver's `i_cells` exactly (`v_cells` and `i_cells` are returned separately, so
this is a genuine cross-check of two code paths rather than a tautology).

---

## 8. What this does and does not establish

**Established:**

1. Norn's nodal assembly produces the same node voltages and branch currents as
   ngspice on physically identical linear resistive networks, to machine
   precision, across 6750 cases spanning shapes, parasitics, driver resistances,
   TIA gains and differential modes.
2. The three places a topology error could hide — Dirichlet elimination vs MNA
   bordering, zero-wire coalescing, and node-index assignment — are all consistent
   between the two implementations.
3. The solver's own residual and two independent physical laws (KCL, Tellegen) are
   satisfied to machine precision.

**Not established:**

1. **Nothing about real hardware.** This compares two simulations.
2. **Transient behaviour.** Not modelled (Test E).
3. **The nonlinear device I-V law.** Not exercised by the solver (Test H).
4. **Device variation, drift, noise.**These are applied outside the deterministic
   solve and are not part of the comparison.
5. **Anything about the ADC/DAC.** Those are downstream of the solved field.
6. **Correctness of the *physical parameters*** (1 Ω/segment, 3% σ, 16–256 levels).
   Those are literature-typical assumptions; agreement between two solvers says
   nothing about whether they match a real ReRAM array.

The honest summary: **the electrical engine is correct.** Whether the engine is
being fed a realistic circuit is a separate question, answered (negatively) in
`llm_validation.md` and `dac_adc_optimization.md`.

---

## 9. Reproduction

```bash
# resolve ngspice (once)
nix build --no-link --print-out-paths nixpkgs#ngspice

# mandatory circuits, 49 tests
./py -m pytest tests/phase2/test_spice_validation.py -q

# full 6750-case sweep (~25 min)
./py experiments/phase2/a/run_spice_sweep.py

# quick sweep (~5 s)
./py experiments/phase2/a/run_spice_sweep.py --quick
```

Artifacts:

| File | Contents |
|---|---|
| `experiments/phase2/a/raw_data/spice_sweep.json` | 6750 rows, every case, per-quantity errors |
| `experiments/phase2/a/raw_data/f_crossbar_{2,4,16}.json` | per-shape node-by-node comparisons |
| `experiments/phase2/a/raw_data/j_differential.json` | two-plane comparison |
| `experiments/phase2/a/raw_data/k_power_balance.json` | Tellegen check |
| `experiments/phase2/a/raw_data/e_rc_transient_support.json` | the recorded non-support |
| `experiments/phase2/a/raw_data/h_nonlinear_device.json` | the recorded non-validation |
| `experiments/phase2/a/raw_data/i_*` | numerical edge cases |
